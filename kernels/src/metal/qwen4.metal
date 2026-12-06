// Metal Qwen 4 (ABI 6): the hyper-connection norm, mix and update, silu, the n-gram gate and sparse attention (QSA),
// ported from cuda/qwen4.cu kernel for kernel. backend.mm runs the shared checks; f32 math as the CPU reference has
// it, sums in a different order (the tests compare within tolerance). QSA scores and picks blocks in one threadgroup
// a row (a radix select over the scores' bits) and attends in a split-position online softmax, one simdgroup a q head.
#include <metal_stdlib>

#include "args.h"

using namespace metal;

typedef device const uchar* bytes_in;

static inline float sigmoid1(float x) { return 1.0f / (1.0f + exp(-x)); }

// The sum of v over the threadgroup (nt threads, whole simdgroups), the same value in every thread. part holds 32
// floats; the barriers on both sides let a caller reduce again with the same part.
static float tg_sum(float v, threadgroup float* part, uint tid, uint nt, uint sg, uint lane) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0;
  for (uint i = 0; i < nt / 32; ++i) s += part[i];
  return s;
}

/// hc_norm: threadgroup (row r, stream s): out = x / sqrt(mean(x^2) + eps) * w[s].
kernel void vv_hc_norm(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], device uchar* out [[buffer(2)]],
                       constant hc_args& a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const uint r = g.x, s = g.y, nt = ntg.x;
  device const float* xs = (device const float*)(x + u64(r) * a.x_rs) + u64(s) * a.d;
  device const float* ws = (device const float*)(w + u64(s) * a.y_rs);
  device half* o = (device half*)(out + u64(r) * a.out_rs) + u64(s) * a.d;
  float ss = 0;
  for (uint i = tid; i < a.d; i += nt) ss += xs[i] * xs[i];
  const float scale = 1.0f / precise::sqrt(tg_sum(ss, part, tid, nt, sg, lane) / float(a.d) + a.eps);
  for (uint i = tid; i < a.d; i += nt) o[i] = half(xs[i] * scale * ws[i]);
}

/// silu: thread (column, row) out = x / (1 + e^-x); each thread reads the x it writes, so out may be x.
kernel void vv_silu(bytes_in x [[buffer(0)]], device uchar* out [[buffer(1)]], constant ew_args& a [[buffer(2)]],
                    uint2 g [[thread_position_in_grid]]) {
  const float v = ((device const half*)(x + g.y * a.rs0))[g.x];
  ((device half*)(out + g.y * a.rs2))[g.x] = half(v / (1.0f + exp(-v)));
}

/// hc_mix: thread (i, row) out = sum over streams s ascending of xn[s d + i] sigmoid(gate[s d + i]), in f32.
kernel void vv_hc_mix(bytes_in xn [[buffer(0)]], bytes_in gate [[buffer(1)]], device uchar* out [[buffer(2)]],
                      constant hc_args& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  device const half* xr = (device const half*)(xn + g.y * a.x_rs);
  device const half* gr = (device const half*)(gate + g.y * a.y_rs);
  float acc = 0;
  for (uint s = 0; s < a.hc; ++s) acc += float(xr[s * a.d + g.x]) * sigmoid1(float(gr[s * a.d + g.x]));
  ((device half*)(out + g.y * a.out_rs))[g.x] = half(acc);
}

/// hc_post: thread (column c of hc d, row) x[c] += y[c % d] (2 sigmoid(inject[c / d])), in f32.
kernel void vv_hc_post(device uchar* x [[buffer(0)]], bytes_in y [[buffer(1)]], bytes_in inj [[buffer(2)]],
                       constant hc_args& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const uint s = g.x / a.d, i = g.x - s * a.d;
  const float z = a.inj_f32 ? ((device const float*)(inj + g.y * a.z_rs))[s]
                            : float(((device const half*)(inj + g.y * a.z_rs))[s]);
  device float* xr = (device float*)(x + g.y * a.x_rs);
  xr[g.x] += float(((device const half*)(y + g.y * a.y_rs))[i]) * (2.0f * sigmoid1(z));
}

/// ple_gate: threadgroup (row r, stream s) of the n-gram gate. Every thread reads only the x elements it writes, and
/// reads them all before its writes.
kernel void vv_ple_gate(device uchar* x [[buffer(0)]], bytes_in key [[buffer(1)]], bytes_in value [[buffer(2)]],
                        bytes_in wk [[buffer(3)]], bytes_in wq [[buffer(4)]], bytes_in wc [[buffer(5)]],
                        device uchar* out [[buffer(6)]], constant ple_args& a [[buffer(7)]],
                        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint2 ntg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const uint r = g.x, s = g.y, d = a.d, nt = ntg.x;
  device float* xs = (device float*)(x + u64(r) * a.x_rs) + u64(s) * d;
  device const half* ks = (device const half*)(key + u64(r) * a.key_rs) + u64(s) * d;
  device const half* val = (device const half*)(value + u64(r) * a.value_rs);
  device const float* wks = (device const float*)(wk + u64(s) * a.wk_rs);
  device const float* wqs = (device const float*)(wq + u64(s) * a.wq_rs);
  device const float* wcs = (device const float*)(wc + u64(s) * a.wc_rs);
  device half* o = (device half*)(out + u64(r) * a.out_rs) + u64(s) * d;
  float kk = 0, qq = 0;
  for (uint i = tid; i < d; i += nt) {
    const float kv = ks[i];
    kk += kv * kv;
    qq += xs[i] * xs[i];
  }
  const float kscale = 1.0f / precise::sqrt(tg_sum(kk, part, tid, nt, sg, lane) / float(d) + a.eps);
  const float qscale = 1.0f / precise::sqrt(tg_sum(qq, part, tid, nt, sg, lane) / float(d) + a.eps);
  float dot = 0;
  for (uint i = tid; i < d; i += nt) dot += (float(ks[i]) * kscale * wks[i]) * (xs[i] * qscale * wqs[i]);
  const float t = tg_sum(dot, part, tid, nt, sg, lane) * (1.0f / precise::sqrt(float(d)));
  const float gt = sigmoid1(float((t > 0) - (t < 0)) * precise::sqrt(max(fabs(t), 1e-6f)));
  float gg = 0;
  for (uint i = tid; i < d; i += nt) {
    const float v = float(val[i]) * gt;
    gg += v * v;
  }
  const float vscale = 1.0f / precise::sqrt(tg_sum(gg, part, tid, nt, sg, lane) / float(d) + a.eps);
  for (uint i = tid; i < d; i += nt) {
    const float v = float(val[i]) * gt;
    o[i] = half(v * vscale * wcs[i]);
    xs[i] += v;
  }
}

/// qsa_write: thread (c, row) copies the raw key's element c into k at the row's slot, and with pooled, the pooled
/// key's into v where the slot ends a block. A slot outside the pool (the checks allow none) writes nothing.
kernel void vv_qsa_write(bytes_in raw [[buffer(0)]], bytes_in pooled [[buffer(1)]], bytes_in slots [[buffer(2)]],
                         device uchar* k [[buffer(3)]], device uchar* v [[buffer(4)]],
                         constant qsa_kv_args& a [[buffer(5)]], uint2 g [[thread_position_in_grid]]) {
  const int slot = *(device const int*)(slots + u64(g.y) * a.slots_rs);
  if (slot < 0 || uint(slot) >= a.n_slots) return;
  if (a.has_raw)
    ((device half*)(k + u64(slot) * a.idx_rs))[g.x] = ((device const half*)(raw + u64(g.y) * a.raw_rs))[g.x];
  if (a.has_pooled && uint(slot) % a.block == a.block - 1)
    ((device half*)(v + u64(slot) * a.idx_rs))[g.x] = ((device const half*)(pooled + u64(g.y) * a.pooled_rs))[g.x];
}

/// qsa_pool: threadgroup a row; at a row whose slot ends a block, the f32 mean of that block's raw keys in slot order,
/// rmsnorm, times w; zeros at every other row.
kernel void vv_qsa_pool(bytes_in k [[buffer(0)]], bytes_in slots [[buffer(1)]], bytes_in w [[buffer(2)]],
                        device uchar* out [[buffer(3)]], constant qsa_kv_args& a [[buffer(4)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  threadgroup float sum[QSA_MAX_HD];
  const int last = *(device const int*)(slots + u64(r) * a.slots_rs);
  device half* o = (device half*)(out + u64(r) * a.out_rs);
  if (last < 0 || uint(last) >= a.n_slots || uint(last) % a.block != a.block - 1) {
    for (uint c = tid; c < a.hd; c += nt) o[c] = half(0.0f);
    return;
  }
  float ss = 0;
  for (uint c = tid; c < a.hd; c += nt) {
    float acc = 0;
    for (uint j = 0; j < a.block; ++j) acc += float(((device const half*)(k + u64(uint(last) - a.block + 1 + j) * a.idx_rs))[c]);
    acc *= 1.0f / float(a.block);
    sum[c] = acc;
    ss += acc * acc;
  }
  const float scale = 1.0f / precise::sqrt(tg_sum(ss, part, tid, nt, sg, lane) / float(a.hd) + a.eps);
  for (uint c = tid; c < a.hd; c += nt) o[c] = half(sum[c] * scale * *(device const float*)(w + u64(c) * a.w_rs));
}

// Row r's sequence and position; false for a padding row (decode length 0, or a row past every span).
static bool qsa_row(bytes_in start, bytes_in lens, constant qsa_args& a, uint r, thread uint& seq, thread int& p) {
  if (!a.has_start) {
    seq = r;
    p = *(device const int*)(lens + u64(r) * a.lens_rs) - 1;
    return p >= 0;
  }
  uint first = 0;
  for (uint s = 0; s < a.seqs; ++s) {
    const uint len = uint(max(*(device const int*)(lens + u64(s) * a.lens_rs), 0));
    if (r < first + len) {
      seq = s;
      p = *(device const int*)(start + u64(s) * a.start_rs) + int(r - first);
      return true;
    }
    first += len;
  }
  return false;
}

static inline u64 qsa_slot(bytes_in table, constant qsa_args& a, uint seq, uint p) {
  return u64(*(device const int*)(table + u64(seq) * a.table_rs + u64(p / a.block_tokens) * 4)) * a.block_tokens +
         p % a.block_tokens;
}

// The exclusive prefix sum of v over the threadgroup (QSA_THREADS threads), and the total.
static uint tg_scan(uint v, threadgroup uint* part, uint sg, uint lane, uint nsg, thread uint& total) {
  const uint x = simd_prefix_exclusive_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 31) part[sg] = x + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0;
  total = 0;
  for (uint i = 0; i < nsg; ++i) {
    if (i < sg) before += part[i];
    total += part[i];
  }
  return x + before;
}

/// qsa_select: threadgroup a sparse row (row0 + the threadgroup's): every complete block's score into scores (f32,
/// >= 0, so its bits order as the floats do), the top-th largest by a radix select over those bits, 8 bits a pass,
/// then the picked blocks in ascending order, ties to the lower block, and with has_sel the same picks as bits of
/// the row's sel words (bit b % 32 of word b / 32, every word to the one holding block nb - 1). Dense rows and padding
/// pick nothing.
kernel void vv_qsa_select(bytes_in iq [[buffer(0)]], bytes_in pooled [[buffer(1)]], bytes_in table [[buffer(2)]],
                          bytes_in start [[buffer(3)]], bytes_in lens [[buffer(4)]], device float* scores [[buffer(5)]],
                          device int* picked [[buffer(6)]], device uint* sel [[buffer(7)]],
                          constant qsa_args& a [[buffer(8)]],
                          uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[QSA_MAX_IQ];
  threadgroup atomic_uint hist[256];
  threadgroup uint part[QSA_THREADS / 32];
  threadgroup uint s_prefix, s_left;
  const uint r = a.row0 + tg, nt = QSA_THREADS, nsg = QSA_THREADS / 32;
  uint seq;
  int p;
  if (!qsa_row(start, lens, a, r, seq, p)) return;
  const uint nb = uint(p + 1) / a.block;
  if (nb <= a.top) return;
  device float* sc = scores + u64(tg) * a.max_nb;
  device const half* qrow = (device const half*)(iq + u64(r) * a.iq_rs);
  for (uint i = tid; i < a.ih * a.ihd; i += nt) qs[i] = qrow[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < nb; b += nt) {
    device const half* key = (device const half*)(pooled + qsa_slot(table, a, seq, b * a.block + a.block - 1) * a.pooled_rs);
    float s = 0;
    for (uint h = 0; h < a.ih; ++h) {
      float dot = 0;
      for (uint c = 0; c < a.ihd; ++c) dot += qs[h * a.ihd + c] * float(key[c]);
      s += max(0.0f, dot);
    }
    sc[b] = s;
  }
  if (tid == 0) s_prefix = 0, s_left = a.top;
  uint mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint i = tid; i < 256; i += nt) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint prefix = s_prefix;
    for (uint b = tid; b < nb; b += nt) {
      const uint key = as_type<uint>(sc[b]);
      if ((key & mask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 255], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint left = s_left, bin = 255;
      for (; bin > 0 && atomic_load_explicit(&hist[bin], memory_order_relaxed) < left; --bin)
        left -= atomic_load_explicit(&hist[bin], memory_order_relaxed);
      s_prefix = prefix | bin << shift;
      s_left = left;
    }
    mask |= 255u << shift;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint t = s_prefix, ties = s_left;  // of the blocks whose score is t, the first `ties` are picked
  uint ties_before = 0, out_before = 0;
  device int* row_picked = picked + u64(tg) * a.top;
  for (uint b0 = 0; b0 < nb; b0 += nt) {
    const uint b = b0 + tid;
    const uint key = b < nb ? as_type<uint>(sc[b]) : 0;
    const uint tie = b < nb && key == t;
    uint n_ties, n_take;
    const uint tie_rank = ties_before + tg_scan(tie, part, sg, lane, nsg, n_ties);
    const uint take = b < nb && (key > t || (tie && tie_rank < ties));
    const uint at = out_before + tg_scan(take, part, sg, lane, nsg, n_take);
    if (take) row_picked[at] = int(b);
    if (a.has_sel) {  // the simdgroup's 32 blocks b0 + 32 sg .. as one word of bits (nt is a multiple of 32)
      const uint bits = simd_or(take ? 1u << lane : 0u);  // lane l holds block b0 + 32 sg + l
      if (lane == 0 && b0 + 32 * sg < nb) sel[u64(a.row0 + tg) * a.sel_words + b0 / 32 + sg] = bits;
    }
    ties_before += n_ties;
    out_before += n_take;
  }
}

// The positions a row attends to, i < its count: all of [0, p] for a dense row, else the picked blocks (ascending)
// and the tail.
static inline uint qsa_position(constant qsa_args& a, device const int* picked, bool dense, uint nb, uint i) {
  if (dense) return i;
  const uint sel = a.top * a.block;
  return i < sel ? uint(picked[i / a.block]) * a.block + i % a.block : nb * a.block + (i - sel);
}

#define QSA_MAX_E 8  // head_dim up to 256 over 32 lanes

/// qsa_attend: threadgroup (row, kv head, split) of one simdgroup a q head of the kv head's group; each keeps its online
/// softmax over the split's share of the row's positions. With one split it writes the output, else (m, l, acc) for
/// vv_qsa_combine.
kernel void vv_qsa_attend(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                          bytes_in table [[buffer(3)]], bytes_in start [[buffer(4)]], bytes_in lens [[buffer(5)]],
                          device const int* picked [[buffer(6)]], device float* partial [[buffer(7)]],
                          device uchar* out [[buffer(8)]], constant qsa_args& a [[buffer(9)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint w [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint group = a.heads / a.kv_heads, kvh = tg.y, split = tg.z, h = kvh * group + w, r = a.row0 + tg.x;
  uint seq = 0;
  int p = -1;
  const bool live = qsa_row(start, lens, a, r, seq, p);
  const uint nb = live ? uint(p + 1) / a.block : 0;
  const bool dense = nb <= a.top;
  const uint n = !live ? 0 : dense ? uint(p + 1) : a.top * a.block + (uint(p + 1) - nb * a.block);
  const uint per = (n + a.splits - 1) / a.splits, i0 = min(n, per * split), i1 = min(n, i0 + per);
  device const int* row_picked = picked + u64(tg.x) * a.top;
  device const half* qr = (device const half*)(q + u64(r) * a.q_rs) + u64(h) * a.hd;
  float qv[QSA_MAX_E], acc[QSA_MAX_E];
  for (uint e = 0; e < QSA_MAX_E; ++e) {
    const uint c = lane + 32 * e;
    qv[e] = c < a.hd ? float(qr[c]) : 0.0f;
    acc[e] = 0;
  }
  float m = -INFINITY, l = 0;
  // Lane j looks up the slot of position i + j of the next 32 (the pick, then the block table), so the walk below
  // loads each position's K and V without waiting on those two reads first, several positions at a time; the sums
  // run in the same order as one position at a time. Looked up in the walk, a position's pick, block and K reads
  // waited on each other: 118 us a layer for 640 positions in 16 splits of 40 (m18 1-chat decode, M5, 6 Dec).
  for (uint i = i0; i < i1; i += 32) {
    const uint cnt = min(32u, i1 - i);
    const uint mine = lane < cnt ? uint(qsa_slot(table, a, seq, qsa_position(a, row_picked, dense, nb, i + lane))) : 0;
#pragma unroll 4
    for (uint j = 0; j < cnt; ++j) {
      const u64 slot = simd_shuffle(mine, ushort(j));
      device const half* kr = (device const half*)(kp + slot * a.k_rs) + u64(kvh) * a.hd;
      float dot = 0;
      for (uint e = 0; e < QSA_MAX_E; ++e)
        if (lane + 32 * e < a.hd) dot += qv[e] * float(kr[lane + 32 * e]);
      const float s = simd_sum(dot) * a.scale, mn = max(m, s), corr = exp(m - mn), pe = exp(s - mn);
      device const half* vr = (device const half*)(vp + slot * a.v_rs) + u64(kvh) * a.hd;
      l = l * corr + pe;
      for (uint e = 0; e < QSA_MAX_E; ++e)
        if (lane + 32 * e < a.hd) acc[e] = acc[e] * corr + pe * float(vr[lane + 32 * e]);
      m = mn;
    }
  }
  if (a.splits == 1) {
    device half* o = (device half*)(out + u64(r) * a.out_rs) + u64(h) * a.hd;
    for (uint e = 0; e < QSA_MAX_E; ++e)
      if (lane + 32 * e < a.hd) o[lane + 32 * e] = half(l > 0 ? acc[e] / l : 0.0f);
    return;
  }
  device float* part = partial + ((u64(tg.x) * a.heads + h) * a.splits + split) * (a.hd + 2);
  if (lane == 0) part[0] = m, part[1] = l;
  for (uint e = 0; e < QSA_MAX_E; ++e)
    if (lane + 32 * e < a.hd) part[2 + lane + 32 * e] = acc[e];
}

/// qsa_combine: threadgroup (row, head): the splits' partial softmaxes in split order.
kernel void vv_qsa_combine(device const float* partial [[buffer(0)]], device uchar* out [[buffer(1)]],
                           constant qsa_args& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]]) {
  const uint r = a.row0 + tg.x, h = tg.y, nt = ntg.x;
  device const float* part = partial + (u64(tg.x) * a.heads + h) * a.splits * (a.hd + 2);
  float m = -INFINITY;
  for (uint s = 0; s < a.splits; ++s) m = max(m, part[s * (a.hd + 2)]);
  device half* o = (device half*)(out + u64(r) * a.out_rs) + u64(h) * a.hd;
  for (uint c = tid; c < a.hd; c += nt) {
    float l = 0, acc = 0;
    for (uint s = 0; s < a.splits; ++s) {
      device const float* ps = part + s * (a.hd + 2);
      if (ps[1] == 0) continue;
      const float f = exp(ps[0] - m);
      l += ps[1] * f;
      acc += ps[2 + c] * f;
    }
    o[c] = half(l > 0 ? acc / l : 0.0f);
  }
}
