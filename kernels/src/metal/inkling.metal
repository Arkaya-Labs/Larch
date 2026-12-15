// Inkling 2's larch.h entries (ABI 6) on Metal, in the CPU reference's f32 order (kernels/src/cpu/inkling.cpp and
// attn_rel in ops.cpp). backend.mm checks every shape and dtype on the host; nothing here checks data, except that a
// bad expert id or relative distance reads nothing out of bounds. Sums accumulate in f32 where the reference's are in
// double: the tolerances of kernels/tests/inkling.cpp allow that.
#include <metal_stdlib>

#include "args.h"

using namespace metal;

typedef device const uchar* bytes_in;

template <typename T>
static inline T at(bytes_in p, u64 rs, uint i) {  // element i of a vector, or row i's first element
  return *(device const T*)(p + i * rs);
}
// Element i of a row that is f32 or f16.
static inline float load(bytes_in row, uint i, uint f32) {
  return f32 ? ((device const float*)row)[i] : float(((device const half*)row)[i]);
}
static inline void store(device uchar* row, uint i, uint f32, float v) {
  if (f32)
    ((device float*)row)[i] = v;
  else
    ((device half*)row)[i] = half(v);
}

/// softcap: out = cap tanh(x / cap), thread (column, row). Each thread reads the x it writes, so out may be x.
kernel void vv_softcap(bytes_in x [[buffer(0)]], device uchar* out [[buffer(1)]], constant softcap_args& a [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
  const float v = ((device const float*)(x + u64(g.y) * a.x_rs))[g.x];
  ((device float*)(out + u64(g.y) * a.out_rs))[g.x] = a.cap * precise::tanh(v * (1.0f / a.cap));
}

/// loop_gate: out = (x - tanh(forget) x) + tanh(gain) msg, thread (column, row). out may be x.
kernel void vv_loop_gate(bytes_in x [[buffer(0)]], bytes_in msg [[buffer(1)]], bytes_in gain [[buffer(2)]],
                         bytes_in forget [[buffer(3)]], device uchar* out [[buffer(4)]],
                         constant loop_gate_args& a [[buffer(5)]], uint2 g [[thread_position_in_grid]]) {
  const float xi = ((device const float*)(x + u64(g.y) * a.x_rs))[g.x];
  const float m = ((device const float*)(msg + u64(g.y) * a.msg_rs))[g.x];
  const float gn = load(gain + u64(g.y) * a.gain_rs, g.x, a.f32_gain);
  const float fg = load(forget + u64(g.y) * a.forget_rs, g.x, a.f32_forget);
  const float kept = xi - precise::tanh(fg) * xi;
  ((device float*)(out + u64(g.y) * a.out_rs))[g.x] = kept + precise::tanh(gn) * m;
}

/// situ_mul: thread (k, slot j, row r) of the fused gate-up output. An expert id outside the scale table gives NaN, so
/// a bad id shows in the output instead of reading past the table.
kernel void vv_situ_mul(bytes_in gu [[buffer(0)]], bytes_in ids [[buffer(1)]], bytes_in scale [[buffer(2)]],
                        device uchar* out [[buffer(3)]], constant situ_args& a [[buffer(4)]],
                        uint3 g [[thread_position_in_grid]]) {
  const uint k = g.x, j = g.y, r = g.z;
  bytes_in row = gu + u64(r) * a.gu_rs;
  float gt = load(row, j * 2 * a.ff + k, a.f32_in), u = load(row, j * 2 * a.ff + a.ff + k, a.f32_in);
  if (a.has_scale) {
    const int e = ((device const int*)(ids + u64(r) * a.ids_rs))[j];
    const float s = e >= 0 && uint(e) < a.experts ? at<float>(scale, a.scale_rs, uint(e)) : NAN;
    gt *= s;
    u *= s;
  }
  const float act = a.beta * precise::tanh(gt * (1.0f / a.beta)) * (1.0f / (1.0f + precise::exp(-gt)));
  const float up = a.lin_beta > 0.0f ? a.lin_beta * precise::tanh(u * (1.0f / a.lin_beta)) : u;
  ((device half*)(out + u64(r) * a.out_rs))[j * a.ff + k] = half(act * up);
}

/// clip_norm: simdgroup (head h, row r); lane l holds elements l, l + 32, ... of the head. out may be x: each lane
/// reads its elements before it writes them.
kernel void vv_clip_norm(bytes_in x [[buffer(0)]], bytes_in scale [[buffer(1)]], bytes_in pos [[buffer(2)]],
                         device uchar* out [[buffer(3)]], constant clip_args& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  bytes_in xr = x + u64(r) * a.x_rs;
  device const float* sc = (device const float*)(scale + u64(h) * a.scale_rs);
  float y[CLIP_MAX_DIM / 32];
  float ss = 0;
  for (uint m = 0; m < CLIP_MAX_DIM / 32; ++m) {
    const uint i = lane + 32 * m;
    y[m] = 0;
    if (i >= a.dim) continue;
    float v = load(xr, h * a.dim + i, a.f32_in);
    if (a.has_scale) v *= sc[i];
    y[m] = v;
    ss += v * v;
  }
  const float inv = 1.0f / max(precise::sqrt(simd_sum(ss)), a.t);
  float tau = 1.0f;
  if (a.has_pos) {
    float p = float(at<int>(pos, a.pos_rs, r)) + 1.0f;
    p = max(p * (1.0f / float(a.floor)), 1.0f);
    tau = precise::log(p) * a.alpha + 1.0f;
  }
  device uchar* o = out + u64(r) * a.out_rs;
  for (uint m = 0; m < CLIP_MAX_DIM / 32; ++m) {
    const uint i = lane + 32 * m;
    if (i >= a.dim) break;
    float v = y[m] * inv * a.t;
    if (a.has_pos) v *= tau;
    store(o, h * a.dim + i, a.f32_out, v);
  }
}

/// depth_mix: threadgroup r takes row r. One pass over the d columns sums each state's squares and its dot with
/// each query (a state's norm scales its dots, so they need not wait for it); then each query's softmax over the
/// states, and the weighted sum of the normed states.
kernel void vv_depth_mix(bytes_in states [[buffer(0)]], bytes_in query [[buffer(1)]], device uchar* out [[buffer(2)]],
                         constant depth_args& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SUMS = DEPTH_MAX_STATES * (DEPTH_MAX_Q + 1);
  threadgroup float part[DEPTH_THREADS / 32][SUMS];
  threadgroup float total[SUMS];
  const uint per = a.nq + 1, used = a.n * per;  // sum j * per: state j's squares; + 1 + i: its dot with query i
  float acc[SUMS];
  for (uint i = 0; i < SUMS; ++i) acc[i] = 0;
  for (uint k = tid; k < a.d; k += DEPTH_THREADS) {
    float qk[DEPTH_MAX_Q];
    for (uint i = 0; i < a.nq; ++i) qk[i] = ((device const float*)(query + u64(i) * a.q_rs))[k];
    for (uint j = 0; j < a.n; ++j) {
      const float v = ((device const float*)(states + u64(j) * a.st_rs))[u64(r) * a.d + k];
      acc[j * per] += v * v;
      for (uint i = 0; i < a.nq; ++i) acc[j * per + 1 + i] += v * qk[i];
    }
  }
  for (uint i = 0; i < used; ++i) {
    const float s = simd_sum(acc[i]);
    if (lane == 0) part[sg][i] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < used) {
    float s = 0;
    for (uint w = 0; w < DEPTH_THREADS / 32; ++w) s += part[w][tid];
    total[tid] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv[DEPTH_MAX_STATES];
  for (uint j = 0; j < a.n; ++j) inv[j] = 1.0f / precise::sqrt(total[j * per] / float(a.d) + 1e-6f);
  const float root_d = precise::sqrt(float(a.d));
  device float* o = (device float*)(out + u64(r) * a.out_rs);
  for (uint i = 0; i < a.nq; ++i) {
    float p[DEPTH_MAX_STATES];
    float mx = -INFINITY, z = 0;
    for (uint j = 0; j < a.n; ++j) {
      p[j] = total[j * per + 1 + i] * inv[j] / root_d;
      mx = max(mx, p[j]);
    }
    for (uint j = 0; j < a.n; ++j) {
      p[j] = precise::exp(p[j] - mx);
      z += p[j];
    }
    for (uint k = tid; k < a.d; k += DEPTH_THREADS) {
      float v = 0;
      for (uint j = 0; j < a.n; ++j)
        v += p[j] * (((device const float*)(states + u64(j) * a.st_rs))[u64(r) * a.d + k] * inv[j]);
      o[i * a.d + k] = v / z;
    }
  }
}

/// depth_mix for d a multiple of 4 up to 4 DEPTH_REG_THREADS: threadgroup r takes row r, thread t columns 4 t .. 4 t + 3
/// of every state, held in registers, so each state is read once (vv_depth_mix reads them twice). Each thread's
/// squares and query dots reduce over the threadgroup once (simd_sum, then the simdgroups' partials). Thread j < n
/// then forms state j's norm and thread i < queries query i's softmax, once for the row (every thread doing it
/// was 46,000 exps and roots a row on one GPU core), and every thread writes its 4 columns of each query's
/// output from them, in vv_depth_mix's order. Loops over states and queries run to their compile-time bounds, so
/// v and qk stay in registers.
kernel void vv_depth_mix_reg(bytes_in states [[buffer(0)]], bytes_in query [[buffer(1)]], device uchar* out [[buffer(2)]],
                             constant depth_args& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SUMS = DEPTH_MAX_STATES * (DEPTH_MAX_Q + 1);
  threadgroup float part[DEPTH_REG_THREADS / 32][SUMS];
  threadgroup float total[SUMS], inv[DEPTH_MAX_STATES], p[DEPTH_MAX_Q][DEPTH_MAX_STATES], z[DEPTH_MAX_Q];
  const uint per = a.nq + 1, used = a.n * per, k = 4 * tid;  // sum j * per: state j's squares; + 1 + i: its dot with query i
  const bool mine = k < a.d;
  float4 v[DEPTH_MAX_STATES], qk[DEPTH_MAX_Q];
  for (uint i = 0; i < DEPTH_MAX_Q; ++i)
    qk[i] = mine && i < a.nq ? float4(*(device const packed_float4*)(query + u64(i) * a.q_rs + 4 * k)) : 0.0f;
  for (uint j = 0; j < DEPTH_MAX_STATES; ++j)
    v[j] = mine && j < a.n ? float4(*(device const packed_float4*)(states + u64(j) * a.st_rs + 4 * (u64(r) * a.d + k)))
                           : 0.0f;
  for (uint j = 0; j < DEPTH_MAX_STATES && j < a.n; ++j) {
    const float ss = simd_sum(dot(v[j], v[j]));
    if (lane == 0) part[sg][j * per] = ss;
    for (uint i = 0; i < DEPTH_MAX_Q && i < a.nq; ++i) {
      const float s = simd_sum(dot(v[j], qk[i]));
      if (lane == 0) part[sg][j * per + 1 + i] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < used) {
    float s = 0;
    for (uint w = 0; w < nsg; ++w) s += part[w][tid];
    total[tid] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.n) inv[tid] = 1.0f / precise::sqrt(total[tid * per] / float(a.d) + 1e-6f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.nq) {
    const float root_d = precise::sqrt(float(a.d));
    float mx = -INFINITY, zi = 0;
    for (uint j = 0; j < a.n; ++j) {
      p[tid][j] = total[j * per + 1 + tid] * inv[j] / root_d;
      mx = max(mx, p[tid][j]);
    }
    for (uint j = 0; j < a.n; ++j) {
      p[tid][j] = precise::exp(p[tid][j] - mx);
      zi += p[tid][j];
    }
    z[tid] = zi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!mine) return;
  device float* o = (device float*)(out + u64(r) * a.out_rs);
  for (uint i = 0; i < DEPTH_MAX_Q && i < a.nq; ++i) {
    float4 acc = 0;
    for (uint j = 0; j < DEPTH_MAX_STATES && j < a.n; ++j) acc += p[i][j] * (v[j] * inv[j]);
    *(device packed_float4*)(o + i * a.d + k) = packed_float4(acc / z[i]);
  }
}

/// moe_route_sigmoid: one simdgroup per row, as vv_moe_route. Lane l holds experts l, l + 32, ...: p = sigmoid(logit)
/// and the score p + bias; each of the k picks takes the largest score not yet taken, the lower id on a tie. The
/// weights are the picks' p over (their sum + eps), times the scale and the expert's down scale.
kernel void vv_moe_route_sigmoid(bytes_in lg [[buffer(0)]], bytes_in bias [[buffer(1)]], bytes_in down [[buffer(2)]],
                                 device uchar* ids [[buffer(3)]], device uchar* wts [[buffer(4)]],
                                 constant route_sigmoid_args& a [[buffer(5)]], uint r [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  device const float* l = (device const float*)(lg + u64(r) * a.lg_rs);
  device int* out_ids = (device int*)(ids + u64(r) * a.ids_rs);
  device float* out_w = (device float*)(wts + u64(r) * a.w_rs);
  const uint per = (a.experts + 31) / 32;
  float p[MOE_ROUTE_MAX / 32], v[MOE_ROUTE_MAX / 32];
  for (uint i = 0; i < per; ++i) {
    const uint e = lane + 32 * i;
    p[i] = e < a.experts ? 1.0f / (1.0f + precise::exp(-l[e])) : 0.0f;
    v[i] = e >= a.experts ? -INFINITY : a.has_bias ? p[i] + at<float>(bias, a.bias_rs, e) : p[i];
  }
  uint taken = 0;  // bit i: expert lane + 32 i is picked
  float sum = 0;
  for (uint j = 0; j < a.k; ++j) {
    float best = -INFINITY;
    uint id = UINT_MAX;
    for (uint i = 0; i < per; ++i) {
      const uint e = lane + 32 * i;
      if (e < a.experts && !(taken >> i & 1) && (id == UINT_MAX || v[i] > best)) {
        best = v[i];
        id = e;
      }
    }
    const float m = simd_max(id == UINT_MAX ? -INFINITY : best);
    const uint pick = simd_min(id != UINT_MAX && best == m ? id : UINT_MAX);
    if (lane == pick % 32) taken |= 1u << (pick / 32);
    const float pp = simd_shuffle(p[pick / 32], ushort(pick % 32));
    sum += pp;
    if (!lane) {
      out_ids[j] = int(pick);
      out_w[j] = pp;
    }
  }
  const float denom = sum + a.eps, mult = a.scale == 0.0f ? 1.0f : a.scale;
  if (!lane)
    for (uint j = 0; j < a.k; ++j) {
      float w = out_w[j] / denom * mult;
      if (a.has_down) w *= at<float>(down, a.down_rs, uint(out_ids[j]));
      out_w[j] = w;
    }
}

/// short_conv: thread (channel c, sequence s) walks the sequence's rows in order with the channel's last taps - 1
/// inputs in registers (the slot's state first), as vv_gdn_conv. Per row: y = w[c] . window, plus each lag's input
/// times its dynamic tap, then (x + y) * scale, plus the residual. out may be the residual: the thread reads its
/// element first. Snapshots and the live slot get the window as of their row (x is f16, so exact).
kernel void vv_short_conv(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], bytes_in dyn [[buffer(2)]],
                          bytes_in res [[buffer(3)]], device uchar* st [[buffer(4)]], bytes_in slots [[buffer(5)]],
                          bytes_in lens [[buffer(6)]], bytes_in snaps [[buffer(7)]], device uchar* out [[buffer(8)]],
                          constant short_conv_args& a [[buffer(9)]], uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, s = g.y, hist = a.taps - 1, at_c = a.offset + c, head = c / (a.c / a.heads);
  uint r0 = 0;
  for (uint i = 0; i < s; ++i) r0 += uint(max(at<int>(lens, a.lens_rs, i), 0));
  const uint len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  device half* live = (device half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
  device const float* wc = (device const float*)(w + u64(c) * a.w_rs);
  float h[GDN_MAX_TAPS - 1], wk[GDN_MAX_TAPS];
  for (uint i = 0; i < hist; ++i) h[i] = float(live[i * a.channels + at_c]);
  for (uint i = 0; i < a.taps; ++i) wk[i] = wc[i];
  for (uint t = 0; t < len; ++t) {
    const uint r = r0 + t;
    const float in = float(((device const half*)(x + u64(r) * a.x_rs))[c]);
    float y = 0;
    for (uint i = 0; i < hist; ++i) y += wk[i] * h[i];
    y += wk[hist] * in;
    if (a.has_dyn) {
      bytes_in dr = dyn + u64(r) * a.dyn_rs;
      for (uint lag = 0; lag < a.taps; ++lag)
        y += (lag == 0 ? in : h[hist - lag]) * load(dr, head * a.taps + lag, a.f32_dyn);
    }
    y = (in + y) * a.scale;
    if (a.has_res) y = ((device const float*)(res + u64(r) * a.res_rs))[c] + y;
    store(out + u64(r) * a.out_rs, c, a.f32_out, y);
    for (uint i = 0; i + 1 < hist; ++i) h[i] = h[i + 1];
    h[hist - 1] = in;
    if (a.has_snaps) {
      const int snap = at<int>(snaps, a.snaps_rs, r);
      if (snap >= 0) {
        device half* d = (device half*)(st + u64(uint(snap)) * a.state_rs);
        for (uint i = 0; i < hist; ++i) d[i * a.channels + at_c] = half(h[i]);
      }
    }
  }
  for (uint i = 0; i < hist; ++i) live[i * a.channels + at_c] = half(h[i]);
}

// The input of sequence s's row t - lag (row r = r0 + t of x): x's row before the sequence's first row is the live
// slot's input (its element hist + t - lag).
static inline float conv_in(bytes_in x, device const half* live, constant short_conv_args& a, uint c, uint r, uint t,
                            uint lag) {
  return lag <= t ? float(((device const half*)(x + u64(r - lag) * a.x_rs))[c])
                  : float(live[(a.taps - 1 + t - lag) * a.channels + a.offset + c]);
}

/// short_conv past SHORT_CONV_WALK_ROWS rows a sequence, 1 of 2: thread (channel c, row r). The convolution has no
/// recurrence, so row t of a sequence needs only its inputs t - taps + 1 .. t, from x or the live slot, and each
/// thread computes its row as vv_short_conv's walk does, in its order: the same bits. Snapshots as the walk's. The
/// live slots are only read here; 2 of 2 writes them once every row has read them (the stream's barrier).
kernel void vv_short_conv_rows(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], bytes_in dyn [[buffer(2)]],
                               bytes_in res [[buffer(3)]], device uchar* st [[buffer(4)]], bytes_in slots [[buffer(5)]],
                               bytes_in lens [[buffer(6)]], bytes_in snaps [[buffer(7)]], device uchar* out [[buffer(8)]],
                               constant short_conv_args& a [[buffer(9)]], uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, r = g.y, hist = a.taps - 1, head = c / (a.c / a.heads);
  uint s = 0, r0 = 0, len = 0;
  for (; s < a.seqs; ++s, r0 += len) {
    len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (r < r0 + len) break;
  }
  if (s == a.seqs) return;  // past every sequence's rows
  const uint t = r - r0;
  device const half* live = (device const half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
  device const float* wc = (device const float*)(w + u64(c) * a.w_rs);
  float h[GDN_MAX_TAPS - 1];
  for (uint i = 0; i < hist; ++i) h[i] = conv_in(x, live, a, c, r, t, hist - i);
  const float in = conv_in(x, live, a, c, r, t, 0);
  float y = 0;
  for (uint i = 0; i < hist; ++i) y += wc[i] * h[i];
  y += wc[hist] * in;
  if (a.has_dyn) {
    bytes_in dr = dyn + u64(r) * a.dyn_rs;
    for (uint lag = 0; lag < a.taps; ++lag) y += (lag == 0 ? in : h[hist - lag]) * load(dr, head * a.taps + lag, a.f32_dyn);
  }
  y = (in + y) * a.scale;
  if (a.has_res) y = ((device const float*)(res + u64(r) * a.res_rs))[c] + y;
  store(out + u64(r) * a.out_rs, c, a.f32_out, y);
  if (a.has_snaps) {
    const int snap = at<int>(snaps, a.snaps_rs, r);
    if (snap >= 0) {
      device half* d = (device half*)(st + u64(uint(snap)) * a.state_rs);
      for (uint i = 0; i < hist; ++i) d[i * a.channels + a.offset + c] = half(i + 1 < hist ? h[i + 1] : in);
    }
  }
}

/// short_conv, 2 of 2: thread (channel c, sequence s) sets the live slot to the sequence's last taps - 1 inputs,
/// from x or, for a sequence shorter than that, the slot's own later inputs (read before any is written).
kernel void vv_short_conv_state(bytes_in x [[buffer(0)]], device uchar* st [[buffer(1)]], bytes_in slots [[buffer(2)]],
                                bytes_in lens [[buffer(3)]], constant short_conv_args& a [[buffer(4)]],
                                uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, s = g.y, hist = a.taps - 1;
  uint r0 = 0;
  for (uint i = 0; i < s; ++i) r0 += uint(max(at<int>(lens, a.lens_rs, i), 0));
  const uint len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  if (len == 0) return;  // the walk writes the slot back unchanged
  device half* live = (device half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
  float h[GDN_MAX_TAPS - 1];
  for (uint i = 0; i < hist; ++i) h[i] = conv_in(x, live, a, c, r0 + len - 1, len - 1, hist - 1 - i);
  for (uint i = 0; i < hist; ++i) live[i * a.channels + a.offset + c] = half(h[i]);
}

/// How attn_rel reads a pool layer's pages (larch.h larch_kv_pool), as ops.metal's kv_pages does: rel_pages<false> f16,
/// rel_pages<true> q8_0, whose slot row is (kv_heads * hd) / 32 blocks of an f16 scale and 32 int8 (hd a multiple of
/// 32, which the host checks). `row` is the first value of a kv head's row, (slot kv_heads + kvh) hd. A q8_0 value is
/// its int8 times the block's scale (exact in f32) rounded to f16, as the reference decodes it, so attn_rel over q8_0
/// pages is attn_rel over f16 pages holding the decoded values, bit for bit.
template <bool Q8>
struct rel_pages {
  static float load1(bytes_in p, u64 row, uint d) { return float(((device const half*)p)[row + d]); }
  static float4 load4(bytes_in p, u64 row, uint d) {  // packed: larch.h promises 2-byte alignment only
    return float4(half4(*(device const packed_half4*)((device const half*)p + row + d)));
  }
};
template <>
struct rel_pages<true> {
  static bytes_in block(bytes_in p, u64 row, uint d) { return p + (row + d) / 32 * 34; }
  static float load1(bytes_in p, u64 row, uint d) {
    const bytes_in b = block(p, row, d);
    return float(half(float(char(b[2 + (row + d) % 32])) * float(*(device const half*)b)));
  }
  // Values d .. d + 3 (row + d a multiple of 4, so one block's).
  static float4 load4(bytes_in p, u64 row, uint d) {
    const bytes_in b = block(p, row, d);
    const float4 q = float4(char4(*(device const packed_char4*)(b + 2 + (row + d) % 32)));
    return float4(half4(q * float(*(device const half*)b)));
  }
};

/// attn_rel, 1 of 2: simdgroup (split, q head hh, row r) over its share of the positions row r attends to, 32 at a
/// time, one a lane: logit = scale (q . k) + (b - sink), b = rel_q . rel_w[p - p'] within the extent; an online
/// softmax as vv_attn_split's, into the share's max, sum and head_dim accumulators. The split bounds depend only on
/// the row's own positions and the call's splits, so a row of a span equals that row as its own span, and as a
/// decode row (larch.h's decode form: row r its own sequence of lens[r] positions, 0 a padding row), bit for bit.
/// A masked-out position counts as absent; a share with none live has sum 0, which the reduce skips. A mask bit past
/// the row's own position (a negative distance) gets no bias. vv_attn_rel reads f16 pages, vv_attn_rel_q8 q8_0 ones.
template <bool Q8>
kernel void attn_rel_head(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                          bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                          bytes_in mask [[buffer(6)]], bytes_in relq [[buffer(7)]], bytes_in relw [[buffer(8)]],
                          bytes_in sink [[buffer(9)]], device float* partial [[buffer(10)]],
                          constant attn_rel_args& ra [[buffer(11)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  typedef rel_pages<Q8> P;
  constant attn_args& a = ra.at;
  const uint split = tg.x / a.heads, hh = tg.x % a.heads, r = tg.y;
  uint s = r, p0, p, hi;
  if (ra.decode) {  // p0 at the end: no position is a span position
    hi = p0 = uint(max(at<int>(lens, a.lens_rs, r), 0));
    p = hi - 1;  // used only when hi > 0
  } else {
    uint first = 0;
    for (s = 0; s + 1 < a.seqs && r >= first + uint(at<int>(lens, a.lens_rs, s)); ++s)
      first += uint(at<int>(lens, a.lens_rs, s));
    p0 = uint(at<int>(start, a.start_rs, s));
    p = p0 + r - first;
    // shortcut: a masked row's split bounds run to its span's end, decode's to p + 1, so a draft check's chain row
    // isn't its decode row bit for bit (C3's rule for spans of 16 rows or fewer). When the drafter lands, bound
    // every row by p + 1 (a tree's ancestors precede the row, so larch.h's mask must then stop at p: NJ's OK) and
    // add an inkling_shapes case, a masked chain against decode. attn_rel_group below the same.
    hi = ra.has_mask ? p0 + uint(at<int>(lens, a.lens_rs, s)) : p + 1;
  }
  const uint end = p + 1;  // the row's window ends at its own position (0 for a padding row: p wrapped)
  const uint lo = ra.window && end > ra.window ? end - ra.window : 0;
  const uint bits = ra.has_mask ? uint(at<int>(mask, ra.mask_rs, r)) : 0;
  const uint n = hi > lo ? hi - lo : 0, used = max(1u, min(a.splits, n / ATTN_REL_SPLIT_POS));
  const uint b0 = split < used ? lo + uint(u64(n) * split / used) : hi;
  const uint b1 = split < used ? lo + uint(u64(n) * (split + 1) / used) : hi;
  device float* dst = partial + ((u64(r) * a.heads + hh) * a.splits + split) * a.partial_stride;
  if (b0 >= b1) {  // the same for the whole simdgroup
    if (lane == 0) dst[1] = 0.0f;
    return;
  }
  threadgroup half qs[ATTN_MAX_HEAD_DIM];
  threadgroup float rq[ATTN_REL_MAX_NREL];
  device const half* qr = (device const half*)(q + u64(r) * a.q_rs) + hh * a.hd;
  for (uint d = lane; d < a.hd; d += 32) qs[d] = qr[d];
  bytes_in rq_row = relq + u64(r) * ra.relq_rs;
  for (uint i = lane; i < ra.n_rel; i += 32) rq[i] = load(rq_row, hh * ra.n_rel + i, ra.f32_relq);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sk = load(sink + u64(r) * ra.sink_rs, hh, ra.f32_sink);
  const uint kvh = hh / (a.heads / a.kv_heads);
  device const int* table = (device const int*)(bt + u64(s) * a.bt_rs);
  float mx = -INFINITY, sum = 0, acc[ATTN_MAX_HEAD_DIM / 32] = {};
  for (uint c0 = b0; c0 < b1; c0 += 32) {
    const uint t = c0 + lane;
    bool live = t < b1;
    if (live && t >= p0) live = ra.has_mask ? (bits >> (t - p0) & 1) != 0 : t <= p;
    float logit = -INFINITY;
    uint slot = 0;
    if (live) {
      slot = uint(table[t / a.block_tokens]) * a.block_tokens + t % a.block_tokens;
      const u64 kr = (u64(slot) * a.kv_heads + kvh) * a.hd;
      float dot = 0;
      for (uint d = 0; d < a.hd; ++d) dot += float(qs[d]) * P::load1(kp, kr, d);
      float b = 0;
      if (t <= p && p - t < ra.extent) {
        device const float* wr = (device const float*)(relw + u64(p - t) * ra.relw_rs);
        for (uint i = 0; i < ra.n_rel; ++i) b += rq[i] * wr[i];
      }
      logit = a.scale * dot + (b - sk);
    }
    const float nmx = max(mx, simd_max(logit));
    if (nmx == -INFINITY) continue;  // the same for the whole simdgroup: nothing live yet
    const float corr = exp(mx - nmx), e = live ? exp(logit - nmx) : 0.0f;
    sum = sum * corr + simd_sum(e);
    for (uint i = 0; i < ATTN_MAX_HEAD_DIM / 32; ++i) acc[i] *= corr;
    mx = nmx;
    for (uint m = 0; m < 32 && c0 + m < b1; ++m) {
      const float em = simd_shuffle(e, ushort(m));
      if (em == 0.0f) continue;  // the same for the whole simdgroup
      const u64 vr = (u64(simd_shuffle(slot, ushort(m))) * a.kv_heads + kvh) * a.hd;
      for (uint i = 0; i < ATTN_MAX_HEAD_DIM / 32; ++i)
        if (lane + 32 * i < a.hd) acc[i] += em * P::load1(vp, vr, lane + 32 * i);
    }
  }
  if (lane == 0) {
    dst[0] = mx;
    dst[1] = sum;
  }
  for (uint i = 0; i < ATTN_MAX_HEAD_DIM / 32; ++i)
    if (lane + 32 * i < a.hd) dst[2 + lane + 32 * i] = acc[i];
}
template [[host_name("vv_attn_rel")]] kernel decltype(attn_rel_head<false>) attn_rel_head<false>;
template [[host_name("vv_attn_rel_q8")]] kernel decltype(attn_rel_head<true>) attn_rel_head<true>;

/// attn_rel, 1 of 2, for G q heads a kv head (inkling2's 3; other ratios keep vv_attn_rel): simdgroup (split, kv head
/// kvh, row r) runs vv_attn_rel's share for heads G kvh .. G kvh + G - 1 at once, so each K and V row is read once for
/// the group, not once a head. Lane j scores position c0 + j: its K row in packed_half4 loads (the pool is 2-byte
/// aligned), its relative row in packed_float4s, each head's dot, bias and logit in vv_attn_rel's order. Each head's
/// online softmax and V sums are vv_attn_rel's too, position by position, with lane l holding V dims 4 l .. 4 l + 3
/// (and 128 on), one 4-wide load a position. Same split bounds, so decode = span still holds bit for bit. A step
/// with no live position is skipped, as vv_attn_rel's is (or, past one, it changes nothing). Decode at 1,024
/// positions, 24 q and 8 kv heads of 128 (M5 Pro, 28 Nov): 1 row 149 -> 63-79 us, 8 rows 485 -> 180 us. Q8 reads
/// q8_0 pages (rel_pages), the same 4-wide loads.
template <uint G, bool Q8>
kernel void attn_rel_group(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                           bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                           bytes_in mask [[buffer(6)]], bytes_in relq [[buffer(7)]], bytes_in relw [[buffer(8)]],
                           bytes_in sink [[buffer(9)]], device float* partial [[buffer(10)]],
                           constant attn_rel_args& ra [[buffer(11)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  typedef rel_pages<Q8> P;
  constant attn_args& a = ra.at;
  const uint split = tg.x / a.kv_heads, kvh = tg.x % a.kv_heads, h0 = kvh * G, r = tg.y;
  uint s = r, p0, p, hi;
  if (ra.decode) {
    hi = p0 = uint(max(at<int>(lens, a.lens_rs, r), 0));
    p = hi - 1;
  } else {
    uint first = 0;
    for (s = 0; s + 1 < a.seqs && r >= first + uint(at<int>(lens, a.lens_rs, s)); ++s)
      first += uint(at<int>(lens, a.lens_rs, s));
    p0 = uint(at<int>(start, a.start_rs, s));
    p = p0 + r - first;
    hi = ra.has_mask ? p0 + uint(at<int>(lens, a.lens_rs, s)) : p + 1;
  }
  const uint end = p + 1;
  const uint lo = ra.window && end > ra.window ? end - ra.window : 0;
  const uint bits = ra.has_mask ? uint(at<int>(mask, ra.mask_rs, r)) : 0;
  const uint n = hi > lo ? hi - lo : 0, used = max(1u, min(a.splits, n / ATTN_REL_SPLIT_POS));
  const uint b0 = split < used ? lo + uint(u64(n) * split / used) : hi;
  const uint b1 = split < used ? lo + uint(u64(n) * (split + 1) / used) : hi;
  const auto dst = [&](uint g) { return partial + ((u64(r) * a.heads + h0 + g) * a.splits + split) * a.partial_stride; };
  if (b0 >= b1) {
    for (uint g = 0; g < G && lane == 0; ++g) dst(g)[1] = 0.0f;
    return;
  }
  threadgroup half4 qs[G][ATTN_MAX_HEAD_DIM / 4];
  threadgroup float rq[G][ATTN_REL_MAX_NREL];
  device const half* qr = (device const half*)(q + u64(r) * a.q_rs) + h0 * a.hd;
  bytes_in rq_row = relq + u64(r) * ra.relq_rs;
  for (uint g = 0; g < G; ++g) {
    for (uint d = lane; d < a.hd; d += 32) ((threadgroup half*)qs[g])[d] = qr[g * a.hd + d];
    for (uint i = lane; i < ra.n_rel; i += 32) rq[g][i] = load(rq_row, (h0 + g) * ra.n_rel + i, ra.f32_relq);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sk[G], mx[G], sum[G], acc[G][8];
  for (uint g = 0; g < G; ++g) {
    sk[g] = load(sink + u64(r) * ra.sink_rs, h0 + g, ra.f32_sink);
    mx[g] = -INFINITY, sum[g] = 0;
    for (uint i = 0; i < 8; ++i) acc[g][i] = 0;
  }
  device const int* table = (device const int*)(bt + u64(s) * a.bt_rs);
  for (uint c0 = b0; c0 < b1; c0 += 32) {
    const uint t = c0 + lane, steps = min(32u, b1 - c0);
    bool live = t < b1;
    if (live && t >= p0) live = ra.has_mask ? (bits >> (t - p0) & 1) != 0 : t <= p;
    if (!simd_any(live)) continue;  // the whole simdgroup
    float logit[G];
    uint slot = 0;
    for (uint g = 0; g < G; ++g) logit[g] = -INFINITY;
    if (live) {
      slot = uint(table[t / a.block_tokens]) * a.block_tokens + t % a.block_tokens;
      const u64 kr = (u64(slot) * a.kv_heads + kvh) * a.hd;
      float dot[G] = {}, b[G] = {};
      uint d = 0;
      for (; d + 4 <= a.hd; d += 4) {
        const float4 k = P::load4(kp, kr, d);
        for (uint g = 0; g < G; ++g) {
          const float4 qv = float4(qs[g][d / 4]);
          dot[g] += qv.x * k.x;
          dot[g] += qv.y * k.y;
          dot[g] += qv.z * k.z;
          dot[g] += qv.w * k.w;
        }
      }
      for (; d < a.hd; ++d)
        for (uint g = 0; g < G; ++g) dot[g] += float(((threadgroup const half*)qs[g])[d]) * P::load1(kp, kr, d);
      if (t <= p && p - t < ra.extent) {
        device const float* wr = (device const float*)(relw + u64(p - t) * ra.relw_rs);
        uint i = 0;
        for (; i + 4 <= ra.n_rel; i += 4) {
          const float4 w = float4(*(device const packed_float4*)(wr + i));
          for (uint g = 0; g < G; ++g) {
            b[g] += rq[g][i] * w.x;
            b[g] += rq[g][i + 1] * w.y;
            b[g] += rq[g][i + 2] * w.z;
            b[g] += rq[g][i + 3] * w.w;
          }
        }
        for (; i < ra.n_rel; ++i)
          for (uint g = 0; g < G; ++g) b[g] += rq[g][i] * wr[i];
      }
      for (uint g = 0; g < G; ++g) logit[g] = a.scale * dot[g] + (b[g] - sk[g]);
    }
    float e[G];
    for (uint g = 0; g < G; ++g) {
      const float nmx = max(mx[g], simd_max(logit[g])), corr = exp(mx[g] - nmx);
      e[g] = live ? exp(logit[g] - nmx) : 0.0f;
      sum[g] = sum[g] * corr + simd_sum(e[g]);
      for (uint i = 0; i < 8; ++i) acc[g][i] *= corr;
      mx[g] = nmx;
    }
    for (uint m = 0; m < steps; ++m) {
      float em[G];
      bool any = false;
      for (uint g = 0; g < G; ++g) any |= (em[g] = simd_shuffle(e[g], ushort(m))) != 0.0f;
      if (!any) continue;  // the same for the whole simdgroup
      const u64 vr = (u64(simd_shuffle(slot, ushort(m))) * a.kv_heads + kvh) * a.hd;
      for (uint c = 0; c < 2; ++c) {
        const uint d = 128 * c + 4 * lane;
        if (d >= a.hd) break;
        float4 v = 0;
        if (d + 4 <= a.hd)
          v = P::load4(vp, vr, d);
        else
          for (uint i = 0; d + i < a.hd; ++i) v[i] = P::load1(vp, vr, d + i);
        for (uint g = 0; g < G; ++g)
          if (em[g] != 0.0f)  // as vv_attn_rel: a zero weight adds nothing, not even a -0's sign
            for (uint i = 0; i < 4; ++i) acc[g][4 * c + i] += em[g] * v[i];
      }
    }
  }
  for (uint g = 0; g < G; ++g) {
    device float* o = dst(g);
    if (lane == 0) {
      o[0] = mx[g];
      o[1] = sum[g];
    }
    for (uint c = 0; c < 2; ++c)
      for (uint i = 0; i < 4; ++i)
        if (const uint d = 128 * c + 4 * lane + i; d < a.hd) o[2 + d] = acc[g][4 * c + i];
  }
}
template [[host_name("vv_attn_rel3")]] kernel decltype(attn_rel_group<3, false>) attn_rel_group<3, false>;
template [[host_name("vv_attn_rel3_q8")]] kernel decltype(attn_rel_group<3, true>) attn_rel_group<3, true>;

/// attn_rel, 2 of 2: vv_attn_split_reduce's merge of a (q head, row)'s splits, plus the one more logit 0 with no
/// value: it joins the max and adds exp(0 - max) to the sum. A row with no live position gives 0.
kernel void vv_attn_rel_reduce(device const float* partial [[buffer(0)]], device uchar* out [[buffer(1)]],
                               constant attn_args& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint hh = tg.x, r = tg.y;
  device const float* base = partial + (u64(r) * a.heads + hh) * a.splits * a.partial_stride;
  const bool live = lane < a.splits && base[lane * a.partial_stride + 1] != 0.0f;
  const bool live1 = lane + 32 < a.splits && base[(lane + 32) * a.partial_stride + 1] != 0.0f;
  const float m = live ? base[lane * a.partial_stride] : -INFINITY;
  const float z = live ? base[lane * a.partial_stride + 1] : 0.0f;
  const float m1 = live1 ? base[(lane + 32) * a.partial_stride] : -INFINITY;
  const float z1 = live1 ? base[(lane + 32) * a.partial_stride + 1] : 0.0f;
  const float mx = max(0.0f, simd_max(max(m, m1))), w = live ? exp(m - mx) : 0.0f, w1 = live1 ? exp(m1 - mx) : 0.0f;
  const float total = simd_sum(w * z + w1 * z1) + exp(-mx);
  float accum[ATTN_MAX_HEAD_DIM / 32] = {};
  for (uint split = 0; split < a.splits; ++split) {
    const float ws = simd_shuffle(split < 32 ? w : w1, ushort(split % 32));
    if (ws == 0.0f) continue;  // the same for every lane
    device const float* src = base + split * a.partial_stride + 2;
    for (uint i = 0; i < ATTN_MAX_HEAD_DIM / 32; ++i)
      if (lane + 32 * i < a.hd) accum[i] += ws * src[lane + 32 * i];
  }
  device half* output = (device half*)(out + u64(r) * a.out_rs) + hh * a.hd;
  for (uint i = 0; i < ATTN_MAX_HEAD_DIM / 32; ++i)
    if (lane + 32 * i < a.hd) output[lane + 32 * i] = half(accum[i] / total);
}
