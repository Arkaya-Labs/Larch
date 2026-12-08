// CUDA Qwen 4 (ABI 6): the hyper-connection norm, mix and update, silu, the n-gram gate and sparse attention (QSA),
// checked by the shared checks, f32 math as the CPU reference has it (sums in a different order: the tests compare
// within tolerance). QSA scores and picks blocks in one kernel per row and attends in a split-position flash pass.
#include <algorithm>
#include <cmath>

#include "common/warp.cuh"
#include "cuda/cuda.cuh"

namespace cuda {

constexpr int Q4_THREADS = 256;

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// One block a (row, stream): out = x / sqrt(mean(x^2) + eps) * w.
__global__ void hc_norm_k(const float* x, int64_t x_ld, const float* w, int64_t w_ld, __half* out, int64_t o_ld,
                          int64_t d, float eps) {
  __shared__ float part[32];
  const int64_t r = blockIdx.x, s = blockIdx.y;
  const float* xs = x + r * x_ld + s * d;
  float ss = 0;
  for (int64_t i = threadIdx.x; i < d; i += blockDim.x) ss += xs[i] * xs[i];
  const float scale = 1.0f / sqrtf(vv_block_reduce_sum(ss, part) / float(d) + eps);
  for (int64_t i = threadIdx.x; i < d; i += blockDim.x) out[r * o_ld + s * d + i] = __float2half_rn(xs[i] * scale * w[s * w_ld + i]);
}

larch_status hc_norm(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, float eps, const larch_tensor* out) {
  return run("hc_norm", vs, [&](const stream& s) {
    const cpu::norm_checked c = cpu::check_hc_norm(sizer(s), x, w, out);
    const view xv = c.x, wv = c.w, o = c.out;
    aligned({xv, wv, o});
    if (!xv.rows) return;
    if (xv.rows > 0x7fffffff || wv.rows > 65535) throw failure{LARCH_ERR_UNSUPPORTED, "too many rows or streams"};
    launch(hc_norm_k, dim3(unsigned(xv.rows), unsigned(wv.rows)), Q4_THREADS, s.s, xv.as<float>(), xv.ld,
           wv.as<float>(), wv.ld, o.as<__half>(), o.ld, wv.cols, eps);
  });
}

// out = silu(x); each thread reads the x it writes, so out may be x.
__global__ void silu_k(const __half* x, int64_t x_ld, __half* out, int64_t o_ld, int64_t cols) {
  const int64_t r = blockIdx.x;
  for (int64_t c = blockIdx.y * int64_t(blockDim.x) + threadIdx.x; c < cols; c += int64_t(gridDim.y) * blockDim.x) {
    const float v = __half2float(x[r * x_ld + c]);
    out[r * o_ld + c] = __float2half_rn(v / (1.0f + expf(-v)));
  }
}

larch_status silu(larch_stream* vs, const larch_tensor* x, const larch_tensor* out) {
  return run("silu", vs, [&](const stream& s) {
    const cpu::elementwise_checked c = cpu::check_silu(sizer(s), x, out);
    const view xv = c.a, o = c.out;
    aligned({xv, o});
    if (!xv.rows) return;
    launch(silu_k, rows_grid(xv.rows, xv.cols, Q4_THREADS), Q4_THREADS, s.s, xv.as<__half>(), xv.ld, o.as<__half>(),
           o.ld, xv.cols);
  });
}

// out[r, i] = sum over s ascending of xn[r, s d + i] sigmoid(gate[r, s d + i]).
__global__ void hc_mix_k(const __half* xn, int64_t xn_ld, const __half* g, int64_t g_ld, __half* out, int64_t o_ld,
                         int64_t d, int64_t hc) {
  const int64_t r = blockIdx.x;
  for (int64_t i = blockIdx.y * int64_t(blockDim.x) + threadIdx.x; i < d; i += int64_t(gridDim.y) * blockDim.x) {
    float acc = 0;
    for (int64_t s = 0; s < hc; ++s)
      acc += __half2float(xn[r * xn_ld + s * d + i]) * sigmoidf(__half2float(g[r * g_ld + s * d + i]));
    out[r * o_ld + i] = __float2half_rn(acc);
  }
}

larch_status hc_mix(larch_stream* vs, const larch_tensor* xn, const larch_tensor* gate, const larch_tensor* out) {
  return run("hc_mix", vs, [&](const stream& s) {
    const cpu::elementwise_checked c = cpu::check_hc_mix(sizer(s), xn, gate, out);
    const view xv = c.a, g = c.b, o = c.out;
    aligned({xv, g, o});
    if (!xv.rows) return;
    launch(hc_mix_k, rows_grid(xv.rows, o.cols, Q4_THREADS), Q4_THREADS, s.s, xv.as<__half>(), xv.ld, g.as<__half>(),
           g.ld, o.as<__half>(), o.ld, o.cols, xv.cols / o.cols);
  });
}

// x[r, s d + i] += 2 sigmoid(inject[r, s]) y[r, i]; inject f32 or f16.
__global__ void hc_post_k(float* x, int64_t x_ld, const __half* y, int64_t y_ld, const void* inj, int64_t inj_ld,
                          bool inj_f32, int64_t d, int64_t cols) {
  const int64_t r = blockIdx.x;
  for (int64_t c = blockIdx.y * int64_t(blockDim.x) + threadIdx.x; c < cols; c += int64_t(gridDim.y) * blockDim.x) {
    const int64_t s = c / d, i = c - s * d;
    const float z = inj_f32 ? static_cast<const float*>(inj)[r * inj_ld + s]
                            : __half2float(static_cast<const __half*>(inj)[r * inj_ld + s]);
    x[r * x_ld + c] += __half2float(y[r * y_ld + i]) * (2.0f * sigmoidf(z));
  }
}

larch_status hc_post(larch_stream* vs, const larch_tensor* x, const larch_tensor* y, const larch_tensor* inject) {
  return run("hc_post", vs, [&](const stream& s) {
    const cpu::elementwise_checked c = cpu::check_hc_post(sizer(s), x, y, inject);
    const view xv = c.a, yv = c.b, inj = c.out;
    aligned({xv, yv, inj});
    if (!xv.rows) return;
    launch(hc_post_k, rows_grid(xv.rows, xv.cols, Q4_THREADS), Q4_THREADS, s.s, xv.as<float>(), xv.ld,
           yv.as<__half>(), yv.ld, static_cast<const void*>(inj.p), inj.ld, inj.dtype == LARCH_F32, yv.cols, xv.cols);
  });
}

// One block a (row, stream) of the n-gram gate; every read of the stream's x precedes the block's writes to it.
__global__ void ple_gate_k(float* x, int64_t x_ld, const __half* key, int64_t k_ld, const __half* value,
                           int64_t v_ld, const float* wk, int64_t wk_ld, const float* wq, int64_t wq_ld,
                           const float* wc, int64_t wc_ld, __half* out, int64_t o_ld, int64_t d, float eps) {
  __shared__ float part[32];
  const int64_t r = blockIdx.x, s = blockIdx.y;
  float* xs = x + r * x_ld + s * d;
  const __half *ks = key + r * k_ld + s * d, *val = value + r * v_ld;
  float kk = 0, qq = 0;
  for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
    const float kv = __half2float(ks[i]);
    kk += kv * kv;
    qq += xs[i] * xs[i];
  }
  const float kscale = 1.0f / sqrtf(vv_block_reduce_sum(kk, part) / float(d) + eps);
  const float qscale = 1.0f / sqrtf(vv_block_reduce_sum(qq, part) / float(d) + eps);
  float dot = 0;
  for (int64_t i = threadIdx.x; i < d; i += blockDim.x)
    dot += (__half2float(ks[i]) * kscale * wk[s * wk_ld + i]) * (xs[i] * qscale * wq[s * wq_ld + i]);
  const float t = vv_block_reduce_sum(dot, part) * (1.0f / sqrtf(float(d)));
  const float g = sigmoidf(float((t > 0) - (t < 0)) * sqrtf(fmaxf(fabsf(t), 1e-6f)));
  float gg = 0;
  for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = __half2float(val[i]) * g;
    gg += v * v;
  }
  const float vscale = 1.0f / sqrtf(vv_block_reduce_sum(gg, part) / float(d) + eps);
  for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = __half2float(val[i]) * g;
    out[r * o_ld + s * d + i] = __float2half_rn(v * vscale * wc[s * wc_ld + i]);
    xs[i] += v;
  }
}

larch_status ple_gate(larch_stream* vs, const larch_tensor* x, const larch_tensor* key, const larch_tensor* value,
                       const larch_tensor* wk, const larch_tensor* wq, const larch_tensor* wc, float eps,
                       const larch_tensor* conv_in) {
  return run("ple_gate", vs, [&](const stream& s) {
    const cpu::ple_gate_checked c = cpu::check_ple_gate(sizer(s), x, key, value, wk, wq, wc, conv_in);
    const view xv = c.x, kv = c.key, vv = c.value, wkv = c.wk, wqv = c.wq, wcv = c.wc, o = c.out;
    aligned({xv, kv, vv, wkv, wqv, wcv, o});
    if (!xv.rows) return;
    if (xv.rows > 0x7fffffff || wkv.rows > 65535) throw failure{LARCH_ERR_UNSUPPORTED, "too many rows or streams"};
    launch(ple_gate_k, dim3(unsigned(xv.rows), unsigned(wkv.rows)), Q4_THREADS, s.s, xv.as<float>(), xv.ld,
           kv.as<__half>(), kv.ld, vv.as<__half>(), vv.ld, wkv.as<float>(), wkv.ld, wqv.as<float>(), wqv.ld,
           wcv.as<float>(), wcv.ld, o.as<__half>(), o.ld, wkv.cols, eps);
  });
}

constexpr int QSA_MAX_HD = 1024;

// One block a row: at a row whose slot ends a block (of n_slots), the f32 mean of that block's keys in slot order,
// rmsnorm, times w; zeros at every other row.
__global__ void qsa_pool_k(const __half* k, int64_t k_ld, int64_t n_slots, const int32_t* slots, int64_t s_ld,
                           int block, const float* w, int64_t w_ld, __half* out, int64_t o_ld, int64_t hd, float eps) {
  __shared__ float part[32];
  __shared__ float sum[QSA_MAX_HD];
  const int64_t i = blockIdx.x, last = slots[i * s_ld];
  if (last < 0 || last >= n_slots || last % block != block - 1) {
    for (int64_t c = threadIdx.x; c < hd; c += blockDim.x) out[i * o_ld + c] = __float2half_rn(0.0f);
    return;
  }
  float ss = 0;
  for (int64_t c = threadIdx.x; c < hd; c += blockDim.x) {
    float acc = 0;
    for (int j = 0; j < block; ++j) acc += __half2float(k[(last - block + 1 + j) * k_ld + c]);
    acc *= 1.0f / float(block);
    sum[c] = acc;
    ss += acc * acc;
  }
  const float scale = 1.0f / sqrtf(vv_block_reduce_sum(ss, part) / float(hd) + eps);
  for (int64_t c = threadIdx.x; c < hd; c += blockDim.x) out[i * o_ld + c] = __float2half_rn(sum[c] * scale * w[c * w_ld]);
}

larch_status qsa_pool(larch_stream* vs, const larch_kv_pool* index, uint32_t head, uint32_t block,
                       const larch_tensor* slots, const larch_tensor* w, float eps, const larch_tensor* out) {
  return run("qsa_pool", vs, [&](const stream& s) {
    const cpu::qsa_checked c = cpu::check_qsa_pool(sizer(s), index, head, block, slots, w, out);
    const view k = c.k, sl = c.slots, wv = c.w, o = c.out;
    aligned({k, sl, wv, o});
    if (k.cols > QSA_MAX_HD) throw failure{LARCH_ERR_UNSUPPORTED, "an index head_dim over 1024"};
    if (block > (1u << 20)) throw failure{LARCH_ERR_UNSUPPORTED, "QSA blocks too large"};
    if (!sl.rows) return;
    launch(qsa_pool_k, unsigned(std::min<int64_t>(sl.rows, 0x7fffffff)), Q4_THREADS, s.s, k.as<__half>(), k.ld,
           k.rows, sl.as<int32_t>(), sl.ld, int(block), wv.as<float>(), wv.ld, o.as<__half>(), o.ld, k.cols, eps);
  });
}

// One block a row: the raw key into k at the row's slot (of n_slots), and with pooled, the pooled key into v where the
// slot ends a block.
__global__ void qsa_write_k(const __half* raw, int64_t r_ld, const __half* pooled, int64_t p_ld, const int32_t* slots,
                            int64_t s_ld, int64_t n_slots, int block, __half* k, __half* v, int64_t ld, int64_t hd) {
  const int64_t i = blockIdx.x, slot = slots[i * s_ld];
  if (slot < 0 || slot >= n_slots) return;
  const bool ends = pooled && slot % block == block - 1;
  for (int64_t c = threadIdx.x; c < hd; c += blockDim.x) {
    if (raw) k[slot * ld + c] = raw[i * r_ld + c];
    if (ends) v[slot * ld + c] = pooled[i * p_ld + c];
  }
}

larch_status qsa_write(larch_stream* vs, const larch_kv_pool* index, uint32_t head, uint32_t block,
                        const larch_tensor* raw, const larch_tensor* pooled, const larch_tensor* slots) {
  return run("qsa_write", vs, [&](const stream& s) {
    const cpu::qsa_checked c = cpu::check_qsa_write(sizer(s), index, head, block, raw, pooled, slots);
    const view k = c.k, v = c.v, sl = c.slots, rv = c.raw, pv = c.pooled;
    aligned({k, v, sl, rv, pv});  // an absent raw or pooled is aligned, its pointer null
    if (block > (1u << 20)) throw failure{LARCH_ERR_UNSUPPORTED, "QSA blocks too large"};
    if (!sl.rows || (!rv.buf && !pv.buf)) return;
    launch(qsa_write_k, unsigned(std::min<int64_t>(sl.rows, 0x7fffffff)), 128, s.s, rv.as<__half>(), rv.ld,
           pv.as<__half>(), pv.ld, sl.as<int32_t>(), sl.ld, k.rows, int(block), k.as<__half>(), v.as<__half>(), k.ld,
           k.cols);
  });
}

// QSA's device arguments: q and out [rows, heads, hd]; the pools' layers [slots, kv_heads hd]; the index query and
// the pooled keys [slots, ihd]; the block table and either spans (start non-null) or decode lengths.
struct qsa_args {
  const __half *q, *iq, *k, *v, *pooled;
  __half* out;
  int64_t q_ld, iq_ld, k_ld, v_ld, pooled_ld, o_ld;
  const int32_t *table, *start, *lens;
  int64_t table_ld, start_ld, lens_ld, seqs, rows;
  int heads, kv_heads, hd, ih, ihd, block, top, block_tokens;
  float scale;
  float iscale;  // each index head's score weight, 1/sqrt(ihd)
};

// Row r's sequence and position; false for a padding row (decode length 0, or a row past every span).
__device__ bool qsa_row(const qsa_args& a, int64_t r, int64_t& seq, int64_t& p) {
  if (!a.start) {
    seq = r;
    p = int64_t(a.lens[r * a.lens_ld]) - 1;
    return p >= 0;
  }
  int64_t first = 0;
  for (int64_t s = 0; s < a.seqs; ++s) {
    const int64_t len = max(a.lens[s * a.lens_ld], 0);
    if (r < first + len) {
      seq = s;
      p = int64_t(a.start[s * a.start_ld]) + (r - first);
      return true;
    }
    first += len;
  }
  return false;
}

__device__ __forceinline__ int64_t qsa_slot(const qsa_args& a, int64_t seq, int64_t p) {
  return int64_t(a.table[seq * a.table_ld + p / a.block_tokens]) * a.block_tokens + p % a.block_tokens;
}

// The positions a row attends to, i < its count: all of [0, p] for a dense row, else the picked blocks (ascending)
// and the tail.
__device__ __forceinline__ int64_t qsa_position(const qsa_args& a, const int32_t* picked, bool dense, int64_t nb,
                                                int64_t i) {
  if (dense) return i;
  const int64_t sel = int64_t(a.top) * a.block;
  return i < sel ? int64_t(picked[i / a.block]) * a.block + i % a.block : nb * a.block + (i - sel);
}

// Exclusive prefix sum of v over the block (blockDim.x a multiple of the warp, at most 32 warps); *total gets the sum.
__device__ int block_scan(int v, int* part, int* total) {
  const int lane = int(threadIdx.x) % warpSize, warp = int(threadIdx.x) / warpSize, nw = int(blockDim.x) / warpSize;
  int x = v;
  for (int o = 1; o < warpSize; o *= 2) {
    const int y = __shfl_up_sync(VV_FULL_MASK, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == warpSize - 1) part[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = lane < nw ? part[lane] : 0;
    for (int o = 1; o < warpSize; o *= 2) {
      const int y = __shfl_up_sync(VV_FULL_MASK, w, o);
      if (lane >= o) w += y;
    }
    if (lane < nw) part[lane] = w;  // inclusive per warp
  }
  __syncthreads();
  *total = part[nw - 1];
  return x - v + (warp ? part[warp - 1] : 0);
}

constexpr int QSA_MAX_IQ = 2048;  // index heads x index head_dim

// One thread a (sparse row, complete block): that block's score into scores (f32, >= 0, so its bits order as the floats
// do). A row's blocks spread over gridDim.y blocks of threads: one thread block a row scanned a decode row's every
// index block on one SM, 8,192 of them at 32k tokens. Each score's sum is the order qsa_select_k's was.
__global__ void __launch_bounds__(Q4_THREADS) qsa_score_k(qsa_args a, int64_t row0, float* scores, int64_t sc_ld) {
  __shared__ float qs[QSA_MAX_IQ];
  const int64_t r = row0 + blockIdx.x, b = int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
  int64_t seq, p;
  if (!qsa_row(a, r, seq, p)) return;
  const int64_t nb = (p + 1) / a.block;
  if (nb <= a.top || int64_t(blockIdx.y) * blockDim.x >= nb) return;  // the whole block
  for (int i = threadIdx.x; i < a.ih * a.ihd; i += blockDim.x) qs[i] = __half2float(a.iq[r * a.iq_ld + i]);
  __syncthreads();
  if (b >= nb) return;
  const __half* key = a.pooled + qsa_slot(a, seq, b * a.block + a.block - 1) * a.pooled_ld;
  float s = 0;
  for (int h = 0; h < a.ih; ++h) {
    float dot = 0;
    for (int c = 0; c < a.ihd; ++c) dot += qs[h * a.ihd + c] * __half2float(key[c]);
    s += fmaxf(0.0f, dot) * a.iscale;
  }
  scores[int64_t(blockIdx.x) * sc_ld + b] = s;
}

// One block a sparse row, after qsa_score_k: the top_blocks-th largest score by a radix select over its bits, then the
// picked blocks in ascending order, ties to the lower block. Dense rows and padding pick nothing.
__global__ void __launch_bounds__(Q4_THREADS) qsa_select_k(qsa_args a, int64_t row0, const float* scores,
                                                            int64_t sc_ld, int32_t* picked) {
  __shared__ int hist[256];
  __shared__ int part[32];
  __shared__ uint32_t s_prefix;
  __shared__ int s_left;
  const int64_t r = row0 + blockIdx.x;
  int64_t seq, p;
  if (!qsa_row(a, r, seq, p)) return;
  const int64_t nb = (p + 1) / a.block;
  if (nb <= a.top) return;
  const float* sc = scores + int64_t(blockIdx.x) * sc_ld;
  // Radix select, 8 bits a pass from the top: the bits of the top-th largest score and how many of its ties to take.
  if (threadIdx.x == 0) s_prefix = 0, s_left = a.top;
  uint32_t mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix;
    for (int64_t b = threadIdx.x; b < nb; b += blockDim.x) {
      const uint32_t key = __float_as_uint(sc[b]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int left = s_left, bin = 255;
      for (; bin > 0 && hist[bin] < left; --bin) left -= hist[bin];
      s_prefix = prefix | uint32_t(bin) << shift;
      s_left = left;
    }
    mask |= 255u << shift;
    __syncthreads();
  }
  const uint32_t t = s_prefix;
  const int ties = s_left;  // of the blocks whose score is t, the first `ties` are picked
  int ties_before = 0, out_before = 0;
  int32_t* row_picked = picked + int64_t(blockIdx.x) * a.top;
  for (int64_t b0 = 0; b0 < nb; b0 += blockDim.x) {
    const int64_t b = b0 + threadIdx.x;
    const uint32_t key = b < nb ? __float_as_uint(sc[b]) : 0;
    const int tie = b < nb && key == t;
    int n_ties;
    const int tie_rank = ties_before + block_scan(tie, part, &n_ties);
    const int take = b < nb && (key > t || (tie && tie_rank < ties));
    int n_take;
    const int at = out_before + block_scan(take, part, &n_take);
    if (take) row_picked[at] = int32_t(b);
    ties_before += n_ties;
    out_before += n_take;
  }
}

constexpr int QSA_SPLIT = 128;  // positions a split of one row attends to, at most
constexpr int QSA_MAX_E = 8;    // head_dim up to 256 over 32 lanes

// The sum over a head's 32 lanes: xor offsets under 32 stay inside each half of a HIP wave64, which holds two heads.
__device__ __forceinline__ float sum32(float v) {
  for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(VV_FULL_MASK, v, o);
  return v;
}

// One block a (row, kv head, split); its 32-lane row w is q head kv_head * group + w and keeps its online softmax over the
// split's positions; with one split it writes the output, else (m, l, acc) for qsa_combine_k.
__global__ void qsa_attend_k(qsa_args a, int64_t row0, const int32_t* picked, int splits, float* partial) {
  const int lane = int(threadIdx.x), w = int(threadIdx.y), group = a.heads / a.kv_heads, kvh = int(blockIdx.y),
            split = int(blockIdx.z), h = kvh * group + w;
  const int64_t r = row0 + blockIdx.x;
  int64_t seq = 0, p = -1;
  const bool live = qsa_row(a, r, seq, p);
  const int64_t nb = live ? (p + 1) / a.block : 0;
  const bool dense = nb <= a.top;
  const int64_t n = !live ? 0 : dense ? p + 1 : int64_t(a.top) * a.block + (p + 1 - nb * a.block);
  const int64_t per = (n + splits - 1) / splits, i0 = min(n, per * split), i1 = min(n, i0 + per);
  const int32_t* row_picked = picked + int64_t(blockIdx.x) * a.top;
  float q[QSA_MAX_E], acc[QSA_MAX_E];
#pragma unroll
  for (int e = 0; e < QSA_MAX_E; ++e) {
    const int c = lane + 32 * e;
    q[e] = c < a.hd ? __half2float(a.q[r * a.q_ld + int64_t(h) * a.hd + c]) : 0.0f;
    acc[e] = 0;
  }
  float m = -INFINITY, l = 0;
  for (int64_t i = i0; i < i1; ++i) {
    const int64_t slot = qsa_slot(a, seq, qsa_position(a, row_picked, dense, nb, i));
    const __half* kr = a.k + slot * a.k_ld + int64_t(kvh) * a.hd;
    float dot = 0;
#pragma unroll
    for (int e = 0; e < QSA_MAX_E; ++e)
      if (lane + 32 * e < a.hd) dot += q[e] * __half2float(kr[lane + 32 * e]);
    const float s = sum32(dot) * a.scale, mn = fmaxf(m, s), corr = expf(m - mn), pe = expf(s - mn);
    const __half* vr = a.v + slot * a.v_ld + int64_t(kvh) * a.hd;
    l = l * corr + pe;
#pragma unroll
    for (int e = 0; e < QSA_MAX_E; ++e)
      if (lane + 32 * e < a.hd) acc[e] = acc[e] * corr + pe * __half2float(vr[lane + 32 * e]);
    m = mn;
  }
  if (splits == 1) {
#pragma unroll
    for (int e = 0; e < QSA_MAX_E; ++e)
      if (lane + 32 * e < a.hd)
        a.out[r * a.o_ld + int64_t(h) * a.hd + lane + 32 * e] = __float2half_rn(l > 0 ? acc[e] / l : 0.0f);
    return;
  }
  float* part = partial + ((int64_t(blockIdx.x) * a.heads + h) * splits + split) * (a.hd + 2);
  if (lane == 0) part[0] = m, part[1] = l;
#pragma unroll
  for (int e = 0; e < QSA_MAX_E; ++e)
    if (lane + 32 * e < a.hd) part[2 + lane + 32 * e] = acc[e];
}

// One block a (row, head): the splits' partial softmaxes in split order.
__global__ void qsa_combine_k(qsa_args a, int64_t row0, int splits, const float* partial) {
  const int64_t r = row0 + blockIdx.x;
  const int h = int(blockIdx.y);
  const float* part = partial + (int64_t(blockIdx.x) * a.heads + h) * splits * (a.hd + 2);
  float m = -INFINITY;
  for (int s = 0; s < splits; ++s) m = fmaxf(m, part[s * (a.hd + 2)]);
  for (int c = threadIdx.x; c < a.hd; c += blockDim.x) {
    float l = 0, acc = 0;
    for (int s = 0; s < splits; ++s) {
      const float* ps = part + s * (a.hd + 2);
      if (ps[1] == 0) continue;
      const float f = expf(ps[0] - m);
      l += ps[1] * f;
      acc += ps[2 + c] * f;
    }
    a.out[r * a.o_ld + int64_t(h) * a.hd + c] = __float2half_rn(l > 0 ? acc / l : 0.0f);
  }
}

larch_status qsa_attn(larch_stream* vs, const larch_tensor* q, const larch_tensor* iq, const larch_kv_pool* pool,
                       const larch_kv_pool* index, uint32_t head, const larch_tensor* block_table,
                       const larch_tensor* q_start_pos, const larch_tensor* lens, uint32_t block, uint32_t top_blocks,
                       float scale, const larch_tensor* out) {
  return run("qsa_attn", vs, [&](const stream& s) {
    const cpu::qsa_attn_checked c = cpu::check_qsa_attn(sizer(s), q, iq, pool, index, head, block_table,
                                                         q_start_pos, lens, block, top_blocks, out);
    const view qv = c.attn.q, ov = c.attn.out, kv = c.attn.k, vv = c.attn.v, tv = c.attn.table, sv = c.attn.start,
               lv = c.attn.lens, iqv = c.iq, pv = c.pooled;
    aligned({qv, ov, kv, vv, tv, sv, lv, iqv, pv});
    if (pool->dtype != LARCH_F16 || index->dtype != LARCH_F16)
      throw failure{LARCH_ERR_UNSUPPORTED, "QSA on pages other than f16"};
    if (pool->head_dim > 32 * QSA_MAX_E) throw failure{LARCH_ERR_UNSUPPORTED, "a head_dim over 256"};
    const int group = int(qv.shape[1] / pool->n_kv_heads);
    if (group > 32) throw failure{LARCH_ERR_UNSUPPORTED, "more than 32 q heads a kv head"};
    if (iqv.shape[1] * iqv.shape[2] > QSA_MAX_IQ) throw failure{LARCH_ERR_UNSUPPORTED, "an index query over 2048"};
    if (top_blocks > (1u << 20) || block > (1u << 20)) throw failure{LARCH_ERR_UNSUPPORTED, "QSA blocks too large"};
    if (!qv.rows) return;
    qsa_args a{qv.as<__half>(), iqv.as<__half>(), kv.as<__half>(), vv.as<__half>(), pv.as<__half>(), ov.as<__half>(),
               qv.ld, iqv.ld, kv.ld, vv.ld, pv.ld, ov.ld, tv.as<int32_t>(), sv.as<int32_t>(), lv.as<int32_t>(),
               tv.ld, sv.ld, lv.ld, tv.rows, qv.rows, int(qv.shape[1]), int(pool->n_kv_heads), int(pool->head_dim),
               int(iqv.shape[1]), int(iqv.shape[2]), int(block), int(top_blocks), int(pool->block_tokens), scale,
               1.0f / std::sqrt(float(iqv.shape[2]))};
    // Blocks a row may score: every block its block table can hold.
    const int64_t max_nb = std::max<int64_t>(1, tv.cols * pool->block_tokens / block);
    const int64_t max_pos = int64_t(top_blocks + 1) * block;
    const int64_t score_tiles = (max_nb + Q4_THREADS - 1) / Q4_THREADS;
    if (score_tiles > 65535) throw failure{LARCH_ERR_UNSUPPORTED, "more QSA blocks a row than qsa_score_k's grid"};
    // Splits by the positions a row attends alone, so a check's rows (up to 64 a step) sum as decode
    // rows do, bit for bit; a larger prefill has rows enough to fill the device without them.
    const int splits = qv.rows > 64 ? 1 : int(std::clamp<int64_t>((max_pos + QSA_SPLIT - 1) / QSA_SPLIT, 1, 16));
    // Rows a pass takes, so the scores of one pass stay within 32 MiB.
    const int64_t chunk = std::clamp<int64_t>((int64_t(32) << 20) / (max_nb * 4), 1, std::min<int64_t>(qv.rows, 65535));
    const int64_t part_floats = splits > 1 ? chunk * qv.shape[1] * splits * (pool->head_dim + 2) : 0;
    scratch sc(uint64_t(chunk * max_nb) * 4 + uint64_t(chunk * top_blocks) * 4 + uint64_t(part_floats) * 4, s);
    float* scores = static_cast<float*>(sc.p);
    int32_t* picked = reinterpret_cast<int32_t*>(scores + chunk * max_nb);
    float* partial = reinterpret_cast<float*>(picked + chunk * top_blocks);
    for (int64_t r0 = 0; r0 < qv.rows; r0 += chunk) {
      const unsigned n = unsigned(std::min(chunk, qv.rows - r0));
      launch(qsa_score_k, dim3(n, unsigned(score_tiles)), Q4_THREADS, s.s, a, r0, scores, max_nb);
      launch(qsa_select_k, n, Q4_THREADS, s.s, a, r0, static_cast<const float*>(scores), max_nb, picked);
      launch(qsa_attend_k, dim3(n, unsigned(pool->n_kv_heads), unsigned(splits)), dim3(32, unsigned(group)), s.s, a,
             r0, static_cast<const int32_t*>(picked), splits, partial);
      if (splits > 1)
        launch(qsa_combine_k, dim3(n, unsigned(qv.shape[1])), 128, s.s, a, r0, splits,
               static_cast<const float*>(partial));
    }
  });
}

}  // namespace cuda
