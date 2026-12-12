// The larch.h ops on Metal (architecture 6.1, 6.4). backend.mm checks every shape and dtype on the host;
// nothing here checks data. Dot products, norm statistics and softmax accumulate in f32. Built with
// -fmetal-math-mode=safe: the attention and top-k code relies on -inf comparing and exp'ing correctly.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "args.h"

using namespace metal;
using namespace mpp::tensor_ops;

#include "quants.h"
using namespace lq;

/// metal_perf's peak-bandwidth probe: 16 bytes per thread, the tail byte by byte.
kernel void vv_perf_copy(device const uchar* source [[buffer(0)]], device uchar* destination [[buffer(1)]],
                         constant u64& bytes [[buffer(2)]], uint index [[thread_position_in_grid]]) {
  const u64 offset = u64(index) * 16;
  if (offset >= bytes) return;
  if (bytes - offset >= 16) {
    *(device uint4*)(destination + offset) = *(device const uint4*)(source + offset);
    return;
  }
  const uint tail = uint(bytes - offset);
  for (uint byte = 0; byte < tail; ++byte) destination[offset + byte] = source[offset + byte];
}

// Element (r, n) of a matmul's c: bias[n] added when there is one, then stored as c's f32 or f16. c_f32 2
// (fused_proj_add's mmvq): c is the f32 residual, and the product rounded to f16, as mmvq stores it, is added onto
// it as vv_add adds it.
void store_c(device uchar* c, constant mm_args& p, bytes_in bias, uint r, uint n, float v) {
  if (p.has_bias) v += at<float>(bias, p.bias_rs, n);
  device uchar* row = c + r * p.c_rs;
  if (p.c_f32 == 2)
    ((device float*)row)[n] = ((device const float*)row)[n] + float(half(v));
  else if (p.c_f32)
    ((device float*)row)[n] = v;
  else
    ((device half*)row)[n] = half(v);
}

// embed, quant table: thread (c, r) decodes sub-block c of row ids[r]. rs0 table, rs1 ids, rs2 out.
template <int QK, int BYTES, deq_fn F>
kernel void embed_q(bytes_in table [[buffer(0)]], bytes_in ids [[buffer(1)]], device uchar* out [[buffer(2)]],
                    constant ew_args& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  float y[32];
  deq32<QK, BYTES, F>(table + u64(at<int>(ids, a.rs1, g.y)) * a.rs0, g.x, y);
  device float* o = (device float*)(out + g.y * a.rs2) + g.x * 32;
  for (int j = 0; j < 32; ++j) o[j] = y[j];
}

// embed, f16 or f32 table: one element per thread.
template <typename T>
kernel void embed_plain(bytes_in table [[buffer(0)]], bytes_in ids [[buffer(1)]], device uchar* out [[buffer(2)]],
                        constant ew_args& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const T x = ((device const T*)(table + u64(at<int>(ids, a.rs1, g.y)) * a.rs0))[g.x];
  ((device float*)(out + g.y * a.rs2))[g.x] = float(x);
}

// dequant: thread (c, r) writes sub-block c of row r as f16. rs0 w, rs1 out.
template <int QK, int BYTES, deq_fn F>
kernel void dequant(bytes_in w [[buffer(0)]], device uchar* out [[buffer(1)]], constant ew_args& a [[buffer(2)]],
                    uint2 g [[thread_position_in_grid]]) {
  float y[32];
  deq32<QK, BYTES, F>(w + g.y * a.rs0, g.x, y);
  device half* o = (device half*)(out + g.y * a.rs1) + g.x * 32;
  for (int j = 0; j < 32; ++j) o[j] = half(y[j]);
}

// mmvq: one simdgroup per output column n. Lane l decodes sub-blocks l, l + 32, ... of w's row n once
// and multiplies each into every x row (rows <= 16). a = x, b = w, c = out.
// Each column reads all of x again, so backend.mm sends 1 row to vv_mmvq1_*, 2-16 rows of the K-quants to
// mmvq_mma (Q4_K, Q5_K and Q6_K from 3), and the other rows and formats to mmvq_ext and mmvq_mm below.
// ponytail: mmvq_mma decodes the K-quants and Q8_0 (k a multiple of 64). Q4_0 and Q5_0 keep mmvq_ext and
// mmvq_mm. Give mmvq_mma a 16-weight decoder for a format when a model with it shows mmvq in W2 (Q3_K and Q5_K:
// the 35B's 8-chat decode, 27 Nov; Q8_0: Qwen 4's dense layers, 25 % of 4-chat decode on mmvq_ext4, 5 Dec).
template <int QK, int BYTES, deq_fn F>
kernel void mmvq(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                 device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * sgs + sg;
  if (n >= a.n) return;  // the whole simdgroup
  float acc[16] = {};
  float y[32];
  for (uint c = lane; c < a.k / 32; c += 32) {
    deq32<QK, BYTES, F>(w + n * a.b_rs, c, y);
    for (uint r = 0; r < a.m; ++r) {
      device const half* xr = (device const half*)(x + r * a.a_rs) + c * 32;
      float s = 0;
      for (int j = 0; j < 32; ++j) s += y[j] * float(xr[j]);
      acc[r] += s;
    }
  }
  for (uint r = 0; r < a.m; ++r) {
    const float v = simd_sum(acc[r]);
    if (!lane) store_c(out, a, bias, r, n, v);
  }
}

// mmvq at 1 row for Q4_K and Q6_K, after llama.cpp's kernel_mul_mv_q4_K_f32 and _q6_K_f32: a simdgroup owns
// MMVQ1_NR columns and walks several blocks at once, each lane reading a few quant bytes of each block in
// wide loads and the x values they pair with once for all its columns. mmvq's one-column kernel decodes 32
// weights per lane byte by byte: 90 against 62 us at 4096 x 4096 Q4_K (M5, 10 Oct).
// This lane's part of x . w[n0 + r] for NR columns of w (rows rs bytes apart, n of them, k wide), in sum.
template <short NR = MMVQ1_NR>
static void mmvq1_q4_k_sum(bytes_in w, u64 rs, uint n0, uint n, uint k, bytes_in x, ushort lane, thread float* sum) {
  // Lane group ix takes blocks ix, ix + 4, ...; in a block, lane (iq, ir) reads 8 quant bytes of each of
  // the two 64-weight halves (qs 32 iq + 8 ir and 64 on): 8 low and 8 high nibbles, 16 bits at a time.
  const short ix = lane / 8, iq = lane / 4 % 2, ir = lane % 4;
  device const half* y = (device const half*)x + 256 * ix + 64 * iq + 8 * ir;
  for (uint ib = ix; ib < k / 256; ib += 4, y += 4 * 256) {
    float yl[16], yh[16];
    float4 sumy = 0;
    for (short i = 0; i < 8; ++i) {
      yl[i] = y[i];
      yl[i + 8] = y[i + 32];
      yh[i] = y[i + 128];
      yh[i + 8] = y[i + 160];
      sumy += float4(yl[i], yl[i + 8], yh[i], yh[i + 8]);
    }
    for (short r = 0; r < NR; ++r) {
      bytes_in b = w + min(n0 + r, n - 1) * rs + ib * 144;  // a ragged tail recomputes column n - 1
      device const ushort* sc = (device const ushort*)(b + 4) + iq;
      device const ushort* q1 = (device const ushort*)(b + 16) + 16 * iq + 4 * ir;
      device const ushort* q2 = q1 + 32;
      // Scales and mins of sub-blocks 2 iq, 2 iq + 1 (bytes 0-3) and 2 iq + 4, 2 iq + 5 (bytes 4-7).
      const ushort s16[4] = {ushort(sc[0] & 0x3f3f), ushort(sc[2] & 0x3f3f),
                             ushort((sc[4] & 0x0f0f) | (sc[0] & 0xc0c0) >> 2),
                             ushort((sc[4] >> 4 & 0x0f0f) | (sc[2] & 0xc0c0) >> 2)};
      thread const uchar* s8 = (thread const uchar*)s16;
      float4 acc1 = 0, acc2 = 0;
      for (short i = 0; i < 4; ++i) {  // masked, not shifted: the scale products below undo the place value
        acc1 += float4(yl[2 * i] * (q1[i] & 0x000F), yl[2 * i + 1] * (q1[i] & 0x0F00),
                       yl[2 * i + 8] * (q1[i] & 0x00F0), yl[2 * i + 9] * (q1[i] & 0xF000));
        acc2 += float4(yh[2 * i] * (q2[i] & 0x000F), yh[2 * i + 1] * (q2[i] & 0x0F00),
                       yh[2 * i + 8] * (q2[i] & 0x00F0), yh[2 * i + 9] * (q2[i] & 0xF000));
      }
      sum[r] += h16(b) * ((acc1[0] + acc1[1] / 256) * s8[0] + (acc1[2] + acc1[3] / 256) * s8[1] / 16 +
                          (acc2[0] + acc2[1] / 256) * s8[4] + (acc2[2] + acc2[3] / 256) * s8[5] / 16) -
                h16(b + 2) * (sumy[0] * s8[2] + sumy[1] * s8[3] + sumy[2] * s8[6] + sumy[3] * s8[7]);
    }
  }
}

// The vv_mmvq1_* kernels at a.m rows: threadgroup tg takes row tg % a.m of column group tg / a.m, so the rows of
// one column group run side by side and share w's reads through the cache, never a sum. Each row runs this
// one-row code on its own x, so its bits are a one-row call's whatever rows run beside it (mmvq_verify's
// one-row route, LARCH_METAL_VERIFY_ONE_ROW).
kernel void vv_mmvq1_q4_k(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                          device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = tg % a.m, n0 = (tg / a.m * MMVQ1_SG + sg) * MMVQ1_NR;
  if (n0 >= a.n) return;  // the whole simdgroup
  float sum[MMVQ1_NR] = {};
  mmvq1_q4_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
  for (short r = 0; r < MMVQ1_NR; ++r) {
    const float v = simd_sum(sum[r]);
    if (!lane && n0 + r < a.n) store_c(out, a, bias, row, n0 + r, v);
  }
}

// mmvq1_q4_k_sum for Q6_K.
template <short NR = MMVQ1_NR>
static void mmvq1_q6_k_sum(bytes_in w, u64 rs, uint n0, uint n, uint k, bytes_in x, ushort lane, thread float* sum) {
  // Lane parity ix takes blocks ix, ix + 2, ...; in a block, lane (ip, il) takes elements l0 .. l0 + 3 of
  // each 32-element quarter of 128-element half ip: ql 64 ip + l0 and 32 on, qh 32 ip + l0.
  const short ix = lane % 2, ip = lane / 16, l0 = 4 * (lane / 2 % 8);
  device const half* y = (device const half*)x + 256 * ix + 128 * ip + l0;
  for (uint ib = ix; ib < k / 256; ib += 2, y += 2 * 256) {
    float yl[16];
    for (short l = 0; l < 4; ++l) {
      yl[4 * l] = y[l];
      yl[4 * l + 1] = y[l + 32];
      yl[4 * l + 2] = y[l + 64];
      yl[4 * l + 3] = y[l + 96];
    }
    for (short r = 0; r < NR; ++r) {
      bytes_in b = w + min(n0 + r, n - 1) * rs + ib * 210;  // a ragged tail recomputes column n - 1
      bytes_in q1 = b + 64 * ip + l0, q2 = q1 + 32, qh = b + 128 + 32 * ip + l0;
      device const char* sc = (device const char*)(b + 192 + 8 * ip + l0 / 16);
      float4 s = 0;
      for (short l = 0; l < 4; ++l)
        s += float4(yl[4 * l] * float(int((q1[l] & 0xF) | (qh[l] & 0x03) << 4) - 32),
                    yl[4 * l + 1] * float(int((q2[l] & 0xF) | (qh[l] & 0x0C) << 2) - 32),
                    yl[4 * l + 2] * float(int((q1[l] >> 4) | (qh[l] & 0x30)) - 32),
                    yl[4 * l + 3] * float(int((q2[l] >> 4) | (qh[l] & 0xC0) >> 2) - 32));
      sum[r] += h16(b + 208) * (s[0] * sc[0] + s[1] * sc[2] + s[2] * sc[4] + s[3] * sc[6]);
    }
  }
}

kernel void vv_mmvq1_q6_k(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                          device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = tg % a.m, n0 = (tg / a.m * MMVQ1_SG + sg) * MMVQ1_NR;
  if (n0 >= a.n) return;  // the whole simdgroup
  float sum[MMVQ1_NR] = {};
  mmvq1_q6_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
  for (short r = 0; r < MMVQ1_NR; ++r) {
    const float v = simd_sum(sum[r]);
    if (!lane && n0 + r < a.n) store_c(out, a, bias, row, n0 + r, v);
  }
}

// mmvq1_q4_k_sum for Q5_K, after llama.cpp's kernel_mul_mv_q5_K_f32: lane % 4 takes blocks lane % 4, + 4, ...; in
// a block, lane (iq, ir) = lane / 4 reads 8 quant bytes of each 64-weight half (qs 32 iq + 8 ir and 64 on) and the
// matching 8 high-bit bytes, whose bits 2 iq, 2 iq + 1 (first half) and 2 iq + 4, 2 iq + 5 (second) it takes.
template <short NR = MMVQ1_NR>
static void mmvq1_q5_k_sum(bytes_in w, u64 rs, uint n0, uint n, uint k, bytes_in x, ushort lane, thread float* sum) {
  const short ix = lane % 4, iq = lane / 16, ir = lane / 4 % 4;
  const uchar hm1 = uchar(1 << (2 * iq)), hm2 = uchar(hm1 << 1), hm3 = uchar(hm1 << 4), hm4 = uchar(hm2 << 4);
  device const half* y = (device const half*)x + 256 * ix + 64 * iq + 8 * ir;
  for (uint ib = ix; ib < k / 256; ib += 4, y += 4 * 256) {
    float yl[16], yh[16];
    float4 sumy = 0;
    for (short l = 0; l < 8; ++l) {
      yl[l] = y[l];
      yl[l + 8] = y[l + 32];
      yh[l] = y[l + 128];
      yh[l + 8] = y[l + 160];
      sumy += float4(yl[l], yl[l + 8], yh[l], yh[l + 8]);
    }
    for (short r = 0; r < NR; ++r) {
      bytes_in b = w + min(n0 + r, n - 1) * rs + ib * 176;  // a ragged tail recomputes column n - 1
      device const ushort* a = (device const ushort*)(b + 4) + iq;
      bytes_in q1 = b + 48 + 32 * iq + 8 * ir, q2 = q1 + 64, qh = b + 16 + 8 * ir;
      const ushort s16[4] = {ushort(a[0] & 0x3f3f), ushort(a[2] & 0x3f3f),
                             ushort((a[4] & 0x0f0f) | (a[0] & 0xc0c0) >> 2),
                             ushort((a[4] >> 4 & 0x0f0f) | (a[2] & 0xc0c0) >> 2)};
      thread const uchar* s8 = (thread const uchar*)s16;
      float4 acc1 = 0, acc2 = 0;
      for (short l = 0; l < 8; ++l) {  // masked, not shifted: the scale products below undo the place value
        const uchar h = qh[l];
        acc1 += float4(yl[l] * (q1[l] & 0x0F), yl[l + 8] * (q1[l] & 0xF0), yh[l] * (q2[l] & 0x0F),
                       yh[l + 8] * (q2[l] & 0xF0));
        acc2 += float4(h & hm1 ? yl[l] : 0.0f, h & hm2 ? yl[l + 8] : 0.0f, h & hm3 ? yh[l] : 0.0f,
                       h & hm4 ? yh[l + 8] : 0.0f);
      }
      sum[r] += h16(b) * (s8[0] * (acc1[0] + 16 * acc2[0]) + s8[1] * (acc1[1] / 16 + 16 * acc2[1]) +
                          s8[4] * (acc1[2] + 16 * acc2[2]) + s8[5] * (acc1[3] / 16 + 16 * acc2[3])) -
                h16(b + 2) * (sumy[0] * s8[2] + sumy[1] * s8[3] + sumy[2] * s8[6] + sumy[3] * s8[7]);
    }
  }
}

kernel void vv_mmvq1_q5_k(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                          device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = tg % a.m, n0 = (tg / a.m * MMVQ1_SG + sg) * MMVQ1_NR;
  if (n0 >= a.n) return;  // the whole simdgroup
  float sum[MMVQ1_NR] = {};
  mmvq1_q5_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
  for (short r = 0; r < MMVQ1_NR; ++r) {
    const float v = simd_sum(sum[r]);
    if (!lane && n0 + r < a.n) store_c(out, a, bias, row, n0 + r, v);
  }
}

// mmvq at 1 row for Q3_K: lane group ix takes blocks ix, ix + 4, ...; in a block, lane (hn, j) of the group takes
// bytes 8 j .. 8 j + 7 of qs half hn and of hmask, all four bit pairs u of them: elements 128 hn + 32 u + 8 j + l.
// 16 bits at a time, masked, not shifted (the place value divides out once a pair), so 8 loads cover 32 weights.
// Byte loads, two a weight, made mmvq_id1_q3_k 47.5% of the M5's MoE decode (Qwen3-30B-A3B Q3_K_M).
template <short NR = MMVQ1_NR>
static void mmvq1_q3_k_sum(bytes_in w, u64 rs, uint n0, uint n, uint k, bytes_in x, ushort lane, thread float* sum) {
  const short ix = lane / 8, hn = lane % 8 / 4, j = lane % 4;
  device const half* y = (device const half*)x + 256 * ix + 128 * hn + 8 * j;
  for (uint ib = ix; ib < k / 256; ib += 4, y += 4 * 256) {
    float yl[32];
    for (short u = 0; u < 4; ++u)
      for (short l = 0; l < 8; ++l) yl[8 * u + l] = y[32 * u + l];
    for (short r = 0; r < NR; ++r) {
      bytes_in b = w + min(n0 + r, n - 1) * rs + ib * 110;  // a ragged tail recomputes column n - 1
      device const ushort* q = (device const ushort*)(b + 32 + 32 * hn + 8 * j);
      device const ushort* hm = (device const ushort*)(b + 8 * j);
      bytes_in s = b + 96;
      float t = 0;
      for (short u = 0; u < 4; ++u) {
        const ushort qm = ushort(3 << (2 * u)), hb = ushort(1 << (4 * hn + u));
        float lo = 0, hi = 0, clear = 0;  // clear: x of the weights whose high bit is clear (minus 4)
        for (short i = 0; i < 4; ++i) {
          const ushort qq = q[i], hh = hm[i];
          const float y0 = yl[8 * u + 2 * i], y1 = yl[8 * u + 2 * i + 1];
          lo += y0 * float(qq & qm);
          hi += y1 * float(qq & ushort(qm << 8));
          clear += (hh & hb ? 0.0f : y0) + (hh & ushort(hb << 8) ? 0.0f : y1);
        }
        const short i = 8 * hn + 2 * u + j / 2;  // the scale of these 8 weights' 16
        const int sc = int((s[i % 8] >> (4 * (i / 8)) & 0xF) | (s[8 + i % 4] >> (2 * (i / 4)) & 3) << 4) - 32;
        t += float(sc) * ((lo + hi / 256) / float(1 << (2 * u)) - 4 * clear);
      }
      sum[r] += h16(b + 108) * t;
    }
  }
}

kernel void vv_mmvq1_q3_k(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                          device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = tg % a.m, n0 = (tg / a.m * MMVQ1_SG + sg) * MMVQ1_NR;
  if (n0 >= a.n) return;  // the whole simdgroup
  float sum[MMVQ1_NR] = {};
  mmvq1_q3_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
  for (short r = 0; r < MMVQ1_NR; ++r) {
    const float v = simd_sum(sum[r]);
    if (!lane && n0 + r < a.n) store_c(out, a, bias, row, n0 + r, v);
  }
}

// The vv_mmvq1_* kernels' rows in one simdgroup (mmvq_verify's one-row route under LARCH_METAL_ROW_SHARE): the
// simdgroup runs its columns for row 0, then row 1, ..., so w's columns are read from memory once and then from
// cache. Each row is the vv_mmvq1_* code on its own x, so its bits are a one-row call's.
template <int BYTES>
kernel void mmvq1_rows(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                       device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * MMVQ1_SG + sg) * MMVQ1_NR;
  if (n0 >= a.n) return;  // the whole simdgroup
  for (uint row = 0; row < a.m; ++row) {
    float sum[MMVQ1_NR] = {};
    if (BYTES == 110)
      mmvq1_q3_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
    else if (BYTES == 144)
      mmvq1_q4_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
    else if (BYTES == 176)
      mmvq1_q5_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
    else
      mmvq1_q6_k_sum(w, a.b_rs, n0, a.n, a.k, x + row * a.a_rs, lane, sum);
    for (short r = 0; r < MMVQ1_NR; ++r) {
      const float v = simd_sum(sum[r]);
      if (!lane && n0 + r < a.n) store_c(out, a, bias, row, n0 + r, v);
    }
  }
}

// mmvq at 1 row for Q8_0, after llama.cpp's kernel_mul_mv_q8_0_f32: lane (ix, il) takes quants 8 il .. 8 il + 7 of
// blocks ix, ix + 8 KS, ... of each of its simdgroup's NR columns, loading their 8 x values once for all of them. The
// threadgroup's SG simdgroups are SG / KS column groups of KS simdgroups that split k between them, summed in
// simdgroup order (a narrow w, Qwen 4's 260-column hyper-connection downs, leaves most cores idle on columns alone).
// mmvq's one-column kernel leaves 3 of 4 lanes idle at k 256 (Qwen 4's hyper-connection ups).
template <short NR, short KS, short SG>
kernel void mmvq1_q8_0(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                       device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[SG][NR];
  const ushort ks = sg % KS;
  const uint n0 = (tg * (SG / KS) + sg / KS) * NR, nb = a.k / 32;
  const short ix = lane / 4, il = lane % 4;
  float sum[NR] = {};
  if (n0 < a.n) {  // no return: a split's simdgroups meet at the barrier below
    device const half* y = (device const half*)x + 32 * (ix + 8 * ks) + 8 * il;
    for (uint ib = ix + 8 * ks; ib < nb; ib += 8 * KS, y += 8 * KS * 32) {
      float yl[8];
      for (short i = 0; i < 8; ++i) yl[i] = y[i];
      for (short r = 0; r < NR; ++r) {
        bytes_in b = w + min(n0 + r, a.n - 1) * a.b_rs + 34 * ib;  // a ragged tail recomputes column n - 1
        device const ushort* q = (device const ushort*)(b + 2 + 8 * il);  // 2-byte aligned: blocks are 34 bytes
        float s = 0;
        for (short i = 0; i < 4; ++i) {
          const char2 c = as_type<char2>(q[i]);
          s += yl[2 * i] * float(c.x) + yl[2 * i + 1] * float(c.y);
        }
        sum[r] += s * h16(b);
      }
    }
  }
  for (short r = 0; r < NR; ++r) sum[r] = simd_sum(sum[r]);
  if (KS > 1) {
    if (!lane)
      for (short r = 0; r < NR; ++r) part[sg][r] = sum[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks) return;
    for (short r = 0; r < NR; ++r) {
      sum[r] = part[sg][r];
      for (short j = 1; j < KS; ++j) sum[r] += part[sg + j][r];
    }
  }
  for (short r = 0; r < NR; ++r)
    if (!lane && n0 + r < a.n) store_c(out, a, bias, 0, n0 + r, sum[r]);
}
// From k 512 (MMVQ1_Q8_SPLIT_K) llama.cpp's layout: 2 columns a threadgroup, its 4 simdgroups splitting k. Below it
// each simdgroup takes 2 columns of its own: split 4 ways, Qwen 4's k 256 hyper-connection ups (8 blocks) leave 3 of
// 4 simdgroups idle, 14.8 us a call at 256 x 8192 against 10.3 (M5 Pro, 6 Dec, median of 8; mmvq's one-column kernel
// 22.2), and m18's 1-chat decode fell from 60.5 to 59.6 tok/s with the split at every k. From k 512 the split ties or
// wins: 512 x 2048 6.4 us against 7.6 unsplit, 2048 x 512 6.0 and 8192 x 260 11.3 against 6.4 and 12.2 for one
// column split 4 ways.
typedef decltype(mmvq1_q8_0<MMVQ1_Q8_NR, 1, MMVQ1_Q8_SG>) mmvq1_q8_0_t;
template [[host_name("vv_mmvq1_q8_0")]] kernel mmvq1_q8_0_t mmvq1_q8_0<MMVQ1_Q8_NR, 1, MMVQ1_Q8_SG>;
template [[host_name("vv_mmvq1_q8_0_split")]] kernel mmvq1_q8_0_t mmvq1_q8_0<MMVQ1_Q8_NR, MMVQ1_Q8_SG, MMVQ1_Q8_SG>;

// mmvq for 5-16 rows, the way llama.cpp's mul_mm does it: a threadgroup of 4 simdgroups owns 32 columns of
// w. Per 128-deep step, each thread decodes one 32-element sub-block of one column into threadgroup memory
// (as f16: ops.cpp's mmvq tolerance allows rounding w to f16) and x's rows are staged beside it, zero past
// m and k; each simdgroup multiplies its 8 columns by every 8-row tile of x with simdgroup_matrix, f32
// accumulate. So w is read once per step for all rows, where mmvq reads all of x again for every column.
// RT is x's 8-row tiles: 1 for up to 8 rows, 2 for up to 16.
template <int QK, int BYTES, deq_fn F, int RT>
kernel void mmvq_mm(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                    device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  // k per step, columns and x rows per threadgroup. Tile rows are LD halves apart, 8 more than KS, so the
  // 8 rows an 8x8 load reads, and the 4 threads storing one column, are not on the same memory banks.
  constexpr uint KS = 128, LD = KS + 8, NC = 32, MR = 8 * RT;
  threadgroup half4 xs4[MR * LD / 4], ws4[NC * LD / 4];  // half4: 8-byte aligned for the 4-wide stores
  threadgroup half* xs = (threadgroup half*)xs4;
  threadgroup half* ws = (threadgroup half*)ws4;
  threadgroup float cs[MR * NC];
  const uint n0 = tg * NC, subs = a.k / 32;
  simdgroup_float8x8 acc[RT];
  for (uint i = 0; i < RT; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint i = a.m * LD / 4 + tid; i < MR * LD / 4; i += 128) xs4[i] = half4(0);  // rows past m stay zero
  for (uint k0 = 0; k0 < a.k; k0 += KS) {
    // k is whole 32-element blocks, so a 4-wide group is all in or all past k. Packed: larch.h promises x
    // 2-byte alignment only.
    for (uint i = tid; i < a.m * KS / 4; i += 128) {
      const uint r = i / (KS / 4), kk = k0 + i % (KS / 4) * 4;
      xs4[r * LD / 4 + i % (KS / 4)] =
          kk < a.k ? half4(*(device const packed_half4*)((device const half*)(x + r * a.a_rs) + kk)) : half4(0);
    }
    const uint col = tid / 4, sb = k0 / 32 + tid % 4;
    threadgroup half4* dst = (threadgroup half4*)(ws + col * LD + tid % 4 * 32);
    if (n0 + col < a.n && sb < subs) {
      float y[32];
      deq32<QK, BYTES, F>(w + u64(n0 + col) * a.b_rs, sb, y);
      for (int j = 0; j < 8; ++j) dst[j] = half4(y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]);
    } else {
      for (int j = 0; j < 8; ++j) dst[j] = half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < KS; kk += 8) {
      simdgroup_half8x8 mb;
      simdgroup_load(mb, ws + sg * 8 * LD + kk, LD, ulong2(0, 0), true);
      for (uint i = 0; i < RT; ++i) {
        simdgroup_half8x8 ma;
        simdgroup_load(ma, xs + i * 8 * LD + kk, LD);
        simdgroup_multiply_accumulate(acc[i], ma, mb, acc[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < RT; ++i) simdgroup_store(acc[i], cs + i * 8 * NC + sg * 8, NC);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < MR * NC; i += 128) {
    const uint r = i / NC, n = n0 + i % NC;
    if (r < a.m && n < a.n) store_c(out, a, bias, r, n, cs[i]);
  }
}

// mmvq for 2-8 rows, the way llama.cpp's mul_mv_ext does it: lane (column, part) of a simdgroup takes
// sub-blocks part, part + NX, ... of one of the simdgroup's 32 / NX columns of w. Lanes with the same part
// read the same x, so one load serves 32 / NX columns. No threadgroup memory, no barriers. R is the most
// rows; rows past m are skipped.
template <int QK, int BYTES, deq_fn F, int R>
kernel void mmvq_ext(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                     device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NX = MMVQ_EXT_NX;
  const uint part = lane % NX, n = (tg * sgs + sg) * (32 / NX) + lane / NX;
  float acc[R] = {};
  if (n < a.n) {
    for (uint c = part; c < a.k / 32; c += NX) {
      float y[32];
      deq32<QK, BYTES, F>(w + n * a.b_rs, c, y);
#pragma clang loop unroll(full)
      for (uint r = 0; r < R; ++r) {
        if (r >= a.m) break;
        device const packed_half4* xr = (device const packed_half4*)((device const half*)(x + r * a.a_rs) + c * 32);
        float s = 0;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
          const float4 v = float4(half4(xr[j]));
          s += y[4 * j] * v.x + y[4 * j + 1] * v.y + y[4 * j + 2] * v.z + y[4 * j + 3] * v.w;
        }
        acc[r] += s;
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < R; ++r) {
    float v = acc[r];
    for (ushort o = 1; o < NX; o *= 2) v += simd_shuffle_xor(v, o);
    if (part == 0 && n < a.n && r < a.m) store_c(out, a, bias, r, n, v);
  }
}

// 16 weights, piece p (0-15) of a 256-weight K-quant block (elements 16 p to 16 p + 15), for mmvq_mma.
typedef void (*deq16_fn)(bytes_in b, int p, thread float* y);
void deq16p_q3_k(bytes_in b, int p, thread float* y) { deq16_q3_k(b, p / 2, p % 2, y); }
void deq16_q5_k(bytes_in b, int p, thread float* y) {
  const int c = p / 2, h = p % 2;
  float sc, m;
  scale_min_k4(c, b + 4, sc, m);
  const float d = h16(b) * sc, mn = h16(b + 2) * m;
  bytes_in qh = b + 16 + 16 * h, ql = b + 48 + 32 * (c / 2) + 16 * h;
  const uchar u = uchar(1 << c);
#pragma clang loop unroll(full)
  for (int l = 0; l < 16; ++l) y[l] = d * float((c & 1 ? ql[l] >> 4 : ql[l] & 0xF) + (qh[l] & u ? 16 : 0)) - mn;
}
void deq16_q4_k(bytes_in b, int p, thread float* y) {
  const int c = p / 2;
  float sc, m;
  scale_min_k4(c, b + 4, sc, m);
  const float d = h16(b) * sc, mn = h16(b + 2) * m;
  bytes_in q = b + 16 + 32 * (c / 2) + 16 * (p % 2);
#pragma clang loop unroll(full)
  for (int l = 0; l < 16; ++l) y[l] = d * float(c & 1 ? q[l] >> 4 : q[l] & 0xF) - mn;
}
void deq16_q6_k(bytes_in b, int p, thread float* y) {
  const int c = p / 2, n = c / 4, q4 = c % 4, h = p % 2;
  bytes_in ql = b + 64 * n + 32 * (q4 & 1) + 16 * h, qh = b + 128 + 32 * n + 16 * h;
  const float d = h16(b + 208) * float(((device const char*)(b + 192 + 8 * n + 2 * q4))[h]);
#pragma clang loop unroll(full)
  for (int l = 0; l < 16; ++l) {
    const int q = int((q4 < 2 ? ql[l] & 0xF : ql[l] >> 4) | ((qh[l] >> (2 * q4)) & 3) << 4) - 32;
    y[l] = d * float(q);
  }
}

// Q8_0 as 256-weight pieces of 8 blocks (34 bytes each, 272 a piece of 256): piece p is half p % 2 of block p / 2.
// A row of k weights, k a multiple of 64, is k / 256 such pieces and a part of one, which mmvq_mma reads only
// up to k.
void deq16_q8_0(bytes_in b, int p, thread float* y) {
  bytes_in blk = b + 34 * (p / 2);
  const float d = h16(blk);
  device const char* q = (device const char*)(blk + 2 + 16 * (p % 2));
#pragma clang loop unroll(full)
  for (int l = 0; l < 16; ++l) y[l] = d * float(q[l]);
}

// mmvq for 2-16 rows of the K-quants (and Q8_0) on simdgroup matrices, after llama.cpp's few-row MMA kernel (mul_mv_mma):
// a threadgroup owns 8 NT columns of w and all 8 RT rows of x, and its MMVQ_MMA_SG simdgroups split k in 64-wide
// steps. A lane decodes the 16 weights its A fragments hold straight into registers and loads the x values of
// its B fragments, so threadgroup memory only sums the simdgroups' partial tiles at the end. The loops must be
// unrolled in full (plain #pragma unroll left them rolled: 2.5x slower, M5, 10 Oct).
// Lane l holds row fm and columns fn, fn + 1 of each 8x8 fragment. MMA s at k index j takes weight
// 16 (j / 2) + 8 (j % 2) + s of the step, so the A fragments of lane l hold piece fn / 2 of row fm.
inline ushort mma_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline ushort mma_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

// One 8x8x8 MMA on operands held in plain registers, c += a b, lane l holding elements (fm, fn), (fm, fn + 1) of
// each. The simdgroup_matrix objects live only inside the call (MLX steel's pattern, as Splash's sgmatrix::mma_acc
// has it), so the accumulators stay float2 registers: persistent simdgroup_matrix arrays read through
// thread_elements() can be kept in thread memory.
template <typename T>
__attribute__((always_inline)) inline void mma_acc(thread float2& c, vec<T, 2> a, vec<T, 2> b) {
  simdgroup_matrix<T, 8, 8> A, B;
  simdgroup_float8x8 C, D;
  A.thread_elements()[0] = a[0];
  A.thread_elements()[1] = a[1];
  B.thread_elements()[0] = b[0];
  B.thread_elements()[1] = b[1];
  C.thread_elements()[0] = c[0];
  C.thread_elements()[1] = c[1];
  simdgroup_multiply_accumulate(D, A, B, C);
  c = float2(D.thread_elements()[0], D.thread_elements()[1]);
}

template <int BYTES, deq16_fn F, int RT>
kernel void mmvq_mma(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in bias [[buffer(2)]],
                     device uchar* out [[buffer(3)]], constant mm_args& a [[buffer(4)]],
                     uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int NT = MMVQ_MMA_NT;
  threadgroup float red[MMVQ_MMA_SG * RT * NT * 64];
  const ushort fm = mma_fm(lane), fn = mma_fn(lane);
  const uint n0 = tg * 8 * NT;
  bytes_in wr[NT];
#pragma clang loop unroll(full)
  for (int t = 0; t < NT; ++t) wr[t] = w + u64(min(n0 + 8 * t + fm, a.n - 1)) * a.b_rs;  // past n: ignored
  device const half* xr[RT][2];
#pragma clang loop unroll(full)
  for (int rt = 0; rt < RT; ++rt)
#pragma clang loop unroll(full)
    for (int e = 0; e < 2; ++e)
      xr[rt][e] = (device const half*)(x + u64(min(uint(8 * rt + fn + e), a.m - 1)) * a.a_rs) + 16 * (fm / 2) +
                  8 * (fm % 2);
  float2 c[RT][NT];
#pragma clang loop unroll(full)
  for (int rt = 0; rt < RT; ++rt)
#pragma clang loop unroll(full)
    for (int t = 0; t < NT; ++t) c[rt][t] = 0.0f;
  for (uint g = sg; g < a.k / 64; g += MMVQ_MMA_SG) {
    float2 b[RT][8];
#pragma clang loop unroll(full)
    for (int rt = 0; rt < RT; ++rt)
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {  // packed: larch.h promises x 2-byte alignment only
        const float4 u = float4(half4(((device const packed_half4*)(xr[rt][0] + 64 * g))[i]));
        const float4 v = float4(half4(((device const packed_half4*)(xr[rt][1] + 64 * g))[i]));
#pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) b[rt][4 * i + s] = float2(u[s], v[s]);
      }
    const int p = 4 * g + fn / 2;
#pragma clang loop unroll(full)
    for (int t = 0; t < NT; ++t) {
      float y[16];
      F(wr[t] + p / 16 * BYTES, p % 16, y);
#pragma clang loop unroll(full)
      for (int s = 0; s < 8; ++s)
#pragma clang loop unroll(full)
        for (int rt = 0; rt < RT; ++rt) mma_acc(c[rt][t], float2(y[s], y[8 + s]), b[rt][s]);
    }
  }
#pragma clang loop unroll(full)
  for (int rt = 0; rt < RT; ++rt)
#pragma clang loop unroll(full)
    for (int t = 0; t < NT; ++t)
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; ++e) red[((sg * RT + rt) * NT + t) * 64 + 2 * lane + e] = c[rt][t][e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg * 32 + lane; i < RT * NT * 64; i += MMVQ_MMA_SG * 32) {
    float v = 0;
#pragma clang loop unroll(full)
    for (int s = 0; s < MMVQ_MMA_SG; ++s) v += red[s * RT * NT * 64 + i];
    const ushort l = i % 64 / 2;
    const uint n = n0 + 8 * (i / 64 % NT) + mma_fm(l), r = 8 * (i / (NT * 64)) + mma_fn(l) + i % 2;
    if (n < a.n && r < a.m) store_c(out, a, bias, r, n, v);
  }
}

// mmvq_id: one simdgroup per column n of w's experts, for one (row, slot) pair or, weighted, for one row
// over its slots in ascending order (the CPU reference's sum, in f32). Each lane decodes sub-blocks lane,
// lane + 32, ... of the chosen expert's row, as mmvq's one-column kernel does.
// Q4_K and Q6_K go to mmvq_id1 below, and from MOE_GROUP_PAIRS pairs per expert every format goes to
// mmvq_id_grouped.
template <int QK, int BYTES, deq_fn F>
kernel void mmvq_id(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in ids [[buffer(2)]],
                    bytes_in bias [[buffer(3)]], bytes_in wt [[buffer(4)]], device uchar* out [[buffer(5)]],
                    constant id_args& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * sgs + sg;
  if (n >= a.n) return;  // the whole simdgroup
  const uint r = a.weighted ? tg.y : tg.y / a.slots, first = a.weighted ? 0 : tg.y % a.slots;
  const uint last = a.weighted ? a.slots : first + 1;
  float y[32], sum = 0;
  for (uint j = first; j < last; ++j) {
    const uint e = uint(at<int>(ids + r * a.ids_rs, 4, j)), row = e * a.n + n;
    device const half* xr = (device const half*)(x + r * a.x_rs + j * a.x_slot_rs);
    bytes_in wr = w + expert_at(a, e) + u64(n) * a.w_rs;
    float acc = 0;
    for (uint c = lane; c < a.k / 32; c += 32) {
      deq32<QK, BYTES, F>(wr, c, y);
      float s = 0;
      for (int i = 0; i < 32; ++i) s += y[i] * float(xr[c * 32 + i]);
      acc += s;
    }
    float v = simd_sum(acc);
    if (a.has_bias) v += at<float>(bias, a.bias_rs, row);
    if (a.weighted) {
      sum += at<float>(wt + r * a.wt_rs, 4, j) * v;
    } else if (!lane) {
      device uchar* o = out + r * a.out_rs + j * a.out_slot_rs;
      if (a.out_f32)
        ((device float*)o)[n] = v;
      else
        ((device half*)o)[n] = half(v);
    }
  }
  if (a.weighted && !lane) {
    device uchar* o = out + r * a.out_rs;
    if (a.out_f32)
      ((device float*)o)[n] = sum;
    else
      ((device half*)o)[n] = half(sum);
  }
}

// This lane's part of x . w[n0 + r] for NR columns of NVFP4 w (rows rs bytes apart, n of them, k wide), in sum:
// lane l takes 16-weight scale groups l, l + 32, ... (k = 2,304 has 144: 90 % of the lanes' steps busy, where whole
// 32-weight sub-blocks leave 72 for 32 lanes), loads their 16 x values once for every column, and reads each
// group's codes as two 32-bit words (a block is 36 bytes, so its codes are 4-byte aligned).
template <short NR = MMVQ1_NR>
static void mmvq1_nvfp4_sum(bytes_in w, u64 rs, uint n0, uint n, uint k, bytes_in x, ushort lane, thread float* sum) {
  for (uint u = lane; u < k / 16; u += 32) {
    float y[16];
    device const packed_half4* xr = (device const packed_half4*)((device const half*)x + 16 * u);
    for (short i = 0; i < 4; ++i) {
      const float4 v = float4(half4(xr[i]));
      y[4 * i] = v.x, y[4 * i + 1] = v.y, y[4 * i + 2] = v.z, y[4 * i + 3] = v.w;
    }
    for (short r = 0; r < NR; ++r) {
      bytes_in b = w + min(n0 + r, n - 1) * rs + u / 4 * 36;  // a ragged tail recomputes column n - 1
      device const uint* q = (device const uint*)(b + 4 + 8 * (u % 4));
      float s = 0;
      for (short h = 0; h < 2; ++h) {
        const uint c = q[h];
        for (short j = 0; j < 4; ++j) {
          s += kvalues_mxfp4_f[c >> (8 * j) & 0xF] * y[4 * h + j];
          s += kvalues_mxfp4_f[c >> (8 * j + 4) & 0xF] * y[4 * h + j + 8];
        }
      }
      sum[r] += s * ue4m3(b[u % 4]);
    }
  }
}

// fused_moe_gate_up's activation from a column's gate and up sums: each rounded to f16 as mmvq_id stores it, then
// vv_silu_mul's expression, so the fused bytes are the sequence's.
static inline float silu_gu(float g, float u) {
  const float gh = float(half(g)), uh = float(half(u));
  return gh / (1.0f + exp(-gh)) * uh;
}

// mmvq_id for Q3_K, Q4_K, Q5_K, Q6_K and NVFP4 (BYTES 110, 144, 176, 210 and 36) up to the grouped kernel's row counts: mmvq1's wide-load sums
// over MMVQ1_NR columns of the chosen expert per simdgroup, for one (row, slot) pair or, weighted, one row over
// its slots in ascending order. mmvq_id's one column per simdgroup decodes byte by byte, and at qwen3moe's
// down projection (k = 768) leaves 8 of 32 lanes idle. mmvq_id1_pairs is the work of one grid row: row r's slots
// first .. last - 1, the simdgroup's columns from n0.
template <int BYTES, bool GU>
static void mmvq_id1_pairs(bytes_in w, bytes_in x, bytes_in ids, bytes_in bias, bytes_in wt, device uchar* out,
                           constant id_args& a, uint n0, uint r, uint first, uint last, ushort lane) {
  float acc[MMVQ1_NR] = {};
  for (uint j = first; j < last; ++j) {
    const uint e = uint(at<int>(ids + r * a.ids_rs, 4, j));
    float gv[MMVQ1_NR] = {};  // GU: the gate's sums, before pass 1's up
    for (short pass = 0; pass < (GU ? 2 : 1); ++pass) {
    bytes_in we = (GU && pass ? wt : w) + expert_at(a, e), xr = x + r * a.x_rs + j * a.x_slot_rs;
    float sum[MMVQ1_NR] = {};
    if (BYTES == 110)
      mmvq1_q3_k_sum(we, a.w_rs, n0, a.n, a.k, xr, lane, sum);
    else if (BYTES == 144)
      mmvq1_q4_k_sum(we, a.w_rs, n0, a.n, a.k, xr, lane, sum);
    else if (BYTES == 176)
      mmvq1_q5_k_sum(we, a.w_rs, n0, a.n, a.k, xr, lane, sum);
    else if (BYTES == 36)
      mmvq1_nvfp4_sum(we, a.w_rs, n0, a.n, a.k, xr, lane, sum);
    else
      mmvq1_q6_k_sum(we, a.w_rs, n0, a.n, a.k, xr, lane, sum);
    if (GU && !pass) {
      for (short c = 0; c < MMVQ1_NR; ++c) gv[c] = simd_sum(sum[c]);
      continue;
    }
    for (short c = 0; c < MMVQ1_NR; ++c) {
      const uint n = min(n0 + c, a.n - 1);
      float v = simd_sum(sum[c]);
      if (GU) v = silu_gu(gv[c], v);
      if (a.has_bias) v += at<float>(bias, a.bias_rs, e * a.n + n);
      if (a.weighted) {
        acc[c] += at<float>(wt + r * a.wt_rs, 4, j) * v;
      } else if (!lane && n0 + c < a.n) {
        device uchar* o = out + r * a.out_rs + j * a.out_slot_rs;
        if (a.out_f32)
          ((device float*)o)[n] = v;
        else
          ((device half*)o)[n] = half(v);
      }
    }
    }
  }
  for (short c = 0; a.weighted && !lane && c < MMVQ1_NR && n0 + c < a.n; ++c) {
    device uchar* o = out + r * a.out_rs;
    if (a.out_f32)
      ((device float*)o)[n0 + c] = acc[c];
    else
      ((device half*)o)[n0 + c] = half(acc[c]);
  }
}

// The expert (row, slot) pair p of mmvq_id picked: pair p is row p / slots, slot p % slots.
static inline uint pair_expert(bytes_in ids, constant id_args& a, uint p) {
  return uint(at<int>(ids + p / a.slots * a.ids_rs, 4, p % a.slots));
}

// SHARE's walk for grid row p0: nothing where an earlier pair picked pair p0's expert, else run(p) for every pair
// p >= p0 that picked it, in order. The lanes test 32 pairs at a time and the outcome is the simdgroup's, so run's
// simd_sums see every lane.
template <class F>
static void shared_pairs(bytes_in ids, constant id_args& a, uint p0, ushort lane, F run) {
  const uint e = pair_expert(ids, a, p0), pairs = a.rows * a.slots;
  uint earlier = 0;
  for (uint q = lane; q < p0; q += 32) earlier |= pair_expert(ids, a, q) == e;
  if (simd_max(earlier)) return;  // that pair's grid row runs this one
  for (uint base = p0; base < pairs; base += 32) {
    const uint q = base + lane, hit = q < pairs && pair_expert(ids, a, q) == e;
    for (ushort i = 0; i < 32; ++i)
      if (simd_shuffle(hit, i)) run(base + i);
  }
}

// SHARE (LARCH_METAL_ROW_SHARE, unweighted calls only): grid row p is pair p. The first pair to pick an expert runs
// every pair that picked it, one after another (shared_pairs), so the expert's columns are read from memory once and
// then from cache; the later pairs' grid rows do nothing. Each pair runs mmvq_id1_pairs as it does alone, so its bits
// are the per-pair kernel's whatever pairs share its expert.
template <int BYTES, bool GU = false, bool SHARE = false>
kernel void mmvq_id1(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in ids [[buffer(2)]],
                     bytes_in bias [[buffer(3)]], bytes_in wt [[buffer(4)]], device uchar* out [[buffer(5)]],
                     constant id_args& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg.x * MMVQ1_SG + sg) * MMVQ1_NR;
  if (n0 >= a.n) return;  // the whole simdgroup
  if (!SHARE) {
    const uint r = a.weighted ? tg.y : tg.y / a.slots, first = a.weighted ? 0 : tg.y % a.slots;
    mmvq_id1_pairs<BYTES, GU>(w, x, ids, bias, wt, out, a, n0, r, first, a.weighted ? a.slots : first + 1, lane);
    return;
  }
  shared_pairs(ids, a, tg.y, lane, [&](uint p) {
    mmvq_id1_pairs<BYTES, GU>(w, x, ids, bias, wt, out, a, n0, p / a.slots, p % a.slots, p % a.slots + 1, lane);
  });
}

// Prototype for metal_perf repack-id only (no backend path yet): mmvq_id per (row, slot) pair on Q3_K experts that
// perf.mm's repack_q3_k rearranged losslessly, on MLX's affine_gather_qmv_fast plan (qmv_fast_impl, mlx
// quantized.h: 2 simdgroups, 4 rows of the expert each, 16 consecutive weights a lane, 512 of k a step).
// A repacked row of nb blocks holds, at 16-byte-aligned stride a.w_rs: the 2-bit low parts of weights 4 m .. 4 m + 3
// in byte m (nb x 64 bytes), then their high bits, 8 a byte (nb x 32), then each block's 12 scale bytes and its
// fp16 d as GGUF has them. So a lane's 16 weights are one 4-byte and one 2-byte load, as in MLX's 3-bit packing,
// and piece p's scale is sub-scale p of the block. Weighted, one row over its slots in ascending order.
kernel void vv_mmvq_id_rq3(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in ids [[buffer(2)]],
                           bytes_in bias [[buffer(3)]], bytes_in wt [[buffer(4)]], device uchar* out [[buffer(5)]],
                           constant id_args& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr short RS = 4;
  const uint n0 = (tg.x * 2 + sg) * RS;
  if (n0 >= a.n) return;  // the whole simdgroup
  const uint r = a.weighted ? tg.y : tg.y / a.slots, first = a.weighted ? 0 : tg.y % a.slots;
  const uint last = a.weighted ? a.slots : first + 1, nb = a.k / 256;
  float acc[RS] = {};
  for (uint j = first; j < last; ++j) {
    const uint e = uint(at<int>(ids + r * a.ids_rs, 4, j));
    bytes_in we = w + expert_at(a, e);
    device const half* xr = (device const half*)(x + r * a.x_rs + j * a.x_slot_rs);
    bytes_in wr[RS];
#pragma clang loop unroll(full)
    for (short c = 0; c < RS; ++c) wr[c] = we + u64(min(n0 + c, a.n - 1)) * a.w_rs;  // a ragged tail recomputes n - 1
    float sum[RS] = {};
    for (uint k0 = 16 * lane; k0 < a.k; k0 += 512) {
      float xv[16];
#pragma clang loop unroll(full)
      for (short i = 0; i < 4; ++i) {  // packed: larch.h promises x 2-byte alignment only
        const float4 u = float4(half4(((device const packed_half4*)(xr + k0))[i]));
#pragma clang loop unroll(full)
        for (short l = 0; l < 4; ++l) xv[4 * i + l] = u[l];
      }
      const uint blk = k0 / 256, p = k0 % 256 / 16;
#pragma clang loop unroll(full)
      for (short c = 0; c < RS; ++c) {
        const uint lo = *(device const uint*)(wr[c] + blk * 64 + 4 * p);
        const uint hi = *(device const ushort*)(wr[c] + nb * 64 + blk * 32 + 2 * p);
        bytes_in sc = wr[c] + nb * 96 + blk * 12;
        const int s = int((p < 8 ? sc[p] & 0xF : sc[p - 8] >> 4) | (sc[8 + p % 4] >> (2 * (p / 4)) & 3) << 4) - 32;
        float t = 0;
#pragma clang loop unroll(full)
        for (short l = 0; l < 16; ++l) t += xv[l] * float(int((lo >> (2 * l)) & 3) - ((hi >> l) & 1 ? 0 : 4));
        sum[c] += h16(wr[c] + nb * 108 + blk * 2) * float(s) * t;
      }
    }
#pragma clang loop unroll(full)
    for (short c = 0; c < RS; ++c) {
      const uint n = min(n0 + c, a.n - 1);
      float v = simd_sum(sum[c]);
      if (a.has_bias) v += at<float>(bias, a.bias_rs, e * a.n + n);
      if (a.weighted) {
        acc[c] += at<float>(wt + r * a.wt_rs, 4, j) * v;
      } else if (!lane && n0 + c < a.n) {
        device uchar* o = out + r * a.out_rs + j * a.out_slot_rs;
        if (a.out_f32)
          ((device float*)o)[n] = v;
        else
          ((device half*)o)[n] = half(v);
      }
    }
  }
  for (short c = 0; a.weighted && !lane && c < RS && n0 + c < a.n; ++c) {
    device uchar* o = out + r * a.out_rs;
    if (a.out_f32)
      ((device float*)o)[n0 + c] = acc[c];
    else
      ((device half*)o)[n0 + c] = half(acc[c]);
  }
}

// Prototype for metal_perf affine-q3 only (no backend path): dense mmvq on Q3_K rewritten exactly into an MLX-style
// affine 3-bit layout, on MLX's qmv_fast plan (quantized.h qmv_fast_impl and qdot<3>: 2 simdgroups of 4 columns, 16
// weights a lane, 512 of k a step, x pre-divided by powers of 2 so each code is masked, never shifted). A row
// (a.b_rs apart) holds the codes q + 4 (0..7) of its k weights, 8 in 3 bytes as MLX packs them (k 3 / 8 bytes),
// then one int8 scale sc - 32 a 16 weights (k / 16), then each Q3_K block's fp16 d (k / 256 x 2). Weight = s
// (code - 4) with s = d sc, the same f32 value Q3_K decodes, so a lane's 16 weights are one group:
// sum = s (codes . x - 4 sum x). Grid (rows, ceil(n / 8)), out f32.
kernel void vv_mmvq_aq3(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], device uchar* out [[buffer(2)]],
                        constant mm_args& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr short RS = 4;
  const uint n0 = (tg.y * 2 + sg) * RS;
  if (n0 >= a.n) return;  // the whole simdgroup
  const uint code_bytes = a.k * 3 / 8, groups = a.k / 16;
  device const half* xr = (device const half*)(x + tg.x * a.a_rs) + lane * 16;
  bytes_in wr[RS];
  for (short i = 0; i < RS; ++i) wr[i] = w + u64(min(n0 + i, a.n - 1)) * a.b_rs;
  float res[RS] = {};
  for (uint k0 = 0; k0 < a.k; k0 += 512, xr += 512) {
    float xt[16], sum = 0.0f;
#pragma unroll
    for (short i = 0; i < 16; i += 8) {
      const float v[8] = {float(xr[i]),     float(xr[i + 1]), float(xr[i + 2]), float(xr[i + 3]),
                          float(xr[i + 4]), float(xr[i + 5]), float(xr[i + 6]), float(xr[i + 7])};
      sum += v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
      xt[i] = v[0];
      xt[i + 1] = v[1] / 8.0f;
      xt[i + 2] = v[2] / 64.0f;
      xt[i + 3] = v[3] / 2.0f;
      xt[i + 4] = v[4] / 16.0f;
      xt[i + 5] = v[5] / 128.0f;
      xt[i + 6] = v[6] / 4.0f;
      xt[i + 7] = v[7] / 32.0f;
    }
    const uint g = k0 / 16 + lane;
#pragma unroll
    for (short r = 0; r < RS; ++r) {
      bytes_in c = wr[r] + g * 6;
      float acc = 0.0f;
#pragma unroll
      for (short i = 0; i < 2; ++i) {
        bytes_in b = c + 3 * i;
        thread const float* t = xt + 8 * i;
        acc += (b[0] & 0x07) * t[0];
        acc += (b[0] & 0x38) * t[1];
        acc += (b[0] & 0xc0) * t[2];
        acc += (b[1] & 0x01) * (t[2] * 256.0f);
        acc += (b[1] & 0x0e) * t[3];
        acc += (b[1] & 0x70) * t[4];
        acc += (b[1] & 0x80) * t[5];
        acc += (b[2] & 0x03) * (t[5] * 256.0f);
        acc += (b[2] & 0x1c) * t[6];
        acc += (b[2] & 0xe0) * t[7];
      }
      const float s = float(*(device const half*)(wr[r] + code_bytes + groups + g / 16 * 2)) *
                      float(*(device const char*)(wr[r] + code_bytes + g));
      res[r] += s * (acc - 4.0f * sum);
    }
  }
  for (short r = 0; r < RS; ++r) {
    const float v = simd_sum(res[r]);
    if (!lane && n0 + r < a.n) ((device float*)(out + tg.x * a.c_rs))[n0 + r] = v;
  }
}

// mmvq_id1 for experts under 4 blocks wide (k < 1024: MoE down projections of 512 and 768),
// where mmvq1's lane groups, which each walk every 4th block (every 2nd for Q6_K), leave groups idle (half of
// them at k = 512). Here a simdgroup owns MMVQ1N_C columns and lane group g takes the (column, block) units
// g, g + groups, ... of its columns' MMVQ1N_C x k / 256, so every group gets k / 256 units at any k. A unit runs
// mmvq1's sum on one block of one column, with the lane's place in its group as mmvq1 gives it. As in MLX's
// gather_qmv, all 32 lanes work at any expert width. mmvq_id1n_pairs is the work of one grid row, as
// mmvq_id1_pairs.
template <int BYTES, bool GU>
static void mmvq_id1n_pairs(bytes_in w, bytes_in x, bytes_in ids, bytes_in bias, bytes_in wt, device uchar* out,
                            constant id_args& a, uint n0, uint r, uint first, uint last, ushort lane) {
  constexpr short C = MMVQ1N_C;
  // Lane groups and a lane's place in its group, as each format's sum reads them (its block stride, then the
  // lane with that stride's bits cleared, so the sum starts at block 0).
  constexpr short G = BYTES == 210 ? 2 : 4;
  const short g = BYTES == 110 || BYTES == 144 ? lane / 8 : lane % G;
  const ushort vl = BYTES == 110 || BYTES == 144 ? lane % 8 : lane & ~ushort(G - 1);
  const uint nb = a.k / 256;
  float acc[C] = {};
  for (uint j = first; j < last; ++j) {
    const uint e = uint(at<int>(ids + r * a.ids_rs, 4, j));
    float gv[C] = {};  // GU: the gate's sums, before pass 1's up
    for (short pass = 0; pass < (GU ? 2 : 1); ++pass) {
    bytes_in we = (GU && pass ? wt : w) + expert_at(a, e), xr = x + r * a.x_rs + j * a.x_slot_rs;
    float sum[C] = {};
    for (uint u = g; u < C * nb; u += G) {
      const uint c = u / nb, ib = u % nb, col = min(n0 + c, a.n - 1);  // a ragged tail recomputes column n - 1
      bytes_in wb = we + ib * BYTES, xb = xr + ib * 512;
      float s[1] = {};
      if (BYTES == 110)
        mmvq1_q3_k_sum<1>(wb, a.w_rs, col, a.n, 256, xb, vl, s);
      else if (BYTES == 144)
        mmvq1_q4_k_sum<1>(wb, a.w_rs, col, a.n, 256, xb, vl, s);
      else if (BYTES == 176)
        mmvq1_q5_k_sum<1>(wb, a.w_rs, col, a.n, 256, xb, vl, s);
      else
        mmvq1_q6_k_sum<1>(wb, a.w_rs, col, a.n, 256, xb, vl, s);
#pragma clang loop unroll(full)
      for (short cc = 0; cc < C; ++cc) sum[cc] += cc == short(c) ? s[0] : 0.0f;
    }
    if (GU && !pass) {
      for (short c = 0; c < C; ++c) gv[c] = simd_sum(sum[c]);
      continue;
    }
    for (short c = 0; c < C; ++c) {
      const uint n = min(n0 + c, a.n - 1);
      float v = simd_sum(sum[c]);
      if (GU) v = silu_gu(gv[c], v);
      if (a.has_bias) v += at<float>(bias, a.bias_rs, e * a.n + n);
      if (a.weighted) {
        acc[c] += at<float>(wt + r * a.wt_rs, 4, j) * v;
      } else if (!lane && n0 + c < a.n) {
        device uchar* o = out + r * a.out_rs + j * a.out_slot_rs;
        if (a.out_f32)
          ((device float*)o)[n] = v;
        else
          ((device half*)o)[n] = half(v);
      }
    }
    }
  }
  for (short c = 0; a.weighted && !lane && c < C && n0 + c < a.n; ++c) {
    device uchar* o = out + r * a.out_rs;
    if (a.out_f32)
      ((device float*)o)[n0 + c] = acc[c];
    else
      ((device half*)o)[n0 + c] = half(acc[c]);
  }
}

// mmvq_id1's SHARE on mmvq_id1n's columns.
template <int BYTES, bool GU = false, bool SHARE = false>
kernel void mmvq_id1n(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], bytes_in ids [[buffer(2)]],
                      bytes_in bias [[buffer(3)]], bytes_in wt [[buffer(4)]], device uchar* out [[buffer(5)]],
                      constant id_args& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg.x * MMVQ1_SG + sg) * MMVQ1N_C;
  if (n0 >= a.n) return;  // the whole simdgroup
  if (!SHARE) {
    const uint r = a.weighted ? tg.y : tg.y / a.slots, first = a.weighted ? 0 : tg.y % a.slots;
    mmvq_id1n_pairs<BYTES, GU>(w, x, ids, bias, wt, out, a, n0, r, first, a.weighted ? a.slots : first + 1, lane);
    return;
  }
  shared_pairs(ids, a, tg.y, lane, [&](uint p) {
    mmvq_id1n_pairs<BYTES, GU>(w, x, ids, bias, wt, out, a, n0, p / a.slots, p % a.slots, p % a.slots + 1, lane);
  });
}

// The (row, slot) pairs of mmvq_id by expert, for the grouped kernel: g[e] is expert e's first entry in order
// (g + experts + 1), g[experts] the pair count. One threadgroup; the order within an expert does not matter, as
// each pair's sum is its own.
kernel void vv_moe_group(bytes_in ids [[buffer(0)]], device uint* g [[buffer(1)]], constant id_args& a [[buffer(2)]],
                         uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup atomic_uint cnt[MOE_ROUTE_MAX];
  const uint pairs = a.rows * a.slots;
  for (uint e = t; e < a.experts; e += nt) atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < pairs; p += nt)
    atomic_fetch_add_explicit(&cnt[uint(at<int>(ids + p / a.slots * a.ids_rs, 4, p % a.slots))], 1u,
                              memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    uint sum = 0;
    for (uint e = 0; e < a.experts; ++e) {
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      g[e] = sum;
      atomic_store_explicit(&cnt[e], sum, memory_order_relaxed);
      sum += c;
    }
    g[a.experts] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  device uint* order = g + a.experts + 1;
  for (uint p = t; p < pairs; p += nt) {
    const uint e = uint(at<int>(ids + p / a.slots * a.ids_rs, 4, p % a.slots));
    order[atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed)] = p;
  }
}

// mmvq_id_mixed's ids as mmvq_id's kernels take them: pair (r, j)'s expert e = ids[r, j] has table entry t, hot
// slot t (t >= 0) or cold slot -1 - t, which expert_at places at id split - 1 - t. Thread (j, r), into i32 [rows,
// slots] out.
kernel void vv_moe_remap(bytes_in ids [[buffer(0)]], bytes_in table [[buffer(1)]], device int* out [[buffer(2)]],
                         constant remap_args& a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
  const int t = at<int>(table, a.table_rs, uint(at<int>(ids + p.y * a.ids_rs, 4, p.x)));
  out[p.y * a.slots + p.x] = t >= 0 ? t : int(a.split) - 1 - t;
}

// mmvq_id grouped by expert: one simdgroup per column n of expert tg.y, over the pairs vv_moe_group listed for
// it. Each pair's sum runs in mmvq_id's order, so the results match its bits. Weighted, out is f32 [pairs, n]
// scratch that vv_moe_reduce sums.
template <int QK, int BYTES, deq_fn F>
kernel void mmvq_id_grouped(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], device const uint* g [[buffer(2)]],
                            bytes_in bias [[buffer(3)]], device uchar* out [[buffer(4)]],
                            constant id_args& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * sgs + sg, e = tg.y;
  if (n >= a.n) return;  // the whole simdgroup
  const uint p0 = g[e], p1 = g[e + 1], blocks = a.k / 32, row = e * a.n + n;
  if (p0 == p1) return;
  device const uint* order = g + a.experts + 1;
  bytes_in wr = w + expert_at(a, e) + u64(n) * a.w_rs;
  float y[MOE_GROUP_T][32];
  for (uint t = 0; t < MOE_GROUP_T; ++t)
    if (lane + 32 * t < blocks) deq32<QK, BYTES, F>(wr, lane + 32 * t, y[t]);
  for (uint i = p0; i < p1; ++i) {
    const uint q = order[i], r = q / a.slots, j = q % a.slots;
    device const half* xr = (device const half*)(x + r * a.x_rs + j * a.x_slot_rs);
    float acc = 0;
    for (uint t = 0; t < MOE_GROUP_T; ++t) {
      const uint c = lane + 32 * t;
      if (c >= blocks) break;
      float s = 0;
      for (int l = 0; l < 32; ++l) s += y[t][l] * float(xr[c * 32 + l]);
      acc += s;
    }
    float v = simd_sum(acc);
    if (a.has_bias) v += at<float>(bias, a.bias_rs, row);
    if (lane) continue;
    if (a.weighted) {
      ((device float*)out)[u64(q) * a.n + n] = v;
    } else {
      device uchar* o = out + r * a.out_rs + j * a.out_slot_rs;
      if (a.out_f32)
        ((device float*)o)[n] = v;
      else
        ((device half*)o)[n] = half(v);
    }
  }
}

// The grouped kernel's weighted rows: out (r, n) sums f32 [pairs, n] by wt over the slots in ascending order, as
// mmvq_id does.
kernel void vv_moe_reduce(bytes_in yp [[buffer(0)]], bytes_in wt [[buffer(1)]], device uchar* out [[buffer(2)]],
                          constant id_args& a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
  const uint n = p.x, r = p.y;
  float sum = 0;
  for (uint j = 0; j < a.slots; ++j)
    sum += at<float>(wt + r * a.wt_rs, 4, j) * ((device const float*)yp)[u64(r * a.slots + j) * a.n + n];
  device uchar* o = out + r * a.out_rs;
  if (a.out_f32)
    ((device float*)o)[n] = sum;
  else
    ((device half*)o)[n] = half(sum);
}

// moe_route: one simdgroup per row. Lane l holds experts l, l + 32, ...; each of the k picks takes the
// largest logit not yet taken, the lower id on a tie, as the CPU reference's partial sort does.
kernel void vv_moe_route(bytes_in lg [[buffer(0)]], device uchar* ids [[buffer(1)]], device uchar* wts [[buffer(2)]],
                         constant route_args& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  device const float* l = (device const float*)(lg + r * a.lg_rs);
  device int* out_ids = (device int*)(ids + r * a.ids_rs);
  device float* out_w = (device float*)(wts + r * a.w_rs);
  const uint per = (a.experts + 31) / 32;
  float v[MOE_ROUTE_MAX / 32];
  float mx = -INFINITY;
  for (uint i = 0; i < per; ++i) {
    const uint e = lane + 32 * i;
    v[i] = e < a.experts ? l[e] : -INFINITY;
    mx = max(mx, v[i]);
  }
  mx = simd_max(mx);
  float z = 0;
  for (uint i = 0; i < per; ++i) z += lane + 32 * i < a.experts ? exp(v[i] - mx) : 0.0f;
  z = simd_sum(z);
  uint taken = 0;  // bit i: expert lane + 32 i is picked
  float top = 0;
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
    const float p = exp(m - mx) / z;
    top += p;
    if (!lane) {
      out_ids[j] = int(pick);
      out_w[j] = p;
    }
  }
  // Over the sum first, then the scale: scale / top overflows for a large finite scale (FLT_MAX, top 0.5).
  const float sum = max(top, 6.103515625e-05f), scale = a.scale == 0.0f ? 1.0f : a.scale;  // 2^-14, as llama.cpp
  if (!lane)
    for (uint j = 0; j < a.k; ++j) out_w[j] = out_w[j] / sum * scale;
}

typedef decltype(embed_q<32, 34, deq_q8_0>) embed_q_t;
typedef decltype(dequant<32, 34, deq_q8_0>) dequant_t;
typedef decltype(mmvq<32, 34, deq_q8_0>) mmvq_t;
typedef decltype(mmvq_mm<32, 34, deq_q8_0, 1>) mmvq_mm_t;
typedef decltype(mmvq_ext<32, 34, deq_q8_0, 4>) mmvq_ext_t;
typedef decltype(mmvq_id<32, 34, deq_q8_0>) mmvq_id_t;
typedef decltype(mmvq_id_grouped<32, 34, deq_q8_0>) mmvq_id_grouped_t;
#define QUANT(name, qk, bytes)                                                                        \
  template [[host_name("vv_embed_" #name)]] kernel embed_q_t embed_q<qk, bytes, deq_##name>;          \
  template [[host_name("vv_dequant_" #name)]] kernel dequant_t dequant<qk, bytes, deq_##name>;        \
  template [[host_name("vv_mmvq_" #name)]] kernel mmvq_t mmvq<qk, bytes, deq_##name>;                 \
  template [[host_name("vv_mmvq_mm8_" #name)]] kernel mmvq_mm_t mmvq_mm<qk, bytes, deq_##name, 1>;    \
  template [[host_name("vv_mmvq_mm16_" #name)]] kernel mmvq_mm_t mmvq_mm<qk, bytes, deq_##name, 2>;    \
  template [[host_name("vv_mmvq_ext4_" #name)]] kernel mmvq_ext_t mmvq_ext<qk, bytes, deq_##name, 4>;  \
  template [[host_name("vv_mmvq_ext8_" #name)]] kernel mmvq_ext_t mmvq_ext<qk, bytes, deq_##name, 8>;  \
  template [[host_name("vv_mmvq_id_" #name)]] kernel mmvq_id_t mmvq_id<qk, bytes, deq_##name>;          \
  template [[host_name("vv_mmvq_id_grouped_" #name)]] kernel mmvq_id_grouped_t mmvq_id_grouped<qk, bytes, deq_##name>;
QUANT(q3_k, 256, 110)
QUANT(q4_k, 256, 144)
QUANT(q5_k, 256, 176)
QUANT(q6_k, 256, 210)
QUANT(q8_0, 32, 34)
QUANT(q4_0, 32, 18)
QUANT(q5_0, 32, 22)
QUANT(nvfp4, 64, 36)
typedef decltype(mmvq_mma<144, deq16_q4_k, 1>) mmvq_mma_t;
template [[host_name("vv_mmvq_id1_q3_k")]] kernel decltype(mmvq_id1<110>) mmvq_id1<110>;
template [[host_name("vv_mmvq_id1_q4_k")]] kernel decltype(mmvq_id1<144>) mmvq_id1<144>;
template [[host_name("vv_mmvq_id1_q6_k")]] kernel decltype(mmvq_id1<210>) mmvq_id1<210>;
template [[host_name("vv_mmvq_id1_q5_k")]] kernel decltype(mmvq_id1<176>) mmvq_id1<176>;
template [[host_name("vv_mmvq_id1_nvfp4")]] kernel decltype(mmvq_id1<36>) mmvq_id1<36>;
template [[host_name("vv_mmvq_id1n_q3_k")]] kernel decltype(mmvq_id1n<110>) mmvq_id1n<110>;
template [[host_name("vv_mmvq_id1n_q4_k")]] kernel decltype(mmvq_id1n<144>) mmvq_id1n<144>;
template [[host_name("vv_mmvq_id1n_q5_k")]] kernel decltype(mmvq_id1n<176>) mmvq_id1n<176>;
template [[host_name("vv_mmvq_id1n_q6_k")]] kernel decltype(mmvq_id1n<210>) mmvq_id1n<210>;
template [[host_name("vv_mmvq_id1s_q3_k")]] kernel decltype(mmvq_id1<110>) mmvq_id1<110, false, true>;
template [[host_name("vv_mmvq_id1s_q4_k")]] kernel decltype(mmvq_id1<144>) mmvq_id1<144, false, true>;
template [[host_name("vv_mmvq_id1s_q5_k")]] kernel decltype(mmvq_id1<176>) mmvq_id1<176, false, true>;
template [[host_name("vv_mmvq_id1s_q6_k")]] kernel decltype(mmvq_id1<210>) mmvq_id1<210, false, true>;
template [[host_name("vv_mmvq_id1ns_q3_k")]] kernel decltype(mmvq_id1n<110>) mmvq_id1n<110, false, true>;
template [[host_name("vv_mmvq_id1ns_q4_k")]] kernel decltype(mmvq_id1n<144>) mmvq_id1n<144, false, true>;
template [[host_name("vv_mmvq_id1ns_q5_k")]] kernel decltype(mmvq_id1n<176>) mmvq_id1n<176, false, true>;
template [[host_name("vv_mmvq_id1ns_q6_k")]] kernel decltype(mmvq_id1n<210>) mmvq_id1n<210, false, true>;
template [[host_name("vv_mmvq1r_q3_k")]] kernel decltype(mmvq1_rows<110>) mmvq1_rows<110>;
template [[host_name("vv_mmvq1r_q4_k")]] kernel decltype(mmvq1_rows<144>) mmvq1_rows<144>;
template [[host_name("vv_mmvq1r_q5_k")]] kernel decltype(mmvq1_rows<176>) mmvq1_rows<176>;
template [[host_name("vv_mmvq1r_q6_k")]] kernel decltype(mmvq1_rows<210>) mmvq1_rows<210>;
template [[host_name("vv_moe_gu_q3_k")]] kernel decltype(mmvq_id1<110>) mmvq_id1<110, true>;
template [[host_name("vv_moe_gu_n_q3_k")]] kernel decltype(mmvq_id1n<110>) mmvq_id1n<110, true>;
template [[host_name("vv_moe_gu_q4_k")]] kernel decltype(mmvq_id1<144>) mmvq_id1<144, true>;
template [[host_name("vv_moe_gu_n_q4_k")]] kernel decltype(mmvq_id1n<144>) mmvq_id1n<144, true>;
template [[host_name("vv_moe_gu_q5_k")]] kernel decltype(mmvq_id1<176>) mmvq_id1<176, true>;
template [[host_name("vv_moe_gu_n_q5_k")]] kernel decltype(mmvq_id1n<176>) mmvq_id1n<176, true>;
template [[host_name("vv_moe_gu_q6_k")]] kernel decltype(mmvq_id1<210>) mmvq_id1<210, true>;
template [[host_name("vv_moe_gu_n_q6_k")]] kernel decltype(mmvq_id1n<210>) mmvq_id1n<210, true>;
template [[host_name("vv_mmvq_mma8_q3_k")]] kernel mmvq_mma_t mmvq_mma<110, deq16p_q3_k, 1>;
template [[host_name("vv_mmvq_mma16_q3_k")]] kernel mmvq_mma_t mmvq_mma<110, deq16p_q3_k, 2>;
template [[host_name("vv_mmvq_mma8_q5_k")]] kernel mmvq_mma_t mmvq_mma<176, deq16_q5_k, 1>;
template [[host_name("vv_mmvq_mma16_q5_k")]] kernel mmvq_mma_t mmvq_mma<176, deq16_q5_k, 2>;
template [[host_name("vv_mmvq_mma8_q4_k")]] kernel mmvq_mma_t mmvq_mma<144, deq16_q4_k, 1>;
template [[host_name("vv_mmvq_mma16_q4_k")]] kernel mmvq_mma_t mmvq_mma<144, deq16_q4_k, 2>;
template [[host_name("vv_mmvq_mma8_q6_k")]] kernel mmvq_mma_t mmvq_mma<210, deq16_q6_k, 1>;
template [[host_name("vv_mmvq_mma16_q6_k")]] kernel mmvq_mma_t mmvq_mma<210, deq16_q6_k, 2>;
template [[host_name("vv_mmvq_mma8_q8_0")]] kernel mmvq_mma_t mmvq_mma<272, deq16_q8_0, 1>;
template [[host_name("vv_mmvq_mma16_q8_0")]] kernel mmvq_mma_t mmvq_mma<272, deq16_q8_0, 2>;
template [[host_name("vv_embed_f32")]] kernel decltype(embed_plain<float>) embed_plain<float>;
template [[host_name("vv_embed_f16")]] kernel decltype(embed_plain<half>) embed_plain<half>;

// gemm: a 32 x 32 tile of c per threadgroup of 4 simdgroups, each 16 x 16 as 2 x 2 8x8 f32 accumulators.
// a and b_t tiles of k-width 32 are staged as T in threadgroup memory, zero past the edges (T half: vv_gemm, the
// simdgroup_matrix fallback for tensor-ineligible prefill shapes and force-simd; float: vv_gemm_f32, gemm_ex).
template <typename T>
kernel void gemm(bytes_in a [[buffer(0)]], bytes_in b [[buffer(1)]], bytes_in bias [[buffer(2)]],
                 device uchar* c [[buffer(3)]], constant mm_args& p [[buffer(4)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup T as[32 * 32], bs[32 * 32];
  threadgroup float cs[32 * 32];
  const uint m0 = (p.m_fast ? tg.x : tg.y) * 32, n0 = (p.m_fast ? tg.y : tg.x) * 32;  // backend.mm gemm()
  const uint sm = sg / 2 * 16, sn = sg % 2 * 16;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint k0 = 0; k0 < p.k; k0 += 32) {
    for (uint i = tid; i < 32 * 32; i += 128) {
      const uint r = i / 32, k = k0 + i % 32;
      as[i] = m0 + r < p.m && k < p.k ? ((device const T*)(a + (m0 + r) * p.a_rs))[k] : T(0);
      bs[i] = n0 + r < p.n && k < p.k ? ((device const T*)(b + (n0 + r) * p.b_rs))[k] : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 32; k += 8) {
      simdgroup_matrix<T, 8, 8> ma[2], mb[2];
      for (uint i = 0; i < 2; ++i) {
        simdgroup_load(ma[i], as + (sm + 8 * i) * 32 + k, 32);
        simdgroup_load(mb[i], bs + (sn + 8 * i) * 32 + k, 32, ulong2(0, 0), true);  // b_t^T
      }
      for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], cs + (sm + 8 * i) * 32 + sn + 8 * j, 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 32 * 32; i += 128) {
    const uint m = m0 + i / 32, n = n0 + i % 32;
    if (m >= p.m || n >= p.n) continue;
    device uchar* row = c + m * p.c_rs;
    float v = p.alpha * cs[i];
    if (p.beta != 0.0f) v += p.beta * (p.c_f32 ? ((device float*)row)[n] : float(((device half*)row)[n]));
    store_c(c, p, bias, m, n, v);
  }
}

/// gemm at up to GEMV_M rows (a decode's MoE router, gated-delta ssm_alpha/beta): one threadgroup per column n of
/// c, its GEMV_SG x 32 threads striding k 4 elements at a time, every row of a at once, then vv_gemm's epilogue.
/// One simdgroup a column left 32-column matrices on 8 threadgroups (vv_gemv was 13 % of a hybrid MoE's decode
/// kernel time, M5, 1 Nov). The tiled kernels stage 32-row tiles of a, all but one row zero at
/// a decode: qwen3moe's router [1, 2048] x [128, 2048]^T took 102 us there (M5), ~4 us of weight reads.
/// T is a and b's element type, M the most rows, SG the simdgroups a column: half, GEMV_M, GEMV_SG (vv_gemv); float,
/// GEMV_F32_M and GEMV_SG, or 1 at k <= 128 (vv_gemv_f32, vv_gemv_f32_narrow: gemm_ex's router and controllers).
/// gemv's column n, by a threadgroup of SG simdgroups; part holds M x SG floats of its threadgroup's (vv_proj runs it
/// too, so a column's bits are vv_gemv's wherever it runs).
template <typename T, uint M, uint SG>
static void gemv_column(bytes_in a, bytes_in b, bytes_in bias, device uchar* c, constant mm_args& p, uint n, uint tid,
                        uint sg, uint lane, threadgroup float* part) {
  typedef packed_vec<T, 4> P4;
  device const T* br = (device const T*)(b + n * p.b_rs);
  float acc[M] = {};
  // 4 elements a step, packed: larch.h promises only element alignment. The tail past k / 4 * 4 one at a time.
  for (uint i = tid; i < p.k / 4; i += 32 * SG) {
    const float4 w = float4(vec<T, 4>(((device const P4*)br)[i]));
    for (uint r = 0; r < M && r < p.m; ++r)  // bounded by M too: a compile-time bound keeps acc in registers
      acc[r] += dot(w, float4(vec<T, 4>(((device const P4*)(a + r * p.a_rs))[i])));
  }
  for (uint i = p.k / 4 * 4 + tid; i < p.k; i += 32 * SG) {
    const float w = float(br[i]);
    for (uint r = 0; r < M && r < p.m; ++r) acc[r] += w * float(((device const T*)(a + r * p.a_rs))[i]);
  }
  for (uint r = 0; r < M && r < p.m; ++r) {
    const float s = simd_sum(acc[r]);
    if (!lane) part[r * SG + sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = tid; r < p.m; r += 32 * SG) {
    float s = 0;
    for (uint g = 0; g < SG; ++g) s += part[r * SG + g];
    device uchar* row = c + r * p.c_rs;
    float v = p.alpha * s;
    if (p.beta != 0.0f) v += p.beta * (p.c_f32 ? ((device float*)row)[n] : float(((device half*)row)[n]));
    store_c(c, p, bias, r, n, v);
  }
}
template <typename T, uint M, uint SG>
kernel void gemv(bytes_in a [[buffer(0)]], bytes_in b [[buffer(1)]], bytes_in bias [[buffer(2)]],
                 device uchar* c [[buffer(3)]], constant mm_args& p [[buffer(4)]],
                 uint n [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[M * SG];
  gemv_column<T, M, SG>(a, b, bias, c, p, n, tid, sg, lane, part);
}
template [[host_name("vv_gemm")]] kernel decltype(gemm<half>) gemm<half>;
template [[host_name("vv_gemm_f32")]] kernel decltype(gemm<float>) gemm<float>;
typedef decltype(gemv<half, GEMV_M, GEMV_SG>) gemv_t;
template [[host_name("vv_gemv")]] kernel gemv_t gemv<half, GEMV_M, GEMV_SG>;
template [[host_name("vv_gemv16")]] kernel gemv_t gemv<half, GEMV_WIDE_M, GEMV_SG>;
template [[host_name("vv_gemv_f32")]] kernel gemv_t gemv<float, GEMV_F32_M, GEMV_SG>;
template [[host_name("vv_gemv_f32_narrow")]] kernel gemv_t gemv<float, GEMV_F32_M, 1>;

// This lane's part of mmvq1's sums for the K-quant of BYTES bytes a block (110, 144, 176 or 210), as vv_mmvq1_* takes
// them.
static void mmvq1_k_sum(uint bytes, bytes_in w, u64 rs, uint n0, uint n, uint k, bytes_in x, ushort lane,
                        thread float* sum) {
  if (bytes == 110)
    mmvq1_q3_k_sum(w, rs, n0, n, k, x, lane, sum);
  else if (bytes == 144)
    mmvq1_q4_k_sum(w, rs, n0, n, k, x, lane, sum);
  else if (bytes == 176)
    mmvq1_q5_k_sum(w, rs, n0, n, k, x, lane, sum);
  else
    mmvq1_q6_k_sum(w, rs, n0, n, k, x, lane, sum);
}

/// fused_moe_in's and fused_gdn_in's projections of x in one dispatch (args.h proj_args; vv_proj_mx below where gemm
/// runs vv_gemv_mx): each segment's threadgroups run vv_gemv's column code (kind 0) or vv_mmvq1_*'s (a K-quant, 1
/// row), and a gu segment both of a gate and its up, then vv_silu_mul's expression (silu_gu), so every output holds
/// the bytes of the op it stands for. Weights bind at 1 to PROJ_SEGS, the gu segment's up after them, the outputs
/// after that. M: the most rows, as the vv_gemv it stands for (vv_proj GEMV_M, vv_proj16 GEMV_WIDE_M).
template <uint M>
kernel void proj_rows(bytes_in x [[buffer(0)]], bytes_in w0 [[buffer(1)]], bytes_in w1 [[buffer(2)]],
                      bytes_in w2 [[buffer(3)]], bytes_in w3 [[buffer(4)]], bytes_in up [[buffer(5)]],
                      device uchar* o0 [[buffer(6)]], device uchar* o1 [[buffer(7)]], device uchar* o2 [[buffer(8)]],
                      device uchar* o3 [[buffer(9)]], constant proj_args& a [[buffer(10)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[M * GEMV_SG];
  uint s = 0;
  while (s + 1 < a.segs && tg >= a.seg[s + 1].first) ++s;
  constant proj_seg& g = a.seg[s];
  bytes_in w = s == 0 ? w0 : s == 1 ? w1 : s == 2 ? w2 : w3;
  device uchar* o = s == 0 ? o0 : s == 1 ? o1 : s == 2 ? o2 : o3;
  const uint t = tg - g.first;
  if (g.kind == 0) {  // uniform over the threadgroup, so its barrier is too
    gemv_column<half, M, GEMV_SG>(x, w, x, o, g.p, t, tid, sg, lane, part);
    return;
  }
  const uint n0 = (t * GEMV_SG + sg) * MMVQ1_NR;
  if (n0 >= g.p.n) return;  // the whole simdgroup
  float sum[MMVQ1_NR] = {};
  mmvq1_k_sum(g.kind, w, g.p.b_rs, n0, g.p.n, g.p.k, x, ushort(lane), sum);
  if (!g.gu) {
    for (short c = 0; c < MMVQ1_NR; ++c) {
      const float v = simd_sum(sum[c]);
      if (!lane && n0 + c < g.p.n) store_c(o, g.p, x, 0, n0 + c, v);
    }
    return;
  }
  float gv[MMVQ1_NR], uv[MMVQ1_NR] = {};
  for (short c = 0; c < MMVQ1_NR; ++c) gv[c] = simd_sum(sum[c]);
  mmvq1_k_sum(g.kind, up, g.up_rs, n0, g.p.n, g.p.k, x, ushort(lane), uv);
  for (short c = 0; c < MMVQ1_NR; ++c) {
    const float v = simd_sum(uv[c]);
    if (!lane && n0 + c < g.p.n) ((device half*)o)[n0 + c] = half(silu_gu(gv[c], v));
  }
}
template [[host_name("vv_proj")]] kernel decltype(proj_rows<GEMV_M>) proj_rows<GEMV_M>;
template [[host_name("vv_proj16")]] kernel decltype(proj_rows<GEMV_WIDE_M>) proj_rows<GEMV_WIDE_M>;

// Eight consecutive f16 values of a row from run `run` (16 bytes, packed: larch.h promises rows only 2-byte
// alignment), or zeros outside it.
struct mx8 {
  half4 lo, hi;
};
inline mx8 mx_run(bytes_in row, uint run, bool inside) {
  device const packed_half4* q = (device const packed_half4*)row + 2 * run;
  return inside ? mx8{half4(q[0]), half4(q[1])} : mx8{half4(0.0h), half4(0.0h)};
}
inline float mx_at(mx8 v, uint i) { return float(i < 4 ? v.lo[i] : v.hi[i - 4]); }

/// vv_gemv_mx's tile (args.h GEMV_MX_*), Splash's gguf_float::project for an f16 weight b_t and f16 rows a: threadgroup
/// (tile, y) computes columns [8 tile, 8 tile + 8) of c's rows [GEMV_MX_TILE y, + GEMV_MX_TILE). K runs in steps of 64
/// inputs, simdgroup sg taking part sg of the steps for every 8-row fragment; simdgroup f then adds fragment f's parts
/// in order, so a row's result depends neither on the grid nor on the rows beside it. MMA j of the step from input k
/// multiplies inputs k + 8 i + j over its index i: lane (fm, fn) loads b_t's columns fn, fn + 1 at [k + 8 fm, + 8) as
/// B and a's row fm at [k + 8 fn, + 16) as A, and holds c's [row fm][column fn, fn + 1]. The weights load a step
/// ahead; even and odd MMAs sum apart (Splash: half each chain of fp32 sums at no cost). k is a multiple of 8 (the
/// backend's gemv_mx_takes); columns past n read column n - 1 and store nothing. Then vv_gemm's alpha / beta / bias
/// epilogue, as gemv_column has it.
static void gemv_mx_tile(bytes_in a, bytes_in b, bytes_in bias, device uchar* c, constant mm_args& p, uint tile,
                         uint y, uint sg, ushort lane, threadgroup float2* parts) {
  const ushort fm = mma_fm(lane), fn = mma_fn(lane);
  const uint K = p.k, runs = K / 8, column = tile * 8 + fn, row0 = y * GEMV_MX_TILE;
  const uint live = min(uint(GEMV_MX_TILE), p.m - row0);
  const uint steps = (runs + 7) / 8, first = sg * steps / GEMV_MX_SG, last = (sg + 1) * steps / GEMV_MX_SG;
  bytes_in w0 = b + u64(min(column, p.n - 1)) * p.b_rs, w1 = b + u64(min(column + 1, p.n - 1)) * p.b_rs;
  float2 acc[GEMV_MX_FRAGS][2];
#pragma clang loop unroll(full)
  for (uint f = 0; f < GEMV_MX_FRAGS; ++f) acc[f][0] = acc[f][1] = float2(0.0f);
  mx8 next0 = {half4(0.0h), half4(0.0h)}, next1 = next0;
  if (first < last) {
    const uint run = first * 8 + fm;
    next0 = mx_run(w0, run, run < runs);
    next1 = mx_run(w1, run, run < runs);
  }
  for (uint step = first; step < last; ++step) {
    const mx8 b0 = next0, b1 = next1;
    if (step + 1 < last) {
      const uint run = (step + 1) * 8 + fm;
      next0 = mx_run(w0, run, run < runs);
      next1 = mx_run(w1, run, run < runs);
    }
    const uint run = step * 8 + fn;
    // Fragments past the live rows are skipped with continue, not ended with break: Splash found a break leave the
    // later fragments' MMAs under an exit the compiler cannot prove uniform (one simdgroup's sums came out wrong under
    // shader validation).
#pragma clang loop unroll(full)
    for (uint f = 0; f < GEMV_MX_FRAGS; ++f) {
      if (f * 8 >= live) continue;
      const uint row = f * 8 + fm;
      bytes_in x = a + u64(row0 + min(row, live - 1)) * p.a_rs;
      const mx8 a0 = mx_run(x, run, row < live && run < runs), a1 = mx_run(x, run + 1, row < live && run + 1 < runs);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; ++j)
        mma_acc<float>(acc[f][j % 2], float2(mx_at(a0, j), mx_at(a1, j)), float2(mx_at(b0, j), mx_at(b1, j)));
    }
  }
#pragma clang loop unroll(full)
  for (uint f = 0; f < GEMV_MX_FRAGS; ++f) parts[(sg * GEMV_MX_FRAGS + f) * 32 + lane] = acc[f][0] + acc[f][1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint f = sg, row = f * 8 + fm;
  if (f >= GEMV_MX_FRAGS || row >= live) return;
  float2 s = float2(0.0f);
  for (uint part = 0; part < GEMV_MX_SG; ++part) s += parts[(part * GEMV_MX_FRAGS + f) * 32 + lane];
  const uint r = row0 + row;
  for (uint e = 0; e < 2; ++e) {
    const uint n = column + e;
    if (n >= p.n) break;
    device uchar* out = c + r * p.c_rs;
    float v = p.alpha * s[e];
    if (p.beta != 0.0f) v += p.beta * (p.c_f32 ? ((device float*)out)[n] : float(((device half*)out)[n]));
    store_c(c, p, bias, r, n, v);
  }
}

/// gemm on Splash's float tile (args.h GEMV_MX_*). Grid (ceil(n / 8), ceil(m / GEMV_MX_TILE)), 32 GEMV_MX_SG threads.
kernel void vv_gemv_mx(bytes_in a [[buffer(0)]], bytes_in b [[buffer(1)]], bytes_in bias [[buffer(2)]],
                       device uchar* c [[buffer(3)]], constant mm_args& p [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 parts[GEMV_MX_SG * GEMV_MX_FRAGS * 32];
  gemv_mx_tile(a, b, bias, c, p, tg.x, tg.y, sg, lane, parts);
}

/// proj_rows on Splash's float tile, to GEMV_WIDE_M rows (args.h proj_args): kind 0 as vv_gemv_mx, 8 columns a
/// threadgroup; a K-quant at 1 row as vv_mmvq1_*, GEMV_MX_SG simdgroups of MMVQ1_NR columns each (a simdgroup's
/// columns are its own, so the bits are proj_rows'); a gu segment as proj_rows'. Same bindings as proj_rows.
kernel void vv_proj_mx(bytes_in x [[buffer(0)]], bytes_in w0 [[buffer(1)]], bytes_in w1 [[buffer(2)]],
                       bytes_in w2 [[buffer(3)]], bytes_in w3 [[buffer(4)]], bytes_in up [[buffer(5)]],
                       device uchar* o0 [[buffer(6)]], device uchar* o1 [[buffer(7)]], device uchar* o2 [[buffer(8)]],
                       device uchar* o3 [[buffer(9)]], constant proj_args& a [[buffer(10)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 parts[GEMV_MX_SG * GEMV_MX_FRAGS * 32];
  uint s = 0;
  while (s + 1 < a.segs && tg >= a.seg[s + 1].first) ++s;
  constant proj_seg& g = a.seg[s];
  bytes_in w = s == 0 ? w0 : s == 1 ? w1 : s == 2 ? w2 : w3;
  device uchar* o = s == 0 ? o0 : s == 1 ? o1 : s == 2 ? o2 : o3;
  const uint t = tg - g.first;
  if (g.kind == 0) {  // uniform over the threadgroup, so its barrier is too
    gemv_mx_tile(x, w, x, o, g.p, t, 0, sg, lane, parts);
    return;
  }
  const uint n0 = (t * GEMV_MX_SG + sg) * MMVQ1_NR;
  if (n0 >= g.p.n) return;  // the whole simdgroup
  float sum[MMVQ1_NR] = {};
  mmvq1_k_sum(g.kind, w, g.p.b_rs, n0, g.p.n, g.p.k, x, lane, sum);
  if (!g.gu) {
    for (short c = 0; c < MMVQ1_NR; ++c) {
      const float v = simd_sum(sum[c]);
      if (!lane && n0 + c < g.p.n) store_c(o, g.p, x, 0, n0 + c, v);
    }
    return;
  }
  float gv[MMVQ1_NR], uv[MMVQ1_NR] = {};
  for (short c = 0; c < MMVQ1_NR; ++c) gv[c] = simd_sum(sum[c]);
  mmvq1_k_sum(g.kind, up, g.up_rs, n0, g.p.n, g.p.k, x, lane, uv);
  for (short c = 0; c < MMVQ1_NR; ++c) {
    const float v = simd_sum(uv[c]);
    if (!lane && n0 + c < g.p.n) ((device half*)o)[n0 + c] = half(silu_gu(gv[c], v));
  }
}

/// gemm through the Metal 4 tensor API (MPP matmul2d): a TM x TN tile of c per SG simdgroups (args.h's
/// GEMM_TENSOR_* sizes), f32 accumulate,
/// then vv_gemm's alpha / beta / bias epilogue.
template <int TM, int TN, int SG>
kernel void gemm_tensor(device half* a [[buffer(0)]], device half* b [[buffer(1)]], bytes_in bias [[buffer(2)]],
                        device uchar* c [[buffer(3)]], constant mm_args& p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr auto descriptor = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<SG>> op;
  using f16_tensor = tensor<device half, dextents<int, 2>, tensor_inline>;
  auto left = f16_tensor(a, dextents<int, 2>(int(p.k), int(p.m)), array<int, 2>({1, int(p.a_rs / sizeof(half))}));
  auto right = f16_tensor(b, dextents<int, 2>(int(p.k), int(p.n)), array<int, 2>({1, int(p.b_rs / sizeof(half))}));
  const int m0 = int(p.m_fast ? tg.x : tg.y) * TM, n0 = int(p.m_fast ? tg.y : tg.x) * TN;
  auto left_tile = left.slice(0, m0);
  auto right_tile = right.slice(0, n0);
  auto result = op.template get_destination_cooperative_tensor<decltype(left_tile), decltype(right_tile), float>();
  #pragma unroll
  for (uint16_t i = 0; i < result.get_capacity(); ++i)
    if (result.is_valid_element(i)) result[i] = 0.0f;
  op.run(left_tile, right_tile, result);
  #pragma unroll
  for (uint16_t i = 0; i < result.get_capacity(); ++i) {
    if (!result.is_valid_element(i)) continue;
    const auto index = result.get_multidimensional_index(i);
    const int m = m0 + index[1], n = n0 + index[0];
    if (m >= int(p.m) || n >= int(p.n)) continue;
    device uchar* row = c + u64(m) * p.c_rs;
    float v = p.alpha * result[i];
    if (p.beta != 0.0f) v += p.beta * (p.c_f32 ? ((device float*)row)[n] : float(((device half*)row)[n]));
    store_c(c, p, bias, uint(m), uint(n), v);
  }
}
template [[host_name("vv_gemm_tensor")]] kernel decltype(gemm_tensor<GEMM_TENSOR_M, GEMM_TENSOR_N, GEMM_TENSOR_SG>)
    gemm_tensor<GEMM_TENSOR_M, GEMM_TENSOR_N, GEMM_TENSOR_SG>;
template [[host_name("vv_gemm_tensor_deep")]] kernel decltype(gemm_tensor<GEMM_TENSOR_DEEP_M, GEMM_TENSOR_N,
                                                                           GEMM_TENSOR_DEEP_SG>)
    gemm_tensor<GEMM_TENSOR_DEEP_M, GEMM_TENSOR_N, GEMM_TENSOR_DEEP_SG>;

/// gemm with b_t still quantized, for a dequant that backend.mm deferred into the gemm reading its output:
/// c = alpha * a dequant(w)^T + beta * c + bias, as vv_gemm_tensor. A TM x TN tile of c per GEMM_Q_SG
/// simdgroups walks k GEMM_Q_K at a time: each thread decodes one 32-element sub-block of w's tile into
/// threadgroup memory as f16 (the rounding the deferred dequant's output has), then MPP matmul2d multiplies
/// a's tile in place by it, f32 accumulate. So w is read once per row tile of c, not dequant's f16 copy.
template <int QK, int BYTES, deq_fn F, int TM, int TN>
kernel void gemm_q(device half* a [[buffer(0)]], bytes_in w [[buffer(1)]], bytes_in bias [[buffer(2)]],
                   device uchar* c [[buffer(3)]], constant mm_args& p [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  // LW: a w row's halves, 8 past KC where that fits (3-5 % on the M5). Shader validation counts twice the
  // static threadgroup memory against the 32 KB limit, which leaves the full-width tile no room for it.
  constexpr int KC = GEMM_Q_K, LW = KC + (TN * (KC + 8) * 2 * 2 <= 32768 ? 8 : 0), NT = GEMM_Q_SG * 32;
  threadgroup half4 ws4[TN * LW / 4];
  threadgroup half* ws = (threadgroup half*)ws4;
  using dev_t = tensor<device half, dextents<int, 2>, tensor_inline>;
  using tg_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
  constexpr auto descriptor = matmul2d_descriptor(TM, TN, KC, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<GEMM_Q_SG>> op;
  const int m0 = int(p.m_fast ? tg.x : tg.y) * TM, n0 = int(p.m_fast ? tg.y : tg.x) * TN;
  const int a_ld = int(p.a_rs / sizeof(half));
  tg_t wt(ws, dextents<int, 2>(KC, TN), array<int, 2>({1, LW}));
  auto result = op.template get_destination_cooperative_tensor<dev_t, tg_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < result.get_capacity(); ++i)
    if (result.is_valid_element(i)) result[i] = 0.0f;
  for (uint k0 = 0; k0 < p.k; k0 += KC) {
    for (uint i = tid; i < TN * KC / 32; i += NT) {  // w rows past n stage zeros
      const uint r = i / (KC / 32), s = i % (KC / 32);
      float y[32] = {};
      if (n0 + r < p.n) deq32<QK, BYTES, F>(w + u64(n0 + r) * p.b_rs, k0 / 32 + s, y);
      threadgroup half4* o = ws4 + (r * LW + s * 32) / 4;
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = half4(y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dev_t left(a + u64(m0) * u64(a_ld) + k0, dextents<int, 2>(KC, int(p.m) - m0), array<int, 2>({1, a_ld}));
    op.run(left, wt, result);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (uint16_t i = 0; i < result.get_capacity(); ++i) {
    if (!result.is_valid_element(i)) continue;
    const auto index = result.get_multidimensional_index(i);
    const int m = m0 + index[1], n = n0 + index[0];
    if (m >= int(p.m) || n >= int(p.n)) continue;
    device uchar* row = c + u64(m) * p.c_rs;
    float v = p.alpha * result[i];
    if (p.beta != 0.0f) v += p.beta * (p.c_f32 ? ((device float*)row)[n] : float(((device half*)row)[n]));
    store_c(c, p, bias, uint(m), uint(n), v);
  }
}
// mmvq_id_mm PF's register loads for step k0: thread tid's XN x pieces (tid, tid + NT, ...; ~0 xoff or past k:
// zeros) and its Q3_K w half sub-block (row r's, tid % HS of the step's; past n or k: a zeroed q3k16).
template <int XN, int KC, int NT, int BYTES, int HS>
static void pf_load(bytes_in x, bytes_in w, constant id_args& a, threadgroup const u64* xoff, uint e, uint r, uint k0,
                    uint tid, uint blocks, thread half4* xr, thread q3k16& wq) {
#pragma unroll
  for (int j = 0; j < XN; ++j) {
    const uint i = tid + uint(j) * NT, m = i / (KC / 4), c = k0 + i % (KC / 4) * 4;
    const u64 off = xoff[m];
    // k is whole 32-element blocks, so a 4-wide group is all in or all past k. Packed: x is 2-byte aligned.
    xr[j] = off != ~u64(0) && c < a.k ? half4(*(device const packed_half4*)((device const half*)(x + off) + c))
                                      : half4(0);
  }
  const uint hs = k0 / 16 + tid % HS, c = hs / 2;
  if (r < a.n && c < blocks) {
    wq = load16_q3_k(w + expert_at(a, e) + u64(r) * a.w_rs + c / 8 * BYTES, int(c % 8), int(hs % 2));
  } else {
    for (int l = 0; l < 8; ++l) wq.q[l] = wq.hm[l] = 0;
    wq.s0 = wq.s1 = 0;
    wq.d = 0;
  }
}

/// mmvq_id grouped by expert through MPP matmul2d (a prefill on the tensor path): threadgroup (tg.x, e) owns
/// TN columns of expert e and walks the pairs vv_moe_group listed for it, TM at a time. Per MOE_MM_K step the
/// threads decode w's tile and gather the pairs' x rows, so w is read once per pair tile instead of once per pair
/// as in mmvq_id_grouped. The 64 x 32 Q3_K and Q6_K tile: there the x loads overlap the costly decode, and reading
/// x in place (mmvq_id_mm_xs) took a Q3_K 768 x 2048 call at 1,955 rows from 11.6 to 14.4 ms (M5 profile).
/// PF (Q3_K only, vv_mmvq_id_mm64x32p_q3_k, LARCH_METAL_MOE_PREFETCH): each thread loads the next step's x row
/// pieces and its w half sub-block's bytes into registers before the step's run, and stages them after it, so the
/// device reads overlap the multiply. Same math and rounding as PF false.
template <int QK, int BYTES, deq_fn F, int TM, int TN, bool PF>
kernel void mmvq_id_mm(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], device const uint* g [[buffer(2)]],
                       bytes_in bias [[buffer(3)]], device uchar* out [[buffer(4)]], constant id_args& a [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int KC = MOE_MM_K, L = KC + 8, NT = MOE_MM_SG * 32;
  const uint e = tg.y, n0 = tg.x * TN, p0 = g[e], p1 = g[e + 1];
  if (p0 == p1) return;
  device const uint* order = g + a.experts + 1;
  threadgroup half4 ws4[TN * L / 4], xs4[TM * L / 4];
  threadgroup u64 xoff[TM];  // byte offset of each pair's x row; ~0: past the expert's pairs, staged as zeros
  using tg_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
  constexpr auto descriptor = matmul2d_descriptor(TM, TN, KC, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<MOE_MM_SG>> op;
  tg_t wt((threadgroup half*)ws4, dextents<int, 2>(KC, TN), array<int, 2>({1, L}));
  tg_t xt((threadgroup half*)xs4, dextents<int, 2>(KC, TM), array<int, 2>({1, L}));
  for (uint m0 = p0; m0 < p1; m0 += TM) {
    for (uint m = tid; m < uint(TM); m += NT) {
      const uint q = m0 + m < p1 ? order[m0 + m] : 0;
      xoff[m] = m0 + m < p1 ? pair_x_off(a, q) : ~u64(0);
    }
    auto result = op.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i)
      if (result.is_valid_element(i)) result[i] = 0.0f;
    for (uint k0 = 0; !PF && k0 < a.k; k0 += KC) {
      threadgroup_barrier(mem_flags::mem_threadgroup);  // xoff written, or the last step's run done
      stage_expert_w<QK, BYTES, F, TN, L>(w, a, e, n0, k0, tid, ws4);
      // k is whole 32-element blocks, so a 4-wide group is all in or all past k. Packed: x is 2-byte aligned.
      for (uint i = tid; i < uint(TM * KC / 4); i += NT) {
        const uint m = i / (KC / 4), c = k0 + i % (KC / 4) * 4;
        const u64 off = xoff[m];
        xs4[(m * L) / 4 + i % (KC / 4)] =
            off != ~u64(0) && c < a.k ? half4(*(device const packed_half4*)((device const half*)(x + off) + c)) : half4(0);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(xt, wt, result);
    }
    if (PF) {
      // Thread tid's share of a step: x pieces tid, tid + NT, ...; for Q3_K, w half sub-block tid (TN rows of
      // KC / 16 halves is NT of them).
      constexpr int XN = TM * KC / 4 / NT, HS = KC / 16;
      static_assert(!PF || (BYTES == 110 && TM * KC / 4 % NT == 0 && TN * HS == NT), "PF: Q3_K, one half sub-block a thread");
      const uint wr = tid / HS, blocks = a.k / 32;
      half4 xr[XN];
      q3k16 wq;
      threadgroup_barrier(mem_flags::mem_threadgroup);  // xoff written
      pf_load<XN, KC, NT, BYTES, HS>(x, w, a, xoff, e, n0 + wr, 0, tid, blocks, xr, wq);
      for (uint k0 = 0; k0 < a.k; k0 += KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the last step's run done
        const uint hs = k0 / 16 + tid % HS;
        float y[16];
        dec16_q3_k(wq, int(hs / 2 % 8), int(hs % 2), y);
        threadgroup half4* o = ws4 + (wr * L + tid % HS * 16) / 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = half4(y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]);
#pragma unroll
        for (int j = 0; j < XN; ++j) {
          const uint i = tid + uint(j) * NT;
          xs4[(i / (KC / 4) * L) / 4 + i % (KC / 4)] = xr[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + KC < a.k) pf_load<XN, KC, NT, BYTES, HS>(x, w, a, xoff, e, n0 + wr, k0 + KC, tid, blocks, xr, wq);
        op.run(xt, wt, result);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the next tile's xoff
#pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) {
      if (!result.is_valid_element(i)) continue;
      const auto index = result.get_multidimensional_index(i);
      const uint m = m0 + index[1], n = n0 + index[0];
      if (m < p1 && n < a.n) store_pair(out, bias, a, order, m, e, n, result[i]);
    }
  }
}

/// mmvq_id_mm's x: row i of xs is pair order[i]'s x row (vv_moe_group's order), zero-padded to a whole MOE_MM_K,
/// so a pair tile's rows sit at a stride for MPP to read in place. One thread per 4 elements.
kernel void vv_moe_gather(bytes_in x [[buffer(0)]], device const uint* g [[buffer(1)]], device half4* xs [[buffer(2)]],
                          constant id_args& a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
  const uint c = 4 * p.x, q = (g + a.experts + 1)[p.y], kp = (a.k + MOE_MM_K - 1) / MOE_MM_K * MOE_MM_K;
  device const half* xr = (device const half*)(x + pair_x_off(a, q));
  // k is whole 32-element blocks, so a 4-wide group is all in or all past it. Packed: x is 2-byte aligned.
  xs[u64(p.y) * (kp / 4) + p.x] = c < a.k ? half4(*(device const packed_half4*)(xr + c)) : half4(0);
}

/// mmvq_id_mm with x read in place from vv_moe_gather's xs, as gemm_q reads a: only w goes through threadgroup
/// memory. The 32 x 64 tile, which staged a pair tile's x once per 64 columns: 1,955 rows (M5 profile), Q4_K
/// 2048 x 768 weighted 6.01 -> 4.72 ms a call; metal_perf at 512 rows, Q4_K -9.9 %, Q3_K 768 x 2048 -1.8 %.
// ponytail: TM 32 at every row count. TM 64 took the Q4_K call at 1,955 rows a further 9.5 % down but lost 12 to
// 28 % at 512 rows; pick it by pairs an expert (as the tall tile) when down leads a long-prompt profile.
template <int QK, int BYTES, deq_fn F, int TM, int TN>
kernel void mmvq_id_mm_xs(bytes_in w [[buffer(0)]], device half* xs [[buffer(1)]], device const uint* g [[buffer(2)]],
                          bytes_in bias [[buffer(3)]], device uchar* out [[buffer(4)]],
                          constant id_args& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  constexpr int KC = MOE_MM_K, L = KC + 8;
  const uint e = tg.y, n0 = tg.x * TN, p0 = g[e], p1 = g[e + 1], kp = (a.k + KC - 1) / KC * KC;
  if (p0 == p1) return;
  device const uint* order = g + a.experts + 1;
  threadgroup half4 ws4[TN * L / 4];
  using dev_t = tensor<device half, dextents<int, 2>, tensor_inline>;
  using tg_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
  constexpr auto descriptor = matmul2d_descriptor(TM, TN, KC, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<MOE_MM_SG>> op;
  tg_t wt((threadgroup half*)ws4, dextents<int, 2>(KC, TN), array<int, 2>({1, L}));
  for (uint m0 = p0; m0 < p1; m0 += TM) {
    auto result = op.template get_destination_cooperative_tensor<dev_t, tg_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i)
      if (result.is_valid_element(i)) result[i] = 0.0f;
    for (uint k0 = 0; k0 < kp; k0 += KC) {
      threadgroup_barrier(mem_flags::mem_threadgroup);  // the last step's run done with ws
      stage_expert_w<QK, BYTES, F, TN, L>(w, a, e, n0, k0, tid, ws4);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // The expert's pairs from m0 on: MPP reads none past p1, which are the next expert's.
      dev_t xt(xs + u64(m0) * kp + k0, dextents<int, 2>(KC, int(p1 - m0)), array<int, 2>({1, int(kp)}));
      op.run(xt, wt, result);
    }
#pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) {
      if (!result.is_valid_element(i)) continue;
      const auto index = result.get_multidimensional_index(i);
      const uint m = m0 + index[1], n = n0 + index[0];
      if (m < p1 && n < a.n) store_pair(out, bias, a, order, m, e, n, result[i]);
    }
  }
}
typedef decltype(mmvq_id_mm<32, 34, deq_q8_0, 64, 32, false>) mmvq_id_mm_t;
typedef decltype(mmvq_id_mm_xs<32, 34, deq_q8_0, 32, 64>) mmvq_id_mm_xs_t;
typedef decltype(gemm_q<32, 34, deq_q8_0, GEMM_Q_M_SMALL, GEMM_Q_N>) gemm_q_t;
#define GEMM_Q1(prefix, name, qk, bytes, tm, tn) \
  template [[host_name(prefix #name)]] kernel gemm_q_t gemm_q<qk, bytes, deq_##name, tm, tn>;
#define GEMM_Q(name, qk, bytes)                                                       \
  template [[host_name("vv_mmvq_id_mm_" #name)]] kernel mmvq_id_mm_xs_t mmvq_id_mm_xs<qk, bytes, deq_##name, 32, 64>; \
  template [[host_name("vv_mmvq_id_mm64x32_" #name)]] kernel mmvq_id_mm_t mmvq_id_mm<qk, bytes, deq_##name, 64, 32, false>; \
  GEMM_Q1("vv_gemm_q_small_", name, qk, bytes, GEMM_Q_M_SMALL, GEMM_Q_N)              \
  GEMM_Q1("vv_gemm_q_", name, qk, bytes, GEMM_Q_M, GEMM_Q_N)                          \
  GEMM_Q1("vv_gemm_q_small_narrow_", name, qk, bytes, GEMM_Q_M_SMALL, GEMM_Q_N / 2) \
  GEMM_Q1("vv_gemm_q_narrow_", name, qk, bytes, GEMM_Q_M, GEMM_Q_N / 2)
GEMM_Q(q3_k, 256, 110)
GEMM_Q(q4_k, 256, 144)
GEMM_Q(q5_k, 256, 176)
GEMM_Q(q6_k, 256, 210)
template [[host_name("vv_mmvq_id_mm64x32p_q3_k")]] kernel mmvq_id_mm_t mmvq_id_mm<256, 110, deq_q3_k, 64, 32, true>;
GEMM_Q(q8_0, 32, 34)
GEMM_Q(q4_0, 32, 18)
GEMM_Q(q5_0, 32, 22)
GEMM_Q(nvfp4, 64, 36)

// The simdgroup-matrix tile of vv_gemm_qs and vv_mmvq_id_mm_sg: c[m][n] += xs[m][:] . ws[n][:] over KC, both f16
// rows L halves apart in threadgroup memory. Simdgroup sg owns rows 16 (sg / 2) .. + 15 and columns 32 (sg % 2)
// .. + 31 of the 32 x 64 tile, as 2 x 4 8x8 f32 accumulators acc[4 i + j].
#define QS_MMA_STEP(acc, xs, ws, L, sg)                                                                  \
  for (uint k_ = 0; k_ < GEMM_QS_K; k_ += 8) {                                                            \
    simdgroup_half8x8 ma_[2], mb_[4];                                                                     \
    for (uint i_ = 0; i_ < 2; ++i_) simdgroup_load(ma_[i_], xs + (sg / 2 * 16 + 8 * i_) * L + k_, L);     \
    for (uint j_ = 0; j_ < 4; ++j_)                                                                       \
      simdgroup_load(mb_[j_], ws + (sg % 2 * 32 + 8 * j_) * L + k_, L, ulong2(0, 0), true);               \
    for (uint i_ = 0; i_ < 2; ++i_)                                                                       \
      for (uint j_ = 0; j_ < 4; ++j_)                                                                     \
        simdgroup_multiply_accumulate(acc[4 * i_ + j_], ma_[i_], mb_[j_], acc[4 * i_ + j_]);              \
  }

// Rows n0 .. n0 + GEMM_QS_N - 1 of w (row stride w_rs, rows past n zero), k0 .. k0 + GEMM_QS_K - 1, decoded to f16
// into ws (rows L halves apart; elements past k zero): thread t decodes sub-block t % 2 of row t / 2. The rounding
// is the deferred dequant's f16.
template <int QK, int BYTES, deq_fn F, int L>
static void stage_w(bytes_in w, u64 w_rs, uint n0, uint n, uint k0, uint k, uint tid, threadgroup half* ws) {
  static_assert(GEMM_QS_N * GEMM_QS_K / 32 == GEMM_QS_SG * 32, "one sub-block per thread per step");
  const uint r = tid / 2, sub = tid % 2, c = k0 / 32 + sub;
  float y[32] = {};
  if (n0 + r < n && c < k / 32) deq32<QK, BYTES, F>(w + u64(n0 + r) * w_rs, c, y);
  threadgroup half4* o = (threadgroup half4*)(ws + r * L + sub * 32);
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = half4(y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]);
}

/// gemm with b_t still quantized, on simdgroup matrices: gemm_q for the GPUs without the tensor API (M1 to M4, or
/// LARCH_METAL_TENSOR=0), where the deferred dequant otherwise writes w's f16 copy and vv_gemm reads it back.
/// c = alpha * a dequant(w)^T + beta * c + bias. A GEMM_QS_M x GEMM_QS_N tile of c per 4 simdgroups, k GEMM_QS_K
/// at a time; the f32 tile goes out through threadgroup memory (the k tiles' space) for vv_gemm's epilogue.
/// llama.cpp's kernel_mul_mm, and our CUDA quant_gemm, in shape. k is whole 32-element blocks (a quant row).
template <int QK, int BYTES, deq_fn F>
kernel void gemm_qs(bytes_in a [[buffer(0)]], bytes_in w [[buffer(1)]], bytes_in bias [[buffer(2)]],
                    device uchar* c [[buffer(3)]], constant mm_args& p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint TM = GEMM_QS_M, TN = GEMM_QS_N, KC = GEMM_QS_K, L = KC + 8;
  constexpr uint HALVES = (TN + TM) * L > 2 * TM * TN ? (TN + TM) * L : 2 * TM * TN;
  threadgroup half4 smem[HALVES / 4];
  threadgroup half* ws = (threadgroup half*)smem;
  threadgroup half* xs = ws + TN * L;
  threadgroup float* cs = (threadgroup float*)smem;
  const uint m0 = (p.m_fast ? tg.x : tg.y) * TM, n0 = (p.m_fast ? tg.y : tg.x) * TN;
  simdgroup_float8x8 acc[8];
  for (uint i = 0; i < 8; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint xr = tid / 4, xq = tid % 4;  // the row of a's tile and the 16-element quarter this thread stages
  for (uint k0 = 0; k0 < p.k; k0 += KC) {
    stage_w<QK, BYTES, F, L>(w, p.b_rs, n0, p.n, k0, p.k, tid, ws);
    // k is whole 32-element blocks, so a 16-element quarter is all in or all past it. Packed: a is 2-byte aligned.
    const uint kk = k0 + xq * 16;
    threadgroup half4* o = (threadgroup half4*)(xs + xr * L + xq * 16);
    if (m0 + xr < p.m && kk < p.k) {
      device const packed_half4* src = (device const packed_half4*)((device const half*)(a + u64(m0 + xr) * p.a_rs) + kk);
#pragma unroll
      for (int j = 0; j < 4; ++j) o[j] = half4(src[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) o[j] = half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    QS_MMA_STEP(acc, xs, ws, L, sg)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 4; ++j)
      simdgroup_store(acc[4 * i + j], cs + (sg / 2 * 16 + 8 * i) * TN + sg % 2 * 32 + 8 * j, TN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < TM * TN; i += GEMM_QS_SG * 32) {
    const uint m = m0 + i / TN, n = n0 + i % TN;
    if (m >= p.m || n >= p.n) continue;
    device uchar* row = c + u64(m) * p.c_rs;
    float v = p.alpha * cs[i];
    if (p.beta != 0.0f) v += p.beta * (p.c_f32 ? ((device float*)row)[n] : float(((device half*)row)[n]));
    store_c(c, p, bias, m, n, v);
  }
}

/// mmvq_id grouped by expert on simdgroup matrices: mmvq_id_mm for the GPUs without the tensor API. Threadgroup
/// (tg.x, e) owns GEMM_QS_N columns of expert e and walks the pairs vv_moe_group listed for it, GEMM_QS_M at a time,
/// so the pairs' dot products run as 8x8 matrix multiplies. mmvq_id_grouped also decodes each column's row once,
/// but then runs one pair at a time, a simdgroup reduction each.
template <int QK, int BYTES, deq_fn F>
kernel void mmvq_id_mm_sg(bytes_in w [[buffer(0)]], bytes_in x [[buffer(1)]], device const uint* g [[buffer(2)]],
                          bytes_in bias [[buffer(3)]], device uchar* out [[buffer(4)]], constant id_args& a [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint TM = GEMM_QS_M, TN = GEMM_QS_N, KC = GEMM_QS_K, L = KC + 8, NT = GEMM_QS_SG * 32;
  constexpr uint HALVES = (TN + TM) * L > 2 * TM * TN ? (TN + TM) * L : 2 * TM * TN;
  const uint e = tg.y, n0 = tg.x * TN, p0 = g[e], p1 = g[e + 1];
  if (p0 == p1) return;
  device const uint* order = g + a.experts + 1;
  threadgroup half4 smem[HALVES / 4];
  threadgroup half* ws = (threadgroup half*)smem;
  threadgroup half* xs = ws + TN * L;
  threadgroup float* cs = (threadgroup float*)smem;
  threadgroup u64 xoff[TM];  // byte offset of each pair's x row; ~0: past the expert's pairs, staged as zeros
  bytes_in we = w + expert_at(a, e);  // expert e's rows
  for (uint m0 = p0; m0 < p1; m0 += TM) {
    for (uint m = tid; m < TM; m += NT) {
      const uint q = m0 + m < p1 ? order[m0 + m] : 0;
      xoff[m] = m0 + m < p1 ? pair_x_off(a, q) : ~u64(0);
    }
    simdgroup_float8x8 acc[8];
    for (uint i = 0; i < 8; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < a.k; k0 += KC) {
      threadgroup_barrier(mem_flags::mem_threadgroup);  // xoff written, or the last step's reads done
      stage_w<QK, BYTES, F, L>(we, a.w_rs, n0, a.n, k0, a.k, tid, ws);
      for (uint i = tid; i < TM * KC / 4; i += NT) {  // k is whole 32-element blocks: a 4-wide group is all in or out
        const uint m = i / (KC / 4), cc = k0 + i % (KC / 4) * 4;
        const u64 off = xoff[m];
        ((threadgroup half4*)(xs + m * L))[i % (KC / 4)] =
            off != ~u64(0) && cc < a.k ? half4(*(device const packed_half4*)((device const half*)(x + off) + cc)) : half4(0);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      QS_MMA_STEP(acc, xs, ws, L, sg)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup's last reads of ws and xs
    for (uint i = 0; i < 2; ++i)
      for (uint j = 0; j < 4; ++j)
        simdgroup_store(acc[4 * i + j], cs + (sg / 2 * 16 + 8 * i) * TN + sg % 2 * 32 + 8 * j, TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TM * TN; i += NT) {
      const uint m = m0 + i / TN, n = n0 + i % TN;
      if (m < p1 && n < a.n) store_pair(out, bias, a, order, m, e, n, cs[i]);
    }
  }
}
typedef decltype(gemm_qs<32, 34, deq_q8_0>) gemm_qs_t;
typedef decltype(mmvq_id_mm_sg<32, 34, deq_q8_0>) mmvq_id_mm_sg_t;
#define GEMM_QS(name, qk, bytes)                                                                    \
  template [[host_name("vv_gemm_qs_" #name)]] kernel gemm_qs_t gemm_qs<qk, bytes, deq_##name>;      \
  template [[host_name("vv_mmvq_id_mm_sg_" #name)]] kernel mmvq_id_mm_sg_t mmvq_id_mm_sg<qk, bytes, deq_##name>;
GEMM_QS(q3_k, 256, 110)
GEMM_QS(q4_k, 256, 144)
GEMM_QS(q5_k, 256, 176)
GEMM_QS(q6_k, 256, 210)
GEMM_QS(q8_0, 32, 34)
GEMM_QS(q4_0, 32, 18)
GEMM_QS(q5_0, 32, 22)
GEMM_QS(nvfp4, 64, 36)

// rmsnorm: threadgroup r normalises row r: out = x / sqrt(mean(x^2) + eps) * w, stored as T (half: vv_rmsnorm,
// float: vv_rmsnorm_f32, the same sums). Each thread writes only elements it read itself.
template <typename T>
kernel void rmsnorm(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], device uchar* out [[buffer(2)]],
                    constant rms_args& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device const float* xr = (device const float*)(x + r * a.x_rs);
  device T* o = (device T*)(out + r * a.out_rs);
  float ss = 0;
  for (uint i = tid; i < a.n; i += nt) ss += xr[i] * xr[i];
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = 0;
  for (uint i = 0; i < nt / 32; ++i) ss += part[i];
  const float scale = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
  for (uint i = tid; i < a.n; i += nt) o[i] = T(xr[i] * scale * at<float>(w, a.w_rs, i));
}
template [[host_name("vv_rmsnorm")]] kernel decltype(rmsnorm<half>) rmsnorm<half>;
template [[host_name("vv_rmsnorm_f32")]] kernel decltype(rmsnorm<float>) rmsnorm<float>;

// rmsnorm_staged (LARCH_METAL_NORM_STAGED): vv_rmsnorm with the row read from device memory once, as Splash's
// norm_rms_staged (runtime/metal/kernels/shared/normalization.metal, Apache-2.0, incoai/splash): the group copies row r
// into threadgroup memory a float4 a thread, the first a.heads threads (vv_rmsnorm's whole group) sum its squares in
// vv_rmsnorm's order and reduce them as it does, and every thread scales its own vectors from the stage. vv_rmsnorm
// reads the row twice (once to sum, once to scale), which Splash measured 1.3-2.6x slower on chains of dependent
// 2048-wide norms of few rows. The same sums in the same order and the same store expression: vv_rmsnorm's bits.
// a.n a multiple of 4 up to RMS_STAGED_MAX, x 16-byte aligned (rows and offset), a.heads a multiple of 32 up to the
// group's threads.
template <typename T>
kernel void rmsnorm_staged(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], device uchar* out [[buffer(2)]],
                           constant rms_args& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 stage[RMS_STAGED_MAX / 4];
  threadgroup float part[32];
  const uint vectors = a.n / 4, red = a.heads;
  device const float4* xr = (device const float4*)(x + r * a.x_rs);
  for (uint i = tid; i < vectors; i += nt) stage[i] = xr[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const float* xs = (threadgroup const float*)stage;
  float ss = 0;
  if (tid < red)
    for (uint i = tid; i < a.n; i += red) ss += xs[i] * xs[i];
  ss = simd_sum(ss);
  if (lane == 0 && sg < red / 32) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = 0;
  for (uint i = 0; i < red / 32; ++i) ss += part[i];
  const float scale = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
  device T* o = (device T*)(out + r * a.out_rs);
  for (uint i = tid; i < vectors; i += nt) {
    const float4 v = stage[i];
    for (uint j = 0; j < 4; ++j) o[4 * i + j] = T(v[j] * scale * at<float>(w, a.w_rs, 4 * i + j));
  }
}
template [[host_name("vv_rmsnorm_staged")]] kernel decltype(rmsnorm_staged<half>) rmsnorm_staged<half>;
template [[host_name("vv_rmsnorm_staged_f32")]] kernel decltype(rmsnorm_staged<float>) rmsnorm_staged<float>;

// qk_norm in place, as vv_rmsnorm a head: simdgroup s of threadgroup g takes head (g % per_row) * simdgroups + s of
// row g / per_row. A simdgroup a head needs no barrier; a prefill threadgroup keeps up to 8 in flight (a threadgroup a
// head took 1.7 ms a call at 2048 MoE prefill rows on the M5), decode's one.
kernel void vv_qk_norm(device uchar* qk [[buffer(0)]], bytes_in w [[buffer(1)]], constant rms_args& a [[buffer(2)]],
                       uint g [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort nsg [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint per_row = (a.heads + nsg - 1) / nsg, hh = g % per_row * nsg + sg;
  if (hh >= a.heads) return;  // the whole simdgroup
  device half* x = (device half*)(qk + g / per_row * a.x_rs) + hh * a.n;
  float ss = 0;
  for (uint i = lane; i < a.n; i += 32) ss += float(x[i]) * float(x[i]);
  const float scale = 1.0f / precise::sqrt(simd_sum(ss) / float(a.n) + a.eps);
  for (uint i = lane; i < a.n; i += 32) x[i] = half(float(x[i]) * scale * at<float>(w, a.w_rs, i));
}

// fused_gdn's tail on the delta rule's output o, in place in out (f16 [rows, heads n]): vv_qk_norm's arithmetic a
// head, rounded to half as it stores it, then vv_silu_mul's with z as the gate, so the bytes are the sequence's
// (qk_norm of o, silu_mul(z, o, out)). Each lane reads its elements of the head for the sum before any is written.
kernel void vv_gdn_norm_gate(device uchar* o [[buffer(0)]], bytes_in w [[buffer(1)]], bytes_in z [[buffer(2)]],
                             constant gate_norm_args& a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const uint per_row = (a.heads + nsg - 1) / nsg, hh = g % per_row * nsg + sg, r = g / per_row;
  if (hh >= a.heads) return;  // the whole simdgroup
  device half* x = (device half*)(o + r * a.x_rs) + hh * a.n;
  device const half* zr = (device const half*)(z + r * a.z_rs) + hh * a.n;
  float ss = 0;
  for (uint i = lane; i < a.n; i += 32) ss += float(x[i]) * float(x[i]);
  const float scale = 1.0f / precise::sqrt(simd_sum(ss) / float(a.n) + a.eps);
  for (uint i = lane; i < a.n; i += 32) {
    const float u = half(float(x[i]) * scale * at<float>(w, a.w_rs, i));
    const float gate = zr[i];
    x[i] = half(gate / (1.0f + exp(-gate)) * u);
  }
}

// ggml_rope_ext in place: thread (pair i, head, row), with the CPU reference's f32 order (iterated theta).
kernel void vv_rope(device uchar* qk [[buffer(0)]], bytes_in pos [[buffer(1)]], bytes_in ff [[buffer(2)]],
                    constant rope_args& a [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
  const uint i = g.x;
  float theta = float(at<int>(pos, a.pos_rs, g.z));
  for (uint j = 0; j < i; ++j) theta *= a.theta_scale;
  const float extrap = theta / (a.has_ff ? at<float>(ff, a.ff_rs, i) : 1.0f), interp = a.freq_scale * extrap;
  float t = interp;
  if (a.ext_factor != 0.0f) {
    const float y = (float(i) - a.lo) / max(0.001f, a.hi - a.lo);
    const float mix = (1 - min(1.0f, max(0.0f, y))) * a.ext_factor;
    t = interp * (1 - mix) + extrap * mix;
  }
  const float c = precise::cos(t) * a.mscale, s = precise::sin(t) * a.mscale;
  device half* x = (device half*)(qk + g.z * a.rs) + g.y * a.hd;
  const uint p0 = a.neox ? i : 2 * i, p1 = a.neox ? i + a.n_dims / 2 : p0 + 1;
  const float x0 = x[p0], x1 = x[p1];
  x[p0] = half(x0 * c - x1 * s);
  x[p1] = half(x0 * s + x1 * c);
}

// One 32-value block of an f16 row into a q8_0 page block, as the CPU reference's kv_from_f32 (ggml's
// quantize_row_q8_0_ref): amax by its NaN-keeping compare, d = amax / 127 to f16, q = round(x / d) with id = 1 / d
// unrounded, NaN to 0. precise:: keeps the two divides correctly rounded, so the page is the reference's bit for bit.
// x is device or threadgroup memory (vv_attn_in quantizes its roped k rows from threadgroup memory).
template <typename P>
static void q8_block(P x, device uchar* b) {
  float amax = 0.0f;
  for (uint j = 0; j < 32; ++j) amax = amax > fabs(float(x[j])) ? amax : fabs(float(x[j]));
  const float d = precise::divide(amax, 127.0f), id = d != 0.0f ? precise::divide(1.0f, d) : 0.0f;
  *(device half*)b = half(d);
  for (uint j = 0; j < 32; ++j) {
    const float q = round(float(x[j]) * id);
    b[2 + j] = uchar(char(isnan(q) ? 0.0f : q));
  }
}

// fused_attn_in: simdgroup s of threadgroup g takes head (g % per_row) * simdgroups + s of row g / per_row, counting
// q's heads then k's. A q head: its half of q_in (the other half to gate), vv_qk_norm, vv_rope, to q. A k head, where
// the row's slot is not negative: the same from k (left as it was) to the pool, and v's head to the pool. Each step
// is its own kernel's arithmetic, rounded to half where that kernel stores, so the result is the sequence's bytes.
// vv_attn_in writes f16 pages; vv_attn_in_q8 q8_0 ones, as vv_kv_write_q8: a k head's roped row stays in x, rounded
// to half as vv_rope stores it, and lane j < head_dim / 32 quantizes block j of it and of v's head.
template <bool Q8>
kernel void attn_in(bytes_in q_in [[buffer(0)]], device uchar* q [[buffer(1)]], device uchar* gate [[buffer(2)]],
                    bytes_in k [[buffer(3)]], bytes_in v [[buffer(4)]], bytes_in slots [[buffer(5)]],
                    bytes_in pos [[buffer(6)]], bytes_in ff [[buffer(7)]], bytes_in qn [[buffer(8)]],
                    bytes_in kn [[buffer(9)]], device uchar* kp [[buffer(10)]], device uchar* vp [[buffer(11)]],
                    constant attn_in_args& a [[buffer(12)]], uint g [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup half heads[8 * ATTN_IN_HD];
  const uint total = a.heads + a.kv_heads, per_row = (total + nsg - 1) / nsg, r = g / per_row,
             hh = g % per_row * nsg + sg, n = a.hd;
  if (hh >= total) return;  // the whole simdgroup
  const bool is_q = hh < a.heads;
  const uint kh = hh - a.heads;
  const int slot = at<int>(slots, a.slots_rs, r);
  if (!is_q && slot < 0) return;
  device const half* src = is_q ? (device const half*)(q_in + r * a.q_in_rs) + hh * (a.gated ? 2 * n : n)
                                : (device const half*)(k + r * a.k_rs) + kh * n;
  threadgroup half* x = heads + sg * ATTN_IN_HD;
  float ss = 0;
  for (uint i = lane; i < n; i += 32) {
    x[i] = src[i];
    ss += float(x[i]) * float(x[i]);
  }
  if (is_q && a.gated) {
    device half* gr = (device half*)(gate + r * a.gate_rs) + hh * n;
    for (uint i = lane; i < n; i += 32) gr[i] = src[n + i];
  }
  if (a.norm) {
    bytes_in w = is_q ? qn : kn;
    const u64 w_rs = is_q ? a.qn_rs : a.kn_rs;
    const float scale = 1.0f / precise::sqrt(simd_sum(ss) / float(n) + a.eps);
    for (uint i = lane; i < n; i += 32) x[i] = half(float(x[i]) * scale * at<float>(w, w_rs, i));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);  // every lane's x, before rope pairs them across lanes
  // On q8_0 pages a k head's rope writes back into x: each pair is one lane's, read before it is written.
  const bool in_x = Q8 && !is_q;
  device half* o = is_q ? (device half*)(q + r * a.q_rs) + hh * n
                        : (device half*)kp + u64(slot) * a.kv_heads * n + kh * n;
  const constant rope_args& p = a.rope;
  for (uint i = lane; i < p.n_dims / 2; i += 32) {
    float theta = float(at<int>(pos, p.pos_rs, r));
    for (uint j = 0; j < i; ++j) theta *= p.theta_scale;
    const float extrap = theta / (p.has_ff ? at<float>(ff, p.ff_rs, i) : 1.0f), interp = p.freq_scale * extrap;
    float t = interp;
    if (p.ext_factor != 0.0f) {
      const float y = (float(i) - p.lo) / max(0.001f, p.hi - p.lo);
      const float mix = (1 - min(1.0f, max(0.0f, y))) * p.ext_factor;
      t = interp * (1 - mix) + extrap * mix;
    }
    const float c = precise::cos(t) * p.mscale, s = precise::sin(t) * p.mscale;
    const uint p0 = p.neox ? i : 2 * i, p1 = p.neox ? i + p.n_dims / 2 : p0 + 1;
    const float x0 = x[p0], x1 = x[p1];
    const half y0 = half(x0 * c - x1 * s), y1 = half(x0 * s + x1 * c);
    if (in_x) {
      x[p0] = y0;
      x[p1] = y1;
    } else {
      o[p0] = y0;
      o[p1] = y1;
    }
  }
  if (!in_x)
    for (uint i = p.n_dims + lane; i < n; i += 32) o[i] = x[i];  // past rope's dims
  if (is_q) return;
  device const half* vr = (device const half*)(v + r * a.v_rs) + kh * n;
  if (Q8) {
    simdgroup_barrier(mem_flags::mem_threadgroup);  // every lane's roped x, before one lane reads 32 of them
    // A slot row of q8_0 pages is kv_heads * head_dim / 32 blocks of 34 bytes (vv_kv_write_q8).
    const uint blocks = n / 32;
    if (lane < blocks) {
      const u64 b = (u64(slot) * a.kv_heads * blocks + kh * blocks + lane) * 34;
      q8_block((threadgroup const half*)x + 32 * lane, kp + b);
      q8_block(vr + 32 * lane, vp + b);
    }
  } else {
    device half* vo = (device half*)vp + u64(slot) * a.kv_heads * n + kh * n;
    for (uint i = lane; i < n; i += 32) vo[i] = vr[i];
  }
}

template [[host_name("vv_attn_in")]] kernel decltype(attn_in<false>) attn_in<false>;
template [[host_name("vv_attn_in_q8")]] kernel decltype(attn_in<true>) attn_in<true>;

// layernorm: threadgroup r normalises row r as vv_rmsnorm, around its mean: out = (x - mean) / sqrt(var + eps) * w
// + b, the mean and var each a sum of its own pass (the reference's order of ggml_norm).
kernel void vv_layernorm(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], bytes_in b [[buffer(2)]],
                         device uchar* out [[buffer(3)]], constant ln_args& a [[buffer(4)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device const float* xr = (device const float*)(x + r * a.x_rs);
  device half* o = (device half*)(out + r * a.out_rs);
  float s = 0;
  for (uint i = tid; i < a.n; i += nt) s += xr[i];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s = 0;
  for (uint i = 0; i < nt / 32; ++i) s += part[i];
  const float mean = s / float(a.n);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // every thread has read part before it is reused
  float ss = 0;
  for (uint i = tid; i < a.n; i += nt) {
    const float d = xr[i] - mean;
    ss += d * d;
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = 0;
  for (uint i = 0; i < nt / 32; ++i) ss += part[i];
  const float scale = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
  for (uint i = tid; i < a.n; i += nt)
    o[i] = half((xr[i] - mean) * scale * at<float>(w, a.w_rs, i) + (a.has_b ? at<float>(b, a.b_rs, i) : 0.0f));
}

// ggml_rope_multi in place: thread (pair i, head, row), each pair's position and theta steps as the CPU reference's
// rope_multi_position, then vv_rope's rope_yarn. Pair i turns element i with element i + pairs.
kernel void vv_rope_multi(device uchar* qk [[buffer(0)]], bytes_in pos [[buffer(1)]], bytes_in ff [[buffer(2)]],
                          constant rope_multi_args& a [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
  const uint i = g.x, s0 = a.s[0], s1 = a.s[1], w = s0 + s1, e = w + a.s[2], j = i % (e + a.s[3]);
  uint k = j < s0 ? 0 : j < w ? 1 : j < e ? 2 : 3;
  if (a.mode == 1)  // LARCH_ROPE_IMROPE: the sections interleaved
    k = j % 3 == 1 && j < 3 * s1 ? 1 : j % 3 == 2 && j < 3 * a.s[2] ? 2 : j % 3 == 0 && j < 3 * s0 ? 0 : 3;
  const uint start = k == 0 ? 0 : k == 1 ? s0 : k == 2 ? w : e;
  const uint steps = a.mode == 2 ? j - start : i;  // LARCH_ROPE_VISION: each section's theta starts over
  float theta = float(((device const int*)(pos + g.z * a.pos_rs))[k]);
  for (uint n = 0; n < steps; ++n) theta *= a.theta_scale;
  const float extrap = theta / (a.has_ff ? at<float>(ff, a.ff_rs, i) : 1.0f), interp = a.freq_scale * extrap;
  float t = interp;
  if (a.ext_factor != 0.0f) {
    const float y = (float(i) - a.lo) / max(0.001f, a.hi - a.lo);
    const float mix = (1 - min(1.0f, max(0.0f, y))) * a.ext_factor;
    t = interp * (1 - mix) + extrap * mix;
  }
  const float c = precise::cos(t) * a.mscale, sn = precise::sin(t) * a.mscale;
  device half* x = (device half*)(qk + g.z * a.rs) + g.y * a.hd;
  const float x0 = x[i], x1 = x[i + a.pairs];
  x[i] = half(x0 * c - x1 * sn);
  x[i + a.pairs] = half(x0 * sn + x1 * c);
}

// gelu, ggml_gelu's tanh form in f32: rs0 x, rs2 out. Each thread reads the x it writes, so out may be x.
kernel void vv_gelu(bytes_in x [[buffer(0)]], device uchar* out [[buffer(1)]], constant ew_args& a [[buffer(2)]],
                    uint2 g [[thread_position_in_grid]]) {
  const float v = ((device const half*)(x + g.y * a.rs0))[g.x];
  ((device half*)(out + g.y * a.rs2))[g.x] =
      half(0.5f * v * (1.0f + precise::tanh(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v))));
}

// gelu_erf, ggml_gelu_erf in f32 with ggml-metal's erf (Abramowitz and Stegun 7.1.26, error under 1.5e-7; MSL has
// no erf): rs0 x, rs2 out. Each thread reads the x it writes, so out may be x.
kernel void vv_gelu_erf(bytes_in x [[buffer(0)]], device uchar* out [[buffer(1)]], constant ew_args& a [[buffer(2)]],
                        uint2 g [[thread_position_in_grid]]) {
  const float v = ((device const half*)(x + g.y * a.rs0))[g.x];
  const float z = fabs(v * 0.70710678118654752440f), t = 1.0f / (1.0f + 0.3275911f * z);
  const float e = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                          0.254829592f) * t * exp(-z * z);
  ((device half*)(out + g.y * a.rs2))[g.x] = half(0.5f * v * (1.0f + sign(v) * e));
}

// to_f16: f32 x rounded to f16 (to nearest even). rs0 x, rs2 out.
kernel void vv_to_f16(bytes_in x [[buffer(0)]], device uchar* out [[buffer(1)]], constant ew_args& a [[buffer(2)]],
                      uint2 g [[thread_position_in_grid]]) {
  ((device half*)(out + g.y * a.rs2))[g.x] = half(((device const float*)(x + g.y * a.rs0))[g.x]);
}

// out = silu(gate) * up. rs0 gate, rs1 up, rs2 out.
kernel void vv_silu_mul(bytes_in gate [[buffer(0)]], bytes_in up [[buffer(1)]], device uchar* out [[buffer(2)]],
                        constant ew_args& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const float x = ((device const half*)(gate + g.y * a.rs0))[g.x];
  const float u = ((device const half*)(up + g.y * a.rs1))[g.x];
  ((device half*)(out + g.y * a.rs2))[g.x] = half(x / (1.0f + exp(-x)) * u);
}

/// sigmoid_mul: out = x * sigmoid(gate), gate per element or, cols 1, per row. Each thread reads the x it writes,
/// so out may be x.
kernel void vv_sigmoid_mul(bytes_in x [[buffer(0)]], bytes_in gate [[buffer(1)]], device uchar* out [[buffer(2)]],
                           constant ew_args& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const float v = ((device const half*)(x + g.y * a.rs0))[g.x];
  const float z = ((device const half*)(gate + g.y * a.rs1))[a.cols == 1 ? 0 : g.x];
  ((device half*)(out + g.y * a.rs2))[g.x] = half(v * (1.0f / (1.0f + exp(-z))));
}

/// fused_moe_down's tail: thread (column, row) runs vv_sigmoid_mul on the shared expert's output and vv_add of it into
/// x, then vv_add of the routed sum, the sequence's arithmetic in its order.
kernel void vv_moe_down_tail(device uchar* x [[buffer(0)]], bytes_in sh [[buffer(1)]], bytes_in gate [[buffer(2)]],
                             bytes_in t [[buffer(3)]], constant moe_tail_args& a [[buffer(4)]],
                             uint2 g [[thread_position_in_grid]]) {
  device float* xr = (device float*)(x + g.y * a.x_rs);
  float v = xr[g.x];
  if (a.shared) {
    const float s = ((device const half*)(sh + g.y * a.sh_rs))[g.x];
    const float z = *(device const half*)(gate + g.y * a.gate_rs);
    v = v + float(half(s * (1.0f / (1.0f + exp(-z)))));
  }
  xr[g.x] = v + float(((device const half*)(t + g.y * a.t_rs))[g.x]);
}

/// fused_moe_down's tail with vv_moe_reduce folded in (LARCH_METAL_MOE_TAIL_REDUCE): thread (column, row) adds the
/// shared expert's gated output as vv_moe_down_tail does, then the routed sum vv_moe_reduce would have stored in t:
/// the slots' f32 sums yp by their weights in ascending slot order, rounded to f16. The same arithmetic in the same
/// order as vv_moe_reduce then vv_moe_down_tail, so their bits, in one dispatch and without t. shared 2
/// (LARCH_METAL_MOE_SHARED): the shared expert's output is the down pass's f32 sums of its tiles, rounded to f16 as
/// mmvq's t would hold them.
kernel void vv_moe_down_tail_reduce(device uchar* x [[buffer(0)]], bytes_in sh [[buffer(1)]],
                                    bytes_in gate [[buffer(2)]], bytes_in yp [[buffer(3)]], bytes_in wt [[buffer(4)]],
                                    constant moe_tail_reduce_args& a [[buffer(5)]],
                                    uint2 g [[thread_position_in_grid]]) {
  device float* xr = (device float*)(x + g.y * a.x_rs);
  float v = xr[g.x];
  if (a.shared) {
    const float s = a.shared == 2 ? float(half(((device const float*)(sh + g.y * a.sh_rs))[g.x]))
                                  : float(((device const half*)(sh + g.y * a.sh_rs))[g.x]);
    const float z = *(device const half*)(gate + g.y * a.gate_rs);
    v = v + float(half(s * (1.0f / (1.0f + exp(-z)))));
  }
  float sum = 0;
  for (uint j = 0; j < a.slots; ++j)
    sum += at<float>(wt + g.y * a.wt_rs, 4, j) * ((device const float*)yp)[u64(g.y * a.slots + j) * a.n + g.x];
  xr[g.x] = v + float(half(sum));
}

// The first row of sequence s: the q_lens before it.
static uint gdn_first_row(bytes_in lens, constant gdn_args& a, uint s) {
  uint r0 = 0;
  for (uint i = 0; i < s; ++i) r0 += uint(max(at<int>(lens, a.lens_rs, i), 0));
  return r0;
}

// Row t's parent within its sequence (from r0), or t - 1 where parents does not name an earlier row (a bad parent
// then reads only the sequence's own rows): what the tree kernels follow.
static int gdn_parent(bytes_in parents, constant gdn_args& a, uint r0, uint t) {
  const int p = at<int>(parents, a.parents_rs, r0 + t);
  return p >= -1 && p < int(t) ? p : int(t) - 1;
}

// Whether row i is on row p's branch (p itself or an ancestor; -1 has none).
static bool gdn_on_branch(bytes_in parents, constant gdn_args& a, uint r0, int p, uint i) {
  while (p > int(i)) p = gdn_parent(parents, a, r0, uint(p));
  return p == int(i);
}

// Sequence s's kept row of a tree call (larch.h's keeps), -1 for none.
static int gdn_keep(bytes_in keeps, constant gdn_args& a, uint s) {
  return a.has_keeps ? at<int>(keeps, a.keeps_rs, s) : -1;
}

// Sequence s's pending rows of a fold entry (larch.h ABI 15): (where its first is in pending_rows, how many), both
// within the table, so a bad count folds fewer rows; none for any other call.
static uint2 gdn_pending(bytes_in plens, constant gdn_args& a, uint s) {
  if (!a.pending || a.pending_p == 0) return uint2(0, 0);
  uint o = 0;
  for (uint i = 0; i < s; ++i) o += uint(max(at<int>(plens, a.pending_lens_rs, i), 0));
  o = min(o, a.pending_n);
  return uint2(o, min(uint(max(at<int>(plens, a.pending_lens_rs, s), 0)), a.pending_n - o));
}

// Pending row i of a sequence whose first is at o in pending_rows: its row of the pending tensors, within them.
static uint gdn_pending_row(bytes_in prows, constant gdn_args& a, uint o, uint i) {
  return uint(clamp(at<int>(prows, a.pending_rows_rs, o + i), 0, int(a.pending_p) - 1));
}

/// gdn_conv, step 1 of Gated DeltaNet: thread (channel c, sequence s) walks the sequence's rows in order with
/// the channel's last taps - 1 inputs in registers (the slot's conv state first): out = silu(w[c] . window).
/// Snapshots and the live slot get the window as of their row, f16 as the state stores it (x is f16, so exact).
kernel void vv_gdn_conv(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], device uchar* st [[buffer(2)]],
                        bytes_in slots [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in snaps [[buffer(5)]],
                        device uchar* out [[buffer(6)]], constant gdn_args& a [[buffer(7)]],
                        uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, s = g.y, hist = a.taps - 1, ch = a.channels;
  const uint r0 = gdn_first_row(lens, a, s), len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  device half* live = (device half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
  device const float* wc = (device const float*)(w + u64(c) * a.w_rs);
  float h[GDN_MAX_TAPS - 1], wk[GDN_MAX_TAPS];
  for (uint i = 0; i < hist; ++i) h[i] = float(live[i * ch + c]);
  for (uint i = 0; i < a.taps; ++i) wk[i] = wc[i];
  for (uint t = 0; t < len; ++t) {
    const uint r = r0 + t;
    const float in = float(((device const half*)(x + u64(r) * a.in_rs))[c]);
    float sum = 0;
    for (uint i = 0; i < hist; ++i) sum += wk[i] * h[i];
    sum += wk[hist] * in;
    ((device half*)(out + u64(r) * a.out_rs))[c] = half(sum / (1.0f + exp(-sum)));
    for (uint i = 0; i + 1 < hist; ++i) h[i] = h[i + 1];
    h[hist - 1] = in;
    if (a.has_snaps) {
      const int snap = at<int>(snaps, a.snaps_rs, r);
      if (snap >= 0) {
        device half* d = (device half*)(st + u64(uint(snap)) * a.state_rs);
        for (uint i = 0; i < hist; ++i) d[i * ch + c] = half(h[i]);
      }
    }
  }
  for (uint i = 0; i < hist; ++i) live[i * ch + c] = half(h[i]);
}

// Input t of a sequence's conv from its first row r0 (gdn_conv's in[c][t + kernel - 1]): row r0 + t of x from t = 0,
// else row kernel - 1 + t of the slot's conv state (t >= 1 - kernel).
static float gdn_conv_in(bytes_in x, device const half* live, constant gdn_args& a, uint r0, int t, uint c) {
  return t >= 0 ? float(((device const half*)(x + u64(r0 + uint(t)) * a.in_rs))[c])
                : float(live[uint(int(a.taps) - 1 + t) * a.channels + c]);
}

/// gdn_conv's prompt rows (over GDN_WIDE_ROWS rows a sequence on average): thread (channel c, row r) sums row r's
/// window alone, the same sum in vv_gdn_conv's order, and writes a snapshot row's window into its slot; the live slots
/// take vv_gdn_conv_live after every row has read them. vv_gdn_conv's walk keeps one thread a channel and sequence
/// through every row: a 1024-row q36 prompt's 8192 channels took ~1 ms a layer (M5, each dispatch timed alone).
kernel void vv_gdn_conv_rows(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], device uchar* st [[buffer(2)]],
                             bytes_in slots [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in snaps [[buffer(5)]],
                             device uchar* out [[buffer(6)]], constant gdn_args& a [[buffer(7)]],
                             uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, r = g.y, hist = a.taps - 1;
  uint s = 0, r0 = 0;
  for (; s < a.seqs; ++s) {
    const uint len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (r < r0 + len) break;
    r0 += len;
  }
  if (s == a.seqs) return;
  const int t = int(r - r0);
  device const half* live = (device const half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
  device const float* wc = (device const float*)(w + u64(c) * a.w_rs);
  float sum = 0;
  for (uint i = 0; i < hist; ++i) sum += wc[i] * gdn_conv_in(x, live, a, r0, t - int(hist) + int(i), c);
  sum += wc[hist] * gdn_conv_in(x, live, a, r0, t, c);
  ((device half*)(out + u64(r) * a.out_rs))[c] = half(sum / (1.0f + exp(-sum)));
  if (a.has_snaps) {
    const int snap = at<int>(snaps, a.snaps_rs, r);
    if (snap >= 0) {
      device half* d = (device half*)(st + u64(uint(snap)) * a.state_rs);
      for (uint i = 0; i < hist; ++i)
        d[i * a.channels + c] = half(gdn_conv_in(x, live, a, r0, t + 1 - int(hist) + int(i), c));
    }
  }
}

/// vv_gdn_conv_rows' live slots: thread (channel c, sequence s) writes the window after the sequence's last row, its
/// last kernel - 1 inputs (from the slot itself for a sequence shorter than that, all read before any write).
kernel void vv_gdn_conv_live(bytes_in x [[buffer(0)]], device uchar* st [[buffer(1)]], bytes_in slots [[buffer(2)]],
                             bytes_in lens [[buffer(3)]], constant gdn_args& a [[buffer(4)]],
                             uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, s = g.y, hist = a.taps - 1;
  if (s >= a.seqs) return;
  const uint r0 = gdn_first_row(lens, a, s);
  const int len = max(at<int>(lens, a.lens_rs, s), 0);
  device half* live = (device half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
  float h[GDN_MAX_TAPS - 1];
  for (uint i = 0; i < hist; ++i) h[i] = gdn_conv_in(x, live, a, r0, len - int(hist) + int(i), c);
  for (uint i = 0; i < hist; ++i) live[i * a.channels + c] = half(h[i]);
}

/// gdn_conv's prompt rows under LARCH_METAL_GDN_CONV_PAR (over GDN_WIDE_ROWS rows a sequence on average), in one
/// dispatch: thread (channels 4 c .. 4 c + 3, row r). A row at or past the sequence's taps - 1 sums its window from x
/// alone (and writes its snapshot window, x's rows too); the sequence's first thread walks rows 0 to taps - 2 (all of
/// them in a shorter sequence) as vv_gdn_conv does, from the slot's state, then writes the live slot: it is the only
/// thread that reads the slot, so no second pass (vv_gdn_conv_rows needs vv_gdn_conv_live). Splash's prefill prepare
/// runs its conv token-parallel the same way (prefill/gdn.metal gdn_prepare_prefill_phase). vv_gdn_conv's sums in its
/// order, 4 channels at a time.
kernel void vv_gdn_conv_par(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], device uchar* st [[buffer(2)]],
                            bytes_in slots [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in snaps [[buffer(5)]],
                            device uchar* out [[buffer(6)]], constant gdn_args& a [[buffer(7)]],
                            uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x * 4, r = g.y, hist = a.taps - 1, ch = a.channels, first = max(hist, 1u);
  if (c >= ch) return;
  uint s = 0, r0 = 0, len = 0;
  for (; s < a.seqs; ++s) {
    len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (r < r0 + len) break;
    r0 += len;
  }
  if (s == a.seqs) return;
  const uint t = r - r0;
  if (t != 0 && t < first) return;  // the sequence's first thread walks these rows
  float4 wk[GDN_MAX_TAPS];
  for (uint i = 0; i < a.taps; ++i)
    for (uint j = 0; j < 4; ++j) wk[i][j] = ((device const float*)(w + u64(c + j) * a.w_rs))[i];
  auto xin = [&](uint row) {
    return float4(half4(*(device const packed_half4*)((device const half*)(x + u64(row) * a.in_rs) + c)));
  };
  auto put = [&](uint row, float4 sum) {
    *(device packed_half4*)((device half*)(out + u64(row) * a.out_rs) + c) = half4(sum / (1.0f + exp(-sum)));
  };
  if (t == 0) {
    device half* live = (device half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
    float4 h[GDN_MAX_TAPS - 1];
    for (uint i = 0; i < hist; ++i) h[i] = float4(half4(*(device const packed_half4*)(live + i * ch + c)));
    const uint walk = min(len, first);
    for (uint u = 0; u < walk; ++u) {
      const float4 in = xin(r0 + u);
      float4 sum = 0;
      for (uint i = 0; i < hist; ++i) sum += wk[i] * h[i];
      sum += wk[hist] * in;
      put(r0 + u, sum);
      for (uint i = 0; i + 1 < hist; ++i) h[i] = h[i + 1];
      if (hist) h[hist - 1] = in;
      if (a.has_snaps) {
        const int snap = at<int>(snaps, a.snaps_rs, r0 + u);
        if (snap >= 0) {
          device half* d = (device half*)(st + u64(uint(snap)) * a.state_rs);
          for (uint i = 0; i < hist; ++i) *(device packed_half4*)(d + i * ch + c) = half4(h[i]);
        }
      }
    }
    // The window after the sequence's last row: x's last taps - 1 rows once the walk stopped short of it.
    if (len > walk)
      for (uint i = 0; i < hist; ++i) h[i] = xin(r0 + len - hist + i);
    for (uint i = 0; i < hist; ++i) *(device packed_half4*)(live + i * ch + c) = half4(h[i]);
    return;
  }
  float4 sum = 0;
  for (uint i = 0; i < hist; ++i) sum += wk[i] * xin(r - hist + i);
  sum += wk[hist] * xin(r);
  put(r, sum);
  if (a.has_snaps) {
    const int snap = at<int>(snaps, a.snaps_rs, r);
    if (snap >= 0) {
      device half* d = (device half*)(st + u64(uint(snap)) * a.state_rs);
      for (uint i = 0; i < hist; ++i)
        *(device packed_half4*)(d + i * ch + c) = half4(xin(r + 1 - hist + i));
    }
  }
}

/// gdn_conv_tree (larch.h ABI 11): vv_gdn_conv over a tree of rows. h holds the window after row `held`; a row whose
/// parent is not `held` first rebuilds its parent's window from the slot's (h0) along that branch, so each row's out
/// is vv_gdn_conv's on its branch alone. Only the kept row (keeps) writes the slot: the window after its branch.
/// A fold entry (gdn_conv_tree_fold, ABI 15) first walks the sequence's pending rows as a chain from the slot's window,
/// their outputs into pout, and writes the slot the window they leave, which the rows then start from.
kernel void vv_gdn_conv_tree(bytes_in x [[buffer(0)]], bytes_in w [[buffer(1)]], device uchar* st [[buffer(2)]],
                             bytes_in slots [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in keeps [[buffer(5)]],
                             device uchar* out [[buffer(6)]], bytes_in parents [[buffer(7)]],
                             bytes_in px [[buffer(8)]], device uchar* pout [[buffer(9)]], bytes_in plens [[buffer(10)]],
                             bytes_in prows [[buffer(11)]], constant gdn_args& a [[buffer(12)]],
                             uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, s = g.y, hist = a.taps - 1, ch = a.channels;
  const uint r0 = gdn_first_row(lens, a, s), len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  const int keep = gdn_keep(keeps, a, s);
  device half* live = (device half*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs);
  device const float* wc = (device const float*)(w + u64(c) * a.w_rs);
  float h0[GDN_MAX_TAPS - 1], h[GDN_MAX_TAPS - 1], wk[GDN_MAX_TAPS];
  for (uint i = 0; i < hist; ++i) h[i] = float(live[i * ch + c]);
  for (uint i = 0; i < a.taps; ++i) wk[i] = wc[i];
  const uint2 pend = gdn_pending(plens, a, s);
  for (uint i = 0; i < pend.y; ++i) {
    const uint r = gdn_pending_row(prows, a, pend.x, i);
    const float in = float(((device const half*)(px + u64(r) * a.pending_in_rs))[c]);
    float sum = 0;
    for (uint k = 0; k < hist; ++k) sum += wk[k] * h[k];
    sum += wk[hist] * in;
    ((device half*)(pout + u64(r) * a.pending_out_rs))[c] = half(sum / (1.0f + exp(-sum)));
    for (uint k = 0; k + 1 < hist; ++k) h[k] = h[k + 1];
    h[hist - 1] = in;
  }
  // The slot was read into h above and only this thread touches channel c of it.
  if (pend.y)
    for (uint i = 0; i < hist; ++i) live[i * ch + c] = half(h[i]);
  for (uint i = 0; i < hist; ++i) h0[i] = h[i];
  int held = -1;
  for (uint t = 0; t < len; ++t) {
    const int p = gdn_parent(parents, a, r0, t);
    if (p != held) {
      for (uint i = 0; i < hist; ++i) h[i] = h0[i];
      for (uint i = 0; int(i) <= p; ++i)
        if (gdn_on_branch(parents, a, r0, p, i)) {
          for (uint k = 0; k + 1 < hist; ++k) h[k] = h[k + 1];
          h[hist - 1] = float(((device const half*)(x + u64(r0 + i) * a.in_rs))[c]);
        }
    }
    const uint r = r0 + t;
    const float in = float(((device const half*)(x + u64(r) * a.in_rs))[c]);
    float sum = 0;
    for (uint i = 0; i < hist; ++i) sum += wk[i] * h[i];
    sum += wk[hist] * in;
    ((device half*)(out + u64(r) * a.out_rs))[c] = half(sum / (1.0f + exp(-sum)));
    for (uint i = 0; i + 1 < hist; ++i) h[i] = h[i + 1];
    h[hist - 1] = in;
    // The slot was read into h0 above and only this thread touches channel c of it.
    if (int(t) == keep)
      for (uint i = 0; i < hist; ++i) live[i * ch + c] = half(h[i]);
    held = int(t);
  }
}

// vv_gdn's step for row r: M = e^g M, d = b (v - M k), M += d k^T, o = M q / sqrt(head_dim), on the R rows of v head
// h's matrix from j0 that this simdgroup holds.
template <uint R>
inline void gdn_step(thread float (&m)[R][GDN_MAX_HD / 32], bytes_in qkv, bytes_in alpha, bytes_in beta,
                     constant gdn_args& a, uint r, uint h, uint kq, uint j0, float dt, float av, uint lane,
                     thread float (&o)[R]) {
  constexpr uint E = GDN_MAX_HD / 32;
  const uint hd = a.hd, ne = hd / 32;
  device const half* row = (device const half*)(qkv + u64(r) * a.in_rs);
  float q[E], k[E], qq = 0, kk = 0;
#pragma unroll
  for (uint e = 0; e < E; ++e) {
    q[e] = e < ne ? float(row[kq * hd + 32 * e + lane]) : 0.0f;
    k[e] = e < ne ? float(row[(a.k_heads + kq) * hd + 32 * e + lane]) : 0.0f;
    qq += q[e] * q[e];
    kk += k[e] * k[e];
  }
  const float qi = 1.0f / sqrt(simd_sum(qq) + a.eps), ki = 1.0f / sqrt(simd_sum(kk) + a.eps);
#pragma unroll
  for (uint e = 0; e < E; ++e) q[e] *= qi, k[e] *= ki;
  const float x = at<float>(alpha + u64(r) * a.alpha_rs, 4, h) + dt;
  const float gate = exp((x > 20.0f ? x : log(1.0f + exp(x))) * av);
  const float b = 1.0f / (1.0f + exp(-at<float>(beta + u64(r) * a.beta_rs, 4, h)));
#pragma unroll
  for (uint j = 0; j < R; ++j) {
    float mk = 0;
#pragma unroll
    for (uint e = 0; e < E; ++e) {
      m[j][e] *= gate;
      mk += m[j][e] * k[e];
    }
    const float d = (float(row[(2 * a.k_heads + h) * hd + j0 + j]) - simd_sum(mk)) * b;
    float mq = 0;
#pragma unroll
    for (uint e = 0; e < E; ++e) {
      m[j][e] += d * k[e];
      mq += m[j][e] * q[e];
    }
    o[j] = simd_sum(mq) * a.scale;
  }
}

// gdn_step's update of M alone (no output) for pending row r of a fold entry (ABI 15), its inputs at the pending
// tensors' strides: the same arithmetic, so a pending row leaves M as gdn_step leaves it.
template <uint R>
inline void gdn_fold_step(thread float (&m)[R][GDN_MAX_HD / 32], bytes_in qkv, bytes_in alpha, bytes_in beta,
                          constant gdn_args& a, uint r, uint h, uint kq, uint j0, float dt, float av, uint lane) {
  constexpr uint E = GDN_MAX_HD / 32;
  const uint hd = a.hd, ne = hd / 32;
  device const half* row = (device const half*)(qkv + u64(r) * a.pending_in_rs);
  float k[E], kk = 0;
#pragma unroll
  for (uint e = 0; e < E; ++e) {
    k[e] = e < ne ? float(row[(a.k_heads + kq) * hd + 32 * e + lane]) : 0.0f;
    kk += k[e] * k[e];
  }
  const float ki = 1.0f / sqrt(simd_sum(kk) + a.eps);
#pragma unroll
  for (uint e = 0; e < E; ++e) k[e] *= ki;
  const float x = at<float>(alpha + u64(r) * a.pending_alpha_rs, 4, h) + dt;
  const float gate = exp((x > 20.0f ? x : log(1.0f + exp(x))) * av);
  const float b = 1.0f / (1.0f + exp(-at<float>(beta + u64(r) * a.pending_beta_rs, 4, h)));
#pragma unroll
  for (uint j = 0; j < R; ++j) {
    float mk = 0;
#pragma unroll
    for (uint e = 0; e < E; ++e) {
      m[j][e] *= gate;
      mk += m[j][e] * k[e];
    }
    const float d = (float(row[(2 * a.k_heads + h) * hd + j0 + j]) - simd_sum(mk)) * b;
#pragma unroll
    for (uint e = 0; e < E; ++e) m[j][e] += d * k[e];
  }
}

// Row r's out from gdn_step's o (lanes below R).
template <uint R>
inline void gdn_out(thread const float (&o)[R], device uchar* out, constant gdn_args& a, uint r, uint h, uint j0,
                    uint lane) {
  if (lane < R) {
    float v = o[0];
#pragma unroll
    for (uint j = 1; j < R; ++j) v = lane == j ? o[j] : v;
    ((device half*)(out + u64(r) * a.out_rs))[h * a.hd + j0 + lane] = half(v);
  }
}

// The simdgroup's R rows of M into a slot's matrix rows from `head`.
template <uint R>
inline void gdn_store(thread const float (&m)[R][GDN_MAX_HD / 32], device float* d, constant gdn_args& a, uint lane) {
  constexpr uint E = GDN_MAX_HD / 32;
  const uint hd = a.hd, ne = hd / 32;
#pragma unroll
  for (uint j = 0; j < R; ++j)
#pragma unroll
    for (uint e = 0; e < E; ++e)
      if (e < ne) d[j * hd + 32 * e + lane] = m[j][e];
}

/// gdn, step 2: the delta rule. Threadgroup (row group, v head h, sequence s) of GDN_SG simdgroups; each holds
/// R rows of h's matrix M in registers for the whole sequence (lane: entries 32 e + lane of each row).
/// Per row r of the sequence: q and k (head h % k_heads) l2-normalised, M = e^g M, d = b (v - M k),
/// M += d k^T, out = M q / sqrt(head_dim). The rows of M are independent given q and k, so the row groups of a
/// head never meet, and a row's math is the same for every R: R = 1 (MLX's gated_delta_step layout, 4x the
/// simdgroups) for decode and check steps, R = GDN_ROWS for prefill, where the redone q and k norms add up.
template <uint R>
kernel void vv_gdn(bytes_in qkv [[buffer(0)]], bytes_in alpha [[buffer(1)]], bytes_in beta [[buffer(2)]],
                   bytes_in dt_bias [[buffer(3)]], bytes_in a_log [[buffer(4)]], device uchar* st [[buffer(5)]],
                   bytes_in slots [[buffer(6)]], bytes_in lens [[buffer(7)]], bytes_in snaps [[buffer(8)]],
                   device uchar* out [[buffer(9)]], constant gdn_args& a [[buffer(10)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint E = GDN_MAX_HD / 32;
  const uint h = tg.y, s = tg.z, hd = a.hd, ne = hd / 32, kq = h % a.k_heads, j0 = (tg.x * GDN_SG + sg) * R;
  if (j0 >= hd) return;  // the whole simdgroup
  const uint r0 = gdn_first_row(lens, a, s), len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  const u64 head = (u64(h) * hd + j0) * hd;  // floats from a slot's start to row j0 of h's matrix
  device float* live = (device float*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs) + head;
  float m[R][E];
#pragma unroll
  for (uint j = 0; j < R; ++j)
#pragma unroll
    for (uint e = 0; e < E; ++e) m[j][e] = e < ne ? live[j * hd + 32 * e + lane] : 0.0f;
  const float dt = at<float>(dt_bias, a.dt_rs, h), av = at<float>(a_log, a.a_rs, h);
  for (uint t = 0; t < len; ++t) {
    const uint r = r0 + t;
    float o[R];
    gdn_step<R>(m, qkv, alpha, beta, a, r, h, kq, j0, dt, av, lane, o);
    gdn_out<R>(o, out, a, r, h, j0, lane);
    if (a.has_snaps) {
      const int snap = at<int>(snaps, a.snaps_rs, r);
      if (snap >= 0) gdn_store<R>(m, (device float*)(st + u64(uint(snap)) * a.state_rs) + head, a, lane);
    }
  }
  gdn_store<R>(m, live, a, lane);
}

/// gdn_tree's walk of state row j0 of v head h over sequence s's tree of rows (rows r0 .. r0 + len): vv_gdn's step at
/// R = 1 (vv_gdn1, which a decode or check step of a branch's length runs). M holds the state after row `held`; a row
/// whose parent is `held` (a chain, and each tree's likeliest path) takes one step, any other first redoes its
/// parent's branch from the slot's state (kept in m0), so every row's out is vv_gdn's on its branch alone, bit for
/// bit. Only the kept row (`keep`) writes the slot's row `live`: the state after its branch. A fold entry's pending
/// rows (`pend`: where in prows, how many) first take gdn_fold_step from the slot's state, which the slot then holds
/// and the rows start from.
inline void gdn_tree_row(bytes_in qkv, bytes_in alpha, bytes_in beta, bytes_in parents, device float* live,
                         device uchar* out, constant gdn_args& a, uint r0, uint len, int keep, uint h, uint kq,
                         uint j0, float dt, float av, uint lane, bytes_in pqkv, bytes_in palpha, bytes_in pbeta,
                         bytes_in prows, uint2 pend) {
  constexpr uint E = GDN_MAX_HD / 32;
  const uint ne = a.hd / 32;
  float m0[1][E], m[1][E];
#pragma unroll
  for (uint e = 0; e < E; ++e) m[0][e] = e < ne ? live[32 * e + lane] : 0.0f;
  for (uint i = 0; i < pend.y; ++i)
    gdn_fold_step<1>(m, pqkv, palpha, pbeta, a, gdn_pending_row(prows, a, pend.x, i), h, kq, j0, dt, av, lane);
  // The slot's rows were read into m above and only this simdgroup touches them.
  if (pend.y) gdn_store<1>(m, live, a, lane);
#pragma unroll
  for (uint e = 0; e < E; ++e) m0[0][e] = m[0][e];
  int held = -1;
  for (uint t = 0; t < len; ++t) {
    const int p = gdn_parent(parents, a, r0, t);
    float o[1];
    if (p != held) {
#pragma unroll
      for (uint e = 0; e < E; ++e) m[0][e] = m0[0][e];
      for (uint i = 0; int(i) <= p; ++i)
        if (gdn_on_branch(parents, a, r0, p, i))
          gdn_step<1>(m, qkv, alpha, beta, a, r0 + i, h, kq, j0, dt, av, lane, o);
    }
    gdn_step<1>(m, qkv, alpha, beta, a, r0 + t, h, kq, j0, dt, av, lane, o);
    gdn_out<1>(o, out, a, r0 + t, h, j0, lane);
    // The slot's rows were read into m0 above and only this simdgroup touches them.
    if (int(t) == keep) gdn_store<1>(m, live, a, lane);
    held = int(t);
  }
}

/// gdn_tree (larch.h ABI 11) and gdn_tree_fold (ABI 15): vv_gdn's simdgroups at R = 1, a simdgroup a state row, each
/// on gdn_tree_row.
kernel void vv_gdn_tree(bytes_in qkv [[buffer(0)]], bytes_in alpha [[buffer(1)]], bytes_in beta [[buffer(2)]],
                        bytes_in dt_bias [[buffer(3)]], bytes_in a_log [[buffer(4)]], device uchar* st [[buffer(5)]],
                        bytes_in slots [[buffer(6)]], bytes_in lens [[buffer(7)]], bytes_in keeps [[buffer(8)]],
                        device uchar* out [[buffer(9)]], bytes_in parents [[buffer(10)]], bytes_in pqkv [[buffer(11)]],
                        bytes_in palpha [[buffer(12)]], bytes_in pbeta [[buffer(13)]], bytes_in plens [[buffer(14)]],
                        bytes_in prows [[buffer(15)]], constant gdn_args& a [[buffer(16)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.y, s = tg.z, hd = a.hd, kq = h % a.k_heads, j0 = tg.x * GDN_SG + sg;
  if (j0 >= hd) return;
  const uint r0 = gdn_first_row(lens, a, s), len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  const u64 head = (u64(h) * hd + j0) * hd;
  device float* live = (device float*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs) + head;
  const float dt = at<float>(dt_bias, a.dt_rs, h), av = at<float>(a_log, a.a_rs, h);
  gdn_tree_row(qkv, alpha, beta, parents, live, out, a, r0, len, gdn_keep(keeps, a, s), h, kq, j0, dt, av, lane, pqkv,
               palpha, pbeta, prows, gdn_pending(plens, a, s));
}

/// fused_gdn_tree_fold's gated norm in vv_gdn_few_fold_ng: once every simdgroup's outputs of head h for the
/// sequence's rows r0 .. r0 + len are stored (the device barrier, which the whole threadgroup reaches), simdgroup sg
/// runs vv_gdn_norm_gate's arithmetic on rows sg, sg + GDN_FEW_SG, ... of them, in place: so the bytes of qk_norm then
/// silu_mul by z, as fused_gdn's tail.
template <uint HD>
static void gdn_few_norm_gate(device uchar* out, bytes_in norm_w, bytes_in z, constant gdn_args& a, uint r0, uint len,
                              uint h, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_device);
  for (uint t = sg; t < len; t += GDN_FEW_SG) {
    device half* x = (device half*)(out + u64(r0 + t) * a.out_rs) + h * HD;
    device const half* zr = (device const half*)(z + u64(r0 + t) * a.z_rs) + h * HD;
    float ss = 0;
    for (uint i = lane; i < HD; i += 32) ss += float(x[i]) * float(x[i]);
    const float scale = 1.0f / precise::sqrt(simd_sum(ss) / float(HD) + a.eps);
    for (uint i = lane; i < HD; i += 32) {
      const float u = half(float(x[i]) * scale * at<float>(norm_w, a.norm_rs, i));
      const float gate = zr[i];
      x[i] = half(gate / (1.0f + exp(-gate)) * u);
    }
  }
}

/// gdn for steps of a few rows a sequence (check steps): Splash's verify_gdn_fused structure (runtime/metal/kernels/
/// decode/gdn.metal, without its tape and fold) on vv_gdn's math. Threadgroup (split x, v head h, sequence s) of
/// GDN_FEW_SG simdgroups, holding HD / GDN_FEW_SPLIT rows of h's matrix M from jt. Per chunk of up to GDN_FEW_ROWS of
/// the sequence's rows, a prologue stages what every vv_gdn simdgroup redoes for itself, once for the threadgroup,
/// one simdgroup a row: q, k and v as read (f16), 1 / |q|, 1 / |k|, the decay e^g, b and the row's snapshot slot.
/// Then each simdgroup walks its rows of M two at a time in registers (Splash's RowsInFlight) through the chunk's
/// rows, loading its next two rows before storing these. A row's math is gdn_step's op for op (q and k scaled as
/// read, the same sums), so the outputs, snapshots and state are vv_gdn1's bits. A sequence of more rows than a
/// chunk takes its chunks in turn, its state through the live slot between them; one of none leaves the slot as is.
/// A tree call (gdn_tree, a.tree: snaps is keeps, parents bound) runs a chain of up to a chunk's rows this way, the
/// slot written only at its kept row (gdn_tree's contract: a folding check's rows write nothing); a sequence of
/// other parents or more rows walks gdn_tree_row, a simdgroup a state row at a time. Either way vv_gdn1's bits.
/// PC > 0 (vv_gdn_few_fold, gdn_tree_fold of ABI 15, a tree call): the prologue also stages up to PC of the sequence's
/// pending rows (their k and v as read, 1 / |k|, decay and b), which each simdgroup folds into its rows of M as it
/// loads them, gdn_fold_step's arithmetic, before storing them as the slot's state and scanning the chunk's rows
/// from there; a sequence of more pending rows, or of none and no rows, walks gdn_tree_row. A separate pipeline, so
/// check steps without pending rows keep vv_gdn_few's threadgroup memory.
/// NG (vv_gdn_few_fold_ng, fused_gdn_tree_fold of ABI 18): after the sequence's rows are out, a device barrier and
/// then vv_gdn_norm_gate's arithmetic on each of them (head h, a simdgroup a row) in place, by norm_w and z: the
/// threadgroup holds the whole head (GDN_FEW_SPLIT 1), and reading o back covers both the chain and the tree walk.
/// norm_w and z are unread without NG (the other calls bind stand-ins).
template <uint HD, uint PC, bool NG>
kernel void vv_gdn_few(bytes_in qkv [[buffer(0)]], bytes_in alpha [[buffer(1)]], bytes_in beta [[buffer(2)]],
                       bytes_in dt_bias [[buffer(3)]], bytes_in a_log [[buffer(4)]], device uchar* st [[buffer(5)]],
                       bytes_in slots [[buffer(6)]], bytes_in lens [[buffer(7)]], bytes_in snaps [[buffer(8)]],
                       device uchar* out [[buffer(9)]], bytes_in parents [[buffer(10)]], bytes_in pqkv [[buffer(11)]],
                       bytes_in palpha [[buffer(12)]], bytes_in pbeta [[buffer(13)]], bytes_in plens [[buffer(14)]],
                       bytes_in prows [[buffer(15)]], bytes_in norm_w [[buffer(16)]], bytes_in z [[buffer(17)]],
                       constant gdn_args& a [[buffer(18)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint E = HD / 32, C = GDN_FEW_ROWS, F = 2, ROWS = HD / GDN_FEW_SPLIT, BATCHES = ROWS / (GDN_FEW_SG * F);
  static_assert(!NG || GDN_FEW_SPLIT == 1, "the gated norm needs the whole head in one threadgroup");
  constexpr uint PS = PC > 0 ? PC : 1;  // the pending arrays' rows (one unused row without pending rows)
  static_assert(BATCHES > 0 && BATCHES * GDN_FEW_SG * F * GDN_FEW_SPLIT == HD, "whole row pairs a simdgroup");
  static_assert(C % GDN_FEW_SG == 0 && (PC == 0 || PS % GDN_FEW_SG == 0), "whole prologue rows a simdgroup");
  // 3 C HD halves and 5 C words: 6,304 bytes at HD 128 and C 8 (shader validation counts it twice against 32 KB);
  // with PC 8 also 2 PC HD halves and 3 PC words, 10,496 bytes.
  threadgroup half tq[C][HD], tk[C][HD], tv[C][HD];
  threadgroup float tqi[C], tki[C], tgate[C], tb[C];
  threadgroup int tsnap[C];
  threadgroup half pk[PS][HD], pv[PS][HD];
  threadgroup float pki[PS], pgate[PS], pb[PS];
  const uint h = tg.y, s = tg.z, kq = h % a.k_heads, jt = tg.x * ROWS;
  const uint r0 = gdn_first_row(lens, a, s), len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  const uint2 pend = PC > 0 ? gdn_pending(plens, a, s) : uint2(0, 0);
  if (len == 0 && pend.y == 0) return;  // the whole threadgroup, before any barrier
  const u64 head = (u64(h) * HD + jt) * HD;  // floats from a slot's start to row jt of h's matrix
  device float* live = (device float*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs) + head;
  const float dt = at<float>(dt_bias, a.dt_rs, h), av = at<float>(a_log, a.a_rs, h);
  // A tree call's kept row, and whether the sequence is a chain of one chunk with its pending rows staged in one go
  // (the same for the whole threadgroup).
  const int keep = a.tree ? gdn_keep(snaps, a, s) : -1;
  bool chain = len <= C && len > 0 && pend.y <= PC;
  for (uint t = 0; a.tree && chain && t < len; ++t) chain = gdn_parent(parents, a, r0, t) == int(t) - 1;
  if (a.tree && !chain) {  // before any barrier, as the whole threadgroup takes it
    for (uint j = sg; j < ROWS; j += GDN_FEW_SG)
      gdn_tree_row(qkv, alpha, beta, parents, live + u64(j) * HD, out, a, r0, len, keep, h, kq, jt + j, dt, av,
                   lane, pqkv, palpha, pbeta, prows, pend);
    if (NG) gdn_few_norm_gate<HD>(out, norm_w, z, a, r0, len, h, sg, lane);
    return;
  }
  // The pending rows' prologue: row t on simdgroup t % GDN_FEW_SG, a simdgroup past them computing the last again and
  // writing none of it (as the chunks' prologue below). Its barrier is the first chunk's.
  for (uint p = 0; PC > 0 && pend.y > 0 && p < PS / GDN_FEW_SG; ++p) {
    const uint t = p * GDN_FEW_SG + sg, r = gdn_pending_row(prows, a, pend.x, min(t, pend.y - 1));
    device const half* row = (device const half*)(pqkv + u64(r) * a.pending_in_rs);
    half kh[E], vh[E];
    float kk = 0;
#pragma unroll
    for (uint e = 0; e < E; ++e) {
      kh[e] = row[(a.k_heads + kq) * HD + 32 * e + lane];
      vh[e] = row[(2 * a.k_heads + h) * HD + 32 * e + lane];
      const float k = float(kh[e]);
      kk += k * k;
    }
    const float ki = 1.0f / sqrt(simd_sum(kk) + a.eps);
    const float x = at<float>(palpha + u64(r) * a.pending_alpha_rs, 4, h) + dt;
    const float gate = exp((x > 20.0f ? x : log(1.0f + exp(x))) * av);
    const float b = 1.0f / (1.0f + exp(-at<float>(pbeta + u64(r) * a.pending_beta_rs, 4, h)));
    if (t < pend.y) {
#pragma unroll
      for (uint e = 0; e < E; ++e) {
        pk[t][32 * e + lane] = kh[e];
        pv[t][32 * e + lane] = vh[e];
      }
      if (lane == 0) {
        pki[t] = ki;
        pgate[t] = gate;
        pb[t] = b;
      }
    }
  }
  for (uint c0 = 0; c0 < len; c0 += C) {
    const uint n = min(C, len - c0);
    // The prologue: row t of the chunk on simdgroup t % GDN_FEW_SG. A simdgroup past the chunk's rows computes its
    // last row again and writes none of it, as Splash's prologue does (skipping that work miscompiled on Apple9).
    for (uint p = 0; p < C / GDN_FEW_SG; ++p) {
      const uint t = p * GDN_FEW_SG + sg, r = r0 + c0 + min(t, n - 1);
      device const half* row = (device const half*)(qkv + u64(r) * a.in_rs);
      half qh[E], kh[E], vh[E];
      float qq = 0, kk = 0;
#pragma unroll
      for (uint e = 0; e < E; ++e) {
        qh[e] = row[kq * HD + 32 * e + lane];
        kh[e] = row[(a.k_heads + kq) * HD + 32 * e + lane];
        vh[e] = row[(2 * a.k_heads + h) * HD + 32 * e + lane];
        const float q = float(qh[e]), k = float(kh[e]);
        qq += q * q;
        kk += k * k;
      }
      const float qi = 1.0f / sqrt(simd_sum(qq) + a.eps), ki = 1.0f / sqrt(simd_sum(kk) + a.eps);
      const float x = at<float>(alpha + u64(r) * a.alpha_rs, 4, h) + dt;
      const float gate = exp((x > 20.0f ? x : log(1.0f + exp(x))) * av);
      const float b = 1.0f / (1.0f + exp(-at<float>(beta + u64(r) * a.beta_rs, 4, h)));
      if (t < n) {
#pragma unroll
        for (uint e = 0; e < E; ++e) {
          tq[t][32 * e + lane] = qh[e];
          tk[t][32 * e + lane] = kh[e];
          tv[t][32 * e + lane] = vh[e];
        }
        if (lane == 0) {
          tqi[t] = qi;
          tki[t] = ki;
          tgate[t] = gate;
          tb[t] = b;
          tsnap[t] = a.has_snaps ? at<int>(snaps, a.snaps_rs, r) : -1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The scan: batch i's rows of M are jt + j0 and jt + j0 + 1, j0 = (i GDN_FEW_SG + sg) F.
    float m[F][E], nx[F][E] = {};
#pragma unroll
    for (uint j = 0; j < F; ++j)
#pragma unroll
      for (uint e = 0; e < E; ++e) m[j][e] = live[(sg * F + j) * HD + 32 * e + lane];
    for (uint i = 0; i < BATCHES; ++i) {
      const uint j0 = (i * GDN_FEW_SG + sg) * F;
      if (i + 1 < BATCHES) {
        const uint j1 = j0 + GDN_FEW_SG * F;
#pragma unroll
        for (uint j = 0; j < F; ++j)
#pragma unroll
          for (uint e = 0; e < E; ++e) nx[j][e] = live[(j1 + j) * HD + 32 * e + lane];
      }
      // The pending rows (before the first chunk: a fold's sequence has no other), gdn_fold_step's arithmetic on these
      // rows of M, which the slot then holds.
      const uint folds = PC > 0 && c0 == 0 ? pend.y : 0;
      for (uint t = 0; t < folds; ++t) {
        float k[E];
        const float ki = pki[t], gate = pgate[t], b = pb[t];
#pragma unroll
        for (uint e = 0; e < E; ++e) k[e] = float(pk[t][32 * e + lane]);
#pragma unroll
        for (uint e = 0; e < E; ++e) k[e] *= ki;
        float mk[F];
#pragma unroll
        for (uint j = 0; j < F; ++j) {
          mk[j] = 0;
#pragma unroll
          for (uint e = 0; e < E; ++e) {
            m[j][e] *= gate;
            mk[j] += m[j][e] * k[e];
          }
          mk[j] = simd_sum(mk[j]);
        }
#pragma unroll
        for (uint j = 0; j < F; ++j) {
          const float d = (float(pv[t][jt + j0 + j]) - mk[j]) * b;
#pragma unroll
          for (uint e = 0; e < E; ++e) m[j][e] += d * k[e];
        }
      }
      if (folds > 0) {
#pragma unroll
        for (uint j = 0; j < F; ++j)
#pragma unroll
          for (uint e = 0; e < E; ++e) live[(j0 + j) * HD + 32 * e + lane] = m[j][e];
      }
      for (uint t = 0; t < n; ++t) {
        // gdn_step's arithmetic, its q and k from the prologue's halves and norms.
        float q[E], k[E];
        const float qi = tqi[t], ki = tki[t], gate = tgate[t], b = tb[t];
#pragma unroll
        for (uint e = 0; e < E; ++e) {
          q[e] = float(tq[t][32 * e + lane]);
          k[e] = float(tk[t][32 * e + lane]);
        }
#pragma unroll
        for (uint e = 0; e < E; ++e) q[e] *= qi, k[e] *= ki;
        float mk[F], o[F];
#pragma unroll
        for (uint j = 0; j < F; ++j) {
          mk[j] = 0;
#pragma unroll
          for (uint e = 0; e < E; ++e) {
            m[j][e] *= gate;
            mk[j] += m[j][e] * k[e];
          }
          mk[j] = simd_sum(mk[j]);
        }
#pragma unroll
        for (uint j = 0; j < F; ++j) {
          const float d = (float(tv[t][jt + j0 + j]) - mk[j]) * b;
          float mq = 0;
#pragma unroll
          for (uint e = 0; e < E; ++e) {
            m[j][e] += d * k[e];
            mq += m[j][e] * q[e];
          }
          o[j] = simd_sum(mq) * a.scale;
        }
        gdn_out<F>(o, out, a, r0 + c0 + t, h, jt + j0, lane);
        // A tree call's kept row writes the live slot (one chunk: nothing later reads it back); a snapshot its slot.
        const int snap = a.tree ? (int(c0 + t) == keep ? -2 : -1) : tsnap[t];
        if (snap != -1) {
          device float* dst = snap == -2 ? live : (device float*)(st + u64(uint(snap)) * a.state_rs) + head;
#pragma unroll
          for (uint j = 0; j < F; ++j)
#pragma unroll
            for (uint e = 0; e < E; ++e) dst[(j0 + j) * HD + 32 * e + lane] = m[j][e];
        }
      }
#pragma unroll
      for (uint j = 0; j < F; ++j)
#pragma unroll
        for (uint e = 0; e < E; ++e) {
          if (!a.tree) live[(j0 + j) * HD + 32 * e + lane] = m[j][e];
          m[j][e] = nx[j][e];
        }
    }
    // The next chunk's prologue overwrites what this one's scan reads.
    if (c0 + C < len) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (NG) gdn_few_norm_gate<HD>(out, norm_w, z, a, r0, len, h, sg, lane);
}

// Element col of chunk row i (sequence row r + i) of qkv, 0 past the chunk's n rows.
static inline float gdn_in(bytes_in qkv, u64 rs, uint r, uint i, uint n, uint col) {
  return i < n ? float(((device const half*)(qkv + u64(r + i) * rs))[col]) : 0.0f;
}
#define GDN_AT(T, i) (T).thread_elements()[i]
// exp of the log decays of rows lo .. hi of a chunk (1 for none), summed apiece: a difference of prefix sums
// would let a huge earlier decay round a later one away (-1e8 - log 2 is -1e8 in f32).
static inline float gdn_decay(threadgroup const float* gl, uint lo, uint hi) {
  float s = 0;
  for (uint i = lo; i <= hi; ++i) s += gl[i];
  return exp(s);
}

// The vv_gdn_chunk adaptation below includes material from Apple MLX.
/*
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
/// gdn for prefill, 8 rows at a time: MLX's gated_delta_fused_chunk (mlx/backend/metal/kernels/
/// gated_delta_update.h, Copyright 2023 Apple Inc., MIT), on larch's layout. Threadgroup (row group, v head
/// h, sequence s) of GDN_SG simdgroups; each holds 8 rows j0 .. of h's matrix M as HD / 8 transposed 8x8
/// simdgroup tiles (k index by row j). Per chunk of n <= 8 rows (a chunk also ends after a snapshot row, so every
/// snapshot sees its own row's state), with q and k l2-normalised, g the rows' log decays and G their prefix sums:
/// T = (I + strictly-lower(diag(b) K K^T))^-1 by its Neumann series (nilpotent: 2 squarings reach the 7th power),
/// delta = (G-decayed T) (b V) - e^G T (b K) M0^T, out = (G-decayed lower(Q K^T)) delta + e^G Q M0^T, then
/// M = e^G_n M0 + delta^T (e^(G_n - G) K). The same recurrence as vv_gdn, summed in another order.
template <uint HD>
kernel void vv_gdn_chunk(bytes_in qkv [[buffer(0)]], bytes_in alpha [[buffer(1)]], bytes_in beta [[buffer(2)]],
                         bytes_in dt_bias [[buffer(3)]], bytes_in a_log [[buffer(4)]], device uchar* st [[buffer(5)]],
                         bytes_in slots [[buffer(6)]], bytes_in lens [[buffer(7)]], bytes_in snaps [[buffer(8)]],
                         device uchar* out [[buffer(9)]], constant gdn_args& a [[buffer(10)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 8, KT = HD / 8;
  threadgroup float vals[GDN_SG][4][C];  // per simdgroup: log decay, 1 / |k|, scale / |q| and b of the chunk's rows
  threadgroup float* G = vals[sg][0];
  threadgroup float* KI = vals[sg][1];
  threadgroup float* QI = vals[sg][2];
  threadgroup float* B = vals[sg][3];
  const uint h = tg.y, s = tg.z, kq = h % a.k_heads, j0 = (tg.x * GDN_SG + sg) * 8;
  if (j0 >= HD) return;  // the whole simdgroup
  const ushort fm = mma_fm(ushort(lane)), fn = mma_fn(ushort(lane));
  const uint qoff = kq * HD, koff = (a.k_heads + kq) * HD, voff = (2 * a.k_heads + h) * HD + j0;
  const uint r0 = gdn_first_row(lens, a, s), len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  const u64 head = (u64(h) * HD + j0) * HD;
  device float* live = (device float*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs) + head;
  simdgroup_float8x8 S[KT];
#pragma clang loop unroll(full)
  for (uint kk = 0; kk < KT; ++kk) simdgroup_load(S[kk], live + 8 * kk, HD, ulong2(0, 0), true);
  simdgroup_float8x8 I = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  GDN_AT(I, 0) = fm == fn ? 1.0f : 0.0f;
  GDN_AT(I, 1) = fm == fn + 1 ? 1.0f : 0.0f;
  const float dt = at<float>(dt_bias, a.dt_rs, h), av = at<float>(a_log, a.a_rs, h);
  for (uint t = 0; t < len;) {
    const uint r = r0 + t;
    uint n = min(C, len - t);
    if (a.has_snaps) {
      const int snap = lane < n ? at<int>(snaps, a.snaps_rs, r + lane) : -1;
      const uint first = simd_min(snap >= 0 ? lane : C);
      if (first < n) n = first + 1;
    }
    // The rows' norms (all lanes, a row at a time), then lane i < n's log decay and b.
    float qi = 0, ki = 0, gl = 0, bl = 0;
    for (uint i = 0; i < n; ++i) {
      device const half* row = (device const half*)(qkv + u64(r + i) * a.in_rs);
      float qq = 0, kk = 0;
      for (uint e = lane; e < HD; e += 32) {
        const float q = float(row[qoff + e]), k = float(row[koff + e]);
        qq += q * q;
        kk += k * k;
      }
      qq = simd_sum(qq);
      kk = simd_sum(kk);
      if (lane == i) {
        qi = a.scale / sqrt(qq + a.eps);
        ki = 1.0f / sqrt(kk + a.eps);
      }
    }
    if (lane < n) {
      const float x = at<float>(alpha + u64(r + lane) * a.alpha_rs, 4, h) + dt;
      gl = (x > 20.0f ? x : log(1.0f + exp(x))) * av;
      bl = 1.0f / (1.0f + exp(-at<float>(beta + u64(r + lane) * a.beta_rs, 4, h)));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the last chunk's reads are done
    if (lane < C) {
      G[lane] = gl;
      KI[lane] = ki;
      QI[lane] = qi;
      B[lane] = bl;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float g_fm = gdn_decay(G, 0, fm), g_fmfn = gdn_decay(G, fn + 1, fm), g_fmfn1 = gdn_decay(G, fn + 2, fm);
    const float g_cfn = gdn_decay(G, fn + 1, C - 1), g_cfn1 = gdn_decay(G, fn + 2, C - 1);
    const float g_c = gdn_decay(G, 0, C - 1);
    const float b_fm = B[fm];
    simdgroup_float8x8 K, KTt, Q, V, W, U, WS, D, QK, O, KD, tmp, T, P;
    // K: rows by row of the chunk; KTt: the same transposed.
#define GDN_LOAD_K(kk)                                                                   \
  GDN_AT(K, 0) = gdn_in(qkv, a.in_rs, r, fm, n, koff + 8 * (kk) + fn) * KI[fm];          \
  GDN_AT(K, 1) = gdn_in(qkv, a.in_rs, r, fm, n, koff + 8 * (kk) + fn + 1) * KI[fm];
#define GDN_LOAD_KT(kk)                                                                  \
  GDN_AT(KTt, 0) = gdn_in(qkv, a.in_rs, r, fn, n, koff + 8 * (kk) + fm) * KI[fn];        \
  GDN_AT(KTt, 1) = gdn_in(qkv, a.in_rs, r, fn + 1, n, koff + 8 * (kk) + fm) * KI[fn + 1];
    simdgroup_float8x8 KK = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
    for (uint kk = 0; kk < KT; ++kk) {
      GDN_LOAD_K(kk)
      GDN_LOAD_KT(kk)
      simdgroup_multiply_accumulate(KK, K, KTt, KK);
    }
    // P = strictly-lower(diag(b) K K^T); T = (I - P)(I + P^2)(I + P^4) = (I + P)^-1.
    GDN_AT(P, 0) = fn < fm ? b_fm * GDN_AT(KK, 0) : 0.0f;
    GDN_AT(P, 1) = fn + 1 < fm ? b_fm * GDN_AT(KK, 1) : 0.0f;
    GDN_AT(T, 0) = GDN_AT(I, 0) - GDN_AT(P, 0);
    GDN_AT(T, 1) = GDN_AT(I, 1) - GDN_AT(P, 1);
#pragma clang loop unroll(full)
    for (uint step = 1; (1u << step) < C; ++step) {
      simdgroup_multiply(P, P, P);
      simdgroup_multiply_accumulate(T, T, P, T);
    }
    WS = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
    for (uint kk = 0; kk < KT; ++kk) {
      GDN_LOAD_K(kk)
      GDN_AT(K, 0) *= b_fm;
      GDN_AT(K, 1) *= b_fm;
      simdgroup_multiply(W, T, K);
      GDN_AT(W, 0) *= g_fm;
      GDN_AT(W, 1) *= g_fm;
      simdgroup_multiply_accumulate(WS, W, S[kk], WS);
    }
    GDN_AT(T, 0) *= fn > fm ? 0.0f : g_fmfn;
    GDN_AT(T, 1) *= fn + 1 > fm ? 0.0f : g_fmfn1;
    GDN_AT(V, 0) = gdn_in(qkv, a.in_rs, r, fm, n, voff + fn) * b_fm;
    GDN_AT(V, 1) = gdn_in(qkv, a.in_rs, r, fm, n, voff + fn + 1) * b_fm;
    simdgroup_multiply(U, T, V);
    GDN_AT(D, 0) = GDN_AT(U, 0) - GDN_AT(WS, 0);
    GDN_AT(D, 1) = GDN_AT(U, 1) - GDN_AT(WS, 1);
    tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    QK = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
    for (uint kk = 0; kk < KT; ++kk) {
      GDN_AT(Q, 0) = gdn_in(qkv, a.in_rs, r, fm, n, qoff + 8 * kk + fn) * QI[fm];
      GDN_AT(Q, 1) = gdn_in(qkv, a.in_rs, r, fm, n, qoff + 8 * kk + fn + 1) * QI[fm];
      GDN_LOAD_KT(kk)
      simdgroup_multiply_accumulate(QK, Q, KTt, QK);
      GDN_AT(Q, 0) *= g_fm;
      GDN_AT(Q, 1) *= g_fm;
      simdgroup_multiply_accumulate(tmp, Q, S[kk], tmp);
    }
    GDN_AT(QK, 0) *= fn > fm ? 0.0f : g_fmfn;
    GDN_AT(QK, 1) *= fn + 1 > fm ? 0.0f : g_fmfn1;
    simdgroup_multiply_accumulate(O, QK, D, tmp);
    if (fm < n) {
      device half* o = (device half*)(out + u64(r + fm) * a.out_rs) + h * HD + j0 + fn;
      o[0] = half(GDN_AT(O, 0));
      o[1] = half(GDN_AT(O, 1));
    }
#pragma clang loop unroll(full)
    for (uint kk = 0; kk < KT; ++kk) {
      GDN_LOAD_KT(kk)
      GDN_AT(KTt, 0) *= g_cfn;
      GDN_AT(KTt, 1) *= g_cfn1;
      simdgroup_multiply(KD, KTt, D);
      GDN_AT(S[kk], 0) = g_c * GDN_AT(S[kk], 0) + GDN_AT(KD, 0);
      GDN_AT(S[kk], 1) = g_c * GDN_AT(S[kk], 1) + GDN_AT(KD, 1);
    }
#undef GDN_LOAD_K
#undef GDN_LOAD_KT
    if (a.has_snaps) {
      const int snap = at<int>(snaps, a.snaps_rs, r + n - 1);
      if (snap >= 0) {
        device float* d = (device float*)(st + u64(uint(snap)) * a.state_rs) + head;
#pragma clang loop unroll(full)
        for (uint kk = 0; kk < KT; ++kk) simdgroup_store(S[kk], d + 8 * kk, HD, ulong2(0, 0), true);
      }
    }
    t += n;
  }
#pragma clang loop unroll(full)
  for (uint kk = 0; kk < KT; ++kk) simdgroup_store(S[kk], live + 8 * kk, HD, ulong2(0, 0), true);
}
#undef GDN_AT

/// gdn for prefill on Splash's scan (runtime/metal/kernels/prefill/gdn.metal gdn_scan_prefill_phase at
/// SPLASH_GDN_SCAN_STATE_ROWS 16, SPLASH_GDN_SCAN_THREADS 128 and GdnScanBlock 16) under LARCH_METAL_GDN_SCAN, at
/// head_dim 128. Threadgroup (row group x, v head h, sequence s) of GDN_SCAN_SG simdgroups carries GDN_SCAN_ROWS rows
/// of h's matrix M in registers through all of the sequence's rows, a row at a time: vv_gdn's recurrence (M = e^g M,
/// m = M k, M += k (v - m) b, out = scale M q, with q and k l2-normalised). A lane holds 16 columns of one row of M,
/// so 8 lanes share a row and each dot product ends in 3 shuffles. Blocks of GDN_SCAN_BLOCK rows' q and k (f16, as
/// read), their norms, the group's v, the decays, b and the snapshot slots are staged in threadgroup memory while the
/// next block's are loaded into registers, so the chain of rows reads only threadgroup memory. A snapshot row stores
/// the group's rows of M after it, into its slot. Changed from Splash: larch's qkv rows and tiled heads (v head h
/// reads q and k head h % k_heads), the norms and gates computed here (Splash stages them in its prepare kernel), q and
/// k staged as f16 with their norms beside them (f32 stages would exceed the 16 KB shader validation allows), and
/// snapshots. Only the order of the sums differs from vv_gdn.
/// STAGE (LARCH_METAL_GDN_SCAN_STAGE): 0 sums the next block's norms and works its gates in fetch, right after
/// issuing its loads, so each block's chain of rows first waits for those loads, and every row of the chain scales
/// its k and q by their norms. 1 leaves fetch only loads (Splash's fetch) and does the norms and gates in stage,
/// after the block's chain, when the loads have long landed; k is staged as f32 already scaled by its norm (the
/// same product the chain made, so the same bits: 8 KB for k and 4 KB for q, still under 16 KB), and the norm is
/// taken from the row's first thread, as before. 2 is 1 with q also staged scaled, by its norm and the output scale,
/// rounded to f16 (Splash stages bf16): one more rounding of q, so not the same bits; llama.cpp parity decides it.
template <uint HD, uint STAGE>
kernel void vv_gdn_scan(bytes_in qkv [[buffer(0)]], bytes_in alpha [[buffer(1)]], bytes_in beta [[buffer(2)]],
                        bytes_in dt_bias [[buffer(3)]], bytes_in a_log [[buffer(4)]], device uchar* st [[buffer(5)]],
                        bytes_in slots [[buffer(6)]], bytes_in lens [[buffer(7)]], bytes_in snaps [[buffer(8)]],
                        device uchar* out [[buffer(9)]], constant gdn_args& a [[buffer(10)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint B = GDN_SCAN_BLOCK, R = GDN_SCAN_ROWS, NT = GDN_SCAN_SG * 32, W = 16, LR = HD / W;
  constexpr bool late = STAGE >= 1, q_scaled = STAGE >= 2;
  static_assert(STAGE <= 2, "LARCH_METAL_GDN_SCAN_STAGE is 0, 1 or 2");
  static_assert(R == GDN_SCAN_SG * (32 / LR), "the simdgroups cover the threadgroup's rows of M");
  static_assert(B * HD == NT * 16 && HD % 16 == 0, "each thread loads 2 x 8 of a block's q and k, 16 threads a row");
  static_assert(B * R == 32 * 8, "the first simdgroup loads the block's v, 8 a thread");
  threadgroup half4 tq4[B * HD / 4], tk4[late ? 1 : B * HD / 4];  // 4 + 4 KB at head_dim 128
  threadgroup float4 tkf[late ? B * HD / 4 : 1];                 // 8 KB at head_dim 128 (STAGE 1, 2)
  threadgroup float tv[B * R], tqi[B], tki[B], tgate[B], tb[B];
  threadgroup int tsnap[B];
  const uint h = tg.y, s = tg.z, kq = h % a.k_heads, tid = sg * 32 + lane;
  const uint r0 = gdn_first_row(lens, a, s), len = uint(max(at<int>(lens, a.lens_rs, s), 0));
  if (len == 0) return;  // the whole threadgroup, before any barrier
  // This lane's row jl of the group's (row j of M) and its columns col .. col + W - 1.
  const uint jl = sg * (32 / LR) + lane / LR, j = tg.x * R + jl, col = lane % LR * W;
  const u64 m_at = (u64(h) * HD + j) * HD + col;  // floats from a slot's start
  device float4* live = (device float4*)((device float*)(st + u64(uint(at<int>(slots, a.slots_rs, s))) * a.state_rs) +
                                         m_at);
  float4 m[W / 4];
#pragma unroll
  for (uint c = 0; c < W / 4; ++c) m[c] = live[c];
  const float dt = at<float>(dt_bias, a.dt_rs, h), av = at<float>(a_log, a.a_rs, h);
  // The next block's registers: thread tid's 8 q and 8 k of block row (n NT + tid) 8 / HD for n = 0, 1 and (STAGE 0)
  // their squares summed over the row's 16 threads; the first simdgroup's 8 v (block row tid 8 / R); thread tid < B's
  // decay and b (STAGE 0; from STAGE 1 the raw alpha and beta they come from) and snapshot slot. Rows past the
  // sequence keep what they held and are never read.
  half4 qf[2][2] = {}, kf[2][2] = {}, vf[2] = {};
  float qn[2] = {}, kn[2] = {}, gf = 0, bf = 0;
  int sf = -1;
  // The squares of thread tid's 8 q and 8 k of n, summed over the row's 16 threads (aligned lanes of one simdgroup).
  auto norms = [&](uint n) {
    float qq = 0, kk = 0;
#pragma unroll
    for (uint x = 0; x < 2; ++x) {
      const float4 q = float4(qf[n][x]), k = float4(kf[n][x]);
      qq += dot(q, q);
      kk += dot(k, k);
    }
#pragma unroll
    for (uint o = 1; o < 16; o <<= 1) {
      qq += simd_shuffle_xor(qq, ushort(o));
      kk += simd_shuffle_xor(kk, ushort(o));
    }
    qn[n] = qq;
    kn[n] = kk;
  };
  auto gates = [&](float x_alpha, float x_beta) {
    const float x = x_alpha + dt;
    gf = exp((x > 20.0f ? x : log(1.0f + exp(x))) * av);
    bf = 1.0f / (1.0f + exp(-x_beta));
  };
  auto fetch = [&](uint start) {
#pragma unroll
    for (uint n = 0; n < 2; ++n) {
      const uint e = (n * NT + tid) * 8, i = start + e / HD;
      if (i < len) {
        device const half* row = (device const half*)(qkv + u64(r0 + i) * a.in_rs) + e % HD;
#pragma unroll
        for (uint x = 0; x < 2; ++x) {
          qf[n][x] = half4(*(device const packed_half4*)(row + kq * HD + 4 * x));
          kf[n][x] = half4(*(device const packed_half4*)(row + (a.k_heads + kq) * HD + 4 * x));
        }
      }
      if (!late) norms(n);
    }
    if (tid < 32) {
      const uint e = tid * 8, i = start + e / R;
      if (i < len) {
        device const half* row = (device const half*)(qkv + u64(r0 + i) * a.in_rs) + (2 * a.k_heads + h) * HD +
                                 tg.x * R + e % R;
#pragma unroll
        for (uint x = 0; x < 2; ++x) vf[x] = half4(*(device const packed_half4*)(row + 4 * x));
      }
    }
    if (tid < B && start + tid < len) {
      const uint r = r0 + start + tid;
      const float xa = at<float>(alpha + u64(r) * a.alpha_rs, 4, h), xb = at<float>(beta + u64(r) * a.beta_rs, 4, h);
      if (late) {
        gf = xa;
        bf = xb;
      } else {
        gates(xa, xb);
      }
      sf = a.has_snaps ? at<int>(snaps, a.snaps_rs, r) : -1;
    }
  };
  auto stage = [&]() {
#pragma unroll
    for (uint n = 0; n < 2; ++n) {
      const uint e = (n * NT + tid) * 8;
      float qi = 0, ki = 0;
      if (late) {
        norms(n);
        // The row's norms as its first thread has them (each thread's shuffled sum may differ in the last bit).
        qi = 1.0f / sqrt(simd_shuffle(qn[n], ushort(lane & ~15u)) + a.eps);
        ki = 1.0f / sqrt(simd_shuffle(kn[n], ushort(lane & ~15u)) + a.eps);
      }
#pragma unroll
      for (uint x = 0; x < 2; ++x) {
        if (q_scaled)
          tq4[e / 4 + x] = half4(float4(qf[n][x]) * qi * a.scale);
        else
          tq4[e / 4 + x] = qf[n][x];
        if (late)
          tkf[e / 4 + x] = float4(kf[n][x]) * ki;
        else
          tk4[e / 4 + x] = kf[n][x];
      }
      if (tid % 16 == 0) {
        tqi[e / HD] = late ? qi : 1.0f / sqrt(qn[n] + a.eps);
        tki[e / HD] = late ? ki : 1.0f / sqrt(kn[n] + a.eps);
      }
    }
    if (tid < 32) {
#pragma unroll
      for (uint x = 0; x < 2; ++x)
#pragma unroll
        for (uint y = 0; y < 4; ++y) tv[tid * 8 + 4 * x + y] = float(vf[x][y]);
    }
    if (tid < B) {
      if (late) gates(gf, bf);  // gf and bf held the raw alpha and beta
      tgate[tid] = gf;
      tb[tid] = bf;
      tsnap[tid] = sf;
    }
  };
  fetch(0);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint start = 0; start < len; start += B) {
    const bool more = start + B < len;
    if (more) fetch(start + B);
    const uint count = min(B, len - start);
    for (uint t = 0; t < count; ++t) {
      const float gate = tgate[t], b = tb[t];
      float4 q[W / 4], k[W / 4];
#pragma unroll
      for (uint c = 0; c < W / 4; ++c) {
        q[c] = q_scaled ? float4(tq4[(t * HD + col) / 4 + c]) : float4(tq4[(t * HD + col) / 4 + c]) * tqi[t];
        k[c] = late ? tkf[(t * HD + col) / 4 + c] : float4(tk4[(t * HD + col) / 4 + c]) * tki[t];
      }
      float4 p = 0.0f;
#pragma unroll
      for (uint c = 0; c < W / 4; ++c) {
        m[c] *= gate;
        p = fma(m[c], k[c], p);
      }
      float mk = (p.x + p.y) + (p.z + p.w);
#pragma unroll
      for (uint o = 1; o < LR; o <<= 1) mk += simd_shuffle_xor(mk, ushort(o));
      const float d = (tv[t * R + jl] - mk) * b;
      p = 0.0f;
#pragma unroll
      for (uint c = 0; c < W / 4; ++c) {
        m[c] = fma(k[c], d, m[c]);
        p = fma(m[c], q[c], p);
      }
      float o = (p.x + p.y) + (p.z + p.w);
#pragma unroll
      for (uint x = 1; x < LR; x <<= 1) o += simd_shuffle_xor(o, ushort(x));
      if (lane % LR == 0)
        ((device half*)(out + u64(r0 + start + t) * a.out_rs))[h * HD + j] = half(q_scaled ? o : o * a.scale);
      const int snap = tsnap[t];
      if (snap >= 0) {
        device float4* d4 = (device float4*)((device float*)(st + u64(uint(snap)) * a.state_rs) + m_at);
#pragma unroll
        for (uint c = 0; c < W / 4; ++c) d4[c] = m[c];
      }
    }
    if (more) {  // every row of the block read before the next block's stage overwrites it
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#pragma unroll
  for (uint c = 0; c < W / 4; ++c) live[c] = m[c];
}

template [[host_name("vv_gdn")]] kernel decltype(vv_gdn<GDN_ROWS>) vv_gdn<GDN_ROWS>;
template [[host_name("vv_gdn1")]] kernel decltype(vv_gdn<1>) vv_gdn<1>;
template [[host_name("vv_gdn_chunk64")]] kernel decltype(vv_gdn_chunk<64>) vv_gdn_chunk<64>;
template [[host_name("vv_gdn_chunk128")]] kernel decltype(vv_gdn_chunk<128>) vv_gdn_chunk<128>;
template [[host_name("vv_gdn_scan128")]] kernel decltype(vv_gdn_scan<128, 0>) vv_gdn_scan<128, 0>;
template [[host_name("vv_gdn_scan128_s1")]] kernel decltype(vv_gdn_scan<128, 1>) vv_gdn_scan<128, 1>;
template [[host_name("vv_gdn_scan128_s2")]] kernel decltype(vv_gdn_scan<128, 2>) vv_gdn_scan<128, 2>;
template [[host_name("vv_gdn_few64")]] kernel decltype(vv_gdn_few<64, 0, false>) vv_gdn_few<64, 0, false>;
template [[host_name("vv_gdn_few128")]] kernel decltype(vv_gdn_few<128, 0, false>) vv_gdn_few<128, 0, false>;
template [[host_name("vv_gdn_few_fold64")]] kernel decltype(vv_gdn_few<64, GDN_FEW_ROWS, false>)
    vv_gdn_few<64, GDN_FEW_ROWS, false>;
template [[host_name("vv_gdn_few_fold128")]] kernel decltype(vv_gdn_few<128, GDN_FEW_ROWS, false>)
    vv_gdn_few<128, GDN_FEW_ROWS, false>;
template [[host_name("vv_gdn_few_fold_ng64")]] kernel decltype(vv_gdn_few<64, GDN_FEW_ROWS, true>)
    vv_gdn_few<64, GDN_FEW_ROWS, true>;
template [[host_name("vv_gdn_few_fold_ng128")]] kernel decltype(vv_gdn_few<128, GDN_FEW_ROWS, true>)
    vv_gdn_few<128, GDN_FEW_ROWS, true>;

// out = a + b, out may be a. rs0 a, rs1 b, rs2 out.
kernel void vv_add(bytes_in a_ [[buffer(0)]], bytes_in b [[buffer(1)]], device uchar* out [[buffer(2)]],
                   constant ew_args& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const float x = ((device const float*)(a_ + g.y * a.rs0))[g.x];
  ((device float*)(out + g.y * a.rs2))[g.x] = x + float(((device const half*)(b + g.y * a.rs1))[g.x]);
}

/// draft_conv, DFlash2's dynamic conv (larch.h): thread (channel c, block row r), in the reference's f32 order; an
/// f32 out (the residual) is added into, an f16 one written. With a.block (draft_conv_blocks) each block's first row
/// sees no row before.
kernel void vv_draft_conv(bytes_in x [[buffer(0)]], bytes_in dyn [[buffer(1)]], bytes_in base [[buffer(2)]],
                          device uchar* out [[buffer(3)]], constant draft_conv_args& a [[buffer(4)]],
                          uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, r = g.y, k = c / a.group;
  device const float* dr = (device const float*)(dyn + u64(r) * a.dyn_rs);
  device const float* b0 = (device const float*)(base + u64(a.t0) * a.base_rs);
  device const float* b1 = (device const float*)(base + u64(a.t0 + 1) * a.base_rs);
  float v = a.f32_out ? ((device const float*)(out + u64(r) * a.out_rs))[c] : 0.0f;
  v += float(((device const half*)(x + u64(r) * a.x_rs))[c]) * (b0[c] + dr[a.t0 * a.groups + k]);
  if (a.block ? r % a.block > 0 : r > 0) v += float(((device const half*)(x + u64(r - 1) * a.x_rs))[c]) * (b1[c] + dr[(a.t0 + 1) * a.groups + k]);
  if (a.f32_out)
    ((device float*)(out + u64(r) * a.out_rs))[c] = v;
  else
    ((device half*)(out + u64(r) * a.out_rs))[c] = half(v);
}

// Row r of k and v into slot slots[r] of the pool's layer (dense, cols = n_kv_heads * head_dim per slot);
// a negative slot skips the row. rs0 k, rs1 v, rs2 slots.
kernel void vv_kv_write(bytes_in k [[buffer(0)]], bytes_in v [[buffer(1)]], bytes_in slots [[buffer(2)]],
                        device half* kp [[buffer(3)]], device half* vp [[buffer(4)]], constant ew_args& a [[buffer(5)]],
                        uint2 g [[thread_position_in_grid]]) {
  const int s = at<int>(slots, a.rs2, g.y);
  if (s < 0) return;
  const u64 i = u64(s) * a.cols + g.x;
  kp[i] = ((device const half*)(k + g.y * a.rs0))[g.x];
  vp[i] = ((device const half*)(v + g.y * a.rs1))[g.x];
}

// The index of bits' k-th set bit (from 0), or 32 past its last.
inline uint nth_bit(uint bits, uint k) {
  for (uint i = 0; i < 32; ++i)
    if (bits >> i & 1) {
      if (k == 0) return i;
      --k;
    }
  return 32;
}

// kv_copy (larch.h ABI 11): thread (byte j, pair i, z) copies byte j of slot from[i] to slot to[i] in layer z / 2 of
// K (z even) or V. The host checks the geometry; the slots are device values, so one out of range copies nothing (the
// CPU reference refuses it), and the copies never overlap (larch.h), so their order is free.
kernel void vv_kv_copy(bytes_in from [[buffer(0)]], bytes_in to [[buffer(1)]], device uchar* kp [[buffer(2)]],
                       device uchar* vp [[buffer(3)]], constant kv_copy_args& a [[buffer(4)]],
                       uint3 g [[thread_position_in_grid]]) {
  const uint f = uint(at<int>(from, a.from_rs, g.y)), t = uint(at<int>(to, a.to_rs, g.y));
  if (f >= a.slots || t >= a.slots) return;
  device uchar* p = (g.z % 2 ? vp : kp) + u64(g.z / 2) * a.layer_bytes;
  p[u64(t) * a.row_bytes + g.x] = p[u64(f) * a.row_bytes + g.x];
}

// vv_kv_write into q8_0 pages (larch.h): thread (c, r) quantizes block c of row r's k and v into slot slots[r]; a
// negative slot skips the row. A slot row is cols / 32 blocks of 34 bytes. rs0 k, rs1 v, rs2 slots.
kernel void vv_kv_write_q8(bytes_in k [[buffer(0)]], bytes_in v [[buffer(1)]], bytes_in slots [[buffer(2)]],
                           device uchar* kp [[buffer(3)]], device uchar* vp [[buffer(4)]],
                           constant ew_args& a [[buffer(5)]], uint2 g [[thread_position_in_grid]]) {
  const int s = at<int>(slots, a.rs2, g.y);
  if (s < 0) return;
  const u64 b = (u64(s) * (a.cols / 32) + g.x) * 34;
  q8_block((device const half*)(k + g.y * a.rs0) + 32 * g.x, kp + b);
  q8_block((device const half*)(v + g.y * a.rs1) + 32 * g.x, vp + b);
}

// q8_0 pages to f16 pages for a prefill (llama.cpp's CUDA flash attention does the same before its f16 kernels):
// threadgroup (j, s) decodes block table[s][j] of the layer's K and V pages, as kv_pages<true> reads them, into the
// same block of the f16 pool k16 / v16 ([slot][kv_head][head_dim], one layer), so the f16 prefill kernel then runs on
// it with the same block table. Only blocks below the sequence's last position: start[s] + lens[s]. A block two
// sequences share decodes twice, to the same bytes. Each thread takes 32-value q8_0 blocks.
kernel void vv_kv_decode_q8(bytes_in kp [[buffer(0)]], bytes_in vp [[buffer(1)]], bytes_in bt [[buffer(2)]],
                            bytes_in lens [[buffer(3)]], bytes_in start [[buffer(4)]], device half* k16 [[buffer(5)]],
                            device half* v16 [[buffer(6)]], constant attn_args& a [[buffer(7)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint2 nt [[threads_per_threadgroup]]) {
  const uint s = tg.y, j = tg.x;
  const int len = at<int>(lens, a.lens_rs, s);
  if (len <= 0 || u64(j) * a.block_tokens >= u64(at<int>(start, a.start_rs, s)) + u64(len)) return;
  const u64 row = u64(a.kv_heads) * a.hd, base = u64(uint(((device const int*)(bt + s * a.bt_rs))[j])) * a.block_tokens * row;
  for (u64 i = tid; i < a.block_tokens * row / 32; i += nt.x) {
    const u64 v0 = base + 32 * i;
    const bytes_in kb = kp + v0 / 32 * 34, vb = vp + v0 / 32 * 34;
    const float ks = h16(kb), vs = h16(vb);
    for (uint c = 0; c < 32; ++c) {
      k16[v0 + c] = half(float(char(kb[2 + c])) * ks);
      v16[v0 + c] = half(float(char(vb[2 + c])) * vs);
    }
  }
}

// How attention reads a pool layer's pages (larch.h larch_kv_pool): kv_pages<false> f16, kv_pages<true> q8_0, whose
// slot row is (kv_heads * hd) / 32 blocks of an f16 scale and 32 int8 (hd a multiple of 32, which the host checks).
// load4 is 4 values from dim d (a multiple of 4) of kv head kvh at slot; q8_0's are q * d rounded to f16, as the
// reference decodes them. Decode reads the pages in place; a NAX prefill decodes the blocks it reads first
// (vv_kv_decode_q8).
template <bool Q8>
struct kv_pages;
template <>
struct kv_pages<false> {
  static float4 load4(bytes_in p, u64 slot, uint kvh, uint d, constant attn_args& a) {
    device const half* r = (device const half*)p + (slot * a.kv_heads + kvh) * a.hd;
    return float4(half4(*(device const packed_half4*)(r + d)));  // packed: larch.h promises 2-byte alignment only
  }
  static float load1(bytes_in p, u64 slot, uint kvh, uint d, constant attn_args& a) {
    return float(((device const half*)p)[(slot * a.kv_heads + kvh) * a.hd + d]);
  }
};
template <>
struct kv_pages<true> {
  static bytes_in block(bytes_in p, u64 slot, uint kvh, uint d, constant attn_args& a) {
    return p + ((slot * a.kv_heads + kvh) * a.hd + d) / 32 * 34;
  }
  // A value is the int8 times its f16 scale (exact in f32), rounded to f16: how larch.h reads q8_0 pages, as
  // llama.cpp's attention kernels do, so a decoded page is an f16 page.
  static float4 load4(bytes_in p, u64 slot, uint kvh, uint d, constant attn_args& a) {
    const bytes_in b = block(p, slot, kvh, d, a);
    return float4(half4(float4(char4(*(device const packed_char4*)(b + 2 + d % 32))) * h16(b)));
  }
  // Dims d .. d + 7 (d a multiple of 8, so one block's): one scale read for both halves.
  static void load8(bytes_in p, u64 slot, uint kvh, uint d, constant attn_args& a, thread float4& lo,
                    thread float4& hi) {
    const bytes_in b = block(p, slot, kvh, d, a);
    const float sc = h16(b);
    lo = float4(half4(float4(char4(*(device const packed_char4*)(b + 2 + d % 32))) * sc));
    hi = float4(half4(float4(char4(*(device const packed_char4*)(b + 6 + d % 32))) * sc));
  }
};
// attn_flash_sg's staging type: f16 pages stage as they are; decoded q8_0 values stage in f32, exactly the
// reference's decoded keys and values (an int8 times an f16 scale is exact in f32, not in f16).
template <bool Q8>
struct flash_stage {
  typedef half T;
};
template <>
struct flash_stage<true> {
  typedef float T;
};

// Lane l's accumulator slot i (0..7) holds dim acc_dim(i, l) of its head: 2 chunks of 128 dims, 4
// contiguous dims per lane, so a position's v row is one 4-wide load per lane.
inline uint acc_dim(uint i, uint lane) { return 128 * (i / 4) + 4 * lane + i % 4; }

// Plain attention's walk: index i is position i, which the row's block table places.
struct same_positions {
  uint operator()(uint i) const { return i; }
  uint of(uint, uint p0, ushort j) const { return p0 + j; }
  int block_of(uint p, device const int* table, uint bt) const { return table[p / bt]; }
  uint off(uint p, uint bt) const { return p % bt; }
};

// A draft tree row's walk (vv_attn_split_tree): index i < ts is position i, and index ts + k is position ts + the
// k-th set bit of bits, so the row walks the positions it keeps in order, as decode would.
struct tree_positions {
  uint ts, bits;
  uint operator()(uint i) const { return i < ts ? i : ts + nth_bit(bits, i - ts); }
  uint of(uint p, uint, ushort j) const { return simd_shuffle(p, j); }
  int block_of(uint p, device const int* table, uint bt) const { return table[p / bt]; }
  uint off(uint p, uint bt) const { return p % bt; }
};

// The online softmax of up to ATTN_GROUP q heads that share kv head kvh (GQA) over positions [first, last)
// of one row's block table, 32 positions per step. Lane j scores position j for every head on its own (q
// from threadgroup memory, k summed in d order like the CPU reference), so each k and v row is read once
// for the group, and a step needs one simd_max and one simd_sum per head, not one per position. Head g's
// accumulator is acc[8 g .. 8 g + 7]. Loops over heads and slots have constant bounds, so every acc index
// is a constant and acc stays in registers. The walk's indexes are positions through `pos`: pos(i) is the i-th,
// pos.of(p, p0, j) the j-th of the step from index p0 where lane l holds position p (same_positions: the row's own),
// and pos.block_of(p, table, bt) and pos.off(p, bt) its pool block and offset in it (the block table's, except
// located_positions' slots).
// ponytail: always ATTN_GROUP heads (unused ones have q = 0): multi-head attention scores 4x and 3 or 7 q
// heads per kv head waste a quarter; give the group width a pipeline each when such a model's decode
// profile shows attention.
// Q8 reads q8_0 pages (kv_pages): each key block's 32 products sum before its scale multiplies them, which moves the
// score only by f32 rounding against the reference's decoded keys.
template <bool Q8, typename Positions = same_positions>
void attend_range(bytes_in kp, bytes_in vp, device const int* table, constant attn_args& a, uint kvh, uint lane,
                  threadgroup const half* qs, uint first, uint last, thread float* mx, thread float* sum,
                  thread float* acc, Positions pos = Positions()) {
  for (uint p0 = first; p0 < last; p0 += 32) {
    const uint n = min(32u, last - p0);
    uint p = 0;
    int block = 0;
    float s[ATTN_GROUP];
#pragma unroll
    for (uint g = 0; g < ATTN_GROUP; ++g) s[g] = -INFINITY;
    if (lane < n) {
      p = pos(p0 + lane);
      block = pos.block_of(p, table, a.block_tokens);
      const u64 slot = u64(uint(block)) * a.block_tokens + pos.off(p, a.block_tokens);
      float dot[ATTN_GROUP] = {};
      if (Q8) {
        for (uint d0 = 0; d0 < a.hd; d0 += 32) {
          const bytes_in kb = kv_pages<true>::block(kp, slot, kvh, d0, a);
          const float scale = h16(kb);
          float part[ATTN_GROUP] = {};
#pragma unroll
          for (uint d = 0; d < 32; d += 4) {  // each key value as kv_pages<true> reads it: rounded to f16
            const float4 k = float4(half4(float4(char4(*(device const packed_char4*)(kb + 2 + d))) * scale));
#pragma unroll
            for (uint g = 0; g < ATTN_GROUP; ++g) {
              const float4 q = float4(*(threadgroup const half4*)(qs + ATTN_MAX_HEAD_DIM * g + d0 + d));
              part[g] += q.x * k.x;
              part[g] += q.y * k.y;
              part[g] += q.z * k.z;
              part[g] += q.w * k.w;
            }
          }
#pragma unroll
          for (uint g = 0; g < ATTN_GROUP; ++g) dot[g] += part[g];
        }
      } else {
        device const half* kr = (device const half*)kp + (slot * a.kv_heads + kvh) * a.hd;
        uint d = 0;
#pragma unroll 4
        for (; d + 4 <= a.hd; d += 4) {  // packed: larch.h promises the pool 2-byte alignment only
          const float4 k = float4(half4(*(device const packed_half4*)(kr + d)));
#pragma unroll
          for (uint g = 0; g < ATTN_GROUP; ++g) {
            const float4 q = float4(*(threadgroup const half4*)(qs + ATTN_MAX_HEAD_DIM * g + d));
            dot[g] += q.x * k.x;
            dot[g] += q.y * k.y;
            dot[g] += q.z * k.z;
            dot[g] += q.w * k.w;
          }
        }
        for (; d < a.hd; ++d) {
          const float k = float(kr[d]);
#pragma unroll
          for (uint g = 0; g < ATTN_GROUP; ++g) dot[g] += float(qs[ATTN_MAX_HEAD_DIM * g + d]) * k;
        }
      }
#pragma unroll
      for (uint g = 0; g < ATTN_GROUP; ++g) s[g] = dot[g] * a.scale;
    }
    float e[ATTN_GROUP];
#pragma unroll
    for (uint g = 0; g < ATTN_GROUP; ++g) {
      const float nmx = max(mx[g], simd_max(s[g])), corr = exp(mx[g] - nmx);
      e[g] = lane < n ? exp(s[g] - nmx) : 0.0f;
      sum[g] = sum[g] * corr + simd_sum(e[g]);
#pragma unroll
      for (uint i = 0; i < 8; ++i) acc[8 * g + i] *= corr;
      mx[g] = nmx;
    }
#pragma unroll 4
    for (uint j = 0; j < n; ++j) {  // unrolled so several positions' v loads are in flight at once
      float ej[ATTN_GROUP];
#pragma unroll
      for (uint g = 0; g < ATTN_GROUP; ++g) ej[g] = simd_shuffle(e[g], ushort(j));
      const u64 slot = u64(uint(simd_shuffle(block, ushort(j)))) * a.block_tokens +
                       pos.off(pos.of(p, p0, ushort(j)), a.block_tokens);
#pragma unroll
      for (uint c = 0; c < 2; ++c) {
        const uint d = acc_dim(4 * c, lane);
        if (d + 4 <= a.hd) {
          const float4 v = kv_pages<Q8>::load4(vp, slot, kvh, d, a);
#pragma unroll
          for (uint g = 0; g < ATTN_GROUP; ++g) {
            acc[8 * g + 4 * c] += ej[g] * v.x;
            acc[8 * g + 4 * c + 1] += ej[g] * v.y;
            acc[8 * g + 4 * c + 2] += ej[g] * v.z;
            acc[8 * g + 4 * c + 3] += ej[g] * v.w;
          }
        } else if (!Q8) {  // q8_0's head_dim is a multiple of 32: no tail
#pragma unroll
          for (uint t = 0; t < 4; ++t) {
            if (d + t >= a.hd) break;
            const float v = kv_pages<false>::load1(vp, slot, kvh, d + t, a);
#pragma unroll
            for (uint g = 0; g < ATTN_GROUP; ++g) acc[8 * g + 4 * c + t] += ej[g] * v;
          }
        }
      }
    }
  }
}

// The simdgroup's q heads h0 .. h0 + ng - 1 of row r in threadgroup memory, ATTN_MAX_HEAD_DIM halves per
// head (q is f16, so nothing is rounded); the unused heads are zero.
void load_q(bytes_in q, constant attn_args& a, uint r, uint h0, uint ng, uint lane, threadgroup half* qs) {
  device const half* qr = (device const half*)(q + r * a.q_rs) + h0 * a.hd;
  for (uint g = 0; g < ATTN_GROUP; ++g)
    for (uint d = lane; d < a.hd; d += 32) qs[ATTN_MAX_HEAD_DIM * g + d] = g < ng ? qr[g * a.hd + d] : half(0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Simdgroup unit's kv head and q heads: a kv head's q heads in groups of ATTN_GROUP.
struct head_group {
  uint kvh, h0, ng;
  head_group(constant attn_args& a, uint unit) {
    const uint per_kv = a.heads / a.kv_heads, groups = (per_kv + ATTN_GROUP - 1) / ATTN_GROUP;
    kvh = unit / groups;
    h0 = kvh * per_kv + unit % groups * ATTN_GROUP;
    ng = min(uint(ATTN_GROUP), kvh * per_kv + per_kv - h0);
  }
};

// Split-K's share of (row r, q head hh, split): max, sum, then head_dim f32 accumulators.
device float* share(device float* partial, constant attn_args& a, uint r, uint hh, uint split) {
  return partial + ((u64(r) * a.heads + hh) * a.splits + split) * a.partial_stride;
}

// Attention, one-split decode and the prefill attn_flash does not take (backend.mm attend): one simdgroup per
// (head group, row). vv_attn reads f16 pages, vv_attn_q8 q8_0 ones.
template <bool Q8>
kernel void attn_one(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                     bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                     device uchar* out [[buffer(6)]], constant attn_args& a [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const head_group h(a, tg.x);
  const uint r = tg.y;
  uint s = r;
  int n;
  if (a.prefill) {  // row r is row r - first of sequence s, at position start[s] + r - first
    uint first = 0;
    for (s = 0; s + 1 < a.seqs && r >= first + uint(at<int>(lens, a.lens_rs, s)); ++s) first += at<int>(lens, a.lens_rs, s);
    n = at<int>(start, a.start_rs, s) + int(r - first) + 1;
  } else {
    n = at<int>(lens, a.lens_rs, r);
  }
  threadgroup half4 qs[ATTN_GROUP * ATTN_MAX_HEAD_DIM / 4];  // half4: attend_range reads q 4-wide
  float acc[8 * ATTN_GROUP] = {}, mx[ATTN_GROUP], sum[ATTN_GROUP] = {};
  for (uint g = 0; g < ATTN_GROUP; ++g) mx[g] = -INFINITY;
  load_q(q, a, r, h.h0, h.ng, lane, (threadgroup half*)qs);
  attend_range<Q8>(kp, vp, (device const int*)(bt + s * a.bt_rs), a, h.kvh, lane, (threadgroup const half*)qs, 0,
                   uint(max(n, 0)), mx, sum, acc);
#pragma unroll
  for (uint g = 0; g < ATTN_GROUP; ++g) {
    if (g >= h.ng) break;
    device half* o = (device half*)(out + r * a.out_rs) + (h.h0 + g) * a.hd;
#pragma unroll
    for (uint i = 0; i < 8; ++i)
      if (const uint d = acc_dim(i, lane); d < a.hd) o[d] = half(n > 0 ? acc[8 * g + i] / sum[g] : 0.0f);
  }
}

template [[host_name("vv_attn")]] kernel decltype(attn_one<false>) attn_one<false>;
template [[host_name("vv_attn_q8")]] kernel decltype(attn_one<true>) attn_one<true>;

// Prefill attention, flash style (FA2), on the tensor API. Threadgroup (tile, q head) takes ATTN_FLASH_ROWS
// consecutive q rows of one sequence (staged once as f16) and walks the positions they see one pool block
// (ATTN_FLASH_BLOCK slots, which for one kv head are kv_heads * hd halves apart) at a time, reading K and V in
// place: S = Q K^T and O += P V are MPP matmul2d with f32 accumulate, and the online softmax between them is f32
// through threadgroup memory (P is rounded to f16 for its multiply, which ops.cpp's attn_prefill tolerance allows).
// DK is head_dim rounded up to 64, 128 or 256 (in tiles of ATTN_FLASH_ROWS256 rows). Tile x counts the sequences'
// row tiles in order; the host launches an upper bound, and the tiles past the last return at once.
template <int DK>
kernel void attn_flash(bytes_in q [[buffer(0)]], device half* kp [[buffer(1)]], device half* vp [[buffer(2)]],
                       bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                       device uchar* out [[buffer(6)]], constant attn_args& a [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  // Q rows LQ halves apart, S rows LS floats, P rows LP halves; TPR threads share a softmax row.
  constexpr uint BR = DK > 128 ? ATTN_FLASH_ROWS256 : ATTN_FLASH_ROWS, BT = ATTN_FLASH_BLOCK, LQ = DK + 8;
  constexpr uint LS = BT + 1, LP = BT + 8, NT = ATTN_FLASH_SG * 32, TPR = NT / BR, CPT = BT / TPR;
  static_assert(NT % BR == 0 && BT % TPR == 0 && TPR <= 32, "a softmax row's threads are lanes of one simdgroup");
  uint t = tg.x, s = 0, first = 0, len = 0;
  for (; s < a.seqs; ++s, first += len, t -= (len + BR - 1) / BR) {
    len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (t < (len + BR - 1) / BR) break;
  }
  // Past the last tile, or past q's rows: lens that sum past them are a caller bug the host cannot see.
  if (s == a.seqs || first + t * BR >= a.q_rows) return;  // the whole threadgroup
  const uint j0 = t * BR, rows = min(min(BR, len - j0), a.q_rows - first - j0);
  const uint h = tg.y, kvh = h / (a.heads / a.kv_heads);
  const uint pos0 = uint(at<int>(start, a.start_rs, s)) + j0, end = pos0 + rows;  // the tile sees [0, end)
  device const int* table = (device const int*)(bt + s * a.bt_rs);

  threadgroup half4 qs4[BR * LQ / 4];
  threadgroup half* qs = (threadgroup half*)qs4;
  threadgroup float ss[BR * LS], rescale[BR];
  threadgroup half ps[BR * LP];
  threadgroup uint moved[2];  // by step parity: some row's max moved, so O needs its rescale
  if (tid == 0) moved[0] = moved[1] = 0;
  for (uint i = tid; i < BR * DK / 4; i += NT) {  // zero past the tile's rows and head_dim (a multiple of 8)
    const uint r = i / (DK / 4), d = i % (DK / 4) * 4;
    qs4[r * LQ / 4 + d / 4] = r < rows && d < a.hd
        ? half4(*(device const packed_half4*)((device const half*)(q + u64(first + j0 + r) * a.q_rs) + h * a.hd + d))
        : half4(0);
  }

  using dev_t = tensor<device half, dextents<int, 2>, tensor_inline>;
  using tg_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
  constexpr auto qk_desc = matmul2d_descriptor(BR, BT, static_cast<int>(dynamic_extent), false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_desc = matmul2d_descriptor(BR, DK, static_cast<int>(dynamic_extent), false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<ATTN_FLASH_SG>> qk;
  matmul2d<pv_desc, execution_simdgroups<ATTN_FLASH_SG>> pv;
  const tg_t qt(qs, dextents<int, 2>(int(a.hd), int(BR)), array<int, 2>({1, int(LQ)}));
  const int slot_rs = int(a.kv_heads * a.hd);  // halves between a kv head's consecutive slots
  auto o = pv.template get_destination_cooperative_tensor<tg_t, dev_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i)
    if (o.is_valid_element(i)) o[i] = 0.0f;
  // Thread (r, part) runs the softmax of row r, columns CPT part ..; a dead row (past the tile's rows) scores
  // 0 everywhere, which keeps its softmax finite whatever S holds there.
  const uint r = tid / TPR, part = tid % TPR, pos = pos0 + r;
  const bool live = r < rows;
  float m = -INFINITY, l = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p0 = 0, step = 0; p0 < end; p0 += BT, ++step) {
    const uint n = min(BT, end - p0);
    const u64 block = (u64(uint(table[p0 / BT])) * BT * a.kv_heads + kvh) * a.hd;
    const dev_t kt(kp + block, dextents<int, 2>(int(a.hd), int(n)), array<int, 2>({1, slot_rs}));
    auto sc = qk.template get_destination_cooperative_tensor<tg_t, dev_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) sc[i] = 0.0f;
    qk.run(qt, kt, sc);
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) {
        const auto at_i = sc.get_multidimensional_index(i);
        ss[at_i[1] * LS + at_i[0]] = sc[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) moved[(step + 1) % 2] = 0;  // the last step's reads of it are done
    float x[CPT], mx = -INFINITY;
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {  // columns past n are past end, so past every row's position
      const uint col = CPT * part + c;
      x[c] = !live ? 0.0f : p0 + col <= pos ? ss[r * LS + col] * a.scale : -INFINITY;
      mx = max(mx, x[c]);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) mx = max(mx, simd_shuffle_xor(mx, o_));
    const float mn = max(m, mx), corr = exp(m - mn);  // a live row sees position 0 on the first step: mn is finite
    float sum = 0;
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {
      const float e = exp(x[c] - mn);
      sum += e;
      ps[r * LP + CPT * part + c] = half(e);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) sum += simd_shuffle_xor(sum, o_);
    l = l * corr + sum;
    m = mn;
    if (part == 0) rescale[r] = corr;
    if (corr != 1.0f) moved[step % 2] = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (moved[step % 2]) {  // the same for the whole threadgroup; rarer as the rows' maxima settle
#pragma unroll
      for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] *= rescale[o.get_multidimensional_index(i)[1]];
    }
    const tg_t pt(ps, dextents<int, 2>(int(n), int(BR)), array<int, 2>({1, int(LP)}));
    const dev_t vt(vp + block, dextents<int, 2>(int(a.hd), int(n)), array<int, 2>({1, slot_rs}));
    pv.run(pt, vt, o);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // every thread's last read of rescale is done before l
  if (part == 0) rescale[r] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i) {
    if (!o.is_valid_element(i)) continue;
    const auto at_i = o.get_multidimensional_index(i);
    const uint row = uint(at_i[1]), d = uint(at_i[0]);
    if (row < rows && d < a.hd)
      ((device half*)(out + u64(first + j0 + row) * a.out_rs))[h * a.hd + d] = half(o[i] / rescale[row]);
  }
}
template [[host_name("vv_attn_flash64")]] kernel decltype(attn_flash<64>) attn_flash<64>;
template [[host_name("vv_attn_flash128")]] kernel decltype(attn_flash<128>) attn_flash<128>;
template [[host_name("vv_attn_flash256")]] kernel decltype(attn_flash<256>) attn_flash<256>;

// attn_flash over q8_0 pages (the tensor API, M5): the same tiles, grid and online softmax, with each pool block
// staged in threadgroup memory, since a q8_0 page is no f16 tensor. A decoded value is an f16 (kv_pages<true>), so K
// stages as it is read and S = Q K^T is one matmul a block, then V takes K's place. The NAX GPUs take
// vv_kv_decode_q8 and vv_attn_paged_nax instead (backend.mm attend); this kernel is the rest of the tensor path.
template <int DK>
kernel void attn_flash_q8(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                          bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                          device uchar* out [[buffer(6)]], constant attn_args& a [[buffer(7)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint BR = DK > 128 ? ATTN_FLASH_ROWS256 : ATTN_FLASH_ROWS, BT = ATTN_FLASH_BLOCK, LQ = DK + 8;
  constexpr uint LS = BT + 1, LP = BT + 8, NT = ATTN_FLASH_SG * 32, TPR = NT / BR, CPT = BT / TPR;
  static_assert(NT % BR == 0 && BT % TPR == 0 && TPR <= 32 && DK % 32 == 0, "attn_flash's tiles, whole blocks");
  uint t = tg.x, s = 0, first = 0, len = 0;
  for (; s < a.seqs; ++s, first += len, t -= (len + BR - 1) / BR) {
    len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (t < (len + BR - 1) / BR) break;
  }
  if (s == a.seqs || first + t * BR >= a.q_rows) return;  // the whole threadgroup
  const uint j0 = t * BR, rows = min(min(BR, len - j0), a.q_rows - first - j0);
  const uint h = tg.y, kvh = h / (a.heads / a.kv_heads);
  const uint pos0 = uint(at<int>(start, a.start_rs, s)) + j0, end = pos0 + rows;  // the tile sees [0, end)
  device const int* table = (device const int*)(bt + s * a.bt_rs);

  threadgroup half4 qs4[BR * LQ / 4];
  threadgroup half* qs = (threadgroup half*)qs4;
  threadgroup half4 cs4[BT * LQ / 4];  // a block's decoded keys, then its decoded V
  threadgroup half* cs = (threadgroup half*)cs4;
  threadgroup float ss[BR * LS], rescale[BR];
  threadgroup half ps[BR * LP];
  threadgroup uint moved[2];
  if (tid == 0) moved[0] = moved[1] = 0;
  for (uint i = tid; i < BR * DK / 4; i += NT) {  // zero past the tile's rows and head_dim
    const uint r = i / (DK / 4), d = i % (DK / 4) * 4;
    qs4[r * LQ / 4 + d / 4] = r < rows && d < a.hd
        ? half4(*(device const packed_half4*)((device const half*)(q + u64(first + j0 + r) * a.q_rs) + h * a.hd + d))
        : half4(0);
  }

  using tg_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
  constexpr auto qk_desc = matmul2d_descriptor(BR, BT, static_cast<int>(dynamic_extent), false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_desc = matmul2d_descriptor(BR, DK, static_cast<int>(dynamic_extent), false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<ATTN_FLASH_SG>> qk;
  matmul2d<pv_desc, execution_simdgroups<ATTN_FLASH_SG>> pv;
  const tg_t qt(qs, dextents<int, 2>(int(a.hd), int(BR)), array<int, 2>({1, int(LQ)}));
  auto o = pv.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i)
    if (o.is_valid_element(i)) o[i] = 0.0f;
  const uint r = tid / TPR, part = tid % TPR, pos = pos0 + r;
  const bool live = r < rows;
  float m = -INFINITY, l = 0;

  for (uint p0 = 0, step = 0; p0 < end; p0 += BT, ++step) {
    const uint n = min(BT, end - p0);
    const u64 slot0 = u64(uint(table[p0 / BT])) * BT;
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Q staged, or every simdgroup done with the last block's V
    for (uint i = tid; i < BT * DK / 8; i += NT) {    // 8 dims an item, within one block
      const uint j = i / (DK / 8), d = i % (DK / 8) * 8;
      float4 k0 = float4(0), k1 = float4(0);
      if (j < n && d < a.hd) kv_pages<true>::load8(kp, slot0 + j, kvh, d, a, k0, k1);
      cs4[(j * LQ + d) / 4] = half4(k0);  // exact: load8's values are f16
      cs4[(j * LQ + d) / 4 + 1] = half4(k1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sc = qk.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) sc[i] = 0.0f;
    const tg_t kt(cs, dextents<int, 2>(int(a.hd), int(n)), array<int, 2>({1, int(LQ)}));
    qk.run(qt, kt, sc);
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) {
        const auto at_i = sc.get_multidimensional_index(i);
        ss[at_i[1] * LS + at_i[0]] = sc[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // S stored, and every simdgroup done with K
    if (tid == 0) moved[(step + 1) % 2] = 0;
    for (uint i = tid; i < BT * DK / 8; i += NT) {  // V takes K's place, decoded
      const uint j = i / (DK / 8), d = i % (DK / 8) * 8;
      float4 v0 = float4(0), v1 = float4(0);
      if (j < n && d < a.hd) kv_pages<true>::load8(vp, slot0 + j, kvh, d, a, v0, v1);
      cs4[(j * LQ + d) / 4] = half4(v0);
      cs4[(j * LQ + d) / 4 + 1] = half4(v1);
    }
    float x[CPT], mx = -INFINITY;
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {  // columns past n are past end, so past every row's position
      const uint col = CPT * part + c;
      x[c] = !live ? 0.0f : p0 + col <= pos ? ss[r * LS + col] * a.scale : -INFINITY;
      mx = max(mx, x[c]);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) mx = max(mx, simd_shuffle_xor(mx, o_));
    const float mn = max(m, mx), corr = exp(m - mn);
    float sum = 0;
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {
      const float e = exp(x[c] - mn);
      sum += e;
      ps[r * LP + CPT * part + c] = half(e);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) sum += simd_shuffle_xor(sum, o_);
    l = l * corr + sum;
    m = mn;
    if (part == 0) rescale[r] = corr;
    if (corr != 1.0f) moved[step % 2] = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);  // P, rescale and V staged
    if (moved[step % 2]) {
#pragma unroll
      for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] *= rescale[o.get_multidimensional_index(i)[1]];
    }
    const tg_t pt(ps, dextents<int, 2>(int(n), int(BR)), array<int, 2>({1, int(LP)}));
    const tg_t vt(cs, dextents<int, 2>(int(a.hd), int(n)), array<int, 2>({1, int(LQ)}));
    pv.run(pt, vt, o);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // every thread's last read of rescale is done before l
  if (part == 0) rescale[r] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i) {
    if (!o.is_valid_element(i)) continue;
    const auto at_i = o.get_multidimensional_index(i);
    const uint row = uint(at_i[1]), d = uint(at_i[0]);
    if (row < rows && d < a.hd)
      ((device half*)(out + u64(first + j0 + row) * a.out_rs))[h * a.hd + d] = half(o[i] / rescale[row]);
  }
}
template [[host_name("vv_attn_flash64_q8")]] kernel decltype(attn_flash_q8<64>) attn_flash_q8<64>;
template [[host_name("vv_attn_flash128_q8")]] kernel decltype(attn_flash_q8<128>) attn_flash_q8<128>;
template [[host_name("vv_attn_flash256_q8")]] kernel decltype(attn_flash_q8<256>) attn_flash_q8<256>;

// Span attention, split-K on the tensor API: larch_attn at splits 0 or with a window (backend.mm attend_span), where
// rows need not match decode bit for bit (larch.h). Threadgroup (unit x split, tile): tile counts the sequences' tiles
// of RT = BR / ATTN_GROUP span rows in order (the host launches an upper bound, and the tiles past the last return at
// once); unit is a kv head's group of up to ATTN_GROUP q heads (head_group). Its BR fused rows are (span row j, head
// g) at j * ATTN_GROUP + g, so S = Q K^T and O += P V (MPP matmul2d with f32 accumulate, P rounded to f16 for its
// multiply as attn_flash's) read each pool block's K and V once for every row and head of the tile, as Splash's
// paged and draft attention do. Row j of sequence s sits at p = start[s] + j and keeps larch_attn's positions: those
// before start[s], then the span rows i <= j, or with a.masked those whose bit i its mask entry sets; with a.window
// only positions p' with p - p' < window. The split takes a contiguous share of the blocks the tile sees and writes
// vv_attn_split's partials (max, sum, unnormalised accumulators) for vv_attn_split_reduce. A block where a row sees
// no position leaves its state alone, so a row that sees nothing in a split leaves sum 0, which the reduce skips;
// a seen position's -Inf score is the softmax's, as decode's.
// A step takes up to RB blocks whose table entries follow each other (a draft cache's table is 0, 1, 2, ..., so its
// pages are one strided run), TW = RB * ATTN_FLASH_BLOCK positions, as Splash's draft attention takes 128 a step
// (draft_attention_split_phase): one score tile, softmax and P V product for all of them. S stays within 16 KB of
// threadgroup memory beside Q (shader validation doubles it, against 32 KB): each row's P overwrites the first half
// of its S row once the row's threads (lanes of one simdgroup) have read it, the step's rescale beside it, and S's
// columns rotate by TPR a row (thread part reads columns part, part + TPR, ...) so a simdgroup's reads mostly hit
// distinct banks.
template <int DK, uint RB>
kernel void attn_span(bytes_in q [[buffer(0)]], device half* kp [[buffer(1)]], device half* vp [[buffer(2)]],
                      bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                      device float* partial [[buffer(6)]], bytes_in mask [[buffer(7)]],
                      constant attn_args& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint2 tgs [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  // Q rows LQ halves apart, S rows LS floats (P rows 2 LS halves); TPR threads share a softmax row.
  constexpr uint BR = DK > 128 ? ATTN_FLASH_ROWS256 : ATTN_FLASH_ROWS, G = ATTN_GROUP, RT = BR / G;
  constexpr uint BT = ATTN_FLASH_BLOCK, TW = RB * BT, LQ = DK, LS = TW, NT = ATTN_FLASH_SG * 32;
  constexpr uint TPR = NT / BR, CPT = TW / TPR;
  static_assert(BR % G == 0 && NT % BR == 0 && TW % TPR == 0 && TPR <= 32 && CPT >= 2,
                "whole span rows a tile; a softmax row's threads are lanes of one simdgroup; P and the rescale fit S");
  const uint units = tgs.x / a.splits, split = tg.x / units;
  const head_group h(a, tg.x % units);
  uint t = tg.y, s = 0, first = 0, len = 0;
  for (; s < a.seqs; ++s, first += len, t -= (len + RT - 1) / RT) {
    len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (t < (len + RT - 1) / RT) break;
  }
  // Past the last tile, or past q's rows: lens that sum past them are a caller bug the host cannot see.
  if (s == a.seqs || first + t * RT >= a.q_rows) return;  // the whole threadgroup
  const uint j0 = t * RT, rows = min(min(RT, len - j0), a.q_rows - first - j0);
  const uint p_start = uint(at<int>(start, a.start_rs, s));
  // The tile sees [lo, hi): from its first row's window start to its last row's position (causal) or the span's end.
  const uint lo = a.window && p_start + j0 + 1 > a.window ? p_start + j0 + 1 - a.window : 0;
  const uint hi = p_start + (a.masked ? len : j0 + rows);
  const uint b0 = lo / BT, blocks = (hi + BT - 1) / BT - b0;
  // The splits that take at least a.split_blocks of the tile's blocks each share them; the rest stay empty.
  const uint used = a.split_blocks ? clamp(blocks / a.split_blocks, 1u, a.splits) : a.splits;
  const uint sb = split < used ? b0 + uint(u64(blocks) * split / used) : b0,
             se = split < used ? b0 + uint(u64(blocks) * (split + 1) / used) : b0;
  device const int* table = (device const int*)(bt + s * a.bt_rs);

  // Thread (r, part) runs the softmax of fused row r, columns part + TPR c; a dead row (past the tile's rows or the
  // unit's heads) sees nothing and is never written.
  const uint r = tid / TPR, part = tid % TPR, j = r / G, g = r % G;
  const bool live = j < rows && g < h.ng;
  const uint pos = p_start + j0 + j, row_lo = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
  const uint bits = live && a.masked
      ? uint(at<int>(mask, a.mask_rs, first + j0 + j)) & (len >= 32 ? ~0u : (1u << len) - 1) : 0u;
  device float* dst = share(partial, a, first + j0 + j, h.h0 + g, split);
  if (sb == se) {  // the same for the whole threadgroup: an empty share is sum 0
    if (live && part == 0) dst[1] = 0.0f;
    return;
  }

  threadgroup half4 qs4[BR * LQ / 4];
  threadgroup half* qs = (threadgroup half*)qs4;
  threadgroup float ss[BR * LS];
  threadgroup half* ps = (threadgroup half*)ss;  // row r's P: halves 2 LS r .., over the first half of its S row
  for (uint i = tid; i < BR * DK / 4; i += NT) {  // zero past the tile's rows, the unit's heads and head_dim
    const uint f = i / (DK / 4), d = i % (DK / 4) * 4, fj = f / G, fg = f % G;
    qs4[f * LQ / 4 + d / 4] = fj < rows && fg < h.ng && d < a.hd
        ? half4(*(device const packed_half4*)((device const half*)(q + u64(first + j0 + fj) * a.q_rs) +
                                              (h.h0 + fg) * a.hd + d))
        : half4(0);
  }

  using dev_t = tensor<device half, dextents<int, 2>, tensor_inline>;
  using tg_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
  constexpr auto qk_desc = matmul2d_descriptor(BR, TW, static_cast<int>(dynamic_extent), false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_desc = matmul2d_descriptor(BR, DK, static_cast<int>(dynamic_extent), false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<ATTN_FLASH_SG>> qk;
  matmul2d<pv_desc, execution_simdgroups<ATTN_FLASH_SG>> pv;
  const tg_t qt(qs, dextents<int, 2>(int(a.hd), int(BR)), array<int, 2>({1, int(LQ)}));
  const int slot_rs = int(a.kv_heads * a.hd);  // halves between a kv head's consecutive slots
  auto o = pv.template get_destination_cooperative_tensor<tg_t, dev_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i)
    if (o.is_valid_element(i)) o[i] = 0.0f;
  float m = -INFINITY, l = 0;
  const uint rot = TPR * r % TW;  // row r's S columns start rot floats into its row
  threadgroup_barrier(mem_flags::mem_threadgroup);  // Q staged

  for (uint b = sb; b < se;) {
    // This step's blocks: up to RB whose pages follow table[b]'s in the pool, so one strided K (and V) view holds
    // their n positions.
    uint nb = 1;
    while (nb < RB && b + nb < se && table[b + nb] == table[b] + int(nb)) ++nb;
    const uint p0 = b * BT, n = min(nb * BT, hi - p0);
    b += nb;
    const u64 block = (u64(uint(table[p0 / BT])) * BT * a.kv_heads + h.kvh) * a.hd;
    const dev_t kt(kp + block, dextents<int, 2>(int(a.hd), int(n)), array<int, 2>({1, slot_rs}));
    auto sc = qk.template get_destination_cooperative_tensor<tg_t, dev_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) sc[i] = 0.0f;
    qk.run(qt, kt, sc);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the last step's P V has read its P and rescale
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) {
        const auto at_i = sc.get_multidimensional_index(i);
        const uint row = uint(at_i[1]), col = uint(at_i[0]);
        ss[row * LS + (col + TPR * row) % TW] = sc[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x[CPT], mx = -INFINITY;
    uint any = 0;  // the row sees a position of this step
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {
      // i: the span row at pp, whose mask bit decides; causal rows see up to their own position, j0 + j in the span.
      const uint col = part + TPR * c, pp = p0 + col, i = pp - p_start;
      const bool seen = live && col < n && pp >= row_lo &&
                        (pp < p_start || (a.masked ? i < 32 && (bits >> i & 1) : pp <= pos));
      const uint at_s = col + rot;
      x[c] = seen ? ss[r * LS + (at_s < TW ? at_s : at_s - TW)] * a.scale : -INFINITY;
      any |= uint(seen);
      mx = max(mx, x[c]);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) {
      mx = max(mx, simd_shuffle_xor(mx, o_));
      any |= simd_shuffle_xor(any, o_);
    }
    const float mn = any ? max(m, mx) : m, corr = any ? exp(m - mn) : 1.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the row's threads have read its S before P overwrites it
    float sum = 0;
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {
      const float e = any ? exp(x[c] - mn) : 0.0f;
      sum += e;
      ps[r * 2 * LS + part + TPR * c] = half(e);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) sum += simd_shuffle_xor(sum, o_);
    l = l * corr + sum;
    m = mn;
    if (part == 0) ss[r * LS + TW / 2] = corr;  // the float past the row's P
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
      if (o.is_valid_element(i)) o[i] *= ss[uint(o.get_multidimensional_index(i)[1]) * LS + TW / 2];
    const tg_t pt(ps, dextents<int, 2>(int(n), int(BR)), array<int, 2>({1, int(2 * LS)}));
    const dev_t vt(vp + block, dextents<int, 2>(int(a.hd), int(n)), array<int, 2>({1, slot_rs}));
    pv.run(pt, vt, o);
  }
  if (live && part == 0) {
    dst[0] = m;
    dst[1] = l;
  }
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i) {
    if (!o.is_valid_element(i)) continue;
    const auto at_i = o.get_multidimensional_index(i);
    const uint row = uint(at_i[1]), d = uint(at_i[0]), rj = row / G, rg = row % G;
    if (rj < rows && rg < h.ng && d < a.hd) share(partial, a, first + j0 + rj, h.h0 + rg, split)[2 + d] = o[i];
  }
}
// _n: a block a step (LARCH_METAL_SPAN_WIDE=0), for A/B timing.
template [[host_name("vv_attn_span64")]] kernel decltype(attn_span<64, ATTN_SPAN_RUN>) attn_span<64, ATTN_SPAN_RUN>;
template [[host_name("vv_attn_span128")]] kernel decltype(attn_span<128, ATTN_SPAN_RUN>) attn_span<128, ATTN_SPAN_RUN>;
template [[host_name("vv_attn_span256")]] kernel decltype(attn_span<256, ATTN_SPAN_RUN>) attn_span<256, ATTN_SPAN_RUN>;
template [[host_name("vv_attn_span64_n")]] kernel decltype(attn_span<64, 1>) attn_span<64, 1>;
template [[host_name("vv_attn_span128_n")]] kernel decltype(attn_span<128, 1>) attn_span<128, 1>;
template [[host_name("vv_attn_span256_n")]] kernel decltype(attn_span<256, 1>) attn_span<256, 1>;

// attn_span over q8_0 pages (LARCH_METAL_SPAN_Q8): the same grid, tiles, splits, causal rows, masks, windows, softmax
// and partials, with each pool block staged in threadgroup memory as attn_flash_q8 stages it, since a q8_0 page is
// no f16 tensor: K decoded (an f16, kv_pages<true>), S = Q K^T on it, then V decoded in K's place for O += P V. So a
// span's rows and heads read each block once, where vv_attn_split_q8 reads it once a row. Splash's int8 pages hold one
// scale a token and kv head, which its scores and P take, so its products read int8 in place; a q8_0 scale is per 32
// dims and cannot leave the dot product. A block a step, as attn_flash_q8; the stage holds KH dims of the block's K a
// pass (S accumulates over DK / KH passes) and VR of its V rows a pass (O over BT / VR passes), so Q, S and the stage
// stay within the 16 KB of static threadgroup memory shader validation allows (it counts it twice against 32 KB):
// 13.3 KB at DK 256 (two passes each), 14.3 KB at 128 and 8.3 KB at 64 (one each).
template <int DK>
kernel void attn_span_q8(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                         bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                         device float* partial [[buffer(6)]], bytes_in mask [[buffer(7)]],
                         constant attn_args& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint2 tgs [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  // Q rows LQ halves apart, S rows LS floats (P rows 2 LS halves), a K pass's rows LK halves and a V pass's LV; TPR
  // threads share a softmax row.
  constexpr uint BR = DK > 128 ? ATTN_FLASH_ROWS256 : ATTN_FLASH_ROWS, G = ATTN_GROUP, RT = BR / G;
  constexpr uint BT = ATTN_FLASH_BLOCK, TW = BT, LQ = DK, LS = TW, NT = ATTN_FLASH_SG * 32;
  constexpr uint KH = DK > 128 ? 128 : DK, VR = DK > 128 ? BT / 2 : BT, LK = KH + 8, LV = DK + 8;
  constexpr uint TPR = NT / BR, CPT = TW / TPR, STAGE = BT * LK > VR * LV ? BT * LK : VR * LV;
  static_assert(BR % G == 0 && NT % BR == 0 && TW % TPR == 0 && TPR <= 32 && CPT >= 2 && DK % 32 == 0 &&
                    DK % KH == 0 && BT % VR == 0 && KH % 8 == 0,
                "whole span rows a tile; a softmax row's threads are lanes of one simdgroup; P and the rescale fit "
                "S; whole q8_0 blocks and whole passes");
  static_assert(2 * (BR * LQ + STAGE) + 4 * BR * LS <= 16384, "Q, S and the stage within 16 KB");
  const uint units = tgs.x / a.splits, split = tg.x / units;
  const head_group h(a, tg.x % units);
  uint t = tg.y, s = 0, first = 0, len = 0;
  for (; s < a.seqs; ++s, first += len, t -= (len + RT - 1) / RT) {
    len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (t < (len + RT - 1) / RT) break;
  }
  // Past the last tile, or past q's rows: lens that sum past them are a caller bug the host cannot see.
  if (s == a.seqs || first + t * RT >= a.q_rows) return;  // the whole threadgroup
  const uint j0 = t * RT, rows = min(min(RT, len - j0), a.q_rows - first - j0);
  const uint p_start = uint(at<int>(start, a.start_rs, s));
  // The tile sees [lo, hi): from its first row's window start to its last row's position (causal) or the span's end.
  const uint lo = a.window && p_start + j0 + 1 > a.window ? p_start + j0 + 1 - a.window : 0;
  const uint hi = p_start + (a.masked ? len : j0 + rows);
  const uint b0 = lo / BT, blocks = (hi + BT - 1) / BT - b0;
  // The splits that take at least a.split_blocks of the tile's blocks each share them; the rest stay empty.
  const uint used = a.split_blocks ? clamp(blocks / a.split_blocks, 1u, a.splits) : a.splits;
  const uint sb = split < used ? b0 + uint(u64(blocks) * split / used) : b0,
             se = split < used ? b0 + uint(u64(blocks) * (split + 1) / used) : b0;
  device const int* table = (device const int*)(bt + s * a.bt_rs);

  // Thread (r, part) runs the softmax of fused row r, columns part + TPR c; a dead row (past the tile's rows or the
  // unit's heads) sees nothing and is never written.
  const uint r = tid / TPR, part = tid % TPR, j = r / G, g = r % G;
  const bool live = j < rows && g < h.ng;
  const uint pos = p_start + j0 + j, row_lo = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
  const uint bits = live && a.masked
      ? uint(at<int>(mask, a.mask_rs, first + j0 + j)) & (len >= 32 ? ~0u : (1u << len) - 1) : 0u;
  device float* dst = share(partial, a, first + j0 + j, h.h0 + g, split);
  if (sb == se) {  // the same for the whole threadgroup: an empty share is sum 0
    if (live && part == 0) dst[1] = 0.0f;
    return;
  }

  threadgroup half4 qs4[BR * LQ / 4];
  threadgroup half* qs = (threadgroup half*)qs4;
  threadgroup float ss[BR * LS];
  threadgroup half* ps = (threadgroup half*)ss;  // row r's P: halves 2 LS r .., over the first half of its S row
  threadgroup half4 cs4[STAGE / 4];              // a pass of the block's decoded K, then of its decoded V
  threadgroup half* cs = (threadgroup half*)cs4;
  for (uint i = tid; i < BR * DK / 4; i += NT) {  // zero past the tile's rows, the unit's heads and head_dim
    const uint f = i / (DK / 4), d = i % (DK / 4) * 4, fj = f / G, fg = f % G;
    qs4[f * LQ / 4 + d / 4] = fj < rows && fg < h.ng && d < a.hd
        ? half4(*(device const packed_half4*)((device const half*)(q + u64(first + j0 + fj) * a.q_rs) +
                                              (h.h0 + fg) * a.hd + d))
        : half4(0);
  }

  using tg_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
  constexpr auto qk_desc = matmul2d_descriptor(BR, TW, static_cast<int>(dynamic_extent), false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_desc = matmul2d_descriptor(BR, DK, static_cast<int>(dynamic_extent), false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<ATTN_FLASH_SG>> qk;
  matmul2d<pv_desc, execution_simdgroups<ATTN_FLASH_SG>> pv;
  auto o = pv.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i)
    if (o.is_valid_element(i)) o[i] = 0.0f;
  float m = -INFINITY, l = 0;
  const uint rot = TPR * r % TW;  // row r's S columns start rot floats into its row

  for (uint b = sb; b < se; ++b) {
    const uint p0 = b * BT, n = min(BT, hi - p0);
    const u64 slot0 = u64(uint(table[b])) * BT;
    auto sc = qk.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) sc[i] = 0.0f;
    // S = Q K^T over head_dim in passes of KH dims (DK > 128: two; past head_dim, a pass's K and Q are zeros).
    for (uint d0 = 0; d0 < DK; d0 += KH) {
      // Q staged, or every simdgroup done with the stage: the last block's P V, or this block's last K pass.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < BT * KH / 8; i += NT) {  // 8 dims an item, within one q8_0 block
        const uint jj = i / (KH / 8), dd = i % (KH / 8) * 8, d = d0 + dd;
        float4 k0 = float4(0), k1 = float4(0);
        if (jj < n && d < a.hd) kv_pages<true>::load8(kp, slot0 + jj, h.kvh, d, a, k0, k1);
        cs4[(jj * LK + dd) / 4] = half4(k0);  // exact: load8's values are f16
        cs4[(jj * LK + dd) / 4 + 1] = half4(k1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const tg_t qt(qs + d0, dextents<int, 2>(int(KH), int(BR)), array<int, 2>({1, int(LQ)}));
      const tg_t kt(cs, dextents<int, 2>(int(KH), int(n)), array<int, 2>({1, int(LK)}));
      qk.run(qt, kt, sc);
    }
#pragma unroll
    for (uint16_t i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) {
        const auto at_i = sc.get_multidimensional_index(i);
        const uint row = uint(at_i[1]), col = uint(at_i[0]);
        ss[row * LS + (col + TPR * row) % TW] = sc[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // S stored, and every simdgroup done with K
    for (uint i = tid; i < VR * DK / 8; i += NT) {    // V's first VR rows take K's place, decoded
      const uint jj = i / (DK / 8), d = i % (DK / 8) * 8;
      float4 v0 = float4(0), v1 = float4(0);
      if (jj < n && d < a.hd) kv_pages<true>::load8(vp, slot0 + jj, h.kvh, d, a, v0, v1);
      cs4[(jj * LV + d) / 4] = half4(v0);
      cs4[(jj * LV + d) / 4 + 1] = half4(v1);
    }
    float x[CPT], mx = -INFINITY;
    uint any = 0;  // the row sees a position of this block
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {
      // i: the span row at pp, whose mask bit decides; causal rows see up to their own position, j0 + j in the span.
      const uint col = part + TPR * c, pp = p0 + col, i = pp - p_start;
      const bool seen = live && col < n && pp >= row_lo &&
                        (pp < p_start || (a.masked ? i < 32 && (bits >> i & 1) : pp <= pos));
      const uint at_s = col + rot;
      x[c] = seen ? ss[r * LS + (at_s < TW ? at_s : at_s - TW)] * a.scale : -INFINITY;
      any |= uint(seen);
      mx = max(mx, x[c]);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) {
      mx = max(mx, simd_shuffle_xor(mx, o_));
      any |= simd_shuffle_xor(any, o_);
    }
    const float mn = any ? max(m, mx) : m, corr = any ? exp(m - mn) : 1.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the row's threads have read its S before P overwrites it
    float sum = 0;
#pragma unroll
    for (uint c = 0; c < CPT; ++c) {
      const float e = any ? exp(x[c] - mn) : 0.0f;
      sum += e;
      ps[r * 2 * LS + part + TPR * c] = half(e);
    }
    for (ushort o_ = 1; o_ < TPR; o_ *= 2) sum += simd_shuffle_xor(sum, o_);
    l = l * corr + sum;
    m = mn;
    if (part == 0) ss[r * LS + TW / 2] = corr;  // the float past the row's P
    threadgroup_barrier(mem_flags::mem_threadgroup);  // P, the rescale and V's first rows staged
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
      if (o.is_valid_element(i)) o[i] *= ss[uint(o.get_multidimensional_index(i)[1]) * LS + TW / 2];
    // O += P V in passes of VR rows (DK > 128: two; a block's last pass may be short or, past n, absent).
    for (uint v0 = 0; v0 < n; v0 += VR) {
      if (v0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup done with the last pass's rows
        for (uint i = tid; i < VR * DK / 8; i += NT) {
          const uint jj = i / (DK / 8), d = i % (DK / 8) * 8;
          float4 w0 = float4(0), w1 = float4(0);
          if (v0 + jj < n && d < a.hd) kv_pages<true>::load8(vp, slot0 + v0 + jj, h.kvh, d, a, w0, w1);
          cs4[(jj * LV + d) / 4] = half4(w0);
          cs4[(jj * LV + d) / 4 + 1] = half4(w1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint nv = min(VR, n - v0);
      const tg_t pt(ps + v0, dextents<int, 2>(int(nv), int(BR)), array<int, 2>({1, int(2 * LS)}));
      const tg_t vt(cs, dextents<int, 2>(int(a.hd), int(nv)), array<int, 2>({1, int(LV)}));
      pv.run(pt, vt, o);
    }
  }
  if (live && part == 0) {
    dst[0] = m;
    dst[1] = l;
  }
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i) {
    if (!o.is_valid_element(i)) continue;
    const auto at_i = o.get_multidimensional_index(i);
    const uint row = uint(at_i[1]), d = uint(at_i[0]), rj = row / G, rg = row % G;
    if (rj < rows && rg < h.ng && d < a.hd) share(partial, a, first + j0 + rj, h.h0 + rg, split)[2 + d] = o[i];
  }
}
template [[host_name("vv_attn_span64_q8")]] kernel decltype(attn_span_q8<64>) attn_span_q8<64>;
template [[host_name("vv_attn_span128_q8")]] kernel decltype(attn_span_q8<128>) attn_span_q8<128>;
template [[host_name("vv_attn_span256_q8")]] kernel decltype(attn_span_q8<256>) attn_span_q8<256>;

// Prefill attention, flash style, on simdgroup matrices: attn_flash for the GPUs without the tensor API (M1 to M4,
// or LARCH_METAL_TENSOR=0), where vv_attn re-reads every earlier K and V row for each q row. Same tiles and grid:
// threadgroup (tile, q head) takes ATTN_FLASH_ROWS q rows of one sequence. Simdgroup g owns rows 8 g .. 8 g + 7 and
// keeps their Q (f16) and O (f32) in 8x8 matrices. Per pool block the threads stage its K and V slots in
// threadgroup memory, zero past the last slot the tile sees and past head_dim (so P's zeros never meet garbage
// rows), then each simdgroup on its own: S = Q K^T, the online softmax of its rows (4 lanes a row), O = diag(corr) O
// + P V. P is rounded to f16 for its multiply, as attn_flash does. Our CUDA attn_prefill_tc_k's shape. At DK 256
// (Qwen 3.5's full attention) K and V take turns in one block's space and Q's tile loads in two halves, which
// keeps the threadgroup memory near 16 KB.
// With Q8 it reads q8_0 pages: Q, K and V stage in f32 (flash_stage), so S and P V meet the decoded values (f16, as
// kv_pages<true> reads them) without a further rounding; threadgroup memory stays under 23 KB at each DK.
template <int DK, bool Q8>
kernel void attn_flash_sg(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                          bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                          device uchar* out [[buffer(6)]], constant attn_args& a [[buffer(7)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BR = ATTN_FLASH_ROWS, BT = ATTN_FLASH_BLOCK, L = DK + 8, LS = BT + 4, LP = BT + 8, D8 = DK / 8;
  constexpr uint NT = ATTN_FLASH_SG * 32;
  static_assert(BR == 8 * ATTN_FLASH_SG && BT == 16 && DK % 8 == 0, "a simdgroup's 8 rows, 4 lanes a row");
  constexpr bool SPLIT = DK > 128;                          // K, then V, through one block's space
  constexpr uint KVN = SPLIT ? BT : 2 * BT, QPASS = SPLIT ? 2 : 1, QR = BR / QPASS;  // Q's rows per pass
  uint t = tg.x, s = 0, first = 0, len = 0;
  for (; s < a.seqs; ++s, first += len, t -= (len + BR - 1) / BR) {
    len = uint(max(at<int>(lens, a.lens_rs, s), 0));
    if (t < (len + BR - 1) / BR) break;
  }
  if (s == a.seqs || first + t * BR >= a.q_rows) return;  // the whole threadgroup
  const uint j0 = t * BR, rows = min(min(BR, len - j0), a.q_rows - first - j0);
  const uint h = tg.y, kvh = h / (a.heads / a.kv_heads);
  const uint pos0 = uint(at<int>(start, a.start_rs, s)) + j0, end = pos0 + rows;  // the tile sees [0, end)
  device const int* table = (device const int*)(bt + s * a.bt_rs);

  typedef typename flash_stage<Q8>::T T;
  typedef vec<T, 4> T4;
  threadgroup T4 kv4[KVN * L / 4];  // a block's K slots then (not SPLIT) its V slots; Q's tile before the first
  threadgroup T* kvs = (threadgroup T*)kv4;
  threadgroup float sb[ATTN_FLASH_SG * 8 * LS];  // a simdgroup's 8 rows of S, then of O on the way out
  threadgroup half pb[ATTN_FLASH_SG * 8 * LP];   // a simdgroup's 8 rows of P
  threadgroup float db[ATTN_FLASH_SG * 64];      // a simdgroup's diag(corr), then diag(1 / l)
  threadgroup float* ss = sb + sg * 8 * LS;
  threadgroup half* ps = pb + sg * 8 * LP;
  threadgroup float* dg = db + sg * 64;
  static_assert(QR <= KVN, "a pass of Q's tile fits the K and V space");
  simdgroup_matrix<T, 8, 8> qm[D8];
  simdgroup_float8x8 om[D8];
  for (uint pass = 0; pass < QPASS; ++pass) {
    if (pass) threadgroup_barrier(mem_flags::mem_threadgroup);  // the last pass's simdgroups loaded their rows
    for (uint i = tid; i < QR * DK / 4; i += NT) {  // zero past the tile's rows and head_dim (a multiple of 8)
      const uint rp = i / (DK / 4), r = pass * QR + rp, d = i % (DK / 4) * 4;
      half4 v = half4(0);
      if (r < rows && d < a.hd)
        v = half4(*(device const packed_half4*)((device const half*)(q + u64(first + j0 + r) * a.q_rs) + h * a.hd + d));
      kv4[(rp * L + d) / 4] = T4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg / (ATTN_FLASH_SG / QPASS) == pass)
      for (uint d = 0; d < D8; ++d) simdgroup_load(qm[d], kvs + (8 * sg - pass * QR) * L + 8 * d, L);
  }
  for (uint i = lane; i < 64; i += 32) dg[i] = 0.0f;
  for (uint d = 0; d < D8; ++d) om[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  // Lane (rr, part) runs the softmax of row 8 sg + rr, columns 4 part .. 4 part + 3; a dead row (past the tile's
  // rows) scores 0 everywhere, which keeps its softmax finite.
  const uint rr = lane / 4, part = lane % 4, pos = pos0 + 8 * sg + rr;
  const bool live = 8 * sg + rr < rows;
  const uint slot_rs = a.kv_heads * a.hd;  // halves between a kv head's consecutive slots
  float m = -INFINITY, l = 0;
  for (uint p0 = 0; p0 < end; p0 += BT) {
    const uint n = min(BT, end - p0);
    const u64 slot0 = u64(uint(table[p0 / BT])) * BT, block = (slot0 * a.kv_heads + kvh) * a.hd;
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Q loaded, or every simdgroup done with the last block
    if (Q8) {  // 8 dims an item, within one block (head_dim is whole blocks): one scale read each
      for (uint i = tid; i < BT * DK / 8; i += NT) {
        const uint j = i / (DK / 8), d = i % (DK / 8) * 8;
        float4 k0 = float4(0), k1 = float4(0), v0 = float4(0), v1 = float4(0);
        if (j < n && d < a.hd) {
          kv_pages<true>::load8(kp, slot0 + j, kvh, d, a, k0, k1);
          if (!SPLIT) kv_pages<true>::load8(vp, slot0 + j, kvh, d, a, v0, v1);
        }
        kv4[(j * L + d) / 4] = T4(k0);
        kv4[(j * L + d) / 4 + 1] = T4(k1);
        if (!SPLIT) {
          kv4[((BT + j) * L + d) / 4] = T4(v0);
          kv4[((BT + j) * L + d) / 4 + 1] = T4(v1);
        }
      }
    } else {
      for (uint i = tid; i < BT * DK / 4; i += NT) {
        const uint j = i / (DK / 4), d = i % (DK / 4) * 4;
        half4 k = half4(0), v = half4(0);
        if (j < n && d < a.hd) {
          k = half4(*(device const packed_half4*)((device const half*)kp + block + u64(j) * slot_rs + d));
          if (!SPLIT) v = half4(*(device const packed_half4*)((device const half*)vp + block + u64(j) * slot_rs + d));
        }
        kv4[(j * L + d) / 4] = T4(k);
        if (!SPLIT) kv4[((BT + j) * L + d) / 4] = T4(v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0;
    for (uint d = 0; d < D8; ++d) {
      simdgroup_matrix<T, 8, 8> k0, k1;
      simdgroup_load(k0, kvs + 8 * d, L, ulong2(0, 0), true);  // K^T: rows d, columns slots 0-7
      simdgroup_load(k1, kvs + 8 * L + 8 * d, L, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, qm[d], k0, s0);
      simdgroup_multiply_accumulate(s1, qm[d], k1, s1);
    }
    simdgroup_store(s0, ss, LS);
    simdgroup_store(s1, ss + 8, LS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float x[4], mx = -INFINITY;
    for (uint c = 0; c < 4; ++c) {  // columns past n are past end, so past every row's position
      const uint col = 4 * part + c;
      x[c] = !live ? 0.0f : p0 + col <= pos ? ss[rr * LS + col] * a.scale : -INFINITY;
      mx = max(mx, x[c]);
    }
    mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
    const float mn = max(m, mx), corr = exp(m - mn);  // a live row sees position 0 on the first block: mn is finite
    float sum = 0;
    for (uint c = 0; c < 4; ++c) {
      const float e = exp(x[c] - mn);
      sum += e;
      ps[rr * LP + 4 * part + c] = half(e);
    }
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(2));
    l = l * corr + sum;
    m = mn;
    if (part == 0) dg[rr * 9] = corr;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd_all(corr == 1.0f)) {  // rarer as the rows' maxima settle
      simdgroup_float8x8 dm;
      simdgroup_load(dm, dg, 8);
      for (uint d = 0; d < D8; ++d) simdgroup_multiply(om[d], dm, om[d]);
    }
    if (SPLIT) {  // every simdgroup's S is done with K: V takes its place
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (Q8) {
        for (uint i = tid; i < BT * DK / 8; i += NT) {
          const uint j = i / (DK / 8), d = i % (DK / 8) * 8;
          float4 v0 = float4(0), v1 = float4(0);
          if (j < n && d < a.hd) kv_pages<true>::load8(vp, slot0 + j, kvh, d, a, v0, v1);
          kv4[(j * L + d) / 4] = T4(v0);
          kv4[(j * L + d) / 4 + 1] = T4(v1);
        }
      } else {
        for (uint i = tid; i < BT * DK / 4; i += NT) {
          const uint j = i / (DK / 4), d = i % (DK / 4) * 4;
          half4 v = half4(0);
          if (j < n && d < a.hd)
            v = half4(*(device const packed_half4*)((device const half*)vp + block + u64(j) * slot_rs + d));
          kv4[(j * L + d) / 4] = T4(v);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup const T* vs = kvs + (SPLIT ? 0 : BT * L);
    simdgroup_half8x8 pm0, pm1;
    simdgroup_load(pm0, ps, LP);
    simdgroup_load(pm1, ps + 8, LP);
    for (uint d = 0; d < D8; ++d) {
      simdgroup_matrix<T, 8, 8> v0, v1;
      simdgroup_load(v0, vs + 8 * d, L);
      simdgroup_load(v1, vs + 8 * L + 8 * d, L);
      simdgroup_multiply_accumulate(om[d], pm0, v0, om[d]);
      simdgroup_multiply_accumulate(om[d], pm1, v1, om[d]);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);  // every lane's last read of dg
  if (part == 0) dg[rr * 9] = 1.0f / l;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 dm;
  simdgroup_load(dm, dg, 8);
  for (uint d = 0; d < D8; ++d) {
    simdgroup_multiply(om[d], dm, om[d]);
    simdgroup_store(om[d], ss, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64; i += 32) {
      const uint row = 8 * sg + i / 8, dd = 8 * d + i % 8;
      if (row < rows && dd < a.hd) ((device half*)(out + u64(first + j0 + row) * a.out_rs))[h * a.hd + dd] = half(ss[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
template [[host_name("vv_attn_flash_sg64")]] kernel decltype(attn_flash_sg<64, false>) attn_flash_sg<64, false>;
template [[host_name("vv_attn_flash_sg128")]] kernel decltype(attn_flash_sg<128, false>) attn_flash_sg<128, false>;
template [[host_name("vv_attn_flash_sg256")]] kernel decltype(attn_flash_sg<256, false>) attn_flash_sg<256, false>;
template [[host_name("vv_attn_flash_sg64_q8")]] kernel decltype(attn_flash_sg<64, true>) attn_flash_sg<64, true>;
template [[host_name("vv_attn_flash_sg128_q8")]] kernel decltype(attn_flash_sg<128, true>) attn_flash_sg<128, true>;
template [[host_name("vv_attn_flash_sg256_q8")]] kernel decltype(attn_flash_sg<256, true>) attn_flash_sg<256, true>;

// Split-K decode, 1 of 2: simdgroup (split, head group, row) writes each head's share. With a.prefill, a causal span of
// larch_attn (a check step's rows): row r is row j of sequence s, attending to start[s] + j + 1 positions, as vv_attn's
// prefill finds it, so it is decode's row with that seq_len, bit for bit (larch.h's verify contract).
// TREE (vv_attn_split_tree): row r keeps the context before start[s] and the span rows its mask bits (i32 [rows]) name,
// walked in order as decode's row over those positions; bits past the span are dropped, so a bad mask reads no slot
// outside it. vv_attn_split binds any buffer at mask and reads none.
// vv_attn_split and vv_attn_split_tree read f16 pages, vv_attn_split_q8 and vv_attn_split_tree_q8 q8_0 ones.
template <bool Q8, bool TREE>
kernel void attn_split(bytes_in q [[buffer(0)]], bytes_in kp [[buffer(1)]], bytes_in vp [[buffer(2)]],
                       bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]], bytes_in start [[buffer(5)]],
                       device float* partial [[buffer(6)]], bytes_in mask [[buffer(7)]],
                       constant attn_args& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint2 tgs [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
  // Split-major order: the live splits' threadgroups come first and contiguous, as at 16 splits. Head-group-major
  // put 48 empty ones between each head group's 16 live ones at 2k positions (+23 %, M5, 1 Nov), which this
  // order is meant to remove.
  const uint groups = tgs.x / a.splits, split = tg.x / groups, r = tg.y;
  const head_group h(a, tg.x % groups);
  uint s = r, n = max(0, at<int>(lens, a.lens_rs, r)), ts = 0, bits = 0;
  if (a.prefill) {
    uint first = 0;
    for (s = 0; s + 1 < a.seqs && r >= first + uint(at<int>(lens, a.lens_rs, s)); ++s) first += at<int>(lens, a.lens_rs, s);
    n = uint(at<int>(start, a.start_rs, s)) + r - first + 1;
    if (TREE) {
      const uint len = uint(max(0, at<int>(lens, a.lens_rs, s)));
      ts = uint(at<int>(start, a.start_rs, s));
      bits = uint(at<int>(mask, a.mask_rs, r)) & (len >= 32 ? ~0u : (1u << len) - 1);
      n = ts + popcount(bits);
    }
  }
  const uint used = min(a.splits, max(16u, n / ATTN_SPLIT_POS));  // the rest stay empty
  const uint first = split < used ? uint(u64(n) * split / used) : n;
  const uint last = split < used ? uint(u64(n) * (split + 1) / used) : n;
  if (first == last) {  // the same for the whole threadgroup: an empty share is sum 0, which the reduce skips
    for (uint g = 0; g < h.ng && lane == 0; ++g) share(partial, a, r, h.h0 + g, split)[1] = 0.0f;
    return;
  }
  threadgroup half4 qs[ATTN_GROUP * ATTN_MAX_HEAD_DIM / 4];
  float acc[8 * ATTN_GROUP] = {}, mx[ATTN_GROUP], sum[ATTN_GROUP] = {};
  for (uint g = 0; g < ATTN_GROUP; ++g) mx[g] = -INFINITY;
  load_q(q, a, r, h.h0, h.ng, lane, (threadgroup half*)qs);
  if (TREE)
    attend_range<Q8>(kp, vp, (device const int*)(bt + s * a.bt_rs), a, h.kvh, lane, (threadgroup const half*)qs,
                     first, last, mx, sum, acc, tree_positions{ts, bits});
  else
    attend_range<Q8>(kp, vp, (device const int*)(bt + s * a.bt_rs), a, h.kvh, lane, (threadgroup const half*)qs,
                     first, last, mx, sum, acc);
#pragma unroll
  for (uint g = 0; g < ATTN_GROUP; ++g) {
    if (g >= h.ng) break;
    device float* dst = share(partial, a, r, h.h0 + g, split);
    if (lane == 0) {
      dst[0] = mx[g];
      dst[1] = sum[g];
    }
#pragma unroll
    for (uint i = 0; i < 8; ++i)
      if (const uint d = acc_dim(i, lane); d < a.hd) dst[2 + d] = acc[8 * g + i];
  }
}

template [[host_name("vv_attn_split")]] kernel decltype(attn_split<false, false>) attn_split<false, false>;
template [[host_name("vv_attn_split_tree")]] kernel decltype(attn_split<false, true>) attn_split<false, true>;
template [[host_name("vv_attn_split_q8")]] kernel decltype(attn_split<true, false>) attn_split<true, false>;
template [[host_name("vv_attn_split_tree_q8")]] kernel decltype(attn_split<true, true>) attn_split<true, true>;

// Split-K decode, 2 of 2: merges a (q head, row)'s splits, skipping empty ones (sum 0). Lane l weighs splits l and
// l + 32 once (splits <= ATTN_MAX_SPLITS, which the host keeps); each output dim then sums the live splits'
// accumulators with those weights.
kernel void vv_attn_split_reduce(device const float* partial [[buffer(0)]], device uchar* out [[buffer(1)]],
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
  const float mx = simd_max(max(m, m1)), w = live ? exp(m - mx) : 0.0f, w1 = live1 ? exp(m1 - mx) : 0.0f;
  const float total = simd_sum(w * z + w1 * z1);  // w1 z1 is 0 up to 32 splits: the same sum as one a lane
  float accum[ATTN_MAX_HEAD_DIM / 32] = {};
  for (uint split = 0; split < a.splits; ++split) {
    const float ws = simd_shuffle(split < 32 ? w : w1, ushort(split % 32));
    if (ws == 0.0f) continue;  // the same for every lane
    device const float* src = base + split * a.partial_stride + 2;
#pragma unroll
    for (uint i = 0; i < ATTN_MAX_HEAD_DIM / 32; ++i)
      if (lane + 32 * i < a.hd) accum[i] += ws * src[lane + 32 * i];
  }
  device half* output = (device half*)(out + r * a.out_rs) + hh * a.hd;
#pragma unroll
  for (uint i = 0; i < ATTN_MAX_HEAD_DIM / 32; ++i)
    if (lane + 32 * i < a.hd) output[lane + 32 * i] = half(total != 0.0f ? accum[i] / total : 0.0f);
}

// The positions a Qwen 4 sparse attention (QSA) row attends to, in order: a dense row's own, else its top picked blocks
// (vv_qsa_select's, ascending, `block` positions each) and the tail past its last whole block (nb of them).
struct qsa_positions {
  device const int* picked;
  uint block, top, nb;
  bool dense;
  uint operator()(uint i) const {
    if (dense) return i;
    const uint sel = top * block;
    return i < sel ? uint(picked[i / block]) * block + i % block : nb * block + (i - sel);
  }
  uint of(uint p, uint, ushort j) const { return simd_shuffle(p, j); }
  int block_of(uint p, device const int* table, uint bt) const { return table[p / bt]; }
  uint off(uint p, uint bt) const { return p % bt; }
};

// larch_qsa_attn_located's positions, in qsa_positions' order: the row's first `want` (min(nb, top)) located blocks,
// `block` slots each from located[i], then the tail past its last whole block through the block table. A located
// position is its pool slot with bit 31 set (the host keeps slots below 2^31), so block_of and off read it directly.
#define QSA_LOCATED 0x80000000u
struct located_positions {
  device const int* located;
  uint block, want, nb;
  uint operator()(uint i) const {
    const uint sel = want * block;
    return i < sel ? (uint(located[i / block]) + i % block) | QSA_LOCATED : nb * block + (i - sel);
  }
  uint of(uint p, uint, ushort j) const { return simd_shuffle(p, j); }
  int block_of(uint p, device const int* table, uint bt) const {
    return (p & QSA_LOCATED) ? int((p & ~QSA_LOCATED) / bt) : table[p / bt];
  }
  uint off(uint p, uint bt) const { return (p & ~QSA_LOCATED) % bt; }
};

// QSA's decode and check rows (and, without NAX, its prefill) on attention's walk: simdgroup (split, head group, row)
// over its share of the row's positions (rows.make's: qsa_positions or located_positions), each share for vv_attn_split_reduce as vv_attn_split
// writes it, or with one split the output as vv_attn does. A share's bounds depend on the split count and the row's
// own position count alone, so a check's rows sum as decode's do at the same table width, and a dense row as
// vv_attn_split's at the same split count up to 16, bit for bit. One simdgroup a q head walking one position at a
// time took 118 us a layer at 640 positions and 397 at 2,052 (m18 1-chat decode, M5, 6 Dec).
// Where vv_qsa_split's positions come from: the pass's picks, top a pass row.
struct qsa_pick_rows {
  device const int* picked;
  qsa_positions make(uint pass_row, uint, uint block, uint top, uint nb) const {
    return {picked + u64(pass_row) * top, block, top, nb, nb <= top};
  }
};
// Where vv_qsa_located's come from: row r's located slots, stride ints a row.
struct located_rows {
  device const int* located;
  uint stride;
  located_positions make(uint, uint r, uint block, uint top, uint nb) const {
    return {located + u64(r) * stride, block, min(nb, top), nb};
  }
};

template <typename Rows>
void qsa_walk(bytes_in q, device const half* kp, device const half* vp, bytes_in bt, bytes_in lens, bytes_in start,
              Rows rows, device float* partial, device uchar* out, constant qsa_split_args& qa, uint2 tg, uint2 tgs,
              uint lane, threadgroup half4* qs) {
  constant attn_args& a = qa.a;
  const uint groups = tgs.x / a.splits, split = tg.x / groups, r = qa.row0 + tg.y;
  const head_group h(a, tg.x % groups);
  uint s = r;
  int last = -1;  // the row's position; -1 for padding
  if (!a.prefill) {
    last = at<int>(lens, a.lens_rs, r) - 1;
  } else {  // row r is row r - begin of sequence s's span, at position start[s] + r - begin
    for (uint t = 0, begin = 0; t < a.seqs; ++t) {
      const uint len = uint(max(at<int>(lens, a.lens_rs, t), 0));
      if (r < begin + len) {
        s = t;
        last = at<int>(start, a.start_rs, t) + int(r - begin);
        break;
      }
      begin += len;
    }
  }
  const uint nb = last >= 0 ? uint(last + 1) / qa.block : 0;
  const bool dense = nb <= qa.top;
  const uint n = last < 0 ? 0 : dense ? uint(last + 1) : qa.top * qa.block + (uint(last + 1) - nb * qa.block);
  const uint used = min(a.splits, max(16u, n / QSA_SPLIT_POS));  // the rest stay empty
  const uint first = split < used ? uint(u64(n) * split / used) : n;
  const uint end = split < used ? uint(u64(n) * (split + 1) / used) : n;
  if (a.splits > 1 && first == end) {  // the same for the whole threadgroup: the reduce skips a share of sum 0
    for (uint g = 0; g < h.ng && lane == 0; ++g) share(partial, a, r, h.h0 + g, split)[1] = 0.0f;
    return;
  }
  float acc[8 * ATTN_GROUP] = {}, mx[ATTN_GROUP], sum[ATTN_GROUP] = {};
  for (uint g = 0; g < ATTN_GROUP; ++g) mx[g] = -INFINITY;
  load_q(q, a, r, h.h0, h.ng, lane, (threadgroup half*)qs);
  const auto pos = rows.make(tg.y, r, qa.block, qa.top, nb);
  attend_range<false>((bytes_in)kp, (bytes_in)vp, (device const int*)(bt + s * a.bt_rs), a, h.kvh, lane,
                      (threadgroup const half*)qs, first, end, mx, sum, acc, pos);
#pragma unroll
  for (uint g = 0; g < ATTN_GROUP; ++g) {
    if (g >= h.ng) break;
    if (a.splits == 1) {
      device half* o = (device half*)(out + r * a.out_rs) + (h.h0 + g) * a.hd;
#pragma unroll
      for (uint i = 0; i < 8; ++i)
        if (const uint d = acc_dim(i, lane); d < a.hd) o[d] = half(n > 0 ? acc[8 * g + i] / sum[g] : 0.0f);
      continue;
    }
    device float* dst = share(partial, a, r, h.h0 + g, split);
    if (lane == 0) {
      dst[0] = mx[g];
      dst[1] = sum[g];
    }
#pragma unroll
    for (uint i = 0; i < 8; ++i)
      if (const uint d = acc_dim(i, lane); d < a.hd) dst[2 + d] = acc[8 * g + i];
  }
}

kernel void vv_qsa_split(bytes_in q [[buffer(0)]], device const half* kp [[buffer(1)]],
                         device const half* vp [[buffer(2)]], bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]],
                         bytes_in start [[buffer(5)]], device const int* picked [[buffer(6)]],
                         device float* partial [[buffer(7)]], device uchar* out [[buffer(8)]],
                         constant qsa_split_args& qa [[buffer(9)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 qs[ATTN_GROUP * ATTN_MAX_HEAD_DIM / 4];  // only a kernel may declare threadgroup memory
  qsa_walk(q, kp, vp, bt, lens, start, qsa_pick_rows{picked}, partial, out, qa, tg, tgs, lane, qs);
}

// larch_qsa_attn_located: the same walk over located_positions, row r's located slots la.loc_stride ints apart. A row's
// position count, so its shares, are vv_qsa_split's at the same row (min(nb, top) blocks plus the tail is the row's
// own count when nb <= top), in qsa_positions' order: where the located slots hold the picked blocks' K and V, the
// result is qsa_attn's, bit for bit.
kernel void vv_qsa_located(bytes_in q [[buffer(0)]], device const half* kp [[buffer(1)]],
                           device const half* vp [[buffer(2)]], bytes_in bt [[buffer(3)]], bytes_in lens [[buffer(4)]],
                           bytes_in start [[buffer(5)]], device const int* located [[buffer(6)]],
                           device float* partial [[buffer(7)]], device uchar* out [[buffer(8)]],
                           constant qsa_located_args& la [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 qs[ATTN_GROUP * ATTN_MAX_HEAD_DIM / 4];
  qsa_walk(q, kp, vp, bt, lens, start, located_rows{located, la.loc_stride}, partial, out, la.split, tg, tgs, lane,
           qs);
}

// sample_prep with a penalty, 1 of 3: scratch row r = logits row r, which the penalty then edits.
kernel void vv_sp_copy(bytes_in lg [[buffer(0)]], device float* scratch [[buffer(1)]],
                       constant sample_args& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  scratch[u64(g.y) * a.vocab + g.x] = ((device const float*)(lg + g.y * a.lg_rs))[g.x];
}

// 2 of 3, thread (i, r): llama.cpp's repetition penalty for window entry i of row r, applied by the
// entry holding the id's first occurrence, so once per distinct id.
kernel void vv_sp_penalty(bytes_in lg [[buffer(0)]], bytes_in pen [[buffer(1)]],
                          device const sample_row* rows [[buffer(2)]], device float* scratch [[buffer(3)]],
                          constant sample_args& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const sample_row p = rows[g.y];
  if (g.x >= p.penalty_window || p.repeat_penalty == 1.0f) return;
  device const int* ids = (device const int*)(pen + g.y * a.pen_rs);
  const int id = ids[g.x];
  if (uint(id) >= a.vocab) return;  // padding, or past the vocabulary (the CPU reference refuses that): no logit
  for (uint j = 0; j < g.x; ++j)
    if (ids[j] == id) return;
  const float x = ((device const float*)(lg + g.y * a.lg_rs))[id];
  scratch[u64(g.y) * a.vocab + uint(id)] = x <= 0 ? x * p.repeat_penalty : x / p.repeat_penalty;
}

// (v, i) comes before (bv, bi) in (value desc, id asc) order; bi < 0 is "none yet".
static bool before(float v, int i, float bv, int bi) { return i >= 0 && (bi < 0 || v > bv || (v == bv && i < bi)); }

// The threadgroup's max or sum of v in every thread; pv holds one value per simdgroup.
static float tg_max(float v, threadgroup float* pv, uint sg, uint lane, uint nsg) {
  v = simd_max(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // earlier reads of pv are done
  if (lane == 0) pv[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v = -INFINITY;
  for (uint i = 0; i < nsg; ++i) v = max(v, pv[i]);
  return v;
}
static float tg_sum(float v, threadgroup float* pv, uint sg, uint lane, uint nsg) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) pv[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v = 0;
  for (uint i = 0; i < nsg; ++i) v += pv[i];
  return v;
}

// The simdgroup's first (bv, bi) in (value desc, id asc) order, in every lane.
static void simd_best(thread float& bv, thread int& bi) {
  for (ushort o = 16; o > 0; o /= 2) {
    const float v = simd_shuffle_xor(bv, o);
    const int i = simd_shuffle_xor(bi, o);
    if (before(v, i, bv, bi)) {
      bv = v;
      bi = i;
    }
  }
}

// Sorted lists of k entries for sp_merge: parts first, first + 1, ... of a row's partials in device memory, or
// lists in threadgroup memory.
struct sp_parts {
  device const float* p;
  uint first, count;
  float val(uint l, uint h) const { return p[(first + l) * SP_PART + 2 + h]; }
  int id(uint l, uint h) const { return as_type<int>(p[(first + l) * SP_PART + 2 + 64 + h]); }
};
struct sp_lists {
  threadgroup const float* v;
  threadgroup const int* i;
  uint count, k;
  float val(uint l, uint h) const { return v[l * k + h]; }
  int id(uint l, uint h) const { return i[l * k + h]; }
};

// One simdgroup merges up to 32 lists of k entries, each in (value desc, id asc) order, into the first k of their
// union: lane l keeps the head of list l. Ids are unique, so the lane whose
// head won advances. No barrier: each simdgroup of a threadgroup can run its own.
template <class L, class V, class I>
void sp_merge(L lists, uint k, V ov, I oi, uint lane) {
  uint h = 0;
  for (uint t = 0; t < k; ++t) {
    float bv = -INFINITY;
    int bi = -1;
    if (lane < lists.count && h < k) {
      bv = lists.val(lane, h);
      bi = lists.id(lane, h);
    }
    const int mine = bi;
    simd_best(bv, bi);
    if (mine == bi && bi >= 0) ++h;
    if (lane == 0) {
      ov[t] = bv;
      oi[t] = bi;
    }
  }
}

// 3 of 3 (the only step without a penalty), 1 of 2: threadgroup (p, r) takes chunk p of row r of lg (the
// logits, or the penalised scratch), rows a.lg_rs apart. Its partial gets the chunk's max m, the sum of
// exp(x - m), and its first k entries in (value desc, id asc) order, from a bitonic sort of the chunk in
// threadgroup memory. The last chunk's padding is -inf with chunk ids past the real ones: it sorts after every real
// entry, k <= vocab real entries come first, and it leaves with id -1.
kernel void vv_sp_part(bytes_in lg [[buffer(0)]], device const sample_row* rows [[buffer(1)]],
                       device float* part [[buffer(2)]], constant sample_args& a [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float xs[SP_CHUNK], pv[32];
  threadgroup ushort xi[SP_CHUNK];  // the chunk's ids
  const uint v0 = tg.x * SP_CHUNK, n = min(uint(SP_CHUNK), a.vocab - v0);  // a.parts = vocab / SP_CHUNK, rounded up
  device const float* l = (device const float*)(lg + u64(tg.y) * a.lg_rs) + v0;
  device float* out = part + (u64(tg.y) * a.parts + tg.x) * SP_PART;
  float mx = -INFINITY;
  for (uint i = tid; i < SP_CHUNK; i += SP_THREADS) {
    const float x = i < n ? l[i] : -INFINITY;
    xs[i] = x;
    xi[i] = ushort(i);
    mx = max(mx, x);
  }
  mx = tg_max(mx, pv, sg, lane, SP_THREADS / 32);  // its barriers also make xs and xi visible to every thread
  float sum = 0;
  if (mx != -INFINITY)  // a chunk of -inf only adds 0 (not NaN) to the row's sum
    for (uint i = tid; i < n; i += SP_THREADS) sum += exp(xs[i] - mx);
  sum = tg_sum(sum, pv, sg, lane, SP_THREADS / 32);
  if (tid == 0) {
    out[0] = mx;
    out[1] = sum;
  }
  for (uint size = 2; size <= SP_CHUNK; size *= 2)
    for (uint stride = size / 2; stride > 0; stride /= 2) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint t = tid; t < SP_CHUNK / 2; t += SP_THREADS) {
        const uint i = 2 * t - (t & (stride - 1)), j = i + stride;
        const float x = xs[i], y = xs[j];
        const ushort xid = xi[i], yid = xi[j];
        if ((y > x || (y == x && yid < xid)) == ((i & size) == 0)) {  // in (value desc, id asc) order per block
          xs[i] = y;
          xs[j] = x;
          xi[i] = yid;
          xi[j] = xid;
        }
      }
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const sample_row p = rows[tg.y];
  const uint k = min(p.top_k ? p.top_k : 64u, a.vocab);
  device int* oi = (device int*)(out + 2 + 64);
  for (uint t = tid; t < k; t += SP_THREADS) {
    out[2 + t] = xs[t];
    oi[t] = xi[t] < n ? int(v0 + xi[t]) : -1;  // -1: the merge takes no padding, whatever a NaN did to the order
  }
}

// sample_prep's first pass at k <= SP16_K on every row, in vv_sp_part's place (Splash's draft_select_top16_sharded,
// sampling.metal): threadgroup (s, r) takes shard s of a.parts of row r, the same partial as vv_sp_part's chunk.
// Each thread streams its share in 4-float vectors, SP16_VECTORS at a time kept in registers, folds them into its
// running max and sum of exp, and keeps a sorted top SP16_K in registers. Each simdgroup bounds a chunk by the
// SP16_K-th largest of its threads' maxima, 32 shuffles a thread and no barrier: at least SP16_K of the shard's
// entries are that large, so nothing below it, nor below an earlier chunk's bound, is in the shard's top SP16_K, and
// the exact sorted insert only runs for the few survivors. k pop rounds then rank the group's best heads. (value
// desc, id asc) is a total order, so the partial is the same whatever the thread split; its sum's order is not.
// An empty slot is (-inf, -1), which the merge never takes; a real -inf entry beats it, as in the CPU reference.
static void sp16_insert(thread float (&v)[SP16_K], thread int (&id)[SP16_K], float x, int i) {
#pragma clang loop unroll(full)
  for (uint s = SP16_K - 1; s > 0; --s) {  // static indices keep the list in registers
    const bool here = before(x, i, v[s], id[s]), above = before(x, i, v[s - 1], id[s - 1]);
    v[s] = here ? (above ? v[s - 1] : x) : v[s];
    id[s] = here ? (above ? id[s - 1] : i) : id[s];
  }
  const bool top = before(x, i, v[0], id[0]);
  v[0] = top ? x : v[0];
  id[0] = top ? i : id[0];
}

kernel void vv_sp_top16(bytes_in lg [[buffer(0)]], device const sample_row* rows [[buffer(1)]],
                        device float* part [[buffer(2)]], constant sample_args& a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint chunk = SP16_THREADS * SP16_VECTORS, nsg = SP16_THREADS / 32;
  static_assert(SP16_K <= 32 && SP16_K <= 64, "a simdgroup's bound ranks SP16_K of its 32 lanes");
  threadgroup float pv[32], rv[2][nsg];  // rv, ri: the pop rounds' simdgroup bests, in two alternating slots
  threadgroup int ri[2][nsg];
  const uint size = (a.vocab + a.parts - 1) / a.parts, begin = min(tg.x * size, a.vocab);
  const uint end = min(begin + size, a.vocab), vectors = (end - begin) / 4, tail = begin + 4 * vectors;
  device const float* l = (device const float*)(lg + u64(tg.y) * a.lg_rs);
  device const packed_float4* lv = (device const packed_float4*)(l + begin);  // 4-byte aligned is enough
  device float* out = part + (u64(tg.y) * a.parts + tg.x) * SP_PART;
  float v[SP16_K];
  int id[SP16_K];
  for (uint i = 0; i < SP16_K; ++i) {
    v[i] = -INFINITY;
    id[i] = -1;
  }
  float mx = -INFINITY, sum = 0;  // sum of exp(x - mx) over what this thread has read
  if (tid < end - tail) {         // the shard's last 1 to 3 entries
    const float x = l[tail + tid];
    mx = x;
    sum = x == -INFINITY ? 0 : 1;
    sp16_insert(v, id, x, int(tail + tid));
  }
  float bound = -INFINITY;
  for (uint c = 0; c < vectors; c += chunk) {
    float4 x[SP16_VECTORS];
    float best = -INFINITY;
    for (uint j = 0; j < SP16_VECTORS; ++j) {
      const uint at = c + tid + j * SP16_THREADS;
      x[j] = at < vectors ? float4(lv[at]) : float4(-INFINITY);
      best = max(best, max(max(x[j].x, x[j].y), max(x[j].z, x[j].w)));
    }
    // A chunk of -inf only adds 0, not NaN.
    if (const float m = max(mx, best); m != -INFINITY) {
      float s = 0;
      for (uint j = 0; j < SP16_VECTORS; ++j) s += dot(exp(x[j] - m), float4(1));
      sum = sum * exp(mx - m) + s;
      mx = m;
    }
    // The simdgroup's SP16_K-th largest thread maximum: the least of the maxima that fewer than SP16_K of its
    // others exceed (-inf, no bound, while fewer than SP16_K of its threads hold an entry).
    uint above = 0;
    for (ushort o = 0; o < 32; ++o) above += simd_shuffle(best, o) > best ? 1u : 0u;
    bound = max(bound, simd_min(above < SP16_K ? best : INFINITY));
    for (uint j = 0; j < SP16_VECTORS; ++j) {
      const uint at = c + tid + j * SP16_THREADS;
      if (at >= vectors) continue;
      const int t = int(begin + 4 * at);
      for (uint e = 0; e < 4; ++e)
        if (x[j][e] >= bound && before(x[j][e], t + int(e), v[SP16_K - 1], id[SP16_K - 1]))
          sp16_insert(v, id, x[j][e], t + int(e));
    }
  }
  const float gm = tg_max(mx, pv, sg, lane, nsg);
  const float gs = tg_sum(mx == -INFINITY ? 0 : sum * exp(mx - gm), pv, sg, lane, nsg);
  if (tid == 0) {
    out[0] = gm;
    out[1] = gs;
  }
  // k rounds take the group's best head; the simdgroup bests alternate between two slots, so one barrier a round.
  device int* oi = (device int*)(out + 2 + 64);
  const sample_row p = rows[tg.y];
  const uint k = min(min(p.top_k ? p.top_k : 64u, a.vocab), uint(SP16_K));
  for (uint rank = 0; rank < k; ++rank) {
    float bv = v[0];
    int bi = id[0];
    simd_best(bv, bi);  // the head's own value: +0.0 and -0.0 keep their bits
    const uint slot = rank & 1;
    if (lane == 0) {
      rv[slot][sg] = bv;
      ri[slot][sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bv = rv[slot][0];
    bi = ri[slot][0];
    for (uint o = 1; o < nsg; ++o)
      if (before(rv[slot][o], ri[slot][o], bv, bi)) {
        bv = rv[slot][o];
        bi = ri[slot][o];
      }
    if (tid == 0) {
      out[2 + rank] = bv;
      oi[rank] = bi;
    }
    if (bi >= 0 && id[0] == bi) {  // ids are unique: only the head's thread pops
#pragma clang loop unroll(full)
      for (uint s = 0; s + 1 < SP16_K; ++s) {
        v[s] = v[s + 1];
        id[s] = id[s + 1];
      }
      v[SP16_K - 1] = -INFINITY;
      id[SP16_K - 1] = -1;
    }
  }
}

// 2 of 2: one threadgroup per row merges the row's partials. The log-sum-exp rescales each part's sum to the row's
// max; a row of -inf only stays NaN, as in the CPU reference. Simdgroup s merges parts 32 s to 32 s + 31, and
// simdgroup 0 merges those lists.
kernel void vv_sp_merge(device const float* part [[buffer(0)]], device const sample_row* rows [[buffer(1)]],
                        device uchar* vals [[buffer(2)]], device uchar* ids [[buffer(3)]], device uchar* lse [[buffer(4)]],
                        constant sample_args& a [[buffer(5)]], uint r [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float pv[32], tv[SP_MERGE_THREADS / 32 * 64];
  threadgroup int ti[SP_MERGE_THREADS / 32 * 64];
  const uint parts = a.parts, nsg = nt / 32;  // nt <= SP_MERGE_THREADS
  device const float* pr = part + u64(r) * parts * SP_PART;
  float mx = -INFINITY;
  for (uint i = tid; i < parts; i += nt) mx = max(mx, pr[i * SP_PART]);
  mx = tg_max(mx, pv, sg, lane, nsg);
  float sum = 0;
  for (uint i = tid; i < parts; i += nt) sum += pr[i * SP_PART + 1] * exp(pr[i * SP_PART] - mx);
  sum = tg_sum(sum, pv, sg, lane, nsg);
  if (tid == 0) *(device float*)(lse + r * a.lse_rs) = mx + precise::log(sum);

  const sample_row p = rows[r];
  const uint k = min(p.top_k ? p.top_k : 64u, a.vocab), first = min(32 * sg, parts);
  sp_merge(sp_parts{pr, first, min(32u, parts - first)}, k, tv + sg * k, ti + sg * k, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  device float* ov = (device float*)(vals + r * a.vals_rs);
  device int* oi = (device int*)(ids + r * a.ids_rs);
  sp_merge(sp_lists{tv, ti, nsg, k}, k, ov, oi, lane);
  for (uint t = k + lane; t < 64; t += 32) {
    ov[t] = -INFINITY;
    oi[t] = -1;
  }
}
