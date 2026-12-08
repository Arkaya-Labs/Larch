// Splash's column tile on Splash's weight planes (planes_abi.h), for the formats Larch's models use: the decode
// projections of few rows and the MoE expert passes, where each expert's routes in a step read its weights once.
// Ported from Splash (https://github.com/incoai/splash at 26e237f, Apache-2.0, splash/LICENSE):
//   runtime/metal/kernels/common/quant_formats.h   FmtQ4K, FmtQ5K, FmtQ6K, FmtQ3K, FmtQ80 and their helpers
//   runtime/metal/kernels/common/gguf_staged.h     staged_linear, dequant_chunk, dequant32_chunks
//   runtime/metal/kernels/common/gguf_column_tile.h column_dot_rows
//   runtime/metal/kernels/decode/linear_gguf_column.metal  the dense column tile (gguf_column_a / _a_f32)
//   runtime/metal/kernels/common/split_reduce.h    the K split's last-arrival reduce
//   runtime/metal/kernels/shared/moe_gguf.metal, common/moe_gguf_expert_tile.h  the expert passes' column path
// Changed (splash/VENDORED): f16 activations instead of bf16 (a half weight times a half input is exact in fp32, as
// Splash's bf16 one is, so every step still rounds once), five formats with a run-time switch, the tile's row count a
// template parameter (Splash's GGUF_COLUMN_ROWS is 2; 4 and 8 are here for exact checks, every row's sum its own at
// any count), the gate/up activation as vv_silu_mul computes it from f16 gate and up (Larch's model numerics), the
// down pass's unweighted f32 sums for vv_moe_reduce to add in slot order, and expert tiles a host or vv_pl_moe_tiles
// builds instead of Splash's MoE scratch.
// Keep the source order of float operations (a row's sum is the same at every row count): before the includes.
#pragma clang fp reassociate(off)
#include <metal_stdlib>

#include "planes_abi.h"

using namespace metal;

namespace pl {

// ---- formats (quant_formats.h) ----

// s.x scales and m.x offsets pairs 0, 1, s.y and m.y pairs 2, 3.
struct QuantCoef {
  float2 s;
  float2 m = float2(0.0f);
};

#define PL_FORMAT(F, Z)                                                                                            \
  enum : uint { Id = F, P0 = kPlFormats[F].plane0_bytes, P1 = kPlFormats[F].plane1_bytes,                       \
                MetaBytes = kPlFormats[F].meta_bytes };                                                            \
  enum : ushort { MetaGroups = kPlFormats[F].meta_groups, Zero = Z }

// The pair words of a word of 4-bit codes: pair p's e0 at bits 4p, e1 at 16 + 4p.
inline uint4 nibble_pairs(uint word) { return (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000F000Fu; }
// Pair-word order of bit fields: the 1-bit fields of the two chunk bytes of a halfword (bit 2p + i of byte b) go to
// bits 8b + 2p (e0) and 16 + 8b + 2p (e1); the 2-bit fields of a chunk halfword (bits 4p + 2i) to bits 4p (e0) and
// 16 + 4p (e1).
inline uint spread1(uint bits) { return (bits & 0x5555u) | ((bits & 0xAAAAu) << 15); }
inline uint spread2(uint bits) { return (bits & 0x3333u) | ((bits & 0xCCCCu) << 14); }

// block_q4_K / block_q5_K header: s = d * sc and m = -dmin * mn with the 6-bit sc, mn of group j. The 12 scale bytes
// are hdr.y (0-3), hdr.z (4-7) and hdr.w (8-11), taken with shifts.
inline QuantCoef k4_coef(uint4 hdr, ushort j) {
  uint sc, m;
  if (j < 4) {
    const uint sh = 8u * j;
    sc = (hdr.y >> sh) & 63u;
    m = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (j - 4), w = hdr.w >> sh;
    sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
    m = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
  }
  const half d = as_type<half>(ushort(hdr.x & 0xFFFF)), dmin = as_type<half>(ushort(hdr.x >> 16));
  return {float2(float(d) * float(sc)), float2(-float(dmin) * float(m))};
}

// Scale bytes 2j, 2j + 1 of 16 bytes: bytes 2(j & 1), 2(j & 1) + 1 of word j >> 1, in bits 0..15.
inline uint scale_pair(packed_uint4 bytes, ushort j) {
  const uint word = j < 2 ? bytes.x : j < 4 ? bytes.y : j < 6 ? bytes.z : bytes.w;
  return word >> (16u * (j & 1));
}

// Q4_K: plane0 4-bit codes; meta the 16-byte block header.
struct FmtQ4K {
  PL_FORMAT(PL_Q4K, 0);
  static constexpr constant bool Int8 = false;
  struct Payload { uint4 a; }; typedef uint Chunk; typedef uint4 Meta;
  static Payload load(device const uchar *p0, device const uchar *) { return {*((device const uint4 *)p0)}; }
  static Meta loadMeta(device const uchar *m) { return *((device const uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
  static uint4 codes(Chunk q) { return nibble_pairs(q); }
  static QuantCoef coef(Meta hdr, ushort j) { return k4_coef(hdr, j); }
};
// Q5_K: plane0 low 4 bits, plane1 the fifth bits (byte c = chunk c); meta as Q4_K.
struct FmtQ5K {
  PL_FORMAT(PL_Q5K, 0);
  static constexpr constant bool Int8 = false;
  struct Payload { uint4 a; uint b; }; typedef uint2 Chunk; typedef uint4 Meta;
  static Payload load(device const uchar *p0, device const uchar *p1) {
    return {*((device const uint4 *)p0), *((device const uint *)p1)};
  }
  static Meta loadMeta(device const uchar *m) { return *((device const uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) { return uint2(w.a[c], spread1(w.b >> (16 * (c >> 1))) >> (8 * (c & 1))); }
  static uint4 codes(Chunk q) { return nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4); }
  static QuantCoef coef(Meta hdr, ushort j) { return k4_coef(hdr, j); }
};
// Q6_K: plane0 low 4 bits, plane1 the high 2 bits (halfword c = chunk c); meta 16 int8 scales, then half d.
// value = d * sc * (q - 32) with one scale per 16-group.
struct FmtQ6K {
  PL_FORMAT(PL_Q6K, 32);
  static constexpr constant bool Int8 = false;
  struct Payload { uint4 a; uint2 b; }; typedef uint2 Chunk; struct Meta { packed_uint4 sc; uint d; };
  static Payload load(device const uchar *p0, device const uchar *p1) {
    return {*((device const uint4 *)p0), *((device const uint2 *)p1)};
  }
  static Meta loadMeta(device const uchar *m) {
    Meta r;
    r.sc = *((device const packed_uint4 *)m);
    r.d = *((device const uint *)(m + 16));
    return r;
  }
  static Chunk chunk(Payload w, ushort c) { return uint2(w.a[c], spread2(w.b[c >> 1] >> (16 * (c & 1)))); }
  static uint4 codes(Chunk q) { return nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4); }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(as_type<half>(ushort(mt.d & 0xFFFF)));
    const uint pair = scale_pair(mt.sc, j);  // the int8 scales of both 16-groups
    return {float2(d * float(as_type<char>(uchar(pair & 0xFFu))), d * float(as_type<char>(uchar(pair >> 8))))};
  }
};
// Q3_K: plane0 low 2 bits (halfword c = chunk c), plane1 the hmask bits (byte c = chunk c); meta half d, 2 zero
// bytes, the 12 packed scale bytes. value = d * (sc - 32) * (q - 4) with one scale per 16-group.
struct FmtQ3K {
  PL_FORMAT(PL_Q3K, 4);
  static constexpr constant bool Int8 = false;
  struct Payload { uint2 a; uint b; }; typedef uint2 Chunk; typedef uint4 Meta;
  static Payload load(device const uchar *p0, device const uchar *p1) {
    return {*((device const uint2 *)p0), *((device const uint *)p1)};
  }
  static Meta loadMeta(device const uchar *m) { return *((device const uint4 *)m); }
  static Chunk chunk(Payload w, ushort c) {
    return uint2(spread2(w.a[c >> 1] >> (16 * (c & 1))), spread1(w.b >> (16 * (c >> 1))) >> (8 * (c & 1)));
  }
  static uint4 codes(Chunk q) {
    return ((uint4(q.x) >> uint4(0, 4, 8, 12)) & 0x00030003u) | (((uint4(q.y) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 2);
  }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(as_type<half>(ushort(mt.x & 0xFFFF)));
    const uint t0 = mt.y, t1 = mt.z, t2 = mt.w;  // scales[0..3], [4..7], [8..11]
    uint aux;
    switch (j >> 1) {
      case 0: aux = (t0 & 0x0f0f0f0fu) | (((t2 >> 0) & 0x03030303u) << 4); break;
      case 1: aux = (t1 & 0x0f0f0f0fu) | (((t2 >> 2) & 0x03030303u) << 4); break;
      case 2: aux = ((t0 >> 4) & 0x0f0f0f0fu) | (((t2 >> 4) & 0x03030303u) << 4); break;
      default: aux = ((t1 >> 4) & 0x0f0f0f0fu) | (((t2 >> 6) & 0x03030303u) << 4); break;
    }
    const uint pair = aux >> (16u * (j & 1));  // 6-bit scales 2j, 2j + 1
    return {float2(d * float(int(pair & 0xFFu) - 32), d * float(int((pair >> 8) & 0xFFu) - 32))};
  }
};
// Q8_0: plane0 int8 values (bytes 8c..8c+7 = chunk c); meta half d per group.
struct FmtQ80 {
  PL_FORMAT(PL_Q80, 0);
  static constexpr constant bool Int8 = true;
  struct Payload { uint4 a; uint4 b; }; typedef uint2 Chunk; typedef ushort Meta;
  static Payload load(device const uchar *p0, device const uchar *) {
    return {*((device const uint4 *)p0), *((device const uint4 *)(p0 + 16))};
  }
  static Meta loadMeta(device const uchar *m) { return *((device const ushort *)m); }
  static Chunk chunk(Payload w, ushort c) {
    const uint4 h = c < 2 ? w.a : w.b;
    return (c & 1) ? h.zw : h.xy;
  }
  static uint2 values(Chunk q) { return q; }
  static QuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt)))}; }
};

// body(F()) with the format type of `fmt` (uniform per threadgroup).
template <class Body>
inline void format_switch(uint fmt, Body body) {
  switch (fmt) {
    case PL_Q4K: body(FmtQ4K()); break;
    case PL_Q5K: body(FmtQ5K()); break;
    case PL_Q6K: body(FmtQ6K()); break;
    case PL_Q3K: body(FmtQ3K()); break;
    default: body(FmtQ80()); break;
  }
}

// ---- dequantization (gguf_staged.h) ----

template <class F>
inline half2 staged_linear(uint pair, float s, float m) {
  // 0x6400 is half 1024, whose ulp is 1: or-ing a code into its mantissa makes 1024 + code, exactly.
  const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + F::Zero)));
  if (F::Zero) return half2(code * s);
  else return half2(fma(code, float2(s), float2(m)));
}
// One chunk of a group: lo its pairs 0, 1 (elements 4c..4c+3), hi its pairs 2, 3 (elements 16+4c..16+4c+3), each
// value rounded once to half.
template <class F>
inline void dequant_chunk(typename F::Chunk q, QuantCoef k, thread half4 &lo, thread half4 &hi) {
  if constexpr (F::Int8) {
    const uint2 v = F::values(q);
    lo = half4(half4(as_type<char4>(v.x)) * half(k.s.x));
    hi = half4(half4(as_type<char4>(v.y)) * half(k.s.y));
  } else {
    const uint4 p = F::codes(q);
    lo = half4(staged_linear<F>(p.x, k.s.x, k.m.x), staged_linear<F>(p.y, k.s.x, k.m.x));
    hi = half4(staged_linear<F>(p.z, k.s.y, k.m.y), staged_linear<F>(p.w, k.s.y, k.m.y));
  }
}
template <class F, class Sink>
inline void dequant32_chunks(typename F::Payload w, typename F::Meta meta, ushort j, Sink sink) {
  const QuantCoef k = F::coef(meta, j);
#pragma unroll
  for (ushort c = 0; c < 4; ++c) {
    half4 lo, hi;
    dequant_chunk<F>(F::chunk(w, c), k, lo, hi);
    sink(c, lo, hi);
  }
}

// ---- the column tile (gguf_column_tile.h) ----

// Each row's sum over groups [g_begin, g_end) of K, of its first `rows` rows (at most Rows): per group one fp32 chain
// of its 32 products in element order, then added to the row's sum. Every row sums alone, so a row's result does not
// depend on the other rows, on its place among them or on Rows. The chain is written as multiplies and adds, whose
// order `reassociate(off)` keeps. Each thread loads the next group's payload while the group's FMAs run, and its meta
// unit when the next group enters a new one, and reads the activations 16 bytes at a time (row_at(r) is 16-byte
// aligned: rows of K a multiple of 32 halves in buffers bound 16-byte aligned).
template <class F, ushort Rows, class RowAt>
inline void column_dot_rows(RowAt row_at, uint rows, uint input_size, device const uchar *w0, device const uchar *w1,
                            device const uchar *meta, uint column, uint g_begin, uint g_end,
                            thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / PL_TILE_ROWS, plane_row = column % PL_TILE_ROWS;
  device const uchar *tw0 = w0 + (ulong(plane_tile) * groups * PL_TILE_ROWS + plane_row) * F::P0;
  device const uchar *tw1 = w1 + (ulong(plane_tile) * groups * PL_TILE_ROWS + plane_row) * F::P1;
  device const uchar *tmeta = meta + (ulong(plane_tile) * units * PL_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  if (g_begin >= g_end) return;
  typename F::Payload w =
      F::load(tw0 + ulong(g_begin) * PL_TILE_ROWS * F::P0, tw1 + ulong(g_begin) * PL_TILE_ROWS * F::P1);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * PL_TILE_ROWS * F::MetaBytes);
  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];  // v[i]: elements 4i..4i+3 of the group
    dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
      v[c] = lo;
      v[4 + c] = hi;
    });
    if (g + 1 < g_end) {
      w = F::load(tw0 + ulong(g + 1) * PL_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * PL_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * PL_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint4 *xr = reinterpret_cast<device const uint4 *>(row_at(r) + g * 32);
      float sum = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<half4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      sums[r] += sum;
    }
  }
}

// ---- the K split's reduce (split_reduce.h) ----

// split_arrive_last for a threadgroup of which one simdgroup alone stores the partials and arrives.
inline bool split_arrive_last_simdgroup(device atomic_uint *counter, uint splits, uint lane) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  simdgroup_barrier(mem_flags::mem_none);
  uint arrival = 0;
  if (lane == 0) arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  if (simd_broadcast(arrival, 0) != splits - 1) return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return true;
}
// The splits' partials added in split order: `own` for split `self`, `partial(s)` for every other split s.
template <typename Partial>
inline float split_sum(float own, uint self, uint splits, Partial partial) {
  float total = 0.0f;
  for (uint s = 0; s < splits; ++s) total += s == self ? own : partial(s);
  return total;
}
// Returns the tile's counter to zero; called by the reducing threadgroup.
inline void split_release(device atomic_uint *counter, uint lane) {
  if (lane == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

}  // namespace pl

// ---- the dense column tile (linear_gguf_column.metal) ----

// One threadgroup: PL_COLUMN_SPLITS simdgroups over the same 32 columns of one of the plan's K partitions (grid.y),
// simdgroup s summing its share of the partition's groups for every live row (column_dot_rows), then simdgroup 0
// adding the parts in simdgroup order, so a column's value depends on its K partitions alone, not on the other
// columns or rows. Unsplit, simdgroup 0 stores it (f32, or f16 with out_f16); split, it stores its fp32 partials
// [split][row][column] and the last partition to arrive adds them in partition order and stores the sum.
// Grid (n / 32, splits), PL_COLUMN_THREADS threads. Bindings: x (f16, rows x_rs bytes apart), w (planes), out,
// partials (f32 [splits][rows][n]; any buffer unsplit), counters (zero, n / 32 of them; any buffer unsplit), args.
template <ushort Rows>
kernel void vv_pl_col(device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device uchar *out [[buffer(2)]], device coherent(device) float *partials [[buffer(3)]],
                      device atomic_uint *counters [[buffer(4)]], constant pl_column_args &p [[buffer(5)]],
                      uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[PL_COLUMN_SPLITS][Rows][32];
  const uint tile = group.x, split = group.y, K = p.k, groups = K / 32;
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint first = begin + sg * (end - begin) / PL_COLUMN_SPLITS,
             last = begin + (sg + 1) * (end - begin) / PL_COLUMN_SPLITS;
  const uint column = tile * PL_COLUMN_COLUMNS + lane;
  float sums[Rows];
  pl::format_switch(p.fmt, [&](auto f) {
    typedef decltype(f) F;
    pl::column_dot_rows<F, Rows>([&](uint r) { return (device const half *)(x + ulong(r) * p.x_rs); }, p.rows, K, w,
                                 w + p.plane1, w + p.meta, column, first, last, sums);
  });
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) parts[sg][r][lane] = sums[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    float total = 0.0f;
    for (uint s = 0; s < PL_COLUMN_SPLITS; ++s) total += parts[s][r][lane];
    sums[r] = total;
  }
  if (p.splits > 1) {
    const auto at = [&](uint s, uint r) { return (ulong(s) * p.rows + r) * p.n + column; };
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= p.rows) break;
      partials[at(split, r)] = sums[r];
    }
    device atomic_uint *counter = counters + tile;
    if (!pl::split_arrive_last_simdgroup(counter, p.splits, lane)) return;
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= p.rows) break;
      sums[r] = pl::split_sum(sums[r], split, p.splits, [&](uint s) { return partials[at(s, r)]; });
    }
    pl::split_release(counter, lane);
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    device uchar *o = out + ulong(r) * p.out_rs;
    if (p.out_f16) ((device half *)o)[column] = half(sums[r]);
    else ((device float *)o)[column] = sums[r];
  }
}
#define PL_COL(R) template [[host_name("vv_pl_col_r" #R)]] kernel decltype(vv_pl_col<R>) vv_pl_col<R>;
PL_COL(1)
PL_COL(2)
PL_COL(4)
PL_COL(8)
#undef PL_COL

// ---- the expert passes' column path (moe_gguf.metal, moe_gguf_expert_tile.h) ----

// A tile's K partitions: a threadgroup of 2 * Partitions simdgroups, simdgroup s working half (or gate/up) s % 2
// over partition s / 2 of K's groups, [steps * partition / Partitions, steps * (partition + 1) / Partitions). Each
// parks its fp32 sums in threadgroup memory, and a half's partition-0 simdgroup adds the partitions' sums in their
// order after the threadgroup's barrier. One partition parks nothing.
inline uint pl_partition_first(uint steps, uint partition, uint partitions) { return steps * partition / partitions; }

// The gate and up passes in one: threadgroup (x, y) runs a gate simdgroup and an up simdgroup on the same 32 columns
// of tile y (and their K partitions), each lane one column over the tile's live routes (column_dot_rows, reading each
// route's x row in place), so a tile's expert weights are read once for all its routes. Output [route][n] f16:
// vv_silu_mul's expression of the f16 gate and up sums (silu_gu in ops.metal). Grid (n / 32, tiles), 64 Partitions
// threads. Bindings: x (f16 [rows][k], x_rs apart), gate planes, up planes, tiles, grouped routes, out, args.
template <ushort Rows, ushort Partitions>
kernel void vv_pl_moe_gu(device const uchar *x [[buffer(0)]], device const uchar *gw [[buffer(1)]],
                         device const uchar *uw [[buffer(2)]], device const pl_moe_tile *tiles [[buffer(3)]],
                         device const uint *routes [[buffer(4)]], device uchar *out [[buffer(5)]],
                         constant pl_moe_args &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                         uint simd_group [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parked[2 * Partitions][Rows][32];
  threadgroup half gate[Rows][32];
  if (group.y >= p.tiles) return;
  const pl_moe_tile tile = tiles[group.y];
  const bool up = simd_group % 2 == 1;
  const uint partition = simd_group / 2;
  const uint K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint column = group.x * 32 + lane, row = tile.expert * p.n + column;
  device const uchar *w = up ? uw : gw;
  const ulong plane1 = up ? p.up_plane1 : p.plane1, meta = up ? p.up_meta : p.meta;
  float sums[Rows];
  pl::format_switch(p.fmt, [&](auto f) {
    typedef decltype(f) F;
    pl::column_dot_rows<F, Rows>(
        [&](uint r) { return (device const half *)(x + ulong(routes[tile.first + r] / p.slots) * p.x_rs); },
        tile.rows, K, w, w + plane1, w + meta, row, first, last, sums);
  });
  if (Partitions > 1) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) parked[simd_group][r][lane] = sums[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition == 0)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        float total = 0.0f;
        for (uint q = 0; q < Partitions; ++q) total += parked[2 * q + (up ? 1 : 0)][r][lane];
        sums[r] = total;
      }
  }
  if (partition == 0 && !up)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) gate[r][lane] = half(sums[r]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition != 0 || !up) return;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= tile.rows) break;
    const float g = float(gate[r][lane]), u = float(half(sums[r]));
    device half *o = (device half *)(out + ulong(routes[tile.first + r]) * p.out_rs);
    o[column] = half(g / (1.0f + exp(-g)) * u);
  }
}

// The down pass: threadgroup (x, y) computes 64 columns of tile y with its expert's weights, two simdgroups of 32
// columns (and their K partitions), each lane one column over the tile's live routes, route r's input x row r (the
// gate/up pass's output). Output [route][n] f32, the unweighted sums (or f16 of them with out_f16 in `weighted` = 2),
// which vv_moe_reduce adds by weight in slot order. Grid (n / 64, tiles), 64 Partitions threads. Bindings: x, w
// planes, tiles, grouped routes, out, args.
template <ushort Rows, ushort Partitions>
kernel void vv_pl_moe_down(device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                           device const pl_moe_tile *tiles [[buffer(2)]], device const uint *routes [[buffer(3)]],
                           device uchar *out [[buffer(4)]], constant pl_moe_args &p [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint simd_group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parked[2 * Partitions][Rows][32];
  if (group.y >= p.tiles) return;
  const pl_moe_tile tile = tiles[group.y];
  const uint half_index = simd_group % 2, partition = simd_group / 2;
  const uint K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint column = group.x * 64 + half_index * 32 + lane, row = tile.expert * p.n + column;
  float sums[Rows];
  pl::format_switch(p.fmt, [&](auto f) {
    typedef decltype(f) F;
    pl::column_dot_rows<F, Rows>(
        [&](uint r) { return (device const half *)(x + ulong(routes[tile.first + r]) * p.x_rs); }, tile.rows, K, w,
        w + p.plane1, w + p.meta, row, first, last, sums);
  });
  if (Partitions > 1) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) parked[simd_group][r][lane] = sums[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition != 0) return;
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      float total = 0.0f;
      for (uint q = 0; q < Partitions; ++q) total += parked[2 * q + half_index][r][lane];
      sums[r] = total;
    }
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= tile.rows) break;
    device uchar *o = out + ulong(routes[tile.first + r]) * p.out_rs;
    if (p.weighted == 2) ((device half *)o)[column] = half(sums[r]);
    else ((device float *)o)[column] = sums[r];
  }
}

#define PL_MOE(R, P)                                                                                               \
  template [[host_name("vv_pl_moe_gu_r" #R "_k" #P)]] kernel decltype(vv_pl_moe_gu<R, P>) vv_pl_moe_gu<R, P>;     \
  template [[host_name("vv_pl_moe_down_r" #R "_k" #P)]] kernel decltype(vv_pl_moe_down<R, P>) vv_pl_moe_down<R, P>;
PL_MOE(2, 1)
PL_MOE(2, 2)
PL_MOE(4, 1)
PL_MOE(4, 2)
PL_MOE(8, 1)
PL_MOE(8, 2)
#undef PL_MOE
