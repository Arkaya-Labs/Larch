// The plane formats, their dequantization, the column tile and the K split's reduce, ported from Splash (see
// planes.metal's header for the files and changes), shared by planes.metal and planes_staged.metal. Includers set
// `#pragma clang fp reassociate(off)` first, so the source order of float operations holds here.
#pragma once
#include <metal_stdlib>

#include "planes_abi.h"

using namespace metal;

namespace pl {

// ---- formats (quant_formats.h) ----
// Each format: load(plane0, plane1) a group's payload, loadMeta(meta) its unit's coefficients, chunk(payload, c)
// chunk c of a loaded payload, loadChunk(plane0, plane1, c) the same chunk read on its own (the matrix tile's lanes,
// which need one chunk of each of their columns' groups), codes or values of a chunk, coef(meta, j) group j's
// coefficients.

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

// The little-endian word of the 4 bytes at p, read as two halfwords (p 2-byte aligned: Q6_K's and Q3_K's meta
// entries, 18 and 14 bytes apart in a tile, planes_abi.h).
inline uint halfwords(device const uchar *p) {
  device const ushort *h = (device const ushort *)p;
  return uint(h[0]) | uint(h[1]) << 16;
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
  static Chunk loadChunk(device const uchar *p0, device const uchar *, ushort c) {
    return *((device const uint *)(p0 + 4 * c));
  }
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
  static Chunk loadChunk(device const uchar *p0, device const uchar *p1, ushort c) {
    return uint2(*((device const uint *)(p0 + 4 * c)), spread1(uint(p1[c])));
  }
  static uint4 codes(Chunk q) { return nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4); }
  static QuantCoef coef(Meta hdr, ushort j) { return k4_coef(hdr, j); }
};
// Q6_K: plane0 low 4 bits, plane1 the high 2 bits (halfword c = chunk c); meta 16 int8 scales, then half d (18
// bytes, 2-byte aligned, read as halfwords into Splash's padded unit: d in bits 0..15 of Meta::d).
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
    r.sc = packed_uint4(uint4(halfwords(m), halfwords(m + 4), halfwords(m + 8), halfwords(m + 12)));
    r.d = uint(*((device const ushort *)(m + 16)));
    return r;
  }
  static Chunk chunk(Payload w, ushort c) { return uint2(w.a[c], spread2(w.b[c >> 1] >> (16 * (c & 1)))); }
  static Chunk loadChunk(device const uchar *p0, device const uchar *p1, ushort c) {
    return uint2(*((device const uint *)(p0 + 4 * c)), spread2(uint(*((device const ushort *)(p1 + 2 * c)))));
  }
  static uint4 codes(Chunk q) { return nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4); }
  static QuantCoef coef(Meta mt, ushort j) {
    const float d = float(as_type<half>(ushort(mt.d & 0xFFFF)));
    const uint pair = scale_pair(mt.sc, j);  // the int8 scales of both 16-groups
    return {float2(d * float(as_type<char>(uchar(pair & 0xFFu))), d * float(as_type<char>(uchar(pair >> 8))))};
  }
};
// Q3_K: plane0 low 2 bits (halfword c = chunk c), plane1 the hmask bits (byte c = chunk c); meta half d, then the 12
// packed scale bytes (14 bytes, 2-byte aligned), read as halfwords into Splash's padded unit: d in bits 0..15 of x,
// the scale bytes in y, z and w. value = d * (sc - 32) * (q - 4) with one scale per 16-group.
struct FmtQ3K {
  PL_FORMAT(PL_Q3K, 4);
  static constexpr constant bool Int8 = false;
  struct Payload { uint2 a; uint b; }; typedef uint2 Chunk; typedef uint4 Meta;
  static Payload load(device const uchar *p0, device const uchar *p1) {
    return {*((device const uint2 *)p0), *((device const uint *)p1)};
  }
  static Meta loadMeta(device const uchar *m) {
    return uint4(uint(*((device const ushort *)m)), halfwords(m + 2), halfwords(m + 6), halfwords(m + 10));
  }
  static Chunk chunk(Payload w, ushort c) {
    return uint2(spread2(w.a[c >> 1] >> (16 * (c & 1))), spread1(w.b >> (16 * (c >> 1))) >> (8 * (c & 1)));
  }
  static Chunk loadChunk(device const uchar *p0, device const uchar *p1, ushort c) {
    return uint2(spread2(uint(*((device const ushort *)(p0 + 2 * c)))), spread1(uint(p1[c])));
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
  static Chunk loadChunk(device const uchar *p0, device const uchar *, ushort c) {
    return *((device const uint2 *)(p0 + 8 * c));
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
// aligned: rows of K a multiple of 32 halves in buffers bound 16-byte aligned). The planes of the tensor at `planes`, plane1
// and meta at pl_layout's in-tile offsets: `column`'s tile is the tile_bytes = meta + units 64 meta bytes from tile
// column / 64's start, planes + (column / 64) tile_bytes.
template <class F, ushort Rows, class RowAt>
inline void column_dot_rows(RowAt row_at, uint rows, uint input_size, device const uchar *planes, ulong plane1,
                            ulong meta, uint column, uint g_begin, uint g_end, thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / PL_TILE_ROWS, plane_row = column % PL_TILE_ROWS;
  device const uchar *tile = planes + ulong(plane_tile) * (meta + ulong(units) * PL_TILE_ROWS * F::MetaBytes);
  device const uchar *tw0 = tile + ulong(plane_row) * F::P0;
  device const uchar *tw1 = tile + plane1 + ulong(plane_row) * F::P1;
  device const uchar *tmeta = tile + meta + ulong(plane_row) * F::MetaBytes;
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
  simdgroup_barrier(mem_flags::mem_device);  // every lane's partials out before lane 0 counts them in, as st_last's
  uint arrival = 0;
  if (lane == 0) arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  simdgroup_barrier(mem_flags::mem_device);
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

// A tile's K partitions: a threadgroup of 2 * Partitions simdgroups, simdgroup s working half (or gate/up) s % 2
// over partition s / 2 of K's groups, [steps * partition / Partitions, steps * (partition + 1) / Partitions). Each
// parks its fp32 sums in threadgroup memory, and a half's partition-0 simdgroup adds the partitions' sums in their
// order after the threadgroup's barrier. One partition parks nothing.
inline uint pl_partition_first(uint steps, uint partition, uint partitions) { return steps * partition / partitions; }
