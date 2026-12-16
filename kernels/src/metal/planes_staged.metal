// Splash's staged expert passes on its weight planes: each expert's routes of a decode step grouped into tiles of up
// to 8 rows, each tile's 32-column slices dequantized one 32-input step at a time into a half stage and multiplied by
// the tile's rows with MPP's matmul2d, so an expert's weights are read once for all its routes in the step. An
// expert's only tile of at most 2 routes runs the column tile instead (pl_column_dot), as Splash's does. Each pass
// reads its weights through a column source: the planes (PlaneColumn, vv_pl_moe_st_*) or the GGUF rows as they are
// stored (NativeColumn, vv_nat_moe_st_*), so a model needs no load-time repack. vv_pl_moe_group plans the tiles.
// Ported from Splash (https://github.com/incoai/splash at 26e237f, Apache-2.0, splash/LICENSE):
//   runtime/metal/kernels/common/gguf_staged_tile.h     staged_accumulator, gguf_elements, gguf_staged_steps (decode
//                                                       tile, 32 threads, lockstep walk), staged_accumulate
//   runtime/metal/kernels/common/gguf_staged.h          dequant32
//   runtime/metal/kernels/common/gguf_column_tile.h     column_dot_rows (as pl::column_dot_rows, on a column source)
//   runtime/metal/kernels/common/moe_gguf_expert_tile.h moe_gguf_expert_tile, moe_partition_total (the down pass)
//   runtime/metal/kernels/shared/moe_gguf.metal         moe_expert_gguf_gate_up (the m8 and m8k2 passes)
//   runtime/metal/kernels/shared/moe.metal              moe_gather_rows, moe_group_routes
// Changed (splash/VENDORED): f16 activations instead of bf16; five formats with a run-time switch (pl::format_switch)
// instead of function constants; tiles of 8, 16, 32 or 64 rows (Splash's m8, m16, m32 and m64, each running the
// matmul of its live rows), without Splash's 2-partition (m8k2) or int8 passes; expert scales and shared
// experts left out (Larch's experts have neither); the gate/up activation as vv_silu_mul computes it from the f16
// gate and up (silu_gu in ops.metal), stored at its route's row; the down pass stores each route's unweighted f32 sums
// at its route, for vv_moe_reduce to add in slot order, where Splash stores bf16 grouped rows and combines them; a
// tile's column-tile choice comes from its descriptor (pl_moe_tile::column) instead of Splash's tile scan; the native
// source decodes the GGUF blocks in place to the planes' values (StagedColumn's per-lane walk, a block's header loaded
// once, as is each block part that several groups share); the grouping places each expert's routes in ascending
// route order (deterministic) where Splash's atomic cursors place them in arrival order, and has no shared experts,
// slots or verified lanes.
// MPP's matmul2d picks its code path by the deployment target: this file builds into its own metallib for macOS 26.4
// (Splash's floor), which a backend loads only there (metal.cmake).
// Keep the source order of float operations: before the includes.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "args.h"
#include "planes_formats.h"

using namespace mpp::tensor_ops;

// The staged tile: a simdgroup's 32 columns, one 32-input group a step (Splash's GGUF_STAGED_*), over a pass's
// Rows-row tiles (8, 16, 32 or 64).
#define PL_ST_COLS 32
#define PL_ST_STEP 32
// A simdgroup's two stages (halves), which the walk alternates.
constant constexpr uint kPlStage = 2 * PL_ST_COLS * PL_ST_STEP;
// A simdgroup's share of a Rows-row pass's threadgroup stage (halves): its two stages, or the fp32 sums of the tile's
// rows it parks there after the walk where they take more (64 rows: 8 KB).
#define PL_ST_STAGE(Rows) (uint(Rows) * PL_ST_COLS * 2u > kPlStage ? uint(Rows) * PL_ST_COLS * 2u : kPlStage)

// The destination of a Rows-row tile, zeroed by the caller (returning an initialized cooperative tensor loses its
// initial values on Apple9 in run-time-format kernels, Splash notes).
template <ushort Rows>
inline auto pl_st_accumulator(device half *input, uint input_size, threadgroup half *stage) {
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor = matmul2d_descriptor(Rows, PL_ST_COLS, PL_ST_STEP, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  auto a0 = a.template slice<PL_ST_STEP, Rows>(0, 0);
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{PL_ST_STEP, PL_ST_COLS},
                                                                 array<int, 2>{1, PL_ST_STEP});
  auto b0 = bt0.slice<PL_ST_STEP, PL_ST_COLS>(0, 0);
  return operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
}
template <class Acc>
inline void pl_zero(thread Acc &acc) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
}
// fn(row, column, value) for every element of a tile's destination.
template <class Acc, class Fn>
inline void pl_elements(thread Acc &acc, Fn fn) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    fn(uint(index[1]), uint(index[0]), float(acc[i]));
  }
}

// ---- the column sources ----
// A lane's column (row of w) of one tensor, as Splash's StagedColumn holds it: the payload of the group of 32 it
// decodes next and that group's meta unit. load(g, fresh) loads group g's payload, and its meta unit when g enters a
// new one or `fresh` (a walk's first group); dequant(g, sink) decodes the loaded group g as dequant32_chunks does,
// sink(c, lo, hi) with lo elements 4c..4c+3 and hi 16+4c..16+4c+3, each the f16 value larch_dequant gives.

// The planes (planes_abi.h) of a [N, k] tensor at w, plane1 and meta at pl_layout's in-tile offsets: column's tile
// starts (column / 64) tile_bytes into w, tile_bytes = meta + units 64 meta bytes.
template <class F>
struct PlaneColumn {
  device const uchar *p0, *p1, *pm;
  typename F::Payload packed;
  typename F::Meta hdr;
  void at(device const uchar *w, ulong plane1, ulong meta, uint k, uint column) thread {
    const uint units = k / 32 / F::MetaGroups;
    const ulong row = column % PL_TILE_ROWS;
    device const uchar *tile = w + ulong(column / PL_TILE_ROWS) * (meta + ulong(units) * PL_TILE_ROWS * F::MetaBytes);
    p0 = tile + row * F::P0;
    p1 = tile + plane1 + row * F::P1;
    pm = tile + meta + row * F::MetaBytes;
  }
  void load(uint g, bool fresh) thread {
    packed = F::load(p0 + ulong(g) * PL_TILE_ROWS * F::P0, p1 + ulong(g) * PL_TILE_ROWS * F::P1);
    if (fresh || g % F::MetaGroups == 0)
      hdr = F::loadMeta(pm + ulong(g / F::MetaGroups) * PL_TILE_ROWS * F::MetaBytes);
  }
  template <class Sink>
  void dequant(uint g, Sink sink) thread {
    pl::dequant32_chunks<F>(packed, hdr, ushort(g % F::MetaGroups), sink);
  }
};

// The GGUF blocks of a native format, read in place (row r of a [N, k] tensor at w + r row_bytes). A group's codes
// come from two parts of its block that neighbouring groups share: Q (the low bits, qs/ql bytes) and H (the high
// bits, hmask/qh; none for Q4_K and Q8_0). loadQ(b, j, p) and loadH(b, j, p) load group j of block b's part into the
// payload p; qkey(j) and hkey(j) name the part inside the block, equal for groups that read the same bytes, so a walk
// loads a part once for all the groups that share it (NativeColumn::load). loadMeta(b) gives the block's scale fields
// as the plane format's Meta (so F::coef gives the planes' scales); codes(w, i, j) the 4 codes of elements 4i..4i+3 of
// group j, one a byte; chunk(b, j, c) reads only the words codes(w, c, j) and codes(w, c + 4, j) take, straight from
// block b, and gives them as (x, y) (the matrix tile's lane, which needs one chunk of each of its columns' groups).
// Q4_K and Q5_K read 16 bytes at once (rows 16-byte aligned: blocks of 144 and 176 bytes);
// Q3_K, Q6_K and Q8_0 blocks (110, 210, 34 bytes) are 2-byte aligned, read a halfword at a time.
inline uint pl_nat_u32(device const uchar *p) {
  device const ushort *h = (device const ushort *)p;
  return uint(h[0]) | uint(h[1]) << 16;
}
inline void pl_nat_words(device const uchar *p, thread uint (&w)[8]) {
#pragma unroll
  for (ushort i = 0; i < 8; ++i) w[i] = pl_nat_u32(p + 4 * i);
}
template <class F>
struct pl_nat;
// Q4_K: d, dmin, 12 scale bytes, qs; group j is nibble j & 1 of qs bytes 32 (j >> 1) .. + 31 (Q shared by 2 groups).
template <>
struct pl_nat<pl::FmtQ4K> {
  struct Payload { uint4 q[2]; };
  static constexpr constant bool HasH = false;
  static ushort qkey(ushort j) { return j >> 1; }
  static ushort hkey(ushort) { return 0; }
  static void loadQ(device const uchar *b, ushort j, thread Payload &r) {
    device const uint4 *q = (device const uint4 *)(b + 16 + 32 * (j >> 1));
    r.q[0] = q[0];
    r.q[1] = q[1];
  }
  static void loadH(device const uchar *, ushort, thread Payload &) {}
  static uint4 loadMeta(device const uchar *b) { return *((device const uint4 *)b); }
  static uint codes(Payload w, ushort i, ushort j) { return (w.q[i >> 2][i & 3] >> (4 * (j & 1))) & 0x0F0F0F0Fu; }
  static uint2 chunk(device const uchar *b, ushort j, ushort c) {
    device const uint *q = (device const uint *)(b + 16 + 32 * (j >> 1)) + c;
    return (uint2(q[0], q[4]) >> uint(4 * (j & 1))) & 0x0F0F0F0Fu;
  }
};
// Q5_K: Q4_K's header, qh (bit j of byte e: element e's fifth bit; H shared by the block's 8 groups), qs from 48 as
// Q4_K's.
template <>
struct pl_nat<pl::FmtQ5K> {
  struct Payload { uint4 q[2], h[2]; };
  static constexpr constant bool HasH = true;
  static ushort qkey(ushort j) { return j >> 1; }
  static ushort hkey(ushort) { return 0; }
  static void loadQ(device const uchar *b, ushort j, thread Payload &r) {
    device const uint4 *q = (device const uint4 *)(b + 48 + 32 * (j >> 1));
    r.q[0] = q[0];
    r.q[1] = q[1];
  }
  static void loadH(device const uchar *b, ushort, thread Payload &r) {
    device const uint4 *h = (device const uint4 *)(b + 16);
    r.h[0] = h[0];
    r.h[1] = h[1];
  }
  static uint4 loadMeta(device const uchar *b) { return *((device const uint4 *)b); }
  static uint codes(Payload w, ushort i, ushort j) {
    return ((w.q[i >> 2][i & 3] >> (4 * (j & 1))) & 0x0F0F0F0Fu) | (((w.h[i >> 2][i & 3] >> j) & 0x01010101u) << 4);
  }
  static uint2 chunk(device const uchar *b, ushort j, ushort c) {
    device const uint *q = (device const uint *)(b + 48 + 32 * (j >> 1)) + c, *h = (device const uint *)(b + 16) + c;
    return ((uint2(q[0], q[4]) >> uint(4 * (j & 1))) & 0x0F0F0F0Fu) |
           (((uint2(h[0], h[4]) >> uint(j)) & 0x01010101u) << 4);
  }
};
// Q6_K: ql, qh, 16 int8 scales, d; group j = 4 n + u: nibble u >> 1 of ql bytes 64 n + 32 (u & 1) .. (Q shared by
// groups j and j + 2), bit pair u of qh bytes 128 + 32 n .. (H shared by 4 groups).
template <>
struct pl_nat<pl::FmtQ6K> {
  struct Payload { uint q[8], h[8]; };
  static constexpr constant bool HasH = true;
  static ushort qkey(ushort j) { return 2 * (j >> 2) + (j & 1); }
  static ushort hkey(ushort j) { return j >> 2; }
  static void loadQ(device const uchar *b, ushort j, thread Payload &r) {
    pl_nat_words(b + 64 * (j >> 2) + 32 * (j & 1), r.q);
  }
  static void loadH(device const uchar *b, ushort j, thread Payload &r) { pl_nat_words(b + 128 + 32 * (j >> 2), r.h); }
  static pl::FmtQ6K::Meta loadMeta(device const uchar *b) {
    pl::FmtQ6K::Meta m;
    m.sc = uint4(pl_nat_u32(b + 192), pl_nat_u32(b + 196), pl_nat_u32(b + 200), pl_nat_u32(b + 204));
    m.d = uint(*((device const ushort *)(b + 208)));
    return m;
  }
  static uint codes(Payload w, ushort i, ushort j) {
    return ((w.q[i] >> (4 * ((j >> 1) & 1))) & 0x0F0F0F0Fu) | (((w.h[i] >> (2 * (j & 3))) & 0x03030303u) << 4);
  }
  static uint2 chunk(device const uchar *b, ushort j, ushort c) {
    device const uchar *q = b + 64 * (j >> 2) + 32 * (j & 1) + 4 * c, *h = b + 128 + 32 * (j >> 2) + 4 * c;
    const uint2 ql = uint2(pl_nat_u32(q), pl_nat_u32(q + 16)), qh = uint2(pl_nat_u32(h), pl_nat_u32(h + 16));
    return ((ql >> uint(4 * ((j >> 1) & 1))) & 0x0F0F0F0Fu) | (((qh >> uint(2 * (j & 3))) & 0x03030303u) << 4);
  }
};
// Q3_K: hmask (bit j of byte e: element e's high bit, set for +4; H shared by the block's 8 groups), qs, 12 scale
// bytes, d; group j = 4 n + u: bit pair u of qs bytes 32 + 32 n .. (Q shared by 4 groups).
template <>
struct pl_nat<pl::FmtQ3K> {
  struct Payload { uint q[8], h[8]; };
  static constexpr constant bool HasH = true;
  static ushort qkey(ushort j) { return j >> 2; }
  static ushort hkey(ushort) { return 0; }
  static void loadQ(device const uchar *b, ushort j, thread Payload &r) { pl_nat_words(b + 32 + 32 * (j >> 2), r.q); }
  static void loadH(device const uchar *b, ushort, thread Payload &r) { pl_nat_words(b, r.h); }
  static uint4 loadMeta(device const uchar *b) {
    return uint4(uint(*((device const ushort *)(b + 108))), pl_nat_u32(b + 96), pl_nat_u32(b + 100),
                 pl_nat_u32(b + 104));
  }
  static uint codes(Payload w, ushort i, ushort j) {
    return ((w.q[i] >> (2 * (j & 3))) & 0x03030303u) | (((w.h[i] >> j) & 0x01010101u) << 2);
  }
  static uint2 chunk(device const uchar *b, ushort j, ushort c) {
    device const uchar *q = b + 32 + 32 * (j >> 2) + 4 * c, *h = b + 4 * c;
    const uint2 ql = uint2(pl_nat_u32(q), pl_nat_u32(q + 16)), qh = uint2(pl_nat_u32(h), pl_nat_u32(h + 16));
    return ((ql >> uint(2 * (j & 3))) & 0x03030303u) | (((qh >> uint(j)) & 0x01010101u) << 2);
  }
};
// Q8_0: d, 32 int8 values; one group a block.
template <>
struct pl_nat<pl::FmtQ80> {
  struct Payload { uint q[8]; };
  static constexpr constant bool HasH = false;
  static ushort qkey(ushort) { return 0; }
  static ushort hkey(ushort) { return 0; }
  static void loadQ(device const uchar *b, ushort, thread Payload &r) { pl_nat_words(b + 2, r.q); }
  static void loadH(device const uchar *, ushort, thread Payload &) {}
  static ushort loadMeta(device const uchar *b) { return *((device const ushort *)b); }
  static uint codes(Payload w, ushort i, ushort) { return w.q[i]; }
  static uint2 chunk(device const uchar *b, ushort, ushort c) {
    return uint2(pl_nat_u32(b + 2 + 4 * c), pl_nat_u32(b + 18 + 4 * c));
  }
};

// The GGUF rows of a [N, k] tensor at w, row_bytes apart (pl_moe_args' plane1 / up_plane1 for these passes; meta
// unused). The walk goes a group a step, but loads each block part once for the groups that share it (Q3_K: the
// hmask once a block, the qs bytes once for 4 groups, so 24 words a block in place of 8 x 16), and a block's header
// once, with its first group (or the walk's). A part that is not reloaded keeps the bytes the next group reads, so the
// codes, values and sums are the per-group walk's, bit for bit; only fewer loads are issued.
template <class F>
struct NativeColumn {
  enum : uint { Groups = kPlFormats[F::Id].block_elements / 32, Bytes = kPlFormats[F::Id].block_bytes };
  typedef pl_nat<F> N;
  device const uchar *row;
  typename N::Payload packed;
  typename F::Meta hdr;
  uint qat, hat;  // block * Groups + the part's key of the loaded Q and H parts
  void at(device const uchar *w, ulong row_bytes, ulong, uint, uint column) thread { row = w + column * row_bytes; }
  void load(uint g, bool fresh) thread {
    const uint block = g / Groups;
    const ushort j = ushort(g % Groups);
    device const uchar *b = row + ulong(block) * Bytes;
    const uint q = block * Groups + N::qkey(j), h = block * Groups + N::hkey(j);
    if (fresh || q != qat) N::loadQ(b, j, packed);
    if (N::HasH && (fresh || h != hat)) N::loadH(b, j, packed);
    qat = q;
    hat = h;
    if (fresh || j == 0) hdr = N::loadMeta(b);
  }
  // The planes' value of 4 codes: staged_linear's (code - Zero) s or fma(code, s, m), Q8_0's code d, each the exact
  // product (or fma) rounded once to f32 and once to f16, as larch_dequant rounds ggml's f32 value.
  static half4 value(uint q, float s, float m) {
    if constexpr (F::Int8) {
      return half4(float4(as_type<char4>(q)) * s);
    } else {
      const float4 code = float4(as_type<uchar4>(q)) - float(F::Zero);
      if (F::Zero) return half4(code * s);
      else return half4(fma(code, float4(s), float4(m)));
    }
  }
  template <class Sink>
  void dequant(uint g, Sink sink) thread {
    const ushort j = ushort(g % Groups);
    const pl::QuantCoef k = F::coef(hdr, j);
#pragma unroll
    for (ushort c = 0; c < 4; ++c)
      sink(c, value(N::codes(packed, c, j), k.s.x, k.m.x), value(N::codes(packed, ushort(c + 4), j), k.s.y, k.m.y));
  }
};

// ---- the tiles ----

// One simdgroup's decode tile over steps [step_begin, step_end) of K, walked in lockstep as Splash's MoE tiles walk:
// lane l dequantizes its column (col) of the step into the step's stage, the simdgroup meets at a barrier, the lane
// loads the next step's payload (and its meta unit when it enters a new one) while the step's matmul of the tile's
// Rows input rows runs. `input`: the tile's first row, rows input_size halves apart.
template <ushort Rows, class Col, class Acc>
inline void pl_st_accumulate(device half *input, uint input_size, thread Col &col, threadgroup half *stage, uint lane,
                             uint step_begin, uint step_end, thread Acc &acc) {
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor = matmul2d_descriptor(Rows, PL_ST_COLS, PL_ST_STEP, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{PL_ST_STEP, PL_ST_COLS},
                                                                 array<int, 2>{1, PL_ST_STEP});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + PL_ST_STEP * PL_ST_COLS,
                                                                 dextents<int, 2>{PL_ST_STEP, PL_ST_COLS},
                                                                 array<int, 2>{1, PL_ST_STEP});
  auto b0 = bt0.slice<PL_ST_STEP, PL_ST_COLS>(0, 0), b1 = bt1.slice<PL_ST_STEP, PL_ST_COLS>(0, 0);
  if (step_begin < step_end) {
    col.load(step_begin, true);
    for (uint s = step_begin; s < step_end; ++s) {
      const uint buffer = s & 1;
      threadgroup half *dst = stage + buffer * (PL_ST_STEP * PL_ST_COLS) + lane * PL_ST_STEP;
      // The group into the stage column: chunk c's elements 4c.. at dst + 4c, 16+4c.. at dst + 16 + 4c.
      col.dequant(s, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
        *((threadgroup half4 *)(dst + 4 * c)) = lo;
        *((threadgroup half4 *)(dst + 16 + 4 * c)) = hi;
      });
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (s + 1 < step_end) col.load(s + 1, false);
      auto a_slice = a.template slice<PL_ST_STEP, Rows>(s * PL_ST_STEP, 0);
      if (buffer) operation.run(a_slice, b1, acc);
      else operation.run(a_slice, b0, acc);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);  // the stage may be reused (parked sums) after the walk
}

// pl::column_dot_rows on a column source: each row's sum over groups [g_begin, g_end) of K, of its first `rows` rows
// (at most Rows), per group one fp32 chain of its 32 products in element order, then added to the row's sum; the
// next group's payload loads while the group's FMAs run. row_at(r) is 16-byte aligned.
template <ushort Rows, class Col, class RowAt>
inline void pl_column_dot(RowAt row_at, uint rows, thread Col &col, uint g_begin, uint g_end,
                          thread float (&sums)[Rows]) {
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  if (g_begin >= g_end) return;
  col.load(g_begin, true);
  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];  // v[i]: elements 4i..4i+3 of the group
    col.dequant(g, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
      v[c] = lo;
      v[4 + c] = hi;
    });
    if (g + 1 < g_end) col.load(g + 1, false);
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

// Runs run(integral_constant<ushort, R>{}) for R the rows of the matmul that holds a Max-row tile's `rows` live rows:
// the first of 8, 16, 32 and Max that does (Splash's moe_live_rows and moe_matmul_rows), so an expert's partial last
// tile does not pay Max rows' matmul steps. Each matmul sums a row's products over the same steps in the same order,
// and Splash's gguf-moe finds a row's sums the same bits on every one.
template <ushort Max, class Run>
inline void pl_live_rows(uint rows, Run run) {
  if constexpr (Max > 8) {
    if (rows <= 8) return run(integral_constant<ushort, 8>{});
  }
  if constexpr (Max > 16) {
    if (rows <= 16) return run(integral_constant<ushort, 16>{});
  }
  if constexpr (Max > 32) {
    if (rows <= 32) return run(integral_constant<ushort, 32>{});
  }
  run(integral_constant<ushort, Max>{});
}

// A simdgroup's sums of its 32 columns (origin + lane) over the tile's live rows and its K partition [first, last) of
// groups, parked as fp32 [row][column] in its own stage (PL_ST_STAGE(Rows) halves): the column tile for a column-tile
// tile (live row r read at row_at(r), parked at row r), else the staged tile on the matmul of `rows` rows of x
// (pl_live_rows), each parked at its row of x, which reads up to Rows - 1 rows of x past them. x and rows: the tile's
// grouped rows and its live rows, or a step's input rows in place and their count (the gate/up pass's p.in_place).
// Col: the weights' source; w, plane1, meta as Col::at takes them.
template <template <class> class Col, ushort Rows, class RowAt>
inline void pl_st_sums(uint fmt, const pl_moe_tile tile, device half *x, uint rows, RowAt row_at, uint input_size,
                       device const uchar *w, ulong plane1, ulong meta, uint expert_rows, uint origin, uint first,
                       uint last, threadgroup half *my, uint lane) {
  threadgroup float *parked = reinterpret_cast<threadgroup float *>(my);
  pl::format_switch(fmt, [&](auto f) {
    typedef decltype(f) F;
    Col<F> col;
    col.at(w, plane1, meta, input_size, tile.expert * expert_rows + origin + lane);
    if (tile.column) {
      float sums[2];
      pl_column_dot<2>(row_at, tile.rows, col, first, last, sums);
      for (uint r = 0; r < tile.rows; ++r) parked[r * PL_ST_COLS + lane] = sums[r];
      return;
    }
    pl_live_rows<Rows>(rows, [&](auto live) {
      constexpr ushort R = decltype(live)::value;
      auto acc = pl_st_accumulator<R>(x, input_size, my);
      pl_zero(acc);
      pl_st_accumulate<R>(x, input_size, col, my, lane, first, last, acc);
      pl_elements(acc, [&](uint row, uint column, float v) { parked[row * PL_ST_COLS + column] = v; });
    });
  });
}

// The partitions' parked sums of half (or gate/up) `which`, row `row`, in partition order, in a Rows-row pass's stage.
template <ushort Rows, ushort Partitions>
inline float pl_st_total(threadgroup half *stage, uint which, uint row, uint lane) {
  float total = 0.0f;
  for (uint partition = 0; partition < Partitions; ++partition)
    total += reinterpret_cast<threadgroup const float *>(stage + (partition * 2 + which) * PL_ST_STAGE(Rows))
        [row * PL_ST_COLS + lane];
  return total;
}

// The grouped input rows (moe_gather_rows): threadgroup (tile, part) copies the part's 256 columns of the tile's
// routes' x rows to their grouped rows, 8 rows at once, each thread 8 columns (16 bytes) of one row (none for a tile
// of 0 rows). Grid (tiles, k / 256), 256 threads. Bindings: x (f16 [rows][k], x_rs apart), tiles, grouped routes,
// grouped out (k halves a row), args (x_rs, k, slots, tiles).
kernel void vv_pl_moe_gather(device const uchar *x [[buffer(0)]], device const pl_moe_tile *tiles [[buffer(1)]],
                             device const uint *routes [[buffer(2)]], device uchar *grouped [[buffer(3)]],
                             constant pl_moe_args &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= p.tiles) return;
  const pl_moe_tile tile = tiles[group.x];
  const uint column = group.y * 256 + (thread_index % 32) * 8;
  for (uint r = thread_index / 32; r < tile.rows; r += 8) {
    const uint at = tile.first + r;
    *reinterpret_cast<device uint4 *>(grouped + (ulong(at) * p.k + column) * 2) =
        *reinterpret_cast<device const uint4 *>(x + ulong(routes[at] / p.slots) * p.x_rs + ulong(column) * 2);
  }
}

// The gate and up passes in one (moe_expert_gguf_gate_up): threadgroup (x, y) runs a gate simdgroup and an up
// simdgroup on the same 32 columns of tile y (and their K partitions), each through its own stage over the tile's
// grouped rows. Output: vv_silu_mul's expression of the f16 gate and up sums, each route's at its route's row (out_rs
// apart), so out is [rows, slots, n] as larch_fused_moe_gate_up's, and with args.keep the same half at its grouped row
// of kept (n halves a row), the down pass's grouped input. Tiles of 0 rows store nothing.
// Tiles of up to Rows routes. Grid (n / 32, tiles + sh_tiles), 64 Partitions threads. Bindings: grouped x (k halves a
// row, Rows - 1 rows past the last readable; with args.in_place the step's rows in place, readable to the tile's
// matmul rows), gate weights, up weights, tiles, grouped routes, out, kept, then the
// shared expert's four (below), args. vv_pl_moe_st_gu_k* (8
// rows) and vv_pl_moe_st_gu_m<Rows>_k*: the weights in planes; vv_nat_moe_st_gu_k* (8 rows): the GGUF rows,
// args.plane1 and up_plane1 their row bytes. args.sh_tiles more tiles (planes only) run the shared expert on the
// shared x (binding 7) by its gate and up (8, 9) into the shared out (10), args at 11: pl_moe_args' sh_* note.
template <template <class> class Col, ushort Rows, ushort Partitions>
kernel void vv_pl_moe_st_gu(device half *x [[buffer(0)]], device const uchar *gw [[buffer(1)]],
                            device const uchar *uw [[buffer(2)]], device const pl_moe_tile *tiles [[buffer(3)]],
                            device const uint *routes [[buffer(4)]], device uchar *out [[buffer(5)]],
                            device half *kept [[buffer(6)]], device half *sx [[buffer(7)]],
                            device const uchar *sgw [[buffer(8)]], device const uchar *suw [[buffer(9)]],
                            device uchar *sout [[buffer(10)]], constant pl_moe_args &p [[buffer(11)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[2 * Partitions * PL_ST_STAGE(Rows)];
  threadgroup half gate[Rows][PL_ST_COLS];
  if (group.y >= p.tiles + p.sh_tiles) return;
  // A shared expert tile (its rows of sx, in place): grid rows [0, sh_tiles) with p.sh_first, else past `tiles`.
  const bool sh = p.sh_first ? group.y < p.sh_tiles : group.y >= p.tiles;
  pl_moe_tile tile;
  if (sh) {
    const uint at = (p.sh_first ? group.y : group.y - p.tiles) * Rows;
    tile = pl_moe_tile{0u, at, min(uint(Rows), p.sh_rows - at), 0u};
  } else {
    tile = tiles[p.sh_first ? group.y - p.sh_tiles : group.y];
  }
  if (tile.rows == 0) return;
  const uint up = simd_group % 2, partition = simd_group / 2, K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint origin = group.x * PL_ST_COLS;
  // A routed tile's input: its grouped rows from x's row tile.first, or with p.in_place the step's rows in place (x
  // its first), whose matmul runs all of them, live row r at the row of its route (routes[tile.first + r] / slots),
  // its sums parked at that row; a column tile reads its live rows alone either way, parked at r.
  const bool in_place = p.in_place != 0 && !sh;
  device half *xt = sh ? sx + ulong(tile.first) * K : in_place ? x : x + ulong(tile.first) * K;
  const auto row_of = [&](uint r) -> uint { return in_place ? routes[tile.first + r] / p.slots : r; };
  const auto row_at = [&](uint r) { return (device const half *)(xt + ulong(row_of(r)) * K); };
  const auto parked_row = [&](uint r) -> uint { return in_place && !tile.column ? row_of(r) : r; };
  const uint rows = in_place ? p.in_place : tile.rows;
  if (sh)
    pl_st_sums<Col, Rows>(p.sh_fmt, tile, xt, rows, row_at, K, up ? suw : sgw, up ? p.sh_up_plane1 : p.sh_plane1,
                          up ? p.sh_up_meta : p.sh_meta, p.n, origin, first, last,
                          stage + simd_group * PL_ST_STAGE(Rows), lane);
  else
    pl_st_sums<Col, Rows>(p.fmt, tile, xt, rows, row_at, K, (up ? uw : gw) + (tile.expert >= p.split ? p.cold : 0),
                          up ? p.up_plane1 : p.plane1,
                          up ? p.up_meta : p.meta, p.n, origin, first, last,
                          stage + simd_group * PL_ST_STAGE(Rows), lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition == 0 && !up)
    for (uint r = 0; r < tile.rows; ++r)
      gate[r][lane] = half(pl_st_total<Rows, Partitions>(stage, 0, parked_row(r), lane));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition != 0 || !up) return;
  for (uint r = 0; r < tile.rows; ++r) {
    const float g = float(gate[r][lane]),
                u = float(half(pl_st_total<Rows, Partitions>(stage, 1, parked_row(r), lane)));
    const half v = half(g / (1.0f + exp(-g)) * u);
    if (sh) {
      ((device half *)(sout + ulong(tile.first + r) * p.sh_out_rs))[origin + lane] = v;
      continue;
    }
    device half *o = (device half *)(out + ulong(routes[tile.first + r]) * p.out_rs);
    o[origin + lane] = v;
    if (p.keep) kept[ulong(tile.first + r) * p.n + origin + lane] = v;
  }
}

// The down pass (moe_expert_gguf_down): threadgroup (x, y) computes 64 columns of tile y, two simdgroups of 32
// columns (and their K partitions) over the tile's grouped activation rows. Output: each route's unweighted f32 sums
// at its route's row (out_rs apart), which vv_moe_reduce adds by weight in slot order. Tiles of 0 rows store nothing.
// Tiles of up to Rows routes. Grid (n / 64, tiles + sh_tiles), 64 Partitions threads. Bindings: grouped x (k halves a
// row, Rows - 1 rows past the last readable), weights, tiles, grouped routes, out, the shared expert's two (below),
// args. vv_pl_moe_st_down_k* (8 rows) and
// vv_pl_moe_st_down_m<Rows>_k*: the weights in planes; vv_nat_moe_st_down_k* (8 rows): the GGUF rows, args.plane1
// their row bytes. args.sh_tiles more tiles (planes only) run the shared expert's down on the shared x (binding 5) by
// its weights (6), f32 sums into out from args.sh_out_at, args at 7: pl_moe_args' sh_* note.
template <template <class> class Col, ushort Rows, ushort Partitions>
kernel void vv_pl_moe_st_down(device half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                              device const pl_moe_tile *tiles [[buffer(2)]], device const uint *routes [[buffer(3)]],
                              device uchar *out [[buffer(4)]], device half *sx [[buffer(5)]],
                              device const uchar *sw [[buffer(6)]], constant pl_moe_args &p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint simd_group [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[2 * Partitions * PL_ST_STAGE(Rows)];
  if (group.y >= p.tiles + p.sh_tiles) return;
  // A shared expert tile (its rows of sx, in place): grid rows [0, sh_tiles) with p.sh_first, else past `tiles`.
  const bool sh = p.sh_first ? group.y < p.sh_tiles : group.y >= p.tiles;
  pl_moe_tile tile;
  if (sh) {
    const uint at = (p.sh_first ? group.y : group.y - p.tiles) * Rows;
    tile = pl_moe_tile{0u, at, min(uint(Rows), p.sh_rows - at), 0u};
  } else {
    tile = tiles[p.sh_first ? group.y - p.sh_tiles : group.y];
  }
  if (tile.rows == 0) return;
  const uint half_index = simd_group % 2, partition = simd_group / 2, K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint origin = group.x * 2 * PL_ST_COLS + half_index * PL_ST_COLS;
  device half *xt = (sh ? sx : x) + ulong(tile.first) * K;  // the tile's grouped rows (or shared rows in place)
  const auto row_at = [&](uint r) { return (device const half *)(xt + ulong(r) * K); };
  if (sh)
    pl_st_sums<Col, Rows>(p.sh_fmt, tile, xt, tile.rows, row_at, K, sw, p.sh_plane1, p.sh_meta, p.n, origin, first,
                          last, stage + simd_group * PL_ST_STAGE(Rows), lane);
  else
    pl_st_sums<Col, Rows>(p.fmt, tile, xt, tile.rows, row_at, K, w + (tile.expert >= p.split ? p.cold : 0), p.plane1,
                          p.meta, p.n, origin, first, last, stage + simd_group * PL_ST_STAGE(Rows), lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition != 0) return;
  for (uint r = 0; r < tile.rows; ++r) {
    const float v = pl_st_total<Rows, Partitions>(stage, half_index, r, lane);
    if (sh) {
      ((device float *)(out + p.sh_out_at + ulong(tile.first + r) * p.n * 4))[origin + lane] = v;
      continue;
    }
    device uchar *o = out + ulong(routes[tile.first + r]) * p.out_rs;
    if (p.weighted == 2) ((device half *)o)[origin + lane] = half(v);
    else ((device float *)o)[origin + lane] = v;
  }
}

#define PL_ST(P)                                                                                                   \
  template [[host_name("vv_pl_moe_st_gu_k" #P)]] kernel decltype(vv_pl_moe_st_gu<PlaneColumn, 8, P>)              \
      vv_pl_moe_st_gu<PlaneColumn, 8, P>;                                                                          \
  template [[host_name("vv_pl_moe_st_down_k" #P)]] kernel decltype(vv_pl_moe_st_down<PlaneColumn, 8, P>)          \
      vv_pl_moe_st_down<PlaneColumn, 8, P>;                                                                        \
  template [[host_name("vv_nat_moe_st_gu_k" #P)]] kernel decltype(vv_pl_moe_st_gu<NativeColumn, 8, P>)            \
      vv_pl_moe_st_gu<NativeColumn, 8, P>;                                                                         \
  template [[host_name("vv_nat_moe_st_down_k" #P)]] kernel decltype(vv_pl_moe_st_down<NativeColumn, 8, P>)        \
      vv_pl_moe_st_down<NativeColumn, 8, P>;
PL_ST(1)  // 2 K partitions asked 33,792 bytes of threadgroup memory on the M5 (limit 32,768)
#undef PL_ST
// The wider tiles on the planes (backend.mm's pl_tile picks them, as Splash's selectMoe does). Declared threadgroup
// bytes, gate/up and down: 8 rows 8,704 and 8,192; 16 rows 9,216 and 8,192; 32 rows 10,240 and 8,192; 64 rows (fp32
// sums of 64 rows park in 8 KB a simdgroup) 20,480 and 16,384. A size the device cannot build is left out at open.
#define PL_ST_WIDE(R, P)                                                                                           \
  template [[host_name("vv_pl_moe_st_gu_m" #R "_k" #P)]] kernel decltype(vv_pl_moe_st_gu<PlaneColumn, R, P>)      \
      vv_pl_moe_st_gu<PlaneColumn, R, P>;                                                                          \
  template [[host_name("vv_pl_moe_st_down_m" #R "_k" #P)]] kernel decltype(vv_pl_moe_st_down<PlaneColumn, R, P>)  \
      vv_pl_moe_st_down<PlaneColumn, R, P>;
PL_ST_WIDE(16, 1)
PL_ST_WIDE(32, 1)
PL_ST_WIDE(64, 1)
#undef PL_ST_WIDE

// The expert tiles of a step (moe_group_routes), as pl_group_args describes them. Thread t counts routes t, t +
// threads, .. into their experts; takes experts [t per, t per + per), per = experts / threads rounded up, whose first
// grouped row and tile come from a simdgroup prefix of the threads' (routes, tiles) and the simdgroups' totals; writes
// their tiles, and the empty tiles past the last of its stride; then places its experts' routes, scanning every route's
// expert in route order (16 bits each, 8 a threadgroup word that all threads read at once: pairs / 8 reads a thread,
// where a scan of the lower routes a route took O(pairs^2) for a prefill chunk's thousands). Past PL_GROUP_MAX_PAIRS
// routes (LARCH_METAL_MOE_GROUP_PAIRS) the counts come from device memory and the scan runs in blocks of
// PL_GROUP_MAX_PAIRS routes, each copied into threadgroup memory between two barriers: Splash's moe_group_routes_phase
// reads its routes from device memory twice too (count, then place), so its grouping has no cap; this keeps ascending
// route order within an expert, so a call's tiles and routes are the ones the routes' blocks would give in one
// threadgroup of unbounded memory. With args.scatter, the routes are placed as Splash places them instead: every thread
// scans only its own routes, each taking its expert's next row from an atomic cursor (no order within an expert; a
// row's sums are its own in any tile, so the outputs keep their bits). One threadgroup of a multiple of 32 threads, at
// most 1024 (backend.mm: 256; perf.mm: the routes rounded up to a power of two, 32 to 1024). Bindings: ids (i32
// [pairs], each in [0, experts)), tiles (`pairs` of them, then pl_moe_grids with args.grids), grouped routes (`pairs`),
// table (i32 [experts] with args.remap, else any buffer, unread), args. experts <= 512, tile_rows >= 1. Threadgroup
// memory: 12,544 bytes (PL_GROUP_MAX_PAIRS 4096), at any pairs.
kernel void vv_pl_moe_group(device const int *ids [[buffer(0)]], device pl_moe_tile *tiles [[buffer(1)]],
                            device uint *routes [[buffer(2)]], device const uchar *table [[buffer(3)]],
                            constant pl_group_args &p [[buffer(4)]],
                            uint t [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 expert_of[PL_GROUP_MAX_PAIRS / 8];  // route r's expert at ushort r; 0xFFFF past the last route
  threadgroup atomic_uint counts[512];
  threadgroup uint firsts[512];  // expert e's next grouped row, which only its thread touches after the prefix
  threadgroup uint2 totals[32];  // a simdgroup's (routes, tiles)
  threadgroup ushort *expert16 = reinterpret_cast<threadgroup ushort *>(expert_of);
  const uint pairs = p.pairs, experts = p.experts, rows = p.tile_rows, block = PL_GROUP_MAX_PAIRS;
  // The first block's routes (all of them up to PL_GROUP_MAX_PAIRS) in expert16, padded to whole words.
  const uint words = (min(pairs, block) + 7) / 8;
  for (uint e = t; e < experts; e += threads) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = t; r < max(words * 8, pairs); r += threads) {
    if (r >= pairs) {
      expert16[r] = 0xFFFF;
      continue;
    }
    const int e = ids[r];
    if (r < block) expert16[r] = ushort(e);
    atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint per = (experts + threads - 1) / threads, e0 = min(t * per, experts), e1 = min(e0 + per, experts);
  uint2 own = 0;  // (routes, tiles) of the thread's experts
  for (uint e = e0; e < e1; ++e) {
    const uint count = atomic_load_explicit(&counts[e], memory_order_relaxed);
    own += uint2(count, (count + rows - 1) / rows);
  }
  uint2 before = simd_prefix_exclusive_sum(own);
  if (lane == 31) totals[simd_group] = before + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint tile_count = 0;
  for (uint s = 0; s < threads / 32; ++s) {
    if (s < simd_group) before += totals[s];
    tile_count += totals[s].y;
  }
  if (p.grids && t == 0) {  // the passes' grids over the live tiles alone (pl_moe_grids), past the `pairs` tiles
    device pl_moe_grids *g = reinterpret_cast<device pl_moe_grids *>(tiles + pairs);
    const uint live = p.sh_tiles + tile_count;
    g->gather[0] = tile_count, g->gather[1] = p.gather_parts, g->gather[2] = 1u, g->gather[3] = 0u;
    g->pass[0] = p.pass_columns, g->pass[1] = live, g->pass[2] = 1u, g->pass[3] = 0u;
    g->down[0] = p.down_columns, g->down[1] = live, g->down[2] = 1u, g->down[3] = 0u;
    g->count_word[0] = tile_count, g->count_word[1] = 0u, g->count_word[2] = 0u, g->count_word[3] = 0u;
  }
  uint row_at = before.x, tile_at = before.y;
  for (uint e = e0; e < e1; ++e) {
    const uint count = atomic_load_explicit(&counts[e], memory_order_relaxed),
               column = count <= p.column_rows ? 1u : 0u;
    firsts[e] = row_at;
    // remap: expert e's place in the store (vv_moe_remap's); a tile of no routes is never written, so an expert no
    // route picks never reads its table entry.
    uint place = e;
    if (p.remap && count) {
      const int s = *reinterpret_cast<device const int *>(table + ulong(e) * p.table_rs);
      place = s >= 0 ? uint(s) : uint(int(p.split) - 1 - s);
    }
    for (uint done = 0; done < count; done += rows)
      tiles[tile_at++] = pl_moe_tile{place, row_at + done, min(rows, count - done), column};
    row_at += count;
  }
  for (uint i = tile_count + t; i < pairs; i += threads) tiles[i] = pl_moe_tile{0u, 0u, 0u, 0u};
  if (p.scatter) {  // Splash's placement: counts become each expert's cursor, once every thread has read its own
    for (uint e = e0; e < e1; ++e) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = t; r < pairs; r += threads) {
      const uint e = uint(ids[r]);
      routes[firsts[e] + atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed)] = r;
    }
    return;
  }
  // One block (pairs <= PL_GROUP_MAX_PAIRS) has no barrier after this, so a thread without experts may leave.
  if (e0 >= e1 && pairs <= block) return;
  for (uint first = 0; first < pairs; first += block) {
    const uint n = min(block, pairs - first), w = (n + 7) / 8;
    if (first) {  // the next block's routes, once every thread has scanned the last
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = t; r < w * 8; r += threads) expert16[r] = r < n ? ushort(ids[first + r]) : ushort(0xFFFF);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < w; ++i) {
      const uint4 word = expert_of[i];
#pragma unroll
      for (uint j = 0; j < 8; ++j) {
        const uint e = (word[j / 2] >> (16 * (j % 2))) & 0xFFFFu;
        if (e - e0 < e1 - e0) routes[firsts[e]++] = first + i * 8 + j;
      }
    }
  }
}

// ---- the matrix tile: dense mmvq at 3 to 16 rows and quant_gemm to MX_MAX_ROWS (LARCH_METAL_DENSE_SPLASH) ----
// Ported from Splash (https://github.com/incoai/splash, Apache-2.0, splash/LICENSE): runtime/metal/kernels/common/
// gguf_matrix_tile.h (matrix_coord, matrix_sums) and decode/linear_gguf_matrix.metal (gguf_matrix_a_m16 to _m64's fold
// and split reduce, row groups on the grid's z). Changed (splash/VENDORED): two column sources, the GGUF blocks read in
// place (vv_nat_mx*: pl_nat::chunk, NativeColumn::value, the f16 value larch_dequant gives) and the planes as Splash
// reads them (vv_pl_mx*, the dense planes dtypes: Splash's loadChunk on Larch's tile-local layout); f16
// activations, read through a tensor of each fragment's live rows (MPP bounds the rows past them) where Splash pads its
// input to 16 rows; one format a kernel instead of fused_formats;
// a ragged last column tile (decoding column n - 1 again for the columns past n, storing none of them); the
// destination read through get_multidimensional_index instead of Splash's fixed layout; bias and f16 or f32 out as
// ops.metal's store_c; the split's arrival word kept in the fold's threadgroup memory once the fold has read it, so the
// threadgroup holds 16 KB (shader validation counts it twice against 32 KB); a fragment with no live rows (a last row
// group's past m) runs no matmul2d, where Splash multiplies its padding rows; device memory in the arrival's barriers.

// This lane's place in matmul2d(16, 32, 16)'s simdgroup layouts (Splash's matrix_coord, Metal 4 MPP from macOS 26.4,
// half and int8 alike): right operand element 4 j + i is column y + 8 j, input x + i of the 16-input step. So in a
// 32-input group the lane's elements of the first step are chunk x / 4's lo (elements 4c..4c+3 of the group) and of
// the second step its hi (16 + 4c..), for its four columns y, y + 8, y + 16 and y + 24.
inline ushort2 pl_mx_coord(ushort lane) {
  return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// The matrix tile's column sources: at(w, p, column) places a lane on its four columns column + 8 j (j = 0..3) of w,
// chunk(j, g, c, lo, hi) decodes chunk c of group g of column j: lo its elements 4c..4c+3, hi 16+4c..16+4c+3, each the
// f16 value larch_dequant gives.
// The GGUF rows read in place (row r at w + r b_rs), NativeColumn's values. A column past n decodes column n - 1 (a
// ragged last column tile), which the tile never stores.
template <class F>
struct MxNative {
  device const uchar *rows[4];
  void at(device const uchar *w, constant mm_args &p, uint column) thread {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) rows[j] = w + ulong(min(column + 8u * j, p.n - 1)) * p.b_rs;
  }
  void chunk(ushort j, uint g, ushort c, thread half4 &lo, thread half4 &hi) thread {
    typedef NativeColumn<F> C;
    device const uchar *b = rows[j] + ulong(g / C::Groups) * C::Bytes;
    const ushort u = ushort(g % C::Groups);
    const uint2 q = pl_nat<F>::chunk(b, u, c);
    const pl::QuantCoef k = F::coef(pl_nat<F>::loadMeta(b), u);
    lo = C::value(q.x, k.s.x, k.m.x);
    hi = C::value(q.y, k.s.y, k.m.y);
  }
};
// Splash's planes (planes_abi.h) of the [n, k] tensor at w, as Splash's matrix_sums reads them: one address a region
// for the lane's first column, column j's entries 8 j plane rows on, which lie in its 64-row tile (column a multiple
// of 32 plus at most 7; n a multiple of 64, so every column is live). The tile's region offsets are pl_layout's,
// which k and the format fix.
template <class F>
struct MxPlanes {
  device const uchar *c0, *c1, *cm;
  void at(device const uchar *w, constant mm_args &p, uint column) thread {
    const ulong groups = p.k / 32, units = groups / F::MetaGroups;
    const ulong plane1 = PL_TILE_ROWS * groups * F::P0, meta = plane1 + PL_TILE_ROWS * groups * F::P1;
    device const uchar *tile = w + ulong(column / PL_TILE_ROWS) * (meta + PL_TILE_ROWS * units * F::MetaBytes);
    const ulong row = column % PL_TILE_ROWS;
    c0 = tile + row * F::P0;
    c1 = tile + plane1 + row * F::P1;
    cm = tile + meta + row * F::MetaBytes;
  }
  void chunk(ushort j, uint g, ushort c, thread half4 &lo, thread half4 &hi) thread {
    const ulong at = ulong(g) * PL_TILE_ROWS + 8u * j;
    const typename F::Chunk q = F::loadChunk(c0 + at * F::P0, c1 + at * F::P1, c);
    const typename F::Meta m = F::loadMeta(cm + (ulong(g / F::MetaGroups) * PL_TILE_ROWS + 8u * j) * F::MetaBytes);
    pl::dequant_chunk<F>(q, F::coef(m, ushort(g % F::MetaGroups)), lo, hi);
  }
};

// Element (r, n) of out: bias[n] added when there is one, then stored as f32 or f16 (ops.metal's store_c).
inline void pl_mx_store(device uchar *out, constant mm_args &p, device const uchar *bias, uint r, uint n, float v) {
  if (p.has_bias) v += *(device const float *)(bias + ulong(n) * p.bias_rs);
  device uchar *row = out + ulong(r) * p.c_rs;
  if (p.c_f32) ((device float *)row)[n] = v;
  else ((device half *)row)[n] = half(v);
}

// Splash's split_arrive_last on a threadgroup word: true in every thread of the last of `splits` partitions to
// arrive at `counter`, after each thread's device-scope fence. The first barrier also ends every read of the fold's
// memory that `arrival` reuses. Its barriers hold device memory too, as the staged tile's st_last: with threadgroup
// memory alone, metal_compare's split_repeat under shader validation on an M5 (9 Dec) found 3 of 1,050 calls of
// quant_gemm q3_k 512 x 2048 at 33 rows (2 splits, 3 fragments) differing from the first run, and 0 of 3,000 with
// them (plain runs: 0 either way).
inline bool pl_mx_last(device atomic_uint *counter, uint splits, uint tid, threadgroup uint *arrival) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0) *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (*arrival != splits - 1) return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return true;
}

/// mmvq and quant_gemm on the matrix tile: out[r, n] = x[r, :] . w[n, :] + bias[n] for the rows of x. Grid (ceil(n /
/// MX_COLS), splits, row groups), MX_SG simdgroups a threadgroup (args.h). Threadgroup (t, p, z) owns columns MX_COLS t
/// .. + MX_COLS - 1 over partition p of k's 32-input groups for row group z: Fragments fragments of MX_ROWS rows from
/// row MX_ROWS Fragments z, each fragment's sums run on the weights its lanes decoded once for all of them (Splash's
/// matrix_sums, its _m16 to _m64 pipelines). Split, each partition stores its f32 sums to parts [splits, m, n] and the
/// last to arrive (counters[z * tiles + t], zero between calls) adds them in partition order. A row's sum depends on
/// its own x and the shape alone, never on the other rows. Src reads w (MxNative or MxPlanes).
/// Padded (vv_*_mxp*, LARCH_METAL_MX_PAD): x's buffer holds every row of each fragment with live rows (MX_ROWS of
/// them), so its 16-input steps are tensors of static extents with no bounds to check, as Splash's matrix_sums reads
/// them (it pads its input to whole fragments; reading live rows alone was among the forms it measured 10-39% slower,
/// gguf_matrix_tile.h). The rows past the live ones are whatever the buffer holds there: their sums, never stored,
/// meet no live row's. Else x is read through a tensor of each fragment's live rows, which MPP bounds.
/// mx_tile is threadgroup tg's work, vv_mx's and each segment's of vv_pl_mxs (fold: the threadgroup's
/// [MX_SG][MX_ROWS][MX_COLS] floats).
template <class Src, ushort Fragments, bool Padded>
inline void mx_tile(device const uchar *w, device half *x, device const uchar *bias, device uchar *out,
                    device coherent(device) float *parts, device atomic_uint *counters, constant st_args &a, uint3 tg,
                    ushort sg, ushort lane, threadgroup float (*fold)[MX_ROWS][MX_COLS]) {
  constexpr uint group_rows = Fragments * MX_ROWS;
  const uint m = a.mm.m, n = a.mm.n, groups = a.mm.k / 32, splits = a.splits, split = tg.y;
  const uint tid = uint(sg) * 32 + lane, column0 = tg.x * MX_COLS, row0 = tg.z * group_rows;
  const uint live = min(m - row0, group_rows);
  const uint begin = split * groups / splits, end = (split + 1) * groups / splits;
  const int x_ld = int(a.mm.a_rs / 2);
  typedef tensor<device half, typename conditional<Padded, extents<int, 16, MX_ROWS>, dextents<int, 2>>::type,
                 tensor_inline>
      x_t;
  constexpr auto descriptor =
      matmul2d_descriptor(MX_ROWS, MX_COLS, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> op;
  auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
  // A cooperative tensor is no array element: the fragments' sums are four tensors, those past Fragments unused.
  auto s0 = op.template get_destination_cooperative_tensor<x_t, decltype(first), float>();
  [[maybe_unused]] auto s1 = op.template get_destination_cooperative_tensor<x_t, decltype(first), float>();
  [[maybe_unused]] auto s2 = op.template get_destination_cooperative_tensor<x_t, decltype(first), float>();
  [[maybe_unused]] auto s3 = op.template get_destination_cooperative_tensor<x_t, decltype(first), float>();
  // Fragment f's live rows (0 for a last row group's fragments past m: uniform over the threadgroup).
  const auto rows_of = [&](uint f) { return live > f * MX_ROWS ? min(live - f * MX_ROWS, uint(MX_ROWS)) : 0u; };
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(0u, s0);
    if constexpr (Fragments > 1) fn(1u, s1);
    if constexpr (Fragments > 2) fn(2u, s2);
    if constexpr (Fragments > 3) fn(3u, s3);
  };
  each([&](uint, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort i = 0; i < sums.get_capacity(); ++i)
      if (sums.is_valid_element(i)) sums[i] = 0.0f;
  });
  const ushort2 coord = pl_mx_coord(lane);
  const ushort chunk = coord.x / 4;
  Src src;
  src.at(w, a.mm, column0 + coord.y);
  for (uint g = begin + sg; g < end; g += MX_SG) {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      half4 lo, hi;
      src.chunk(j, g, chunk, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4 * j + i] = lo[i];
        second[4 * j + i] = hi[i];
      }
    }
    each([&](uint f, thread auto &sums) __attribute__((always_inline)) {
      const uint r = rows_of(f);
      if (!r) return;
      device half *xf = x + ulong(row0 + f * MX_ROWS) * uint(x_ld) + g * 32;
      if constexpr (Padded) {
        x_t x0(xf, extents<int, 16, MX_ROWS>(), array<int, 2>({1, x_ld}));
        x_t x1(xf + 16, extents<int, 16, MX_ROWS>(), array<int, 2>({1, x_ld}));
        op.run(x0, first, sums);
        op.run(x1, second, sums);
      } else {
        x_t x0(xf, dextents<int, 2>(16, int(r)), array<int, 2>({1, x_ld}));
        x_t x1(xf + 16, dextents<int, 2>(16, int(r)), array<int, 2>({1, x_ld}));
        op.run(x0, first, sums);
        op.run(x1, second, sums);
      }
    });
  }
  // Fragment by fragment, the simdgroups' sums meet in threadgroup memory; each thread folds two outputs of each in
  // simdgroup order.
  constexpr uint outputs = MX_ROWS * MX_COLS / (MX_SG * 32);
  each([&](uint f, thread auto &sums) __attribute__((always_inline)) {
    const uint r0 = row0 + f * MX_ROWS, live_f = rows_of(f);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the last fragment's reads of fold are done
#pragma unroll
    for (ushort i = 0; i < sums.get_capacity(); ++i) {
      if (!sums.is_valid_element(i)) continue;
      const auto index = sums.get_multidimensional_index(i);
      fold[sg][index[1]][index[0]] = sums[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint o = 0; o < outputs; ++o) {
      const uint e = tid + o * MX_SG * 32, r = e / MX_COLS, c = e % MX_COLS, cn = column0 + c;
      float total = 0.0f;
      for (uint s = 0; s < MX_SG; ++s) total += fold[s][r][c];
      if (r >= live_f || cn >= n) continue;
      if (splits > 1) parts[(ulong(split) * m + r0 + r) * n + cn] = total;
      else pl_mx_store(out, a.mm, bias, r0 + r, cn, total);
    }
  });
  if (splits == 1) return;
  device atomic_uint *counter = counters + tg.z * ((n + MX_COLS - 1) / MX_COLS) + tg.x;
  if (!pl_mx_last(counter, splits, tid, (threadgroup uint *)&fold[0][0][0])) return;
#pragma unroll
  for (uint f = 0; f < Fragments; ++f) {
    const uint r0 = row0 + f * MX_ROWS, live_f = rows_of(f);
#pragma unroll
    for (uint o = 0; o < outputs; ++o) {
      const uint e = tid + o * MX_SG * 32, r = e / MX_COLS, c = e % MX_COLS, cn = column0 + c;
      if (r >= live_f || cn >= n) continue;
      float total = 0.0f;
      // Every partition's sums, this one's included, read back from parts in partition order: no thread-private
      // copy of its own (Splash's split_sum keeps one), the form the split_repeat runs passed.
      for (uint p = 0; p < splits; ++p) total += parts[(ulong(p) * m + r0 + r) * n + cn];
      pl_mx_store(out, a.mm, bias, r0 + r, cn, total);
    }
  }
  if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

template <class Src, ushort Fragments, bool Padded>
kernel void vv_mx(device const uchar *w [[buffer(0)]], device half *x [[buffer(1)]],
                  device const uchar *bias [[buffer(2)]], device uchar *out [[buffer(3)]],
                  device coherent(device) float *parts [[buffer(4)]], device atomic_uint *counters [[buffer(5)]],
                  constant st_args &a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float fold[MX_SG][MX_ROWS][MX_COLS];
  mx_tile<Src, Fragments, Padded>(w, x, bias, out, parts, counters, a, tg, sg, lane, fold);
}

/// LARCH_METAL_MX_JOIN: up to MXS_SEGS projections of one x of at most MX_ROWS rows on planes weights in one
/// dispatch (args.h mxs_args), as Splash's gguf_matrix_fused runs a layer's input projections. The threadgroups cover
/// the segments' column tiles in order; each runs its segment's vv_pl_mx16 or vv_pl_mxp16 work (mx_tile, one
/// fragment) on that segment's weight, format, output, K split and split scratch, so every output holds the bytes of
/// its own matrix tile call. F0 and F1: the segments' formats (fmt 0 and 1; the same where they share one), so the
/// compiler builds, and allocates registers for, these two decodes alone (Splash's fused_formats). Grid (the
/// segments' column tiles, the most K partitions of any segment); a threadgroup past its segment's partitions ends at
/// once, uniform over the threadgroup. Bindings: the segments' weights (0-3), x (4), their outputs (5-8; unused ones
/// any buffer), parts and counters (any buffer where no segment splits), mxs_args.
template <class F0, class F1, bool Padded>
kernel void vv_pl_mxs(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                      device const uchar *w2 [[buffer(2)]], device const uchar *w3 [[buffer(3)]],
                      device half *x [[buffer(4)]], device uchar *o0 [[buffer(5)]], device uchar *o1 [[buffer(6)]],
                      device uchar *o2 [[buffer(7)]], device uchar *o3 [[buffer(8)]],
                      device coherent(device) float *parts [[buffer(9)]], device atomic_uint *counters [[buffer(10)]],
                      constant mxs_args &a [[buffer(11)]], uint3 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float fold[MX_SG][MX_ROWS][MX_COLS];
  uint s = 0;
  while (s + 1 < a.segs && tg.x >= a.seg[s + 1].first) ++s;
  constant mxs_seg &g = a.seg[s];
  if (tg.y >= g.a.splits) return;
  device const uchar *w = s == 0 ? w0 : s == 1 ? w1 : s == 2 ? w2 : w3;
  device uchar *o = s == 0 ? o0 : s == 1 ? o1 : s == 2 ? o2 : o3;
  const uint3 t = uint3(tg.x - g.first, tg.y, 0u);
  device coherent(device) float *p = parts + g.parts_at;
  device atomic_uint *c = counters + g.counters_at;
  device const uchar *none = (device const uchar *)x;  // no bias: has_bias 0
  if (g.fmt == 0) mx_tile<MxPlanes<F0>, 1, Padded>(w, x, none, o, p, c, g.a, t, sg, lane, fold);
  else mx_tile<MxPlanes<F1>, 1, Padded>(w, x, none, o, p, c, g.a, t, sg, lane, fold);
}

#define PL_MX(fmt, F, R, Fr)                                                                                     \
  template [[host_name("vv_nat_mx" #R "_" #fmt)]] kernel decltype(vv_mx<MxNative<pl::F>, Fr, false>)             \
      vv_mx<MxNative<pl::F>, Fr, false>;                                                                           \
  template [[host_name("vv_pl_mx" #R "_" #fmt)]] kernel decltype(vv_mx<MxPlanes<pl::F>, Fr, false>)              \
      vv_mx<MxPlanes<pl::F>, Fr, false>;                                                                           \
  template [[host_name("vv_nat_mxp" #R "_" #fmt)]] kernel decltype(vv_mx<MxNative<pl::F>, Fr, true>)             \
      vv_mx<MxNative<pl::F>, Fr, true>;                                                                            \
  template [[host_name("vv_pl_mxp" #R "_" #fmt)]] kernel decltype(vv_mx<MxPlanes<pl::F>, Fr, true>)              \
      vv_mx<MxPlanes<pl::F>, Fr, true>;
#define PL_MX_ROWS(fmt, F) PL_MX(fmt, F, 16, 1) PL_MX(fmt, F, 32, 2) PL_MX(fmt, F, 48, 3) PL_MX(fmt, F, 64, 4)
PL_MX_ROWS(q3_k, FmtQ3K)
PL_MX_ROWS(q4_k, FmtQ4K)
PL_MX_ROWS(q5_k, FmtQ5K)
PL_MX_ROWS(q6_k, FmtQ6K)
PL_MX_ROWS(q8_0, FmtQ80)
#undef PL_MX_ROWS
#undef PL_MX

// vv_pl_mxs_<f0>_<f1> and vv_pl_mxsp_<f0>_<f1> (padded x) for each pair of the tile's formats, f0 no later than f1 in
// the order below (backend.mm's mxs_format): the dispatch's segments hold one or two of them.
#define PL_MXS(f0, F0, f1, F1)                                                                                 \
  template [[host_name("vv_pl_mxs_" #f0 "_" #f1)]] kernel decltype(vv_pl_mxs<pl::F0, pl::F1, false>)          \
      vv_pl_mxs<pl::F0, pl::F1, false>;                                                                        \
  template [[host_name("vv_pl_mxsp_" #f0 "_" #f1)]] kernel decltype(vv_pl_mxs<pl::F0, pl::F1, true>)          \
      vv_pl_mxs<pl::F0, pl::F1, true>;
PL_MXS(q3_k, FmtQ3K, q3_k, FmtQ3K)
PL_MXS(q3_k, FmtQ3K, q4_k, FmtQ4K)
PL_MXS(q3_k, FmtQ3K, q5_k, FmtQ5K)
PL_MXS(q3_k, FmtQ3K, q6_k, FmtQ6K)
PL_MXS(q3_k, FmtQ3K, q8_0, FmtQ80)
PL_MXS(q4_k, FmtQ4K, q4_k, FmtQ4K)
PL_MXS(q4_k, FmtQ4K, q5_k, FmtQ5K)
PL_MXS(q4_k, FmtQ4K, q6_k, FmtQ6K)
PL_MXS(q4_k, FmtQ4K, q8_0, FmtQ80)
PL_MXS(q5_k, FmtQ5K, q5_k, FmtQ5K)
PL_MXS(q5_k, FmtQ5K, q6_k, FmtQ6K)
PL_MXS(q5_k, FmtQ5K, q8_0, FmtQ80)
PL_MXS(q6_k, FmtQ6K, q6_k, FmtQ6K)
PL_MXS(q6_k, FmtQ6K, q8_0, FmtQ80)
PL_MXS(q8_0, FmtQ80, q8_0, FmtQ80)
#undef PL_MXS

// ---- the prefill tile on the planes: a deferred dequant's gemm of a planes dtype (backend.mm gemm) ----
// Ported from Splash (https://github.com/incoai/splash at 26e237f, Apache-2.0, splash/LICENSE):
// runtime/metal/kernels/shared/gguf_linear.metal gguf_prefill_sums and common/gguf_staged_tile.h gguf_staged_steps at
// GGUF_PREFILL_SIMDGROUPS 4, GGUF_PREFILL_SIMDGROUP_ROWS 32, GGUF_TILE_COLUMNS 64 and GGUF_PREFILL_STEP 64 (args.h's
// PF_*), the lockstep walk. Changed (splash/VENDORED): f16 activations read in place, through a tensor of the
// PF_SG_ROWS rows that end at m at most (vv_pl_pfw_*) or of the simdgroup's live rows (vv_pl_pf_*); one format a
// kernel; c = alpha x . w^T + beta c + bias stored as f16 or f32 (vv_gemm_q's job, which mm_args describes) where
// Splash stores bf16 through its epilogues; the planes' regions at Larch's tile-local offsets.

/// c = alpha x . w^T + beta c + bias for a planes w [n, k] (n a multiple of 64, k of PF_K): grid as vv_gemm_pf's (row
/// tiles of PF_M on x when m_fast, else column tiles of PF_N), PF_SG simdgroups a threadgroup. A threadgroup owns PF_M
/// rows by one plane tile's PF_N columns of c. A step of PF_K inputs, thread t stages group t / PF_N of the step of
/// column t % PF_N, all 32 inputs at once (F::load, then dequant32 as Splash's), so the threadgroup's loads of each
/// plane region are one contiguous run of the tile's 64 entries a group; the threadgroup meets at one barrier a step
/// (the other stage's last reader ran its matmul before this step's staging) and each simdgroup runs its PF_SG_ROWS-row
/// matmul2d on the stage. Each thread loads the next step's payload, and its meta unit where it enters a new one,
/// after the barrier, while the step's matmul runs. A simdgroup whose rows all lie past m stages and meets every
/// barrier but runs no matmul. A weight's f16 value is larch_dequant's; only the order of the k sums differs from
/// dequant + gemm.
/// Whole (vv_pl_pfw_*, LARCH_METAL_PF_WHOLE): x and the stage are tensors of static extents, a simdgroup's PF_SG_ROWS
/// rows by PF_K inputs and the stage's PF_K by PF_N, so MPP checks no bounds, as Splash's gguf_staged_steps reads them
/// (static slices; reading live rows alone was among the forms Splash measured 10-39% slower for its matrix tile, and
/// LARCH_METAL_MX_PAD's padded matrix tile gained 3.1% at 4 chats). A simdgroup with fewer rows left than PF_SG_ROWS
/// (the call's last) reads the PF_SG_ROWS rows that end at m instead, every one in bounds (the host takes the tile
/// from PF_SG_ROWS rows on), and stores only its own, from m0: the simdgroup before it stores the rows before them.
/// Else x is read through a tensor of the simdgroup's live rows, which MPP bounds.
/// Ep (LARCH_METAL_PF_EPILOGUE, whole tiles only): 0 picks the store per call, as above; PF_EP_PLAIN stores the common
/// call's sums alone (alpha 1, beta 0, no bias, f16 c) and PF_EP_ADD adds them onto an f32 c (alpha 1, beta 1, no
/// bias: a residual add), each without the other stores' code, the general store's bits (1 * v + 1 * c is v + c).
/// PF_EP_TAIL (LARCH_METAL_PF_TAIL, whole tiles only): the plain store's call with no test of each element, as
/// Splash's prefill store (gguf_prefill_sums) has none: the test alone took 16% of the q5_k 1024 x 8192 x 2048 tile's
/// time (pf_ab, M5, 12 Dec: 2,716 against 2,269 us; 2,541 with the checked loop kept beside an unchecked one, so this
/// kernel holds one store loop). Every simdgroup that owns rows stores all its PF_SG_ROWS rows (n is a multiple of
/// PF_N): rows m0 on into c, or, the simdgroup short of rows, the PF_SG_ROWS rows that end at m into `bias`, the tail
/// [PF_SG_ROWS, n] f16 (a plain call has no bias), whose rows from m0 on vv_pl_pf_tail then copies into c. Each row
/// of c gets the plain store's bits, once, from the simdgroup that stores it today.
template <class F, bool Whole, int Ep = 0>
kernel void vv_pl_pf(device half *a [[buffer(0)]], device const uchar *w [[buffer(1)]],
                     device uchar *bias [[buffer(2)]], device uchar *c [[buffer(3)]],
                     constant mm_args &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint KS = PF_K, GPS = KS / 32;
  static_assert(PF_N * GPS == PF_SG * 32, "a thread stages one group of one column a step");
  static_assert(PF_N == PL_TILE_ROWS, "a threadgroup's columns are one plane tile");
  threadgroup half stage[2 * PF_N * KS];
  typedef typename conditional<Whole, extents<int, int(KS), int(PF_N)>, dextents<int, 2>>::type stage_e;
  typedef typename conditional<Whole, extents<int, int(KS), int(PF_SG_ROWS)>, dextents<int, 2>>::type x_e;
  typedef tensor<threadgroup half, stage_e, tensor_inline> stage_t;
  typedef tensor<device half, x_e, tensor_inline> x_t;
  constexpr auto descriptor = matmul2d_descriptor(PF_SG_ROWS, PF_N, KS, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> op;
  const auto stage_at = [&](threadgroup half *at) __attribute__((always_inline)) {
    if constexpr (Whole)
      return stage_t(at, stage_e(), array<int, 2>({1, int(KS)}));
    else
      return stage_t(at, stage_e(int(KS), int(PF_N)), array<int, 2>({1, int(KS)}));
  };
  stage_t b0 = stage_at(stage), b1 = stage_at(stage + PF_N * KS);
  const uint m0 = (p.m_fast ? tg.x : tg.y) * PF_M + sg * PF_SG_ROWS, n0 = (p.m_fast ? tg.y : tg.x) * PF_N;
  const bool owns = m0 < p.m;  // uniform per simdgroup
  // The first row this simdgroup reads: m0, or (Whole) the first of the PF_SG_ROWS rows that end at m.
  const uint base = Whole && owns ? min(m0, p.m - uint(PF_SG_ROWS)) : m0;
  const int x_ld = int(p.a_rs / 2);
  [[maybe_unused]] const int rows = owns ? int(p.m - m0) : 0;  // live rows, the extent of x (not Whole)
  device half *x = a + (owns ? ulong(base) * ulong(x_ld) : 0);
  auto acc = op.template get_destination_cooperative_tensor<x_t, stage_t, float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  const uint tid = uint(sg) * 32 + lane, col = tid % PF_N, gi = tid / PF_N, steps = p.k / KS;
  const ulong groups = p.k / 32, units = groups / F::MetaGroups;
  const ulong plane1 = PL_TILE_ROWS * groups * F::P0, meta = plane1 + PL_TILE_ROWS * groups * F::P1;
  device const uchar *tile = w + ulong(n0 / PL_TILE_ROWS) * (meta + PL_TILE_ROWS * units * F::MetaBytes);
  device const uchar *t0 = tile + col * F::P0, *t1 = tile + plane1 + col * F::P1;
  device const uchar *tm = tile + meta + col * F::MetaBytes;
  // The payload of the group this thread stages next, and that group's meta unit.
  typename F::Payload packed = F::load(t0 + ulong(gi) * PL_TILE_ROWS * F::P0, t1 + ulong(gi) * PL_TILE_ROWS * F::P1);
  typename F::Meta hdr = F::loadMeta(tm + ulong(gi / F::MetaGroups) * PL_TILE_ROWS * F::MetaBytes);
  for (uint s = 0; s < steps; ++s) {
    const uint g = s * GPS + gi;
    threadgroup half *st = stage + (s & 1) * (PF_N * KS) + col * KS + gi * 32;
    pl::dequant32_chunks<F>(packed, hdr, ushort(g % F::MetaGroups),
                            [&](ushort q, half4 lo, half4 hi) __attribute__((always_inline)) {
                              *((threadgroup half4 *)(st + 4 * q)) = lo;
                              *((threadgroup half4 *)(st + 16 + 4 * q)) = hi;
                            });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1 < steps) {
      const uint next = g + GPS;
      packed = F::load(t0 + ulong(next) * PL_TILE_ROWS * F::P0, t1 + ulong(next) * PL_TILE_ROWS * F::P1);
      if (next / F::MetaGroups != g / F::MetaGroups)
        hdr = F::loadMeta(tm + ulong(next / F::MetaGroups) * PL_TILE_ROWS * F::MetaBytes);
    }
    if (owns) {
      if constexpr (Whole) {
        x_t xt(x + s * KS, x_e(), array<int, 2>({1, x_ld}));
        if (s & 1)
          op.run(xt, b1, acc);
        else
          op.run(xt, b0, acc);
      } else {
        x_t xt(x + s * KS, x_e(int(KS), rows), array<int, 2>({1, x_ld}));
        if (s & 1)
          op.run(xt, b1, acc);
        else
          op.run(xt, b0, acc);
      }
    }
  }
  if (!owns) return;
  if constexpr (Ep == PF_EP_TAIL) {
    const bool whole = base == m0;  // uniform per simdgroup: its rows all lie below m
    device uchar *out = whole ? c + ulong(m0) * p.c_rs : bias;
    const ulong out_rs = whole ? p.c_rs : ulong(p.n) * 2;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto index = acc.get_multidimensional_index(i);
      ((device half *)(out + ulong(index[1]) * out_rs))[n0 + uint(index[0])] = half(acc[i]);
    }
    return;
  }
  if constexpr (Ep == PF_EP_ADD) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto index = acc.get_multidimensional_index(i);
      const uint r = base + uint(index[1]), cn = n0 + uint(index[0]);  // r: the row of c
      if (r < m0 || r >= p.m || cn >= p.n) continue;
      device float *row = (device float *)(c + ulong(r) * p.c_rs);
      row[cn] = acc[i] + row[cn];
    }
    return;
  }
  // The common call (alpha 1, beta 0, no bias, f16 c) stores each sum as it is, the general store's bits (1 * v is v),
  // without its tests of each element: metal_perf linear about 4-6% faster on q36's prompt shapes (DK2, M5, 10 Dec).
  if (Ep == PF_EP_PLAIN || (p.alpha == 1.0f && p.beta == 0.0f && !p.has_bias && !p.c_f32)) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto index = acc.get_multidimensional_index(i);
      const uint r = base + uint(index[1]), cn = n0 + uint(index[0]);  // r: the row of c
      if (r < m0 || r >= p.m || cn >= p.n) continue;
      ((device half *)(c + ulong(r) * p.c_rs))[cn] = half(acc[i]);
    }
    return;
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint r = base + uint(index[1]), cn = n0 + uint(index[0]);  // r: the row of c
    if (r < m0 || r >= p.m || cn >= p.n) continue;
    float v = p.alpha * acc[i];
    device uchar *row = c + ulong(r) * p.c_rs;
    if (p.beta != 0.0f) v += p.beta * (p.c_f32 ? ((device float *)row)[cn] : float(((device half *)row)[cn]));
    pl_mx_store(c, p, bias, r, cn, v);
  }
}

#define PL_PF(fmt, F)                                                                                  \
  template [[host_name("vv_pl_pf_" #fmt)]] kernel decltype(vv_pl_pf<pl::F, false>) vv_pl_pf<pl::F, false>; \
  template [[host_name("vv_pl_pfw_" #fmt)]] kernel decltype(vv_pl_pf<pl::F, true>) vv_pl_pf<pl::F, true>;    \
  template [[host_name("vv_pl_pfwp_" #fmt)]] kernel decltype(vv_pl_pf<pl::F, true, PF_EP_PLAIN>)               \
      vv_pl_pf<pl::F, true, PF_EP_PLAIN>;                                                                         \
  template [[host_name("vv_pl_pfwa_" #fmt)]] kernel decltype(vv_pl_pf<pl::F, true, PF_EP_ADD>)                 \
      vv_pl_pf<pl::F, true, PF_EP_ADD>;                                                                          \
  template [[host_name("vv_pl_pfwt_" #fmt)]] kernel decltype(vv_pl_pf<pl::F, true, PF_EP_TAIL>)                \
      vv_pl_pf<pl::F, true, PF_EP_TAIL>;
PL_PF(q3_k, FmtQ3K)
PL_PF(q4_k, FmtQ4K)
PL_PF(q5_k, FmtQ5K)
PL_PF(q6_k, FmtQ6K)
PL_PF(q8_0, FmtQ80)
#undef PL_PF

/// The tail's rows from m0 on into c, after vv_pl_pfwt_* (PF_EP_TAIL): thread (x, y) copies halves 8x to 8x + 7 of
/// c's row m - m % PF_SG_ROWS + y, the tail's row PF_SG_ROWS - m % PF_SG_ROWS + y (the tail holds the PF_SG_ROWS rows
/// that end at m). Grid n / 8 by m % PF_SG_ROWS.
kernel void vv_pl_pf_tail(device const uchar *tail [[buffer(0)]], device uchar *c [[buffer(1)]],
                          constant mm_args &p [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
  const uint q = p.m % PF_SG_ROWS;
  *(device uint4 *)(c + ulong(p.m - q + t.y) * p.c_rs + t.x * 16) =
      *(device const uint4 *)(tail + ulong(PF_SG_ROWS - q + t.y) * p.n * 2 + t.x * 16);
}
