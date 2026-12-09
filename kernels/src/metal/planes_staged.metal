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
// group j, one a byte. Q4_K and Q5_K read 16 bytes at once (rows 16-byte aligned: blocks of 144 and 176 bytes);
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
// tile (reading the tile's grouped rows), else the staged tile on the matmul of its live rows (pl_live_rows), which
// reads up to Rows - 1 grouped rows past them. Col: the weights' source; w, plane1, meta as Col::at takes them.
template <template <class> class Col, ushort Rows>
inline void pl_st_sums(uint fmt, const pl_moe_tile tile, device half *x, uint input_size, device const uchar *w,
                       ulong plane1, ulong meta, uint expert_rows, uint origin, uint first, uint last,
                       threadgroup half *my, uint lane) {
  threadgroup float *parked = reinterpret_cast<threadgroup float *>(my);
  pl::format_switch(fmt, [&](auto f) {
    typedef decltype(f) F;
    Col<F> col;
    col.at(w, plane1, meta, input_size, tile.expert * expert_rows + origin + lane);
    if (tile.column) {
      float sums[2];
      pl_column_dot<2>([&](uint r) { return (device const half *)(x + ulong(r) * input_size); }, tile.rows, col,
                       first, last, sums);
      for (uint r = 0; r < tile.rows; ++r) parked[r * PL_ST_COLS + lane] = sums[r];
      return;
    }
    pl_live_rows<Rows>(tile.rows, [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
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
// apart), so out is [rows, slots, n] as larch_fused_moe_gate_up's. Tiles of 0 rows store nothing.
// Tiles of up to Rows routes. Grid (n / 32, tiles), 64 Partitions threads. Bindings: grouped x (k halves a row, Rows -
// 1 rows past the last readable), gate weights, up weights, tiles, grouped routes, out, args. vv_pl_moe_st_gu_k* (8
// rows) and vv_pl_moe_st_gu_m<Rows>_k*: the weights in planes; vv_nat_moe_st_gu_k* (8 rows): the GGUF rows,
// args.plane1 and up_plane1 their row bytes.
template <template <class> class Col, ushort Rows, ushort Partitions>
kernel void vv_pl_moe_st_gu(device half *x [[buffer(0)]], device const uchar *gw [[buffer(1)]],
                            device const uchar *uw [[buffer(2)]], device const pl_moe_tile *tiles [[buffer(3)]],
                            device const uint *routes [[buffer(4)]], device uchar *out [[buffer(5)]],
                            constant pl_moe_args &p [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[2 * Partitions * PL_ST_STAGE(Rows)];
  threadgroup half gate[Rows][PL_ST_COLS];
  if (group.y >= p.tiles) return;
  const pl_moe_tile tile = tiles[group.y];
  if (tile.rows == 0) return;
  const uint up = simd_group % 2, partition = simd_group / 2, K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint origin = group.x * PL_ST_COLS;
  pl_st_sums<Col, Rows>(p.fmt, tile, x + ulong(tile.first) * K, K, up ? uw : gw, up ? p.up_plane1 : p.plane1,
                        up ? p.up_meta : p.meta, p.n, origin, first, last,
                        stage + simd_group * PL_ST_STAGE(Rows), lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition == 0 && !up)
    for (uint r = 0; r < tile.rows; ++r) gate[r][lane] = half(pl_st_total<Rows, Partitions>(stage, 0, r, lane));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition != 0 || !up) return;
  for (uint r = 0; r < tile.rows; ++r) {
    const float g = float(gate[r][lane]), u = float(half(pl_st_total<Rows, Partitions>(stage, 1, r, lane)));
    device half *o = (device half *)(out + ulong(routes[tile.first + r]) * p.out_rs);
    o[origin + lane] = half(g / (1.0f + exp(-g)) * u);
  }
}

// The down pass (moe_expert_gguf_down): threadgroup (x, y) computes 64 columns of tile y, two simdgroups of 32
// columns (and their K partitions) over the tile's grouped activation rows. Output: each route's unweighted f32 sums
// at its route's row (out_rs apart), which vv_moe_reduce adds by weight in slot order. Tiles of 0 rows store nothing.
// Tiles of up to Rows routes. Grid (n / 64, tiles), 64 Partitions threads. Bindings: grouped x (k halves a row, Rows -
// 1 rows past the last readable), weights, tiles, grouped routes, out, args. vv_pl_moe_st_down_k* (8 rows) and
// vv_pl_moe_st_down_m<Rows>_k*: the weights in planes; vv_nat_moe_st_down_k* (8 rows): the GGUF rows, args.plane1
// their row bytes.
template <template <class> class Col, ushort Rows, ushort Partitions>
kernel void vv_pl_moe_st_down(device half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                              device const pl_moe_tile *tiles [[buffer(2)]], device const uint *routes [[buffer(3)]],
                              device uchar *out [[buffer(4)]], constant pl_moe_args &p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint simd_group [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[2 * Partitions * PL_ST_STAGE(Rows)];
  if (group.y >= p.tiles) return;
  const pl_moe_tile tile = tiles[group.y];
  if (tile.rows == 0) return;
  const uint half_index = simd_group % 2, partition = simd_group / 2, K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint origin = group.x * 2 * PL_ST_COLS + half_index * PL_ST_COLS;
  pl_st_sums<Col, Rows>(p.fmt, tile, x + ulong(tile.first) * K, K, w, p.plane1, p.meta, p.n, origin, first, last,
                        stage + simd_group * PL_ST_STAGE(Rows), lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition != 0) return;
  for (uint r = 0; r < tile.rows; ++r) {
    const float v = pl_st_total<Rows, Partitions>(stage, half_index, r, lane);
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

// The expert tiles of a step (moe_group_routes), as pl_group_args describes them. Thread t counts routes t,
// t + threads, .. into their experts; takes experts [t per, t per + per), per = experts / threads rounded up, whose
// first grouped row and tile come from a simdgroup prefix of the threads' (routes, tiles) and the simdgroups' totals;
// writes their tiles, and the empty tiles past the last of its stride; then places its experts' routes, scanning
// every route's expert in route order (16 bits each, 8 a threadgroup word that all threads read at once: pairs / 8
// reads a thread, where a scan of the lower routes a route took O(pairs^2) for a prefill chunk's thousands). One
// threadgroup of a multiple of 32 threads, at most 1024 (backend.mm: 256; perf.mm: the routes rounded up to a power of
// two, 32 to 1024). Bindings: ids (i32 [pairs], each in [0, experts)), tiles (`pairs` of them), grouped routes
// (`pairs`), args. pairs <= PL_GROUP_MAX_PAIRS, experts <= 512, tile_rows >= 1. Threadgroup memory: 12,544 bytes
// at PL_GROUP_MAX_PAIRS 4096.
kernel void vv_pl_moe_group(device const int *ids [[buffer(0)]], device pl_moe_tile *tiles [[buffer(1)]],
                            device uint *routes [[buffer(2)]], constant pl_group_args &p [[buffer(3)]],
                            uint t [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 expert_of[PL_GROUP_MAX_PAIRS / 8];  // route r's expert at ushort r; 0xFFFF past the last route
  threadgroup atomic_uint counts[512];
  threadgroup uint firsts[512];  // expert e's next grouped row, which only its thread touches after the prefix
  threadgroup uint2 totals[32];  // a simdgroup's (routes, tiles)
  threadgroup ushort *expert16 = reinterpret_cast<threadgroup ushort *>(expert_of);
  const uint pairs = p.pairs, experts = p.experts, rows = p.tile_rows, words = (pairs + 7) / 8;
  for (uint e = t; e < experts; e += threads) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = t; r < words * 8; r += threads) {
    if (r >= pairs) {
      expert16[r] = 0xFFFF;
      continue;
    }
    const int e = ids[r];
    expert16[r] = ushort(e);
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
  uint row_at = before.x, tile_at = before.y;
  for (uint e = e0; e < e1; ++e) {
    const uint count = atomic_load_explicit(&counts[e], memory_order_relaxed),
               column = count <= p.column_rows ? 1u : 0u;
    firsts[e] = row_at;
    for (uint done = 0; done < count; done += rows)
      tiles[tile_at++] = pl_moe_tile{e, row_at + done, min(rows, count - done), column};
    row_at += count;
  }
  for (uint i = tile_count + t; i < pairs; i += threads) tiles[i] = pl_moe_tile{0u, 0u, 0u, 0u};
  if (e0 >= e1) return;
  for (uint i = 0; i < words; ++i) {
    const uint4 word = expert_of[i];
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
      const uint e = (word[j / 2] >> (16 * (j % 2))) & 0xFFFFu;
      if (e - e0 < e1 - e0) routes[firsts[e]++] = i * 8 + j;
    }
  }
}
