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
#include "args.h"
#include "planes_formats.h"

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
                                 p.plane1, p.meta, column, first, last, sums);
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

// ---- dequant of a dense planes dtype (backend.mm dequant, LARCH_METAL_DENSE_PLANES) ----

// Thread (r, g) writes group g of row r of the [rows, k] planes tensor at w (its first tile) as f16 at out + r rs1,
// each value larch_dequant's (dequant32_chunks, as the tiles stage it). Rows run along the grid's x, so a simdgroup's
// loads of a group are one run of each region's entries. a.cols: k. Grid (rows, k / 32).
template <class F>
kernel void vv_pl_dequant(device const uchar *w [[buffer(0)]], device uchar *out [[buffer(1)]],
                          constant ew_args &a [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
  const uint r = t.x, g = t.y;
  const ulong groups = a.cols / 32, units = groups / F::MetaGroups;
  const ulong plane1 = PL_TILE_ROWS * groups * F::P0, meta = plane1 + PL_TILE_ROWS * groups * F::P1;
  device const uchar *tile = w + ulong(r / PL_TILE_ROWS) * (meta + PL_TILE_ROWS * units * F::MetaBytes);
  const ulong at = ulong(g) * PL_TILE_ROWS + r % PL_TILE_ROWS;
  const typename F::Payload packed = F::load(tile + at * F::P0, tile + plane1 + at * F::P1);
  const typename F::Meta hdr =
      F::loadMeta(tile + meta + (ulong(g / F::MetaGroups) * PL_TILE_ROWS + r % PL_TILE_ROWS) * F::MetaBytes);
  // Halves one at a time: out is only 2-byte aligned (larch.h).
  device half *o = (device half *)(out + ulong(r) * a.rs1) + ulong(g) * 32;
  pl::dequant32_chunks<F>(packed, hdr, ushort(g % F::MetaGroups), [&](ushort c, half4 lo, half4 hi) {
#pragma unroll
    for (ushort e = 0; e < 4; ++e) {
      o[4 * c + e] = lo[e];
      o[16 + 4 * c + e] = hi[e];
    }
  });
}
#define PL_DEQUANT(fmt, F) \
  template [[host_name("vv_pl_dequant_" #fmt)]] kernel decltype(vv_pl_dequant<pl::F>) vv_pl_dequant<pl::F>;
PL_DEQUANT(q3_k, FmtQ3K)
PL_DEQUANT(q4_k, FmtQ4K)
PL_DEQUANT(q5_k, FmtQ5K)
PL_DEQUANT(q6_k, FmtQ6K)
PL_DEQUANT(q8_0, FmtQ80)
#undef PL_DEQUANT

// ---- the expert passes' column path (moe_gguf.metal, moe_gguf_expert_tile.h) ----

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
  device const uchar *w = (up ? uw : gw) + (tile.expert >= p.split ? p.cold : 0);  // pl_moe_args' cold places
  const ulong plane1 = up ? p.up_plane1 : p.plane1, meta = up ? p.up_meta : p.meta;
  float sums[Rows];
  pl::format_switch(p.fmt, [&](auto f) {
    typedef decltype(f) F;
    pl::column_dot_rows<F, Rows>(
        [&](uint r) { return (device const half *)(x + ulong(routes[tile.first + r] / p.slots) * p.x_rs); },
        tile.rows, K, w, plane1, meta, row, first, last, sums);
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
        [&](uint r) { return (device const half *)(x + ulong(routes[tile.first + r]) * p.x_rs); }, tile.rows, K,
        w + (tile.expert >= p.split ? p.cold : 0), p.plane1, p.meta, row, first, last, sums);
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
