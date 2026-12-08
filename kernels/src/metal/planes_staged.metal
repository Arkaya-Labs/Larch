// Splash's staged expert passes on its weight planes: each expert's routes of a decode step grouped into tiles of up
// to 8 rows, each tile's 32-column slices dequantized one 32-input step at a time into a half stage and multiplied by
// the tile's rows with MPP's matmul2d, so an expert's weights are read once for all its routes in the step. An
// expert's only tile of at most 2 routes runs the column tile instead (planes_formats.h), as Splash's does.
// Ported from Splash (https://github.com/incoai/splash at 26e237f, Apache-2.0, splash/LICENSE):
//   runtime/metal/kernels/common/gguf_staged_tile.h     staged_accumulator, gguf_elements, gguf_staged_steps (decode
//                                                       tile, 32 threads, lockstep walk), staged_accumulate
//   runtime/metal/kernels/common/gguf_staged.h          dequant32
//   runtime/metal/kernels/common/moe_gguf_expert_tile.h moe_gguf_expert_tile, moe_partition_total (the down pass)
//   runtime/metal/kernels/shared/moe_gguf.metal         moe_expert_gguf_gate_up (the m8 and m8k2 passes)
//   runtime/metal/kernels/shared/moe.metal              moe_gather_rows
// Changed (splash/VENDORED): f16 activations instead of bf16; five formats with a run-time switch (pl::format_switch)
// instead of function constants; 8-row tiles only (Splash's decode plans run m8 and m8k2); expert scales and shared
// experts left out (Larch's experts have neither); the gate/up activation as vv_silu_mul computes it from the f16
// gate and up (silu_gu in ops.metal); the down pass stores each route's unweighted f32 sums at its route, for
// vv_moe_reduce to add in slot order, where Splash stores bf16 grouped rows and combines them; a tile's column-tile
// choice comes from its descriptor (pl_moe_tile::column) instead of Splash's tile scan.
// MPP's matmul2d picks its code path by the deployment target: this file builds into its own metallib for macOS 26.4
// (Splash's floor), which a backend loads only there (metal.cmake).
// Keep the source order of float operations: before the includes.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "planes_formats.h"

using namespace mpp::tensor_ops;

// The decode tile: 8 rows, a simdgroup's 32 columns, one 32-input group a step (Splash's GGUF_STAGED_*).
#define PL_ST_ROWS 8
#define PL_ST_COLS 32
#define PL_ST_STEP 32
// A simdgroup's two stages (halves), which the walk alternates.
constant constexpr uint kPlStage = 2 * PL_ST_COLS * PL_ST_STEP;

// The group into a stage column: chunk c's pairs 0, 1 at dst + 4c, pairs 2, 3 at dst + 16 + 4c.
template <class F>
inline void pl_dequant32(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half *dst) {
  pl::dequant32_chunks<F>(w, meta, j, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
    *((threadgroup half4 *)(dst + 4 * c)) = lo;
    *((threadgroup half4 *)(dst + 16 + 4 * c)) = hi;
  });
}

// The destination of an 8-row tile, zeroed by the caller (returning an initialized cooperative tensor loses its
// initial values on Apple9 in run-time-format kernels, Splash notes).
inline auto pl_st_accumulator(device half *input, uint input_size, threadgroup half *stage) {
  auto a = tensor(input, dextents<int, 2>{int(input_size), PL_ST_ROWS}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor = matmul2d_descriptor(PL_ST_ROWS, PL_ST_COLS, PL_ST_STEP, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  auto a0 = a.template slice<PL_ST_STEP, PL_ST_ROWS>(0, 0);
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

// One simdgroup's decode tile over steps [step_begin, step_end) of K, walked in lockstep as Splash's MoE tiles walk:
// lane l dequantizes column origin + l of the step into the step's stage, the simdgroup meets at a barrier, the lane
// loads the next step's payload (and its meta unit when it enters a new one) while the step's matmul of the tile's 8
// input rows runs. `input`: the tile's first row, rows input_size halves apart.
template <class F, class Acc>
inline void pl_st_accumulate(device half *input, uint input_size, device const uchar *w0, device const uchar *w1,
                             device const uchar *meta, uint origin, threadgroup half *stage, uint lane,
                             uint step_begin, uint step_end, thread Acc &acc) {
  auto a = tensor(input, dextents<int, 2>{int(input_size), PL_ST_ROWS}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor = matmul2d_descriptor(PL_ST_ROWS, PL_ST_COLS, PL_ST_STEP, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = origin / PL_TILE_ROWS, plane_row = origin % PL_TILE_ROWS + lane;
  device const uchar *tw0 = w0 + (ulong(plane_tile) * groups * PL_TILE_ROWS + plane_row) * F::P0;
  device const uchar *tw1 = w1 + (ulong(plane_tile) * groups * PL_TILE_ROWS + plane_row) * F::P1;
  device const uchar *tmeta = meta + (ulong(plane_tile) * units * PL_TILE_ROWS + plane_row) * F::MetaBytes;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{PL_ST_STEP, PL_ST_COLS},
                                                                 array<int, 2>{1, PL_ST_STEP});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + PL_ST_STEP * PL_ST_COLS,
                                                                 dextents<int, 2>{PL_ST_STEP, PL_ST_COLS},
                                                                 array<int, 2>{1, PL_ST_STEP});
  auto b0 = bt0.slice<PL_ST_STEP, PL_ST_COLS>(0, 0), b1 = bt1.slice<PL_ST_STEP, PL_ST_COLS>(0, 0);
  if (step_begin < step_end) {
    typename F::Payload packed = F::load(tw0 + ulong(step_begin) * PL_TILE_ROWS * F::P0,
                                         tw1 + ulong(step_begin) * PL_TILE_ROWS * F::P1);
    typename F::Meta hdr = F::loadMeta(tmeta + ulong(step_begin / F::MetaGroups) * PL_TILE_ROWS * F::MetaBytes);
    for (uint s = step_begin; s < step_end; ++s) {
      const uint buffer = s & 1;
      pl_dequant32<F>(packed, hdr, ushort(s % F::MetaGroups),
                      stage + buffer * (PL_ST_STEP * PL_ST_COLS) + lane * PL_ST_STEP);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (s + 1 < step_end) {
        const uint next = s + 1;
        packed = F::load(tw0 + ulong(next) * PL_TILE_ROWS * F::P0, tw1 + ulong(next) * PL_TILE_ROWS * F::P1);
        if (next / F::MetaGroups != s / F::MetaGroups)
          hdr = F::loadMeta(tmeta + ulong(next / F::MetaGroups) * PL_TILE_ROWS * F::MetaBytes);
      }
      auto a_slice = a.template slice<PL_ST_STEP, PL_ST_ROWS>(s * PL_ST_STEP, 0);
      if (buffer) operation.run(a_slice, b1, acc);
      else operation.run(a_slice, b0, acc);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);  // the stage may be reused (parked sums) after the walk
}

// A simdgroup's sums of its 32 columns (origin + lane) over the tile's live rows and its K partition [first, last) of
// groups, parked as fp32 [row][column] in its own stage: the column tile for a column-tile tile (reading the tile's
// grouped rows), else the staged tile.
inline void pl_st_sums(uint fmt, const pl_moe_tile tile, device half *x, uint input_size, device const uchar *w,
                       ulong plane1, ulong meta, uint expert_rows, uint origin, uint first, uint last,
                       threadgroup half *my, uint lane) {
  threadgroup float *parked = reinterpret_cast<threadgroup float *>(my);
  pl::format_switch(fmt, [&](auto f) {
    typedef decltype(f) F;
    const uint row0 = tile.expert * expert_rows + origin;
    if (tile.column) {
      float sums[2];
      pl::column_dot_rows<F, 2>([&](uint r) { return (device const half *)(x + ulong(r) * input_size); }, tile.rows,
                                input_size, w, w + plane1, w + meta, row0 + lane, first, last, sums);
      for (uint r = 0; r < tile.rows; ++r) parked[r * PL_ST_COLS + lane] = sums[r];
      return;
    }
    auto acc = pl_st_accumulator(x, input_size, my);
    pl_zero(acc);
    pl_st_accumulate<F>(x, input_size, w, w + plane1, w + meta, row0, my, lane, first, last, acc);
    pl_elements(acc, [&](uint row, uint column, float v) { parked[row * PL_ST_COLS + column] = v; });
  });
}

// The partitions' parked sums of half (or gate/up) `which`, row `row`, in partition order.
template <ushort Partitions>
inline float pl_st_total(threadgroup half *stage, uint which, uint row, uint lane) {
  float total = 0.0f;
  for (uint partition = 0; partition < Partitions; ++partition)
    total += reinterpret_cast<threadgroup const float *>(stage + (partition * 2 + which) * kPlStage)
        [row * PL_ST_COLS + lane];
  return total;
}

// The grouped input rows (moe_gather_rows): threadgroup (tile, part) copies the part's 256 columns of the tile's
// routes' x rows to their grouped rows, 8 rows at once, each thread 8 columns (16 bytes) of one row. Grid (tiles,
// k / 256), 256 threads. Bindings: x (f16 [rows][k], x_rs apart), tiles, grouped routes, grouped out (k halves a
// row), args (x_rs, k, slots, tiles).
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
// grouped rows. Output: the grouped activation rows (out_rs apart), vv_silu_mul's expression of the f16 gate and up
// sums. Grid (n / 32, tiles), 64 Partitions threads. Bindings: grouped x (k halves a row, 8 rows past the last
// readable), gate planes, up planes, tiles, out, args.
template <ushort Partitions>
kernel void vv_pl_moe_st_gu(device half *x [[buffer(0)]], device const uchar *gw [[buffer(1)]],
                            device const uchar *uw [[buffer(2)]], device const pl_moe_tile *tiles [[buffer(3)]],
                            device uchar *out [[buffer(4)]], constant pl_moe_args &p [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[2 * Partitions * kPlStage];
  threadgroup half gate[PL_ST_ROWS][PL_ST_COLS];
  if (group.y >= p.tiles) return;
  const pl_moe_tile tile = tiles[group.y];
  const uint up = simd_group % 2, partition = simd_group / 2, K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint origin = group.x * PL_ST_COLS;
  pl_st_sums(p.fmt, tile, x + ulong(tile.first) * K, K, up ? uw : gw, up ? p.up_plane1 : p.plane1,
             up ? p.up_meta : p.meta, p.n, origin, first, last, stage + simd_group * kPlStage, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition == 0 && !up)
    for (uint r = 0; r < tile.rows; ++r) gate[r][lane] = half(pl_st_total<Partitions>(stage, 0, r, lane));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition != 0 || !up) return;
  for (uint r = 0; r < tile.rows; ++r) {
    const float g = float(gate[r][lane]), u = float(half(pl_st_total<Partitions>(stage, 1, r, lane)));
    device half *o = (device half *)(out + ulong(tile.first + r) * p.out_rs);
    o[origin + lane] = half(g / (1.0f + exp(-g)) * u);
  }
}

// The down pass (moe_expert_gguf_down): threadgroup (x, y) computes 64 columns of tile y, two simdgroups of 32
// columns (and their K partitions) over the tile's grouped activation rows. Output: each route's unweighted f32 sums
// at its route's row (out_rs apart), which vv_moe_reduce adds by weight in slot order. Grid (n / 64, tiles), 64
// Partitions threads. Bindings: grouped x (k halves a row, 8 rows past the last readable), planes, tiles, grouped
// routes, out, args.
template <ushort Partitions>
kernel void vv_pl_moe_st_down(device half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                              device const pl_moe_tile *tiles [[buffer(2)]], device const uint *routes [[buffer(3)]],
                              device uchar *out [[buffer(4)]], constant pl_moe_args &p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint simd_group [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[2 * Partitions * kPlStage];
  if (group.y >= p.tiles) return;
  const pl_moe_tile tile = tiles[group.y];
  const uint half_index = simd_group % 2, partition = simd_group / 2, K = p.k, groups = K / 32;
  const uint first = pl_partition_first(groups, partition, Partitions),
             last = pl_partition_first(groups, partition + 1, Partitions);
  const uint origin = group.x * 2 * PL_ST_COLS + half_index * PL_ST_COLS;
  pl_st_sums(p.fmt, tile, x + ulong(tile.first) * K, K, w, p.plane1, p.meta, p.n, origin, first, last,
             stage + simd_group * kPlStage, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (partition != 0) return;
  for (uint r = 0; r < tile.rows; ++r) {
    const float v = pl_st_total<Partitions>(stage, half_index, r, lane);
    device uchar *o = out + ulong(routes[tile.first + r]) * p.out_rs;
    if (p.weighted == 2) ((device half *)o)[origin + lane] = half(v);
    else ((device float *)o)[origin + lane] = v;
  }
}

#define PL_ST(P)                                                                                                   \
  template [[host_name("vv_pl_moe_st_gu_k" #P)]] kernel decltype(vv_pl_moe_st_gu<P>) vv_pl_moe_st_gu<P>;          \
  template [[host_name("vv_pl_moe_st_down_k" #P)]] kernel decltype(vv_pl_moe_st_down<P>) vv_pl_moe_st_down<P>;
PL_ST(1)
PL_ST(2)
#undef PL_ST
