// The plane layout of Splash's weight image, for the formats Larch's models use (Q3_K, Q4_K, Q5_K, Q6_K, Q8_0),
// shared by the host repack (planes_host.h, larch_planes_repack) and the column tile (planes.metal). Ported from
// Splash (https://github.com/incoai/splash at 26e237f, Apache-2.0, splash/LICENSE) runtime/metal/abi/QuantFormat.h
// and Gguf.h: the same plane bytes for these formats, in 64-row tiles of the tensor's GGUF size (splash/VENDORED).
//
// A [N, K] tensor (N a multiple of T = PL_TILE_ROWS, K of its native block) with G = K / 32 groups and U = G / meta
// groups meta units a row is N / T tiles; tile t holds rows [T t, T t + T) at byte T t row_bytes (row_bytes = K /
// block elements * block bytes, the GGUF row) as
//   plane0 [G][T][plane0 bytes]   at 0
//   plane1 [G][T][plane1 bytes]   at pl_layout's plane1 (none when plane1 bytes is 0)
//   meta   [U][T][meta bytes]     at pl_layout's meta
// so the entry of (row r of the tile, group g or unit u) is at (g T + r) * bytes from its region (pl_in_tile). A
// meta unit is one native block's scale fields, unpadded: Q4_K and Q5_K d, dmin, 12 scale bytes (16 bytes); Q6_K
// 16 int8 scales, d (18); Q3_K d, 12 scale bytes (14); Q8_0 d (2). Per row and native block the planes take
// (block elements / 32) (plane0 + plane1 bytes) + meta bytes, which is the block's bytes for all five (Q4_K 8 * 16 +
// 16 = 144, Q5_K 8 * 20 + 16 = 176, Q6_K 8 * 24 + 18 = 210, Q3_K 8 * 12 + 14 = 110, Q8_0 32 + 2 = 34), so a tile is
// exactly its 64 GGUF rows' bytes and the tensor its GGUF size. Every region is a multiple of T = 64 entries, so
// plane0, plane1 and meta each start 16-byte aligned within a tile (as does a tile: T row_bytes, from a 16-byte
// aligned tensor); a plane entry is aligned to its size up to 16 (32, 16, 8 or 4 bytes), a meta entry only to 2
// bytes for Q6_K, Q3_K and Q8_0 (16 for Q4_K and Q5_K), so a kernel reads those as halfwords.
//
// Splash stores plane0 for the whole tensor, then plane1, then meta, each from a 16-byte boundary, with Q3_K's and
// Q6_K's meta padded to 16 and 20 bytes: 112 and 212 bytes a block, not the GGUF's 110 and 210. Larch keeps each
// tile self-contained and unpadded instead, so a loader can rewrite a tensor in place in its mapped GGUF file image
// (larch_planes_repack, one tile at a time, as the earlier nq3 repack did) with every tensor's file offset
// unchanged. Only the addresses differ from Splash; every bit of every entry is Splash's.
//
// Inside a group of 32 the elements are in lane-owned chunk order: chunk c (0..3) holds elements 4c..4c+3 and
// 16+4c..16+4c+3 as pairs p = 0..3, pair p being elements e0 and e0 + 1 with e0 = 16 (p >> 1) + 4c + 2 (p & 1);
// element e is at slot pl_slot(e) = 8c + 2p + (e & 1). 4-bit codes (Q4_K, the low bits of Q5_K and Q6_K): word c
// holds slots 8c..8c+7, pair p's e0 at bits 4p and e1 at 16 + 4p. Every other field is a little-endian bit string
// of the 32 slots: Q8_0 values (8 bits), Q6_K high and Q3_K low bits (2), Q5_K fifth and Q3_K hmask bits (1).
#pragma once

#ifdef __METAL_VERSION__
#define PL_CONSTANT constant constexpr
typedef ulong pl_u64;
typedef uint pl_u32;
#else
#include <cstdint>
#define PL_CONSTANT inline constexpr
typedef uint64_t pl_u64;
typedef uint32_t pl_u32;
#endif

// Format ids: the index of kPlFormats, and the format a kernel decodes (Splash's GGUF_FMT_* ids for these five).
#define PL_Q4K 0u
#define PL_Q5K 3u
#define PL_Q6K 4u
#define PL_Q3K 5u
#define PL_Q80 6u
#define PL_FORMATS 7u

struct pl_format {
  pl_u32 ggml_type;       // GGUF tensor type (0: no format at this id)
  pl_u32 block_elements;  // elements per native block
  pl_u32 block_bytes;     // bytes per native block
  pl_u32 plane0_bytes;    // per row and group of 32
  pl_u32 plane1_bytes;    // per row and group of 32
  pl_u32 meta_bytes;      // per row and meta unit, unpadded
  pl_u32 meta_groups;     // groups of 32 per meta unit
};

PL_CONSTANT pl_format kPlFormats[PL_FORMATS] = {
    {12, 256, 144, 16, 0, 16, 8},  // Q4_K. meta: d, dmin, 12 scale bytes
    {0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0},
    {13, 256, 176, 16, 4, 16, 8},  // Q5_K. plane1: fifth bits; meta as Q4_K
    {14, 256, 210, 16, 8, 18, 8},  // Q6_K. plane1: high 2 bits; meta: 16 int8 scales, d
    {11, 256, 110, 8, 4, 14, 8},   // Q3_K. plane1: hmask bits; meta: d, 12 scale bytes
    {8, 32, 34, 32, 0, 2, 1},      // Q8_0. meta: d
};

// A plane tile holds one 64-column tile of every kernel, so any projection or expert of a multiple of 64 rows starts
// on a tile.
#define PL_TILE_ROWS 64u

// The column tile (Splash's GGUF_COLUMN_*): GGUF_COLUMN_SPLITS simdgroups of 32 columns, one a lane, each summing
// its share of K for every live row.
#define PL_COLUMN_COLUMNS 32u
#define PL_COLUMN_SPLITS 8u
#define PL_COLUMN_THREADS (PL_COLUMN_SPLITS * 32u)

// The chunk-order slot of element e (0..31) of a group.
inline constexpr pl_u32 pl_slot(pl_u32 e) { return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3); }

// Index of the entry of (row, group or meta unit `block`) in its tile's plane0, plane1 or meta region.
inline constexpr pl_u32 pl_in_tile(pl_u32 row, pl_u32 block) { return block * PL_TILE_ROWS + row % PL_TILE_ROWS; }

// A [rows, k] tensor's layout: plane1 and meta, the byte offsets of those regions within a tile (plane0 is at 0);
// tile_bytes, one tile's (64 GGUF rows'); bytes, the tensor's (rows / 64 tiles, its GGUF bytes).
struct pl_offsets {
  pl_u64 plane1, meta, bytes, tile_bytes;
};
inline pl_offsets pl_layout(pl_u32 fmt, pl_u64 rows, pl_u64 k) {
  const pl_u64 groups = k / 32, units = groups / kPlFormats[fmt].meta_groups;
  const pl_u64 at1 = PL_TILE_ROWS * groups * kPlFormats[fmt].plane0_bytes,
               atm = at1 + PL_TILE_ROWS * groups * kPlFormats[fmt].plane1_bytes,
               tile = atm + PL_TILE_ROWS * units * kPlFormats[fmt].meta_bytes;
  return {at1, atm, rows / PL_TILE_ROWS * tile, tile};
}

// The column tile's arguments (Splash's GgufColumnParams, plus row strides): `rows` live rows of x, each x_rs bytes
// apart, their outputs out_rs bytes apart (f32, or f16 with out_f16).
struct pl_column_args {
  pl_u64 x_rs, out_rs;
  pl_u32 rows, k, n, fmt, splits, out_f16;
  pl_u64 plane1, meta;  // pl_layout's in-tile offsets of the tensor bound at w
};

// One expert tile of an expert pass: `rows` routes of one expert, at grouped routes [first, first + rows). `column`:
// the staged passes (planes_staged.metal) run it on the column tile, as Splash's moe_column_tile picks an expert's
// only tile of at most 2 live rows (0 runs every tile staged; the column passes ignore it).
struct pl_moe_tile {
  pl_u32 expert, first, rows, column;
};

// An expert pass on the column tile (Splash's moe_expert_gguf_gate_up / _down column path): routes are (row, slot)
// pairs r * slots + j of ids [rows, slots]. gate/up: route's input is x row r (x_rs apart), output [route][n] f16
// silu(gate) * up as ops.metal's vv_silu_mul computes it from f16 gate and up. down: route's input is x row route
// (x_rs apart), output [route][n] f32 sums times the route's weight (wt, f32 [rows, slots]); a second pass adds a
// row's slots in ascending slot order (vv_moe_reduce's order). Experts are n rows apart in w (expert e's rows
// [e n, e n + n)), N = experts * n, planes of the whole [N, k] tensor.
struct pl_moe_args {
  pl_u64 x_rs, out_rs;
  pl_u32 n, k, fmt, slots, tiles, weighted;
  pl_u64 plane1, meta;            // pl_layout's in-tile offsets of the [experts * n, k] tensor
  pl_u64 up_plane1, up_meta;      // the up tensor's (gate/up only)
  // gate/up only: 1 also stores each route's activation at its grouped row of the kept binding (n halves a row), the
  // rows the down pass reads where it skips its own gather (backend.mm's LARCH_METAL_MOE_KEEP); 0 stores none there.
  // in_place (staged passes, gate/up only): 0 reads each routed tile's grouped rows (x the gathered rows); else the
  // step's input rows in place, this many of them (at most the pass's tile rows), x their first (k halves a row),
  // readable up to the tile's matmul rows (8 or 16) past it, as Splash's narrow steps read them
  // (backend.mm's LARCH_METAL_MOE_IN_PLACE).
  pl_u32 keep, in_place;
  // LARCH_METAL_MOE_SHARED (backend.mm): sh_tiles more tiles past the routed grid's `tiles` run the shared expert, a
  // tile its Rows rows from row (tile - tiles) Rows of sh_rows rows of the shared x binding (k halves a row, read in
  // place), on its weights in planes of format sh_fmt (n rows: sh_plane1, sh_meta and, gate/up, sh_up_plane1 and
  // sh_up_meta their pl_layout offsets). gate/up: its activation to the shared out binding, sh_out_rs bytes a row;
  // down: its f32 sums to out from byte sh_out_at, n floats a row. 0 tiles: none (every other binding unread).
  // sh_first (LARCH_METAL_MOE_EXACT_GRID): the shared tiles come first, grid rows [0, sh_tiles), and routed tile t at
  // row sh_tiles + t, so a grid that ends at the routed tiles' count (pl_moe_grids) still holds them; 0: past `tiles`.
  pl_u32 sh_tiles, sh_rows, sh_fmt, sh_first;
  pl_u64 sh_plane1, sh_meta, sh_up_plane1, sh_up_meta, sh_out_rs, sh_out_at;
  // The SSD expert store's mixed places (backend.mm mmvq_id_mixed, LARCH_STORE_PLANES): a routed tile of expert
  // split or later reads its weights `cold` bytes further into w (pl_cold), where the store's temporary area holds
  // the cold experts from place split on; cold 0 (every other call) reads every expert at expert * n rows.
  pl_u64 cold;
  pl_u32 split, cold_pad;
};

// The native-GGUF expert passes (planes_staged.metal vv_nat_moe_*) take pl_moe_args with plane1 = the gate (or down)
// tensor's row bytes, up_plane1 = the up tensor's row bytes; meta and up_meta are unused. Weights stay as the GGUF
// stores them ([experts * n, k] row-major blocks), so no load-time repack is needed.

// vv_pl_moe_group: the expert tiles of `pairs` routes (ids i32, route p = r * slots + j) over `experts`: each expert's
// routes in ascending route order, cut into tiles of at most tile_rows (2, 8, 16, 32 or 64), experts ascending; a
// tile's `column` is 1 where its expert has at most column_rows (2) routes in all. Tiles past the last get rows = 0
// (every pass skips them), so a pass's grid can hold `pairs` tiles, or pl_max_tiles, without reading a count back.
// grids (LARCH_METAL_MOE_EXACT_GRID): 1 also writes pl_moe_grids past the `pairs` tiles, the passes' grids over the
// live tiles alone, from gather_parts (the x gather's k / 256), pass_columns (this call's pass: n / 32 gate/up, n / 64
// down), down_columns (a kept down pass's, the gate/up call's k / 64) and sh_tiles (the shared tiles, which come
// first: pl_moe_args::sh_first); 0 writes none (the tiles' buffer then holds `pairs` of them).
// scatter (LARCH_METAL_MOE_GROUP_SCATTER): 1 places the routes as Splash's moe_group_routes_phase does, each thread
// its routes t, t + threads, .. at its expert's next row from a threadgroup atomic cursor, so an expert's routes come
// in no fixed order; 0 scans every route in order (ascending within an expert).
// remap (mmvq_id_mixed): 1 groups the routes by their ids, the table's experts, as mmvq_id on one tensor of them
// does, and writes each tile's expert as its place in the store, table[e] for a hot slot and split - 1 - table[e] for
// a cold one (vv_moe_remap's), the table's entries table_rs bytes apart: two experts on one slot keep their own tiles,
// so their routes take the column tile or the matrix tile as they would on one tensor; 0 writes the ids' experts.
struct pl_group_args {
  pl_u32 pairs, experts, tile_rows, column_rows;
  pl_u32 grids, gather_parts, pass_columns, down_columns, sh_tiles, scatter, remap, split;
  pl_u32 table_rs, pad1, pad2, pad3;
};
// What vv_pl_moe_group writes past the tiles with pl_group_args::grids: each a MTLDispatchThreadgroupsIndirectArguments
// (x, y, z) of `count` live tiles, which an indirect dispatch launches as Splash's MoeTileCount grids launch its live
// tiles alone (pl_max_tiles' grid holds empty ones past them): gather (count, gather_parts, 1), pass (pass_columns,
// sh_tiles + count, 1), down (down_columns, sh_tiles + count, 1); count_word's x the count. 16 bytes each.
struct pl_moe_grids {
  pl_u32 gather[4], pass[4], down[4], count_word[4];
};
// One threadgroup groups them, holding a block of this many routes' experts in 16 bits (8 KB): 512 rows of 8 experts
// a row, keeping the grouping's threadgroup memory at 12,544 bytes (8192 asked 20,736, past 32 KB if validation
// doubles it as it did the 2-partition pass). backend.mm's LARCH_METAL_MOE_GROUP_PAIRS (default twice this) takes
// larger calls in blocks of this; at this many a call's scratch is ~50 MB on q36.
#define PL_GROUP_MAX_PAIRS 4096u

// The most tiles vv_pl_moe_group can cut `pairs` routes over `experts` into at tile_rows: each expert with routes
// takes its routes / tile_rows tiles rounded up, at most one more than rounded down, so a pass's grid of this many
// covers every tile (and of far fewer empty ones than `pairs` at a prompt chunk's).
inline pl_u32 pl_max_tiles(pl_u32 pairs, pl_u32 experts, pl_u32 tile_rows) {
  const pl_u32 bound = pairs / tile_rows + (experts < pairs ? experts : pairs);
  return bound < pairs ? bound : pairs;
}
