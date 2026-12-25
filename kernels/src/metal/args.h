// Kernel arguments, shared by backend.mm (setBytes) and ops.metal. Every `*_rs` is the byte stride
// between rows, which for a vector (larch.h allows stride[0] > 1) is the stride between elements.
#pragma once

#ifdef __METAL_VERSION__
typedef ulong u64;
typedef uint u32;
#else
#include <cstdint>
typedef uint64_t u64;
typedef uint32_t u32;
#endif

/// Elementwise ops over [rows, cols] (embed, dequant, silu_mul, add, kv_write): up to 3 tensors.
struct ew_args {
  u64 rs0, rs1, rs2;
  u32 cols;
};

/// fused_moe_down's tail (vv_moe_down_tail): x (f32) += the gated shared expert's f16 output, then += the routed
/// experts' weighted f16 sum, each as vv_sigmoid_mul and vv_add compute it. shared 0: no shared expert.
struct moe_tail_args {
  u64 x_rs, sh_rs, gate_rs, t_rs;
  u32 shared;
};
/// vv_moe_down_tail_reduce (LARCH_METAL_MOE_TAIL_REDUCE): moe_tail_args' tail with the routed sum vv_moe_reduce's
/// sum of the down pass's f32 sums (f32 [rows * slots, n]) by wt (f32 [rows, slots], wt_rs apart), rounded to f16.
/// shared: 0 none, 1 the shared expert's f16 output (sh), 2 its f32 sums (sh, LARCH_METAL_MOE_SHARED).
struct moe_tail_reduce_args {
  u64 x_rs, sh_rs, gate_rs, wt_rs;
  u32 shared, n, slots, pad;
};

/// rmsnorm and qk_norm: `heads` groups of n elements per row, each normalised on its own.
struct rms_args {
  u64 x_rs, w_rs, out_rs;
  u32 n, heads;  // vv_rmsnorm_staged*: heads holds the reduction's threads (vv_rmsnorm's group), not heads
  float eps;
};
/// The widest row vv_rmsnorm_staged* holds in threadgroup memory (f32: 16 KB).
#define RMS_STAGED_MAX 4096
/// The most rows a call runs on vv_rmsnorm_staged* (Splash's SPLASH_STAGED_NORM_ROWS: past 64, vv_rmsnorm's smaller
/// groups overlap and match it).
#define RMS_STAGED_ROWS 64

/// vv_gdn_norm_gate (fused_gdn): heads of n a row of o (x_rs) normed by w, gated by z (z_rs) in place.
struct gate_norm_args {
  u64 x_rs, w_rs, z_rs;
  u32 n, heads;
  float eps;
};

/// rope: the host-side constants of ggml's rope_yarn.
struct rope_args {
  u64 rs, pos_rs, ff_rs;
  u32 heads, hd, n_dims, neox, has_ff;
  float theta_scale, freq_scale, ext_factor, mscale, lo, hi;
};

/// fused_attn_in: q's heads then k's, each one head_dim wide (at most ATTN_IN_HD), with rope_args' constants
/// (its rs, heads and hd unused).
#define ATTN_IN_HD 512
struct attn_in_args {
  u64 q_in_rs, q_rs, gate_rs, k_rs, v_rs, slots_rs, qn_rs, kn_rs;
  u32 heads, kv_heads, hd, gated, norm;
  float eps;
  rope_args rope;
};

/// layernorm: rms_args' row of n, minus its mean first, plus an optional bias.
struct ln_args {
  u64 x_rs, w_rs, b_rs, out_rs;
  u32 n, has_b;
  float eps;
};

/// rope_multi: rope_args' constants, the four sections and the mode (larch_rope_mode); pair i turns with i + pairs.
struct rope_multi_args {
  u64 rs, pos_rs, ff_rs;
  u32 hd, pairs, mode, has_ff;
  u32 s[4];
  float theta_scale, freq_scale, ext_factor, mscale, lo, hi;
};

/// attn_full: the simdgroups of MLX's attention kernels (WM 4, WN 1).
#define ATTN_FULL_SG 4

/// The tensor GEMM's tile of c: GEMM_TENSOR_M rows of a by GEMM_TENSOR_N rows of b_t, GEMM_TENSOR_SG
/// simdgroups. Measured (M5, 9 Oct, m 512-2048): 128 x 64 beat 64 x 64 by 10-25 % at every prefill shape, and
/// 64 x 128, 128 x 128, 128 x 32 and 8-simdgroup tiles.
#define GEMM_TENSOR_M 128
#define GEMM_TENSOR_N 64
#define GEMM_TENSOR_SG 4
/// The deep variant, 256 x 64 on 8 simdgroups, for k > n at 256+ rows (ffn down in a prefill chunk): 512 x 4096
/// x 14336 took 7-10 ms against 13 ms; equal at 1024 rows, slower at 64.
#define GEMM_TENSOR_DEEP_M 256
#define GEMM_TENSOR_DEEP_SG 8

/// mmvq_ext's lanes per column of w: 32 / MMVQ_EXT_NX columns per simdgroup, 4 simdgroups per threadgroup.
/// Measured (M5, 9 Oct, m1 shapes, 2-4 rows): 8 beat 4 and 16 by 3-8 %, except 4 on the 128256-wide output.
#define MMVQ_EXT_NX 8

/// mmvq_mma: simdgroups per threadgroup, each over every MMVQ_MMA_SG-th 64-wide k step, and 8-column tiles of w
/// per threadgroup. Measured (M5, 10 Oct, m1 shapes, 2-16 rows): 2 tiles was within 3 % of the best of 1, 2
/// and 4 everywhere but n 128256 (4 tiles, 2.5 % faster) and n 1024 (1 tile, up to 10 % faster, 3 us).
#define MMVQ_MMA_SG 8
#define MMVQ_MMA_NT 2

/// mmvq and gemm: c[m, n] = alpha * a[m, :] . b[n, :] + beta * c[m, n] + bias[n].
struct mm_args {
  u64 a_rs, b_rs, c_rs, bias_rs;
  u32 m, n, k, has_bias, c_f32;
  float alpha, beta;
  u32 m_fast;  // gemm: the grid's x walks c's row tiles (else its column tiles); 0 elsewhere
  u32 silu_n;  // mmvq_silu: c's columns below it take vv_silu's silu of their f16 value (store_c); 0 elsewhere
};

/// mmvq_id: row r's slot j multiplies x's row r (x_slot_rs 0) or (r, j) by row ids[r, j] * n + column of w.
/// Weighted, out's row r is the slots' sum by wt[r, j]; else out's (r, j) is that slot's product.
/// mmvq_id_mixed sets split and cold: expert ids from split on have their rows cold bytes past w (expert_at);
/// both 0 (mmvq_id) place every expert e at row e * n.
struct id_args {
  u64 x_rs, x_slot_rs, w_rs, ids_rs, wt_rs, out_rs, out_slot_rs, bias_rs;
  u32 n, k, slots, has_bias, out_f32, weighted, experts, rows;
  u64 cold;
  u32 split, pad;
};

/// vv_moe_remap: mmvq_id_mixed's ids through its table, as mmvq_id's kernels take them (expert_at).
struct remap_args {
  u64 ids_rs, table_rs;
  u32 slots, split;
};

/// mmvq_id grouped by expert (a prefill): from MOE_GROUP_PAIRS (row, slot) pairs per expert, each simdgroup
/// decodes one column of an expert once, MOE_GROUP_T sub-blocks per lane (so k up to 1024 MOE_GROUP_T), and
/// dots it with every pair that chose the expert, where the per-pair kernel decodes it again for each.
#define MOE_GROUP_PAIRS 4
#define MOE_GROUP_T 2
/// The grouped kernel's weighted f32 partials per call at most (a 1024-row qwen3moe down: 8 x 2048 x 4 bytes a
/// row); the engine's fit charges it with the pair lists.
#define MOE_PARTIAL_BYTES (64ull << 20)

/// mmvq_id grouped on the tensor path (vv_mmvq_id_mm): MOE_MM_SG simdgroups per tile of an expert's pairs and
/// columns, k MOE_MM_K at a time. qwen3moe averages 32 pairs an expert at a 512-token chunk. vv_moe_gather lays
/// x's rows out in expert order, MOE_MM_K-padded, for its 32 x 64 tile; the engine's fit charges them (fit.rs).
#define MOE_MM_SG 4
#define MOE_MM_K 64

/// moe_route: one simdgroup per row holds MOE_ROUTE_MAX / 32 logits per lane.
#define MOE_ROUTE_MAX 512
struct route_args {
  u64 lg_rs, ids_rs, w_rs;
  u32 experts, k;
  float scale;
};

/// gemm on a deferred dequant (gemm_q): a GEMM_Q_M (GEMM_Q_M_SMALL for few rows) x GEMM_Q_N (half that for
/// k <= n) tile of c per GEMM_Q_SG simdgroups, k in steps of GEMM_Q_K. Measured (M5, 10 Oct, m1 shapes at 52 and
/// 512 rows): k steps of 128 beat 64 by 3 % end to end; 32-row tiles lost at 52 rows.
#define GEMM_Q_M 128
#define GEMM_Q_M_SMALL 64
#define GEMM_Q_N 64
#define GEMM_Q_K 128
#define GEMM_Q_SG 4

/// The staged decode tile (vv_mmvq_st<KS>_m<ROWS>_<fmt>, staged.metal): mmvq at 1 to 32 rows on one kernel, so a
/// row's bits do not depend on the rows beside it. A threadgroup of one simdgroup owns ST_N columns of w and walks
/// k in units of ST_UNIT inputs (half a K-quant block, four Q8_0 blocks), each lane holding its share of the next
/// unit's quant bytes in registers while the current unit is staged as f16, KS inputs a step (32, 64 or 128),
/// into a double buffer that matmul2d multiplies by up to ROWS (8, 16 or 32) rows of x.
#define ST_N 32
#define ST_UNIT 128
/// The K split: parts of whole units until the grid has ST_TG_PER_CORE threadgroups a core (the design's 8 of two
/// simdgroups), each part at least ST_MIN_PART inputs, at most ST_MAX_SPLITS parts.
#define ST_TG_PER_CORE 16
#define ST_MIN_PART 512
#define ST_MAX_SPLITS 8

/// Splash's prefill tile (vv_gemm_pf_<fmt>, staged.metal; Splash's GGUF_PREFILL_SIMDGROUPS,
/// GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_TILE_COLUMNS and GGUF_PREFILL_STEP): PF_SG simdgroups of PF_SG_ROWS rows
/// each share one f16 stage of PF_N columns, PF_K inputs a step, under LARCH_METAL_PREFILL_TILE.
#define PF_SG 4
#define PF_SG_ROWS 32
#define PF_M (PF_SG * PF_SG_ROWS)
#define PF_N 64
#define PF_K 64
/// The whole prefill tile's store specializations (vv_pl_pfwp_*, vv_pl_pfwa_*: LARCH_METAL_PF_EPILOGUE): the common
/// call's plain f16 store, and the sums added onto an f32 c (alpha 1, beta 1, no bias).
#define PF_EP_PLAIN 1
#define PF_EP_ADD 2
/// The plain store with no test of each element, the short simdgroup's rows into a tail (LARCH_METAL_PF_TAIL).
#define PF_EP_TAIL 3

/// The staged tile's arguments: mm (a = x, b = w, c = out; alpha 1, beta 0, m_fast unused), the K split's parts
/// (st_splits), and spread 1 to start each column tile's walk at its own unit (0: every tile from its part's first).
struct st_args {
  mm_args mm;
  u32 splits, spread;
};

/// The staged tile's K split for an n x k weight on a GPU of `cores` cores. Shape and core count only, never the
/// row count, so a row's sums are added in the same order at every row count. Every part gets units.
static inline u32 st_splits(u32 n, u32 k, u32 cores) {
  const u32 tiles = (n + ST_N - 1) / ST_N, units = k / ST_UNIT, most = k / ST_MIN_PART;
  u32 s = (ST_TG_PER_CORE * cores + tiles - 1) / tiles;
  s = s < ST_MAX_SPLITS ? s : ST_MAX_SPLITS;
  s = s < most ? s : most;
  if (s <= 1) return 1;
  const u32 per = (units + s - 1) / s;
  return (units + per - 1) / per;
}

/// The matrix tile (vv_nat_mx16_<fmt>, planes_staged.metal; Splash's GgufMatrix, linear_gguf_matrix.metal): mmvq at 3
/// to MX_ROWS rows, LARCH_METAL_DENSE_SPLASH's route. A threadgroup of MX_SG simdgroups owns MX_COLS columns of w
/// over one K partition; simdgroup s takes every MX_SG-th 32-input group from the partition's s-th, decodes its lane's
/// chunk of each group straight from the GGUF blocks into registers and runs matmul2d(MX_ROWS, MX_COLS, 16) on them
/// (no stage, no barrier in the K walk); the simdgroups' sums fold in simdgroup order. st_args carry its arguments
/// (spread unused) and a split reuses the staged tile's parts and per-32-column counters.
#define MX_COLS 32
#define MX_SG 8
#define MX_ROWS 16
/// The matrix tile's rows past one fragment (Splash's matrixRowGroups, its _m16 to _m64 pipelines): a call of up to
/// MX_GROUP_ROWS rows is one row group of ceil(rows / MX_ROWS) fragments (vv_nat_mx16_* to vv_nat_mx64_*), whose
/// sums all run on the weights a group's lanes decode once; a call of MX_GROUP_ROWS + 1 to MX_MAX_ROWS rows (a check
/// step of five to eight chats) is two groups of half its rows each, which read the weights once each. quant_gemm takes
/// it to MX_MAX_ROWS; mmvq to MX_ROWS (larch.h's 16).
#define MX_GROUP_ROWS 64
#define MX_MAX_ROWS 128
/// Splash's matrix split law (KernelSelection.cpp's matrixSplits, KernelCalibration.hpp's kMatrixLaw): K partitions
/// double while the grid's threadgroups keep under about 600 ns of the GPU's DRAM rate in flight, each partition holds
/// at least MX_MIN_HALF inputs a half, and they take whole groups, at most MX_MAX_SPLITS. A threadgroup keeps 64 x
/// bits16 bytes in flight (bits16: a format's sixteenths of a bit a weight); Splash reads the DRAM rate from its
/// device table, here MX_FLIGHT_PER_CORE a GPU core: 600 ns of the M5 family's ~15.3 GB/s a core (153 GB/s on 10
/// cores, 307 on 20, 614 on 40). Revisit on a family whose rate a core differs.
#define MX_FLIGHT_PER_CORE 9216
#define MX_MIN_HALF 512
#define MX_MAX_SPLITS 8
static inline u32 mx_splits(u32 n, u32 k, u32 bits16, u32 cores) {
  const u64 grid = (n + MX_COLS - 1) / MX_COLS, flight = 64 * u64(bits16), need = u64(MX_FLIGHT_PER_CORE) * cores;
  u32 s = 1;
  while (s < MX_MAX_SPLITS && grid * s * flight < need && k / (2 * s) >= MX_MIN_HALF && (k / 32) % (2 * s) == 0) s *= 2;
  return s;
}

/// LARCH_METAL_MX_JOIN's dispatch (planes_staged.metal vv_pl_mxs*): up to MXS_SEGS projections of one x on the matrix
/// tile, as Splash's gguf_matrix_fused runs a layer's input projections. Segment s: a, its own matrix tile call's
/// arguments (its K split included); first, its first column tile among the dispatch's; fmt, its format (0: the
/// kernel's first, 1: its second); parts_at and counters_at, where its split partials (floats into the parts binding)
/// and counters (words into the counters binding) start.
#define MXS_SEGS 4
struct mxs_seg {
  st_args a;
  u32 first, fmt, parts_at, counters_at;
};
struct mxs_args {
  mxs_seg seg[MXS_SEGS];
  u32 segs;
};

/// The simdgroup-matrix kernels for GPUs without the tensor API (M1 to M4, or LARCH_METAL_TENSOR=0): gemm on a
/// deferred dequant (vv_gemm_qs) and the grouped expert mm (vv_mmvq_id_mm_sg) take a GEMM_QS_M x GEMM_QS_N tile
/// of c (rows of a or an expert's pairs, by rows of w) on GEMM_QS_SG simdgroups, k GEMM_QS_K at a time: thread t
/// decodes one 32-element sub-block of w per step. llama.cpp's kernel_mul_mm has the same tile.
#define GEMM_QS_M 32
#define GEMM_QS_N 64
#define GEMM_QS_K 64
#define GEMM_QS_SG 4

/// gemm at up to GEMV_M rows of a: vv_gemv, a threadgroup of GEMV_SG simdgroups per column of c splitting k, so a
/// narrow matrix (a gated-delta ssm_alpha or ssm_beta, 32 columns; a shared-expert gate, 1) still fills the GPU.
#define GEMV_M 8
#define GEMV_SG 4
/// gemm from GEMV_M + 1 to GEMV_WIDE_M rows: vv_gemv16, vv_gemv's code with room for 16 rows (vv_proj16 likewise),
/// so a check step's routers, shared-expert gates and gated-delta alpha and beta keep vv_gemv's columns. vv_gemm's
/// 32 x 32 tiles left those narrow matrices on 1 to 8 threadgroups: ~170 us a call at 9 to 16 rows, 140 calls a q36
/// check step (20.6 ms of a 4 x 10-row step, M5, G4b 8 Dec), where 8 rows took 1.0 ms on vv_proj. Each row's sum is
/// vv_gemv's whatever the rows beside it.
#define GEMV_WIDE_M 16
/// vv_gemv_mx and vv_proj_mx (backend.mm LARCH_METAL_GEMV_MX): Splash's float tile (its
/// kernels/shared/gguf_float.metal) for an f16 weight of up to GEMV_MX_WIDE_N columns (a router, a shared-expert gate,
/// gated-delta alpha and beta) at 1 to GEMV_MX_ROWS rows of a, in vv_gemv's and vv_gemv16's place and, past
/// GEMV_WIDE_M rows, the tensor tiles'. A threadgroup of GEMV_MX_SG simdgroups computes 8 columns of c by
/// GEMV_MX_TILE rows on 8x8 f32 MMAs, each simdgroup one K part, so each row's sum is the same whatever the rows beside
/// it. Past GEMV_WIDE_M rows the tensor tiles left those weights on 1 to 4 threadgroups; at 12 rows vv_gemv16 took
/// ~25 us a q36 router (1.36 ms of a 4 x 12-row check step with alpha and beta) and Splash's tile ~12.6 (0.71 ms), M5,
/// S180 10 Dec.
#define GEMV_MX_SG 8
#define GEMV_MX_FRAGS 4
#define GEMV_MX_TILE (8 * GEMV_MX_FRAGS)
#define GEMV_MX_ROWS 64
#define GEMV_MX_WIDE_N 1024
/// gemm_ex (f32) to GEMV_F32_M rows: vv_gemv_f32, one simdgroup a column (vv_gemv_f32_narrow) at k <= GEMV_NARROW_K,
/// whose k / 4 lanes fill one simdgroup at most. The 32 x 32 tiles left Inkling's [16, 4,608] x [64, 4,608]^T on 2
/// threadgroups: 298 us, against 4.7 us at 1 row (M5 Pro, 28 Nov).
#define GEMV_F32_M 16
#define GEMV_NARROW_K 128

/// vv_proj (fused_moe_in, fused_gdn_in): up to PROJ_SEGS projections of one x in one dispatch, threadgroups of
/// GEMV_SG simdgroups. Segment s takes threadgroups first .. the next segment's first - 1, each as the op it stands
/// for would run it, so its bits are that op's: kind 0 an f16 weight, one column a threadgroup as vv_gemv (up to
/// GEMV_M rows; vv_proj16 as vv_gemv16, up to GEMV_WIDE_M); kind 110, 144, 176 or 210 a Q3_K, Q4_K, Q5_K or Q6_K
/// weight at 1 row, MMVQ1_NR columns a simdgroup as vv_mmvq1_* (each simdgroup's columns are its own, so GEMV_SG of
/// them a threadgroup leave its bits alone). gu (a K-quant at 1 row): the weight is a gate, the binding after the
/// last weight is its up (up_rs bytes a row), and out gets vv_silu_mul of the two products, each rounded to f16 as
/// mmvq stores it. p is the op's own mm_args. vv_proj_mx (to GEMV_WIDE_M rows) runs kind 0 on vv_gemv_mx's tile, 8
/// columns a threadgroup of GEMV_MX_SG simdgroups, and a K-quant on GEMV_MX_SG simdgroups of MMVQ1_NR columns.
#define PROJ_SEGS 4
struct proj_seg {
  mm_args p;
  u64 up_rs;
  u32 kind, first, gu, pad;
};
struct proj_args {
  proj_seg seg[PROJ_SEGS];
  u32 segs, pad;
};

/// mmvq at 1 row (Q4_K, Q6_K): MMVQ1_SG simdgroups per threadgroup, MMVQ1_NR columns each, as llama.cpp's
/// mul_mv for these formats.
#define MMVQ1_SG 2
#define MMVQ1_NR 2
#define MMVQ1N_C 4  // columns per simdgroup of mmvq_id1n (experts under 4 blocks wide)
/// mmvq at 1 row for Q8_0 (ops.metal mmvq1_q8_0): MMVQ1_Q8_SG simdgroups a threadgroup and MMVQ1_Q8_NR columns a
/// simdgroup. From k MMVQ1_Q8_SPLIT_K, as llama.cpp's kernel_mul_mv_q8_0_f32, the threadgroup's simdgroups share
/// its MMVQ1_Q8_NR columns and split k; below it each simdgroup takes its own.
#define MMVQ1_Q8_SG 4
#define MMVQ1_Q8_NR 2
#define MMVQ1_Q8_SPLIT_K 512

/// Attention's shape limits, shared so host dispatch and kernel layout agree: one simdgroup serves up to
/// ATTN_GROUP q heads of a kv head, each lane holds 2 chunks of 4 dims per head, and the split-K reduce
/// weighs two splits per lane. Splits past 16 run only for sequences of ATTN_SPLIT_POS positions a split or more
/// (lengths are device data): few-head models (2 kv heads of 16 q: 4 head groups) at long contexts, where
/// 16 splits left most of the GPU idle (8k decode 357 us, MLX 144, M5, 1 Nov), without the 2x loss 64 splits
/// had at 128-512 positions.
#define ATTN_GROUP 4
#define ATTN_MAX_HEAD_DIM 256
#define ATTN_MAX_SPLITS 64
#define ATTN_SPLIT_POS 128

/// Flash prefill attention: ATTN_FLASH_ROWS q rows of one sequence per threadgroup of ATTN_FLASH_SG simdgroups,
/// one pool block of ATTN_FLASH_BLOCK slots per step, head_dim a multiple of 8 up to 256. Measured (M5, 9 Oct,
/// m1 heads, one sequence): 16 and 64 rows were no faster than 32, two blocks per step no faster than one.
/// The tensor kernel takes head_dim 129-256 in ATTN_FLASH_ROWS256 rows: 32 rows used 41,496 bytes of
/// threadgroup memory there, past the 32 KB limit (M5, run 12, Metal API validation).
#define ATTN_FLASH_ROWS 32
#define ATTN_FLASH_ROWS256 16
#define ATTN_FLASH_SG 4
#define ATTN_FLASH_BLOCK 16
/// The tensor kernels' P (a softmax weight over its row's max, 0 to 1) is an f16 tensor. Times 2^15 it keeps f16's 11
/// bits down to 29 log2 below the max and is 0 only past 40 (unscaled: 14 and 25), so a long context's many small
/// weights still count; the sums carry the scale until they are divided by the row's total, or stored.
#define ATTN_P_SCALE 32768.0f
#define ATTN_FEW_ROWS 16  // attn_prefill calls of at most this many rows take split-K (backend.mm)

/// Span attention (vv_attn_span, larch_attn at splits 0 or with a window): a threadgroup fuses ATTN_FLASH_ROWS
/// (ATTN_FLASH_ROWS256 past head_dim 128) rows as span rows x the ATTN_GROUP q heads of a kv head, so each pool
/// block's K and V are read once for all of them. Without a window it takes calls of up to ATTN_SPAN_MAX_ROWS q rows
/// (check and draft spans; the rest keep vv_attn_split). The automatic split count aims at ATTN_SPAN_TGS threadgroups
/// a GPU core and at least ATTN_SPAN_BLOCKS blocks a split of the table's width; on the device a tile then keeps
/// only the splits that hold ATTN_SPAN_SPLIT_BLOCKS blocks of its own positions each (lengths are device data), and
/// the rest stay empty. Measured (M5, q36, 4 chats, ~1.7k-token contexts, 9 Dec): the automatic ~20 splits of a draft
/// ask (5 blocks each) cost 2.98 ms a check step of span and reduce in the draft and 2.64 in the check; 8 splits
/// (~13 blocks each) 2.53 and 2.53; 4 splits 2.87 and 2.53.
// ponytail: ATTN_SPAN_TGS and ATTN_SPAN_BLOCKS are first guesses from Splash's draft grid (8 query groups x 16 splits
// of 128 keys); LARCH_METAL_SPAN_SPLITS sweeps the split count on the Mac, LARCH_METAL_SPAN_SPLIT_BLOCKS the blocks a
// split.
#define ATTN_SPAN_MAX_ROWS 64
#define ATTN_SPAN_TGS 16
#define ATTN_SPAN_BLOCKS 4
#define ATTN_SPAN_SPLIT_BLOCKS 12
/// vv_attn_span's most blocks a step (LARCH_METAL_SPAN_WIDE): where the table's pages follow each other, as a draft
/// cache's do, a step scores ATTN_SPAN_RUN blocks' positions at once (Splash's draft attention: 128 a step). 3 keeps
/// Q and S (BR x 48 f32) at 14 KB, under the 16 KB that shader validation doubles to its 32 KB limit; 4 would fill it.
#define ATTN_SPAN_RUN 3

/// Attention's tensor strides and geometry; split-K decode also uses splits and partial_stride, and flash
/// prefill bounds its rows by q_rows.
struct attn_args {
  u64 q_rs, out_rs, bt_rs, lens_rs, start_rs;
  u32 heads, kv_heads, hd, block_tokens, seqs, prefill, splits, partial_stride;
  float scale;
  u32 q_rows;
  u64 mask_rs;  // vv_attn_split_tree's mask (i32 [rows]) row stride
  u32 window;   // vv_attn_span: larch_attn's window (0: none)
  u32 masked;   // vv_attn_span: 1 when the mask buffer holds larch_attn's mask, else rows are causal
  u32 split_blocks;  // vv_attn_span: the fewest blocks of a tile's positions a split takes (0: every split takes some)
};

/// gdn_conv and gdn (Gated DeltaNet): the strides, the layer's state slots (state_rs bytes apart) and geometry.
/// gdn: one simdgroup holds GDN_ROWS rows of a v head's delta-rule matrix, head_dim / 32 entries a row per lane,
/// so head_dim is a multiple of 32 up to GDN_MAX_HD. gdn_conv keeps a channel's last taps - 1 inputs in
/// registers, taps up to GDN_MAX_TAPS.
#define GDN_ROWS 4
#define GDN_SG 4          // simdgroups per gdn threadgroup
#define GDN_WIDE_ROWS 32  // gdn rows a sequence, on average, up to which each simdgroup takes one state row
#define GDN_MAX_HD 256
#define GDN_MAX_TAPS 10  // Qwen 4's n-gram conv: 4 taps at dilation 3, the gaps zero
/// vv_gdn_few (Splash's verify_gdn_fused layout): GDN_FEW_SG simdgroups a v head, which stage GDN_FEW_ROWS of a
/// sequence's rows at a time (Splash's narrow rows: its 16-row kernel ran 13-19% slower at 8 rows for its larger
/// threadgroup memory), over GDN_FEW_SPLIT threadgroups a head (Splash: 1). gdn steps of more than one and up to
/// GDN_FEW_MAX rows a sequence on average (check steps) take it at head_dim 64 and 128.
#define GDN_FEW_SG 8
#define GDN_FEW_ROWS 8
#define GDN_FEW_SPLIT 1
#define GDN_FEW_MAX 16
/// vv_gdn_scan (Splash's prefill scan, SPLASH_GDN_SCAN_STATE_ROWS, SPLASH_GDN_SCAN_THREADS / 32 and GdnScanBlock):
/// GDN_SCAN_ROWS rows of a v head's matrix a threadgroup of GDN_SCAN_SG simdgroups, GDN_SCAN_BLOCK rows staged at a
/// time, at head_dim 128 under LARCH_METAL_GDN_SCAN.
#define GDN_SCAN_ROWS 16
#define GDN_SCAN_SG 4
#define GDN_SCAN_BLOCK 16
/// vv_gdn_conv_blocks (LARCH_METAL_GDN_CONV_BLOCKS): a thread a channel and GDN_CONV_BLOCK rows of a sequence, at
/// least GDN_MAX_TAPS - 1 so that a sequence's first block holds every row whose window reaches into the slot.
#define GDN_CONV_BLOCK 16
struct gdn_args {
  u64 in_rs, out_rs, w_rs, alpha_rs, beta_rs, dt_rs, a_rs, slots_rs, lens_rs, snaps_rs, state_rs;
  u32 seqs, channels, taps, k_heads, v_heads, hd, has_snaps;
  float eps, scale;
  u64 parents_rs, keeps_rs;  // the tree kernels' parents (i32 [rows]) and keeps (i32 [seqs]) strides
  u32 has_keeps;
  u32 tree;  // a gdn_tree call on vv_gdn_few: its snaps binding is keeps, and parents are bound
  // A fold entry's (larch.h ABI 15) pending tensors' row strides: conv's pending_x and pending_out, gdn's pending_qkv
  // (in), alpha and beta; then pending_lens and pending_rows. pending: the entry's call (its pending buffers are
  // bound); pending_n: pending_rows' length; pending_p: the pending tensors' rows.
  u64 pending_in_rs, pending_out_rs, pending_alpha_rs, pending_beta_rs, pending_lens_rs, pending_rows_rs;
  u32 pending, pending_n, pending_p;
};

/// kv_copy: byte j of slot from[i] to slot to[i] at layer z / 2 of K (z even) or V; slots past `slots` copy nothing.
struct kv_copy_args {
  u64 from_rs, to_rs, row_bytes, layer_bytes;
  u32 slots;
};

/// draft_conv: the row strides, d, its channels per group and the groups, the stage's first tap row, an f32 out and
/// the rows a block (draft_conv_blocks; 0: the rows are one block).
struct draft_conv_args {
  u64 x_rs, dyn_rs, base_rs, out_rs;
  u32 d, group, groups, t0, f32_out, block;
};

/// sample_prep: the strides of logits, penalty ids and the three outputs, and the partials a row (vv_sp_part's
/// chunks or vv_sp_top16's shards) that vv_sp_merge merges.
struct sample_args {
  u64 lg_rs, pen_rs, vals_rs, ids_rs, lse_rs;
  u32 vocab, parts;
};

/// sample_prep: vv_sp_part sorts SP_CHUNK logits of a row per threadgroup of SP_THREADS into a partial of SP_PART
/// floats (max, sum of exp, then 64 values and 64 ids), and vv_sp_merge merges a row's partials on SP_MERGE_THREADS,
/// one part per lane. Each keeps its threadgroup memory under 16 KB: shader validation doubles it, against 32 KB.
/// Measured (M5, 10 Oct, 128256 ids, top 64, rows 1/4/16): chunks of 1024 on 128 threads 79/212/761 us, 1024 on
/// 256 81/225/819, 2048 on 256 93/253/912; one threadgroup per row (before) 1042/1074/3288.
#define SP_CHUNK 1024
#define SP_PART 130
#define SP_THREADS 128
#define SP_MERGE_THREADS 512
/// sample_prep at k <= SP16_K on every row (the drafter's candidates): vv_sp_top16 (Splash's
/// draft_select_top16_sharded, sampling.metal) takes the place of vv_sp_part over a row's power of two of shards,
/// 2 to SP16_MOST_SHARDS (Splash's DraftSelector::shards: nearest in ratio to the rows' share of the threadgroups
/// that stay resident, SP16_RESIDENT_PER_FOUR_CORES every four GPU cores, Splash's Apple10 calibration), each on
/// SP16_THREADS threads that stream SP16_VECTORS 4-float vectors at a time into registers.
#define SP16_K 16
#define SP16_THREADS 256
#define SP16_VECTORS 16
#define SP16_MOST_SHARDS 32
#define SP16_RESIDENT_PER_FOUR_CORES 6

/// larch_sample_params, field for field (backend.mm asserts the layout).
struct sample_row {
  float temperature;
  u32 top_k;
  float repeat_penalty;
  u32 penalty_window;
};

/// Qwen 4 (qwen4.metal). hc_norm and ple_gate: a threadgroup a (row, stream) of d elements; hc_mix: thread (i, row)
/// sums the hc streams; hc_post: thread (column of hc d, row), inject f32 (inj_f32) or f16.
struct hc_args {
  u64 x_rs, y_rs, z_rs, out_rs;
  u32 d, hc, inj_f32;
  float eps;
};
/// hc_post_norm: threadgroup (row, stream) of hc_norm's; y2 read only where has_y2.
struct hc_post_norm_args {
  u64 x_rs, y_rs, y2_rs, inj_rs, w_rs, out_rs;
  u32 d, has_y2, inj_f32;
  float eps;
};
struct ple_args {
  u64 x_rs, key_rs, value_rs, wk_rs, wq_rs, wc_rs, out_rs;
  u32 d;
  float eps;
};

/// qsa_write and qsa_pool: an index pool head of hd f16 (k and v rows idx_rs bytes apart, n_slots of them), blocks of
/// `block` slots, the raw, pooled and out rows and the slots' strides; qsa_pool's w (f32 [hd], w_rs apart) and eps.
#define QSA_MAX_HD 1024
struct qsa_kv_args {
  u64 idx_rs, raw_rs, pooled_rs, slots_rs, w_rs, out_rs;
  u32 hd, block, n_slots, has_raw, has_pooled;
  float eps;
};

/// qsa_attn's and qsa_select's block picks (vv_qsa_score, vv_qsa_select): the index query [rows, ih, ihd] and pooled
/// keys (pooled_rs apart); the block table and either spans (has_start) or decode lengths. Rows [row0, row0 + the
/// grid's) of a pass; scores max_nb a row in scratch. Block b's key is at position b key_mul + key_add of the table
/// (qsa_attn: the block's last position in the pool; qsa_select: plane position b). A pass row tg's top picks go to
/// row pick_row0 + tg of picked, picks_stride ints apart; with fill, every pick of a row as larch_qsa_select says
/// (a dense row's blocks, then -1), else only a sparse row's.
#define QSA_THREADS 256
#define QSA_MAX_IQ 2048  // index heads x index head_dim
struct qsa_args {
  u64 iq_rs, pooled_rs, table_rs, start_rs, lens_rs;
  u32 seqs, ih, ihd, block, top, block_tokens, max_nb, row0, has_start;
  u32 sel_words;  // with has_sel, vv_qsa_select also sets a sparse row's picked blocks as bits, sel_words words a row
  u32 has_sel;
  float iscale;  // each index head's score weight, 1/sqrt(ihd) (llama.cpp's lightning indexer head weights)
  u32 key_mul, key_add, pick_row0, picks_stride, fill;
};
/// vv_qsa_split (ops.metal): attention's split-K args (prefill: spans), then the picks: positions a block, top picked
/// blocks a row from row row0 of the pass. A row of n positions takes min(a.splits, max(16, n / QSA_SPLIT_POS))
/// shares: vv_attn_split's at 16 splits or fewer, and past 16 a share of half its positions (32 shares took m18's
/// 2,051 positions in 74 us a layer, M5, 6 Dec).
#define QSA_SPLIT_POS 64
struct qsa_split_args {
  attn_args a;
  u32 block, top, row0;
};
/// vv_qsa_located (ops.metal): vv_qsa_split's args, and the located rows' stride in ints.
struct qsa_located_args {
  qsa_split_args split;
  u32 loc_stride;
};
/// vv_qsa_paged_nax256 (attn_full_nax.metal): attn_paged_nax's args, then its mask's: each q row's picked blocks in
/// sel_rs bytes of bits (vv_qsa_select's), the pooled block and the top blocks a sparse row keeps.
struct qsa_nax_args {
  attn_args a;
  u64 sel_rs;
  u32 block, top;
};
/// Inkling 2's entries (larch.h ABI 6, inkling.metal). f32_* flags pick a tensor's f32 form over f16.
/// softcap and loop_gate: thread (column, row); rs as each tensor's row stride.
struct softcap_args {
  u64 x_rs, out_rs;
  float cap;
};
struct loop_gate_args {
  u64 x_rs, msg_rs, gain_rs, forget_rs, out_rs;
  u32 f32_gain, f32_forget;
};
/// situ_mul: thread (k, slot, row) of gu [rows, slots, 2 ff].
struct situ_args {
  u64 gu_rs, ids_rs, scale_rs, out_rs;
  u32 ff, f32_in, has_scale, experts;
  float beta, lin_beta;
};
/// clip_norm: one simdgroup per (head, row), up to CLIP_MAX_DIM elements a head.
#define CLIP_MAX_DIM 256
struct clip_args {
  u64 x_rs, scale_rs, pos_rs, out_rs;
  u32 heads, dim, f32_in, f32_out, has_scale, has_pos, floor;
  float t, alpha;
};
/// depth_mix: one threadgroup of DEPTH_THREADS per row, up to DEPTH_MAX_STATES states and DEPTH_MAX_Q queries, so
/// each thread holds a partial sum of squares per state and a partial dot per (state, query) in registers.
#define DEPTH_THREADS 256
#define DEPTH_MAX_STATES 16
#define DEPTH_MAX_Q 4
/// depth_mix with every state in registers (vv_depth_mix_reg): a thread per 4 columns, d / 4 of them up to this.
#define DEPTH_REG_THREADS 1024
struct depth_args {
  u64 st_rs, q_rs, out_rs;
  u32 n, d, nq;
};
/// moe_route_sigmoid: route_args' one simdgroup a row, with the bias and the down projections' scales.
struct route_sigmoid_args {
  u64 lg_rs, ids_rs, w_rs, bias_rs, down_rs;
  u32 experts, k, has_bias, has_down;
  float eps, scale;
};
/// short_conv: thread (channel c, sequence s), gdn_conv's walk, kernels up to GDN_MAX_TAPS wide. The state's slot
/// rows are state_rs bytes apart; a slot's tap i of channel c is element i * channels + offset + c.
/// short_conv: up to SHORT_CONV_WALK_ROWS rows a sequence on average, vv_short_conv's one dispatch walks them;
/// more, vv_short_conv_rows takes a thread a row and vv_short_conv_state the slots (the same bits). C 2,304, M5 Pro,
/// 28 Nov, metal_perf short-conv, walk against rows: 1 row 3.8 / 5.2 us, 8 sequences of 1 6.5 / 8.9, of 8 11.5 /
/// 18.7; one sequence of 4 rows 7.6 / 6.8, 8 6.7 / 6.0, 16 8.8 / 7.7, 512 293 / 88.
#define SHORT_CONV_WALK_ROWS 8
struct short_conv_args {
  u64 x_rs, w_rs, dyn_rs, res_rs, out_rs, slots_rs, lens_rs, snaps_rs, state_rs;
  u32 seqs, c, taps, channels, offset, heads, has_dyn, f32_dyn, has_res, f32_out, has_snaps;
  float scale;
};
/// attn_rel: simdgroup (split, q head, row), up to ATTN_REL_MAX_NREL relative dims; attn_args' strides and geometry,
/// with mask, rel_q, rel_w and sink. decode: larch.h's decode form, row r its own sequence at lens[r] - 1. Each row uses at most min(splits, its positions / ATTN_REL_SPLIT_POS) splits, and
/// never fewer than 1, so a row's bits depend only on its own positions and the call's splits.
#define ATTN_REL_MAX_NREL 128
/// attn_rel's positions a split (vv_attn_split's ATTN_SPLIT_POS is 128): 64 gives a 1,024-position decode row its
/// 16 splits, 128 simdgroups (M5 Pro, 28 Nov, 24 q and 8 kv heads of 128: 1 row 63 -> 43 us, 8 rows 180 -> 179;
/// 32 a split with up to 32 or 64 splits: 41-45 us and 190-213).
#define ATTN_REL_SPLIT_POS 64
struct attn_rel_args {
  attn_args at;
  u64 mask_rs, relq_rs, relw_rs, sink_rs;
  u32 n_rel, extent, window, has_mask, f32_relq, f32_sink, decode;
};
