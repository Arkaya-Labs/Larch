// Metal backend (architecture 6.4): device, props, buffers, streams, events and the ops of ops.metal.
// A stream is one MTLCommandQueue. Work encodes into its open command buffer; sync, download, event_record
// and the early commit (feed) commit it. Any command-buffer error is LARCH_ERR_DEVICE_LOST (no reset, D2).
// Every entry point is static and reached through vv_metal_ops() (common/backend.hpp).
#import <Metal/Metal.h>
#include <IOKit/IOKitLib.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/backend.hpp"
#include "cpu/cpu.h"  // the GGML block table, size checks and bad_arg the CPU reference's checks use
#include "metal/args.h"
#include "metal/mlx/backend/metal/kernels/steel/attn/params.h"  // MLX attention's AttnParams
#include "metal/planes_abi.h"                                   // the staged expert passes' arguments

extern "C" const unsigned char larch_metallib[];
extern "C" const std::size_t larch_metallib_len;
extern "C" const unsigned char larch_nax_metallib[];  // attn_full_nax.metal, built for macOS 26.2
extern "C" const std::size_t larch_nax_metallib_len;
extern "C" const unsigned char larch_mpp_metallib[];  // planes_staged.metal, built for macOS 26.4
extern "C" const std::size_t larch_mpp_metallib_len;

/// Every kernel of ops.metal as a pipeline, built at open. A per-dtype slot is nil where the op has no
/// kernel for that dtype; the op's host checks rule those dtypes out first.
// Per-dtype tables run to LARCH_NVFP4; Q2_K's slot stays nil and the IQ quants have none (no_weights refuses them
// first).
constexpr int DTYPES = LARCH_NVFP4 + 1;
// The matrix tile's GGUF formats in LARCH_METAL_MX_JOIN's pipeline order (planes_staged.metal's PL_MXS).
constexpr int MXS_FORMATS = 5;
static const larch_dtype mxs_formats[MXS_FORMATS] = {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0};
// t's index in mxs_formats, -1 for a format the tile does not run.
static int mxs_format(larch_dtype t) {
  for (int i = 0; i < MXS_FORMATS; ++i)
    if (mxs_formats[i] == t) return i;
  return -1;
}

struct kernels {
  id<MTLComputePipelineState> embed[DTYPES], dequant[DTYPES], mmvq[DTYPES];
  id<MTLComputePipelineState> mmvq_mm[2][DTYPES];  // up to 8 and up to 16 rows
  id<MTLComputePipelineState> mmvq_ext[2][DTYPES];  // up to 4 and up to 8 rows
  id<MTLComputePipelineState> mmvq1[DTYPES];        // 1 row: Q3_K-Q6_K and Q8_0 (below k MMVQ1_Q8_SPLIT_K), nil others
  id<MTLComputePipelineState> mmvq1_q8_split;       // Q8_0 at 1 row from k MMVQ1_Q8_SPLIT_K (mmvq1[Q8_0] below it)
  id<MTLComputePipelineState> mmvq_mma[2][DTYPES];  // up to 8 and up to 16 rows: the K-quants
  // fused_moe_gate_up's per-pair kernels (mmvq_id1 and mmvq_id1n's, both sums then silu_mul's expression):
  // the K-quants, nil for the others; _n is under 1024 wide, as mmvq_id picks it.
  id<MTLComputePipelineState> moe_gu[DTYPES], moe_gu_n[DTYPES];
  // mmvq_verify's staged tile at 8, 16 and 32 rows (vv_mmvq_st, staged.metal): Q3_K to Q8_0 on Apple GPU family 10,
  // nil elsewhere
  id<MTLComputePipelineState> mmvq_st[3][DTYPES];
  // LARCH_METAL_DENSE_SPLASH's matrix tile (vv_nat_mx16 to vv_nat_mx64, planes_staged.metal in larch_mpp), [fragments
  // - 1]: mmvq at 3 to 16 rows and quant_gemm to MX_MAX_ROWS, Q3_K to Q8_0 on macOS 26.4 and Apple GPU family 10; nil
  // elsewhere or with the switch at 0
  id<MTLComputePipelineState> mmvq_mx[MX_GROUP_ROWS / MX_ROWS][DTYPES];
  // The same tiles on padded x (LARCH_METAL_MX_PAD: vv_nat_mxp*, vv_pl_mxp*), [fragments - 1]; nil with the switch at
  // 0 or where the unpadded one is nil
  id<MTLComputePipelineState> mmvq_mxp[MX_GROUP_ROWS / MX_ROWS][DTYPES], pl_mxp[MX_GROUP_ROWS / MX_ROWS][DTYPES];
  // LARCH_METAL_DENSE_PLANES's kernels for the dense planes dtypes (LARCH_PL_*), by the GGUF format each holds
  // (pl_native_of): Splash's matrix tile [fragments - 1] (vv_pl_mx16 to vv_pl_mx64) and prefill tile (vv_pl_pf), both
  // in larch_mpp, dequant (vv_pl_dequant), and the column tile at 1 and 2 rows (vv_pl_col_r1, _r2, every format), all
  // three in planes.metal. All or none: nil with the switch at 0 or where larch_mpp does not load (before macOS 26.4,
  // without Apple GPU family 10 and the tensor API), and then every dense planes call is UNSUPPORTED.
  id<MTLComputePipelineState> pl_mx[MX_GROUP_ROWS / MX_ROWS][DTYPES], pl_pf[DTYPES], pl_dequant[DTYPES], pl_col[2];
  // pl_pf holds the whole-fragment prefill tiles (LARCH_METAL_PF_WHOLE, vv_pl_pfw_*): PF_SG_ROWS rows or more
  bool pl_pf_whole = false;
  // The whole tile's store specializations (LARCH_METAL_PF_EPILOGUE): [0] the plain f16 store (vv_pl_pfwp_*), [1] the
  // add onto f32 c (vv_pl_pfwa_*); nil by default, without the whole tile, or where pl_pf is
  id<MTLComputePipelineState> pl_pf_ep[2][DTYPES];
  // The whole tile's plain store with no test of each element (LARCH_METAL_PF_TAIL, vv_pl_pfwt_*) and its tail's
  // copy (vv_pl_pf_tail); nil with the switch at 0 or without the whole tile
  id<MTLComputePipelineState> pl_pf_tail[DTYPES], pl_pf_tail_copy;
  // LARCH_METAL_MX_JOIN's tile (vv_pl_mxs_*, planes_staged.metal), [padded][f0][f1] by mxs_format, f0 <= f1: nil with
  // the switch at 0, where the dense planes kernels are nil, and [1] where pl_mxp is
  id<MTLComputePipelineState> pl_mxs[2][MXS_FORMATS][MXS_FORMATS];
  id<MTLComputePipelineState> gemm_q[2][2][DTYPES];  // [rows > GEMM_Q_M_SMALL][k <= n]; nil: none
  // Splash's prefill tile (staged.metal) under LARCH_METAL_PREFILL_TILE: Q3_K to Q8_0 with the tensor API, nil
  // elsewhere and by default
  id<MTLComputePipelineState> gemm_pf[DTYPES];
  id<MTLComputePipelineState> mmvq_id[DTYPES], mmvq_id_grouped[DTYPES];
  id<MTLComputePipelineState> mmvq_id_mm[2][DTYPES];  // the tensor path's grouped mmvq_id, [64 x 32 tile]
  // The grouped mmvq_id on NAX fragments under LARCH_METAL_MOE_NAX: Q3_K and Q4_K, nil for the others
  id<MTLComputePipelineState> mmvq_id_nax[DTYPES];
  id<MTLComputePipelineState> mmvq_id1[DTYPES];  // Q3_K, Q4_K, Q5_K, Q6_K and NVFP4, nil for the others
  id<MTLComputePipelineState> mmvq_id1n[DTYPES];  // the same formats, for experts under 1024 wide
  // Under LARCH_METAL_ROW_SHARE (nil otherwise): mmvq_id1 and mmvq_id1n with pairs that pick one expert run together
  // (SHARE), and vv_mmvq1_* with its rows in one simdgroup
  id<MTLComputePipelineState> mmvq_id1s[DTYPES], mmvq_id1ns[DTYPES], mmvq1r[DTYPES];
  // LARCH_METAL_MOE_STAGED_ROWS's passes (planes_staged.metal, larch_mpp): the grouping, the gather, and the gate/up
  // and down passes on the GGUF rows at 1 and 2 K partitions; nil when the switch is off
  id<MTLComputePipelineState> moe_st_group, moe_st_gather, moe_st_gu, moe_st_down;
  // LARCH_METAL_EXPERT_PLANES's passes on planes dtypes (LARCH_PL_*): the staged gate/up and down passes on the planes
  // (larch_mpp, beside moe_st_group and moe_st_gather) and the column passes of 2-route tiles (planes.metal); all or
  // none, nil when the switch is off or larch_mpp does not load, and then every planes call is UNSUPPORTED. The staged
  // passes at tiles of 8 << i rows (pl_tile): [0] with the others, [1] to [3] each pair nil where it does not build
  id<MTLComputePipelineState> pl_st_gu[4], pl_st_down[4], pl_gu, pl_down;
  id<MTLComputePipelineState> attn_flash[3];                 // head_dim up to 64, 128 and 256
  // vv_attn_span at head_dim up to 64, 128 and 256; nil without the tensor API or with LARCH_METAL_SPAN_ATTN=0
  id<MTLComputePipelineState> attn_span[3];
  // vv_attn_span*_q8 (q8_0 pages, staged) at the same head dims; also nil with LARCH_METAL_SPAN_Q8=0
  id<MTLComputePipelineState> attn_span_q8[3];
  // The simdgroup-matrix kernels for GPUs without the tensor API; nil when LARCH_METAL_SIMD_KERNELS=0.
  id<MTLComputePipelineState> gemm_qs[DTYPES], mmvq_id_mm_sg[DTYPES];
  id<MTLComputePipelineState> attn_flash_sg[3];  // head_dim up to 64, 128 and 256
  // The q8_0 pages' kernels (larch.h larch_kv_pool): kv_write and the attention readers, which take them in place.
  // Flash prefill takes attn_flash_q8 where attn_flash runs (the tensor API), else attn_flash_sg_q8; nil as they are.
  // q8_0 pages take vv_attn_span*_q8 where vv_attn_span runs (attend_span), else vv_attn_split(_tree)_q8.
  id<MTLComputePipelineState> kv_write_q8, kv_decode_q8, attn_q8, attn_split_q8, attn_split_tree_q8, attn_flash_q8[3],
      attn_flash_sg_q8[3];
  id<MTLComputePipelineState> gemm, gemv, gemm_tensor, gemm_tensor_deep, rmsnorm, qk_norm, rope, silu_mul, add, kv_write,
      kv_copy, attn, attn_split, attn_split_tree,
      gemm_f32, gemv_f32, gemv_f32_narrow, rmsnorm_f32,  // gemm_ex and rmsnorm_f32 (f32 in and out)
      attn_split_reduce, sp_copy, sp_penalty, sp_part, sp_merge, moe_route, moe_group, moe_gather, moe_reduce,
      moe_remap, sigmoid_mul, gdn_conv, gdn, gdn1, gdn_conv_tree, gdn_tree, layernorm, gelu, gelu_erf, to_f16,
      rope_multi, draft_conv, attn_in, moe_down_tail, gdn_norm_gate,
      moe_down_tail_reduce,  // LARCH_METAL_MOE_TAIL_REDUCE's; nil keeps vv_moe_reduce then vv_moe_down_tail
      gdn_conv_rows, gdn_conv_live,  // LARCH_METAL_GDN_CONV_ROWS's prompt-step conv; nil keeps vv_gdn_conv
      gdn_conv_blocks, gdn_conv_blocks4,  // LARCH_METAL_GDN_CONV_BLOCKS's prompt-step conv (4: at 4 taps), both or
                                          // neither; nil keeps the above
      sp_top16,                      // LARCH_METAL_SP_TOP16's first sample_prep pass; nil keeps vv_sp_part
      proj,  // vv_proj: fused_moe_in's and fused_gdn_in's projections of one x in one dispatch
      gemv16, proj16,  // vv_gemv and vv_proj to GEMV_WIDE_M rows; nil: vv_gemm, and the entries refuse past GEMV_M
      gemv_mx, proj_mx,  // LARCH_METAL_GEMV_MX's (args.h GEMV_MX_*); nil, both or neither: vv_gemv's and vv_proj's
      attn_in_q8,
      rmsnorm_staged, rmsnorm_staged_f32;  // LARCH_METAL_NORM_STAGED; nil keeps vv_rmsnorm and vv_rmsnorm_f32
  // Qwen 4 (qwen4.metal)
  id<MTLComputePipelineState> hc_norm, silu, hc_mix, hc_post, hc_post_norm, ple_gate, qsa_write, qsa_pool, qsa_score,
      qsa_select, qsa_split, qsa_located;
  // Inkling 2's entries (inkling.metal)
  id<MTLComputePipelineState> short_conv, short_conv_rows, short_conv_state, clip_norm, depth_mix, depth_mix_reg, loop_gate, situ_mul, moe_route_sigmoid, attn_rel,
      attn_rel3, attn_rel_reduce, softcap;
  id<MTLComputePipelineState> attn_full_sg[2], attn_full_nax;  // head_dim 64 and 72; NAX 64, nil without the tensor API
  // Paged prefill attention on NAX fragments, head_dim exactly 64, 128 and 256 (attn_full_nax.metal); nil without
  // macOS 26.2 and the tensor API, or with LARCH_METAL_ATTN_NAX=0
  id<MTLComputePipelineState> attn_paged_nax[3];
  // The same reading q8_0 pages in place (vv_attn_paged_nax*_q8, LARCH_METAL_ATTN_NAX_Q8); nil when off
  id<MTLComputePipelineState> attn_paged_nax_q8[3];
  // Its QSA form for Qwen 4's prefill rows at head_dim 256 (vv_qsa_paged_nax256); nil as attn_paged_nax[2]
  id<MTLComputePipelineState> qsa_paged_nax;
  id<MTLComputePipelineState> gdn_chunk[2];  // head_dim 64 and 128; nil when LARCH_METAL_GDN_CHUNK=0
  id<MTLComputePipelineState> gdn_few[2];    // head_dim 64 and 128; nil when LARCH_METAL_GDN_FEW=0
  id<MTLComputePipelineState> gdn_few_fold[2];  // vv_gdn_few_fold64/128 (gdn_tree_fold); nil as gdn_few
  id<MTLComputePipelineState> gdn_scan;  // vv_gdn_scan128 under LARCH_METAL_GDN_SCAN (vv_gdn_scan2_128 with
                                        // LARCH_METAL_GDN_SCAN_V2); nil at 0
};
// How a device's streams feed the GPU, read from the environment at device_open, which rejects a value other
// than 0 or 1 (0 to 16 for LARCH_METAL_MOE_STAGED_ROWS):
// LARCH_METAL_CONCURRENT (default 1): dispatches share a concurrent encoder, with a barrier only where one binds
//   bytes that a dispatch since the last barrier wrote, or writes bytes one read. A serial encoder puts a barrier
//   between every two, and a decode step of a MoE model is about 1,000 small dispatches.
// LARCH_METAL_COMMIT (default 1): commit the open command buffer after 32 dispatches, then after every 128, so
//   the GPU starts while the host still encodes the step (llama.cpp's n_nodes_0; CUDA replays a graph instead).
//   64,256 was within noise of 32,128, and 0 cost 2.6 % MoE decode (M5, 26 Oct).
// LARCH_METAL_PROFILE (default 0): each dispatch commits alone and its GPU time adds to its kernel's row of a
//   table printed to stderr at exit. Profiling runs only: the gaps between dispatches are not timed.
// LARCH_METAL_PROFILE_LOG (default 0, only with LARCH_METAL_PROFILE=1): each profiled dispatch or copy also waits
//   for its command buffer and prints `larch_disp,<kernel>,<GPU us>` to stderr on the calling thread, so its line
//   lands in order with the engine's own stderr lines (LARCH_VERIFY_TIME's phase marks) and a tool can split a
//   step's kernels by phase (draft pass, state copies, the step itself). Profiling runs only.
// LARCH_METAL_SIMD_KERNELS (default 1): 0 leaves out the simdgroup-matrix prefill kernels (vv_gemm_qs,
//   vv_mmvq_id_mm_sg, vv_attn_flash_sg), so a GPU without the tensor API takes dequant + vv_gemm, mmvq_id_grouped
//   and vv_attn.
// LARCH_METAL_MOE_PREFETCH (default 1): the 64 x 32 grouped expert tile for Q3_K (gate/up prefill) loads the next
//   k step into registers while the current one multiplies (vv_mmvq_id_mm64x32p_*); 0 takes the plain tile, for
//   A/B timing on one build. With LARCH_METAL_PROFILE=1, the table also shows how many pairs each expert got.
// LARCH_METAL_GDN_WIDE (default 1): gdn steps of up to GDN_WIDE_ROWS rows a sequence on average (decode and
//   check steps) give each simdgroup one state row (vv_gdn1); 0 keeps GDN_ROWS rows a simdgroup, for A/B timing.
// LARCH_METAL_GDN_CHUNK (default 1): the other gdn steps (prefill) at head_dim 64 or 128 take vv_gdn_chunk, 8 rows
//   at a time on simdgroup matrices (MLX's chunked delta rule); 0 keeps vv_gdn's row-by-row walk, for A/B timing.
// LARCH_METAL_GDN_SCAN (default 1): runs those prefill gdn steps at head_dim 128 on vv_gdn_scan, Splash's prefill
//   scan (GDN_SCAN_ROWS rows of a v head's matrix a threadgroup in registers through the whole sequence, rows staged
//   GDN_SCAN_BLOCK at a time with the next block's loads in flight) instead of vv_gdn_chunk; 0 keeps vv_gdn_chunk.
//   q36 pp1024 (M5, 9 Dec, back to back): 0.813 / 0.818 s against 0.882 / 0.885 s; llama.cpp parity passes.
// LARCH_METAL_LAZY_READS (default 1): a dispatch or copy that only reads a deferred dequant's w leaves the dequant
//   deferred (touches_lazy); 0 runs it first, as before, for A/B timing.
// LARCH_METAL_GDN_CONV_ROWS (default 0): 1 runs gdn_conv's prompt steps (over GDN_WIDE_ROWS rows a sequence on
//   average) a thread a channel and row (vv_gdn_conv_rows, then vv_gdn_conv_live for the live slots) instead of
//   vv_gdn_conv's walk of every row a thread a channel. The same sums. q36 on the M5 (9 Dec, back to back): pp1024
//   1.2-1.4% faster in each of 3 pairs, but 4 chats 0.8% slower in both pairs (119.2 against 120.2 tok/s), so off.
// LARCH_METAL_GDN_CONV_BLOCKS (default 1): gdn_conv's prompt steps (as LARCH_METAL_GDN_CONV_ROWS's, which it takes
//   precedence over) run a thread a channel and GDN_CONV_BLOCK rows of a sequence (vv_gdn_conv_blocks, Splash's
//   prefill_gdn_prepare spread of the conv over the prompt's rows), the live slots in the same dispatch. The same sums.
//   0 keeps vv_gdn_conv (or LARCH_METAL_GDN_CONV_ROWS's kernels). q36 pp1024 on the M5 (12 Dec, LARCH_METAL_PROFILE):
//   268 us a layer against vv_gdn_conv's ~1010 us and vv_gdn_conv_rows + vv_gdn_conv_live's 684 + 844 us.
// LARCH_METAL_GDN_SCAN_V2 (default 1): LARCH_METAL_GDN_SCAN's prefill steps run on vv_gdn_scan2_128: the norms and
//   gates computed after a block's rows instead of on its loads, and folded into each row's scalars instead of
//   scaling q and k every row. f32 reordering of vv_gdn_scan128's sums; 0 keeps vv_gdn_scan128. q36 pp1024 on the M5
//   (12 Dec, LARCH_METAL_PROFILE): 2149 us a layer against 2700. Both switches, back to back (old new new old old
//   new): 0.742 0.704 0.706 0.749 0.751 0.714 s; llama.cpp parity (prefill and chunked) passes. On by default: in two
//   q36 serve A/Bs (M5 24 GB, 12 Dec, both switches against neither, 6 interleaved runs an arm in all) prompt steps
//   were 1.4-5.5% shorter at every load and check steps unchanged, and tok/s rose 1.2% at 16 conversations (157.6 to
//   159.6), 1.3% at 8 chats (148.8 to 150.8) and 1.7% at 4 (146.2 to 148.6). Serve tok/s also follows the guesses kept
//   a check, which swing more than that between runs of one setting.
// LARCH_METAL_GDN_FEW (default 1): gdn steps of more than one and up to GDN_FEW_MAX rows a sequence on average
//   (check steps) at head_dim 64 or 128 take vv_gdn_few (Splash's verify_gdn_fused layout: each row's norms and
//   gates staged once a v head, state rows in registers), vv_gdn1's bits; 0 keeps vv_gdn1 (LARCH_METAL_GDN_WIDE's
//   path), for A/B timing.
// LARCH_METAL_MOE_NARROW (default 1): mmvq_id at decode and check row counts on experts under 1024 wide takes
//   vv_mmvq_id1n, which keeps all 32 lanes busy; 0 keeps vv_mmvq_id1, for A/B timing.
// LARCH_METAL_MOE_NAX (default 1): a prefill's grouped Q3_K and Q4_K mmvq_id under 32 pairs an expert takes
//   vv_mmvq_id_nax (MLX's affine_gather_qmm_rhs_nax on NAX fragments, macOS 26.2 and the tensor API) instead of
//   the MPP tiles; 0 keeps them, for A/B timing.
// LARCH_METAL_ATTN_NAX (default 1): flash prefill at head_dim 64, 128 or 256 takes vv_attn_paged_nax (MLX's NAX
//   attention over the paged pool, macOS 26.2 and the tensor API); 0 keeps vv_attn_flash, for A/B timing.
// LARCH_METAL_ATTN_NAX_HM (default 0): 1 launches vv_attn_paged_nax with the q head as grid x (the _hm kernels),
//   for A/B timing at long contexts.
// LARCH_METAL_ATTN_NAX_Q8 (default 1): a prefill over q8_0 pages takes vv_attn_paged_nax*_q8, which decodes each K
//   and V fragment as it loads it, instead of vv_kv_decode_q8 decoding the call's blocks into kv16_scratch, an f16
//   layer of the whole pool, first (0). The tiles meet the same f16 values, so the output keeps its bits; the stream
//   holds no f16 layer, and the engine's fit (fit.rs kv_block_charge, which reads this switch) stops charging each
//   KV block one layer of f16 K and V (q36: ~32 KB on ~164 KB, ~19% more blocks in the same bytes). Without the
//   kernel (no NAX) a q8_0 prefill takes attn_flash_q8, which needs no scratch either. Measured (Mac job AQ1, M5,
//   q36, 12 Dec): the kernel alone is ~2x slower (metal_perf attn-prefill, 512 rows, 16 q / 2 kv heads: 1,813 ->
//   3,668 us at 2K keys, 37,862 -> 71,326 at 32K), prompt steps 5-7% longer in serve, but plain serve's plan keeps
//   5 guessing chats instead of 4 (kv_blocks 2,685 -> 2,917): 8 chats 150.34 -> 153.32 tok/s (+2.0%), 16
//   conversations 161.21 -> 165.75 (+2.8%, every run above every run), parity identical to the last digit.
//   ponytail: decode a fixed chunk of blocks at a time instead, to keep the memory without the inner-loop decode.
// LARCH_METAL_VERIFY_ONE_ROW (default 0): 1 runs mmvq_verify (the exact check steps' projections) on the kernels a
//   one-row decode takes, every row on its own (vv_mmvq1_* at all its rows in one call, the other formats one row a
//   call), so a checked row gets a drafter-off decode's bits and a one-row step pays no staged-tile cost; 0 keeps
//   the staged tile, which was 1.2-2.3x one-row mmvq at one row (M5, 27 Nov). Default 1 once a Mac A/B times
//   check rows at 1, 4 and 8 checking rows no slower than the tile.
// LARCH_METAL_ROW_SHARE (default 0): 1 lets rows share weight reads where each row keeps its one-row bits. mmvq_id's
//   per-pair route (decode and check steps) at 2 rows or more runs every (row, slot) pair that picked an expert in
//   one threadgroup after another (vv_mmvq_id1s_*, vv_mmvq_id1ns_*; a weighted call writes each pair's f32 sums and
//   adds them by weight in ascending slot order, as the weighted kernel does, with vv_moe_reduce), and the one-row
//   kernels at 2 rows or more (mmvq_verify's one-row route) run all rows in each simdgroup (vv_mmvq1r_*), so an
//   expert's or w's columns come from memory once and then from cache. Every row's bits stay the per-pair and
//   one-row kernels' (ctest verify_row_share). Default 1 once a Mac A/B times decode and check steps no slower.
// LARCH_METAL_MOE_STAGED_ROWS (default 0, off): mmvq_id and fused_moe_gate_up calls of that many rows up to 32
//   (a check step's calls take at most 32 rows; several chats' checks pass 16 under fast checks) on Q3_K, Q4_K,
//   Q5_K, Q6_K or Q8_0 experts take Splash's staged expert passes (planes_staged.metal, macOS 26.4 and Apple GPU
//   family 10, else off): each expert's routes grouped on the GPU into tiles of up to 8 rows,
//   so its weights are read once for them all. Not row-invariant: a row's bits depend on the rows that share its
//   experts (fast checks, as Splash's), so exact checks (LARCH_EXACT_CHECKS=1) need it at 0. Off by default: reading
//   the GGUF blocks in place, it measured (M5, q36 shapes, 7 Dec) 0.77-0.87x today's experts at 8-16 rows that share
//   experts but 1.54x at 8 random rows; the same passes on Splash's planes ran at Splash's speed (0.46-0.56x shared,
//   ~1.0x random), so turn it on once the loader repacks experts into planes (ctest ops_moe_staged runs it from 2).
// LARCH_METAL_EXPERT_PLANES (default 1): builds the passes that read planes dtypes (LARCH_PL_*, which larch-model's
//   loader writes for routed experts: planes::wanted, on by default for qwen35moe on Apple10; 0 here keeps every
//   load native), so mmvq_id, fused_moe_gate_up and fused_moe_down run on
//   them (moe_planes); where larch_mpp cannot load (before macOS 26.4, or without Apple GPU family 10 and the tensor
//   API) every planes call answers UNSUPPORTED at once, which the loader's probe reads to keep the experts native.
//   Not row-invariant past 1 row (fast checks): exact checks (LARCH_EXACT_CHECKS=1) do not mix with it, so the loader
//   keeps experts native under them, and a planes call here never takes drafter mode's per-pair kernels.
// LARCH_METAL_PL_TILE_ROWS (default 0, Splash's rule): the rows of LARCH_METAL_EXPERT_PLANES's staged expert tiles,
//   8, 16, 32 or 64 at every call of 3 rows or more, for A/B timing; 0 picks them as Splash's selectMoe does
//   (pl_tile: 16 at 9 to 16 rows, 8 at a route an expert or fewer, 64 on an M5 Pro's long prompt chunks, else 32),
//   where 8 everywhere was the rule before (prompt chunks then read each expert's weights once per 8 routes).
// LARCH_METAL_SPAN_ATTN (default 1): larch_attn at splits 0 or with a window (check spans under fast checks, the
//   drafter's block rows) takes vv_attn_span on the tensor API, which reads each pool block's K and V once for a
//   span's rows and heads instead of once a row; 0 keeps vv_attn_split a row (and refuses windows), for A/B timing.
// LARCH_METAL_SPAN_SPLITS (default 0, auto): vv_attn_span's split count, 1 to ATTN_MAX_SPLITS, for the Mac's sweep.
// LARCH_METAL_SPAN_SPLIT_BLOCKS (default ATTN_SPAN_SPLIT_BLOCKS): a vv_attn_span tile keeps only the splits that take
//   at least this many pool blocks of its own positions, and leaves the rest empty, so a short context does not pay
//   for splits the host sized from the table's width; 0 lets every split take some, as before, for A/B timing.
// LARCH_METAL_SPAN_WIDE (default 1): a vv_attn_span step takes up to ATTN_SPAN_RUN pool blocks whose table entries
//   follow each other (a draft cache's always do) in one score tile, softmax and P V product, as Splash's draft
//   attention takes 128 positions a step; 0 keeps a block (16 positions) a step (vv_attn_span*_n), for A/B timing.
//   q36's drafter at 4 chats spent 2.80 ms a check step in vv_attn_span128 against Splash's 1.39 (M5, 9 Dec).
// LARCH_METAL_SPAN_Q8 (default 1): where vv_attn_span runs, q8_0 pages take vv_attn_span*_q8, which stages each pool
//   block's K and V as f16 in threadgroup memory (as attn_flash_q8) and so reads it once for a span's rows and heads;
//   0 keeps vv_attn_split(_tree)_q8, a row at a time, and refuses windows on q8_0 pages, for A/B timing. At 16
//   conversations q8_0 KV ran 3.2% under f16 with the row kernel (M5, 10 Dec).
// LARCH_METAL_DENSE_SPLASH (default 1): mmvq (the dense projections, a check step's among them) at 3 to 16 rows on
//   Q3_K, Q4_K, Q5_K, Q6_K or Q8_0 weights at least 256 wide takes Splash's matrix tile (vv_nat_mx16_*, macOS 26.4 and
//   Apple GPU family 10; Splash's GgufMatrix, which its selection runs on Apple10 for every dense GGUF plan of 3 to 64
//   decode rows), reading the GGUF blocks in place; 0 keeps vv_mmvq_mma / the tile, shared-x and one-column kernels,
//   for A/B timing. Splash's int8-activation decode tiles are not ported: Splash takes them only for rotated PQ2_0
//   units, never for GGUF K-quants or Q8_0. At 8 check rows on q36 Splash's dense matmuls cost about half of
//   today's (M5, 9 Dec); keep it on once a Mac A/B (metal_perf mmvq at q36's shapes) confirms.
// LARCH_METAL_QUANT_GEMM (default 1): quant_gemm at 1 to MX_MAX_ROWS rows takes the same matrix tile (it needs
//   LARCH_METAL_DENSE_SPLASH's pipelines), in one or two row groups of up to 4 fragments, as Splash runs every dense
//   plan of a decode step of 3 to 128 rows; the model sends it a step's dense projections of 17 to 128 rows (mmvq's
//   end to eight chats' checks), which took dequant + gemm's gemm_q_small: about 40 ms a step at 18 rows on q36
//   (M5, G4b 8 Dec). 0 answers UNSUPPORTED, and the model keeps dequant + gemm, for A/B timing.
// LARCH_METAL_FUSED_PROJ_ADD (default 1): fused_proj_add at 1 or 2 rows runs mmvq's own kernel with the residual add
//   in its store (after the gate's sigmoid_mul, when there is one): one dispatch fewer a layer's output projection.
//   0 answers UNSUPPORTED, and the model runs mmvq and add as before (Splash's Residual linear epilogue).
// LARCH_METAL_FUSED_GDN (default 1): fused_gdn runs gdn_conv, gdn into out, then one vv_gdn_norm_gate for the per-head
//   norm and silu(z) gate in place: 3 dispatches of 4 a Gated DeltaNet layer. 0 answers UNSUPPORTED (the 4 ops).
// LARCH_METAL_FUSED_MOE_IN (default 1): fused_moe_in runs rmsnorm, one vv_proj for the router's and the shared gate
//   input's gemms and (1 row, a K-quant shared expert) the shared gate, up and silu_mul, then moe_route: 3 dispatches
//   of 7 a MoE block at a decode row (6 of 7 at 2 to 8 rows). 0 answers UNSUPPORTED (the 7 ops), as Splash's router
//   and select take the shared gate.
// LARCH_METAL_PREFILL_TILE (default 0): 1 runs a deferred dequant's gemm (vv_gemm_q's, a prompt's dense
//   projections) on Splash's prefill tile, vv_gemm_pf: four simdgroups of 32 rows share a double-buffered stage of 64
//   columns, one barrier a step, the next unit's quant bytes prefetched into registers. Off until a Mac A/B keeps it.
// LARCH_METAL_FUSED_GDN_IN (default 1): fused_gdn_in runs rmsnorm, then one vv_proj for the qkv, z, alpha and beta
//   projections (Splash's multi-segment gguf_decode_fused_m*): 2 dispatches of 5 a Gated DeltaNet layer at a
//   decode row on K-quant and f16 weights. 0 answers UNSUPPORTED (the 5 ops).
// LARCH_METAL_SP_TOP16 (default 1): sample_prep at top_k 1 to SP16_K on every row (the drafter's candidates) takes
//   vv_sp_top16, Splash's sharded top-16 (registers and a simdgroup bound, a row over 2 to SP16_MOST_SHARDS
//   shards), instead of vv_sp_part's bitonic sort of every 1024 logits; 0 keeps vv_sp_part, for A/B timing. The
//   same candidates, values and ids; the LSE's f32 sum runs in another order (its bits can differ, within the
//   compare test's bound). q36's drafter at 4 chats spent 1.44 ms a check step in vv_sp_part (M5, 9 Dec).
// LARCH_METAL_DENSE_PLANES (default 1): builds the kernels that read dense projections in planes dtypes (LARCH_PL_*,
//   which larch-model's loader writes for a load's dense matrices under the same switch), Splash's own kernels on its
//   own layout: mmvq at 1 and 2 rows on the column tile (vv_pl_col), mmvq to 16 rows and quant_gemm to MX_MAX_ROWS
//   on the matrix tile (vv_pl_mx*), a deferred dequant's gemm on the prefill tile (vv_pl_pf) and dequant itself
//   (vv_pl_dequant); fused_moe_in, fused_gdn_in and fused_moe_down run their planes projections as those mmvq calls.
//   Where they cannot load, or at 0, every such call answers UNSUPPORTED, which the loader's probe reads to keep the
//   dense weights native. q36 4 chats (M5, 9 Dec, back to back): 114.4 against 111.6 tok/s; 1 chat even. Not
//   row-invariant across the column and matrix tiles (fast checks): exact checks keep them native, as
//   LARCH_METAL_EXPERT_PLANES's experts.
// LARCH_METAL_MX_PAD (default 1): a matrix tile call (vv_nat_mx*, vv_pl_mx*) whose x buffer holds every row of each
//   fragment it runs (16 a fragment, past the call's live rows) takes the padded kernels (vv_nat_mxp*, vv_pl_mxp*),
//   which read x as Splash's matrix_sums does, through tensors of static extents with no bounds to check; the rows past
//   the live ones are read but never stored. 0 keeps the kernels that bound each fragment to its live rows, for A/B
//   timing. A check step's dense projections run 12 live rows of 16 at 4 chats.
// LARCH_METAL_PF_WHOLE (default 1): a deferred dequant's gemm of a dense planes dtype at PF_SG_ROWS rows or more runs
//   the whole-fragment prefill tile (vv_pl_pfw_*), whose x and stage are tensors of static extents as Splash's
//   gguf_staged_steps reads them; a simdgroup short of PF_SG_ROWS rows re-reads the PF_SG_ROWS rows that end at m and
//   stores its own. Fewer rows run the dequant and the gemm on its f16 copy. q36 prompt steps (M5, 10 Dec, profiled,
//   live-row tile): the dense tiles took 343 ms of a 1,024-token prompt against Splash's 187.5. 0 keeps the live-row
//   tile (vv_pl_pf_*) at any row count, for A/B timing.
// LARCH_METAL_PF_EPILOGUE (default 0): the whole prefill tile's calls of alpha 1, no bias, either beta 0 and an f16 c
//   (q36's dense prompt projections) or beta 1 and an f32 c (a projection added onto the residual, LARCH_GEMM_ADD)
//   run a tile built for that store alone (vv_pl_pfwp_*, vv_pl_pfwa_*), without the general store's code: the same
//   bits. metal_perf linear (M5, 12 Dec, 50 iterations, old new new old): the add tile 2.1% (q5_k 2048x8192), 1.6%
//   (q3_k 4096x2048) and 7.0% (q8_0 512x2048) less time than the general store at 1,024 rows; the plain tile even
//   with the general kernel's own branch for that call (q5_k 2733 us both). 1 for A/B timing until a serve A/B.
// LARCH_METAL_PF_TAIL (default 1): the whole prefill tile's plain calls (alpha 1, beta 0, no bias, f16 c 16-byte
//   aligned) at any row count run vv_pl_pfwt_*, whose store tests no element: the simdgroup short of rows stores its
//   PF_SG_ROWS rows into a tail [PF_SG_ROWS, n] f16 (pf_tail), and vv_pl_pf_tail copies its last m % PF_SG_ROWS rows
//   into c; m a multiple of PF_SG_ROWS needs no copy. The same bits. pf_ab (M5, 12 Dec, copy included): 12-34% less
//   time on q36's prompt shapes of every planes format at 1,024, 519 and 1,031 rows (q5_k 8192 x 2048: 2,718 ->
//   2,270, 1,555 -> 1,262, 2,891 -> 2,381 us); q36 pp1024 0.758 / 0.752 -> 0.718 / 0.719 s. 0 keeps the tested
//   store (vv_pl_pfw_*), for A/B timing.
// LARCH_METAL_GEMV_MX (default 1): gemm of an f16 weight of up to GEMV_MX_WIDE_N columns at 1 to GEMV_MX_ROWS rows,
//   k a multiple of 8, runs Splash's float tile (vv_gemv_mx, args.h), and fused_moe_in's and fused_gdn_in's vv_proj
//   its projections on the same tile (vv_proj_mx), so each keeps its op's bytes; an f16 projection the tile does not
//   take (wider, k off its runs) no longer joins vv_proj. Every row's sum is the same at any row count on the tile, as
//   vv_gemv's were to 16 rows. 0 keeps vv_gemv, vv_gemv16 and the tensor tiles past 16 rows, for A/B timing.
// LARCH_METAL_MX_JOIN (default 1): fused_gdn_in's projections on planes weights that mmvq runs on the matrix tile (3
//   to 16 rows: a Gated DeltaNet layer's qkv and z in a check step) run in one dispatch (vv_pl_mxs_*, Splash's
//   gguf_matrix_fused), each segment as its own call runs it, so each keeps its mmvq's bytes: 3 dispatches of 5 a
//   layer with f16 alpha and beta, where they took 4. 0 runs each as its mmvq, for A/B timing.
// LARCH_METAL_MOE_KEEP (default 1): a staged gate/up pass (fused_moe_gate_up from 3 rows on the expert passes) also
//   stores each route's activation in grouped order, beside the route order larch.h's out holds, with its tiles and
//   routes, in the stream's moe_keep; the next staged pass, when it is the down projection of that same activation
//   and ids (nothing having written either since), reads them there and skips its own grouping and gather: 2
//   dispatches fewer a MoE layer, 80 a q36 check step (Splash's moe.metal groups a layer's routes once for both
//   passes). The same tiles and the same grouped f16 bytes the gather would copy, so the same output bits. 0 groups
//   and gathers again for the down pass, as before.
// LARCH_METAL_NORM_STAGED (default 1): rmsnorm and rmsnorm_f32 of up to RMS_STAGED_ROWS rows of a multiple of 4 up to
//   RMS_STAGED_MAX columns (16-byte aligned) run vv_rmsnorm_staged*, Splash's norm_rms_staged: the row read from
//   device memory once into threadgroup memory, not twice, with vv_rmsnorm's sums in its order, so its bits. q36's
//   4-chat 12-row check step spent 0.405 ms in 81 rmsnorms against Splash's 0.212 (S180 profile, M5, 10 Dec). 0
//   keeps vv_rmsnorm.
// LARCH_METAL_MOE_TAIL_REDUCE (default 1): fused_moe_down onto an f32 residual whose routed down takes the staged
//   planes passes (3 rows or more) leaves the down pass's f32 sums to its tail, vv_moe_down_tail_reduce, which adds
//   them by weight as vv_moe_reduce does, rounds to f16 as t holds them, and adds as vv_moe_down_tail does: one
//   dispatch fewer a MoE layer (40 a q36 check step) and no t. 0 keeps vv_moe_reduce into t, then the tail.
// LARCH_METAL_SHARED_JOIN (default 1): fused_moe_in's shared gate and up at 3 to 16 rows (a check step), planes
//   weights mmvq runs on the matrix tile, run in one vv_pl_mxs dispatch (mmvq_mx_join, under LARCH_METAL_MX_JOIN),
//   each segment as its own mmvq runs it, so the same bytes: one dispatch fewer a MoE layer (40 a q36 check step).
//   0 runs each as its mmvq.
// LARCH_METAL_MOE_SHARED (default 1): the shared expert inside the staged expert passes (Splash's moe.metal), at 3 rows
//   or more in one call's routes on planes weights of the expert's shape: fused_moe_gate_up_shared (larch.h ABI 16)
//   runs its gate and up as more tiles of the routed gate/up pass, on the block's input in place, and fused_moe_down
//   (under LARCH_METAL_MOE_TAIL_REDUCE) its down as more tiles of the routed down pass, the tail reading their f32
//   sums rounded to f16. 2 dispatches fewer a MoE layer than LARCH_METAL_SHARED_JOIN's (silu_mul and the down's mmvq,
//   80 a q36 check step) and its 2 projections on the expert tiles. Not mmvq's bytes (the staged tile's sums, fast
//   checks, as larch.h allows). 0: fused_moe_gate_up_shared answers UNSUPPORTED and fused_moe_down runs mmvq.
// LARCH_METAL_MOE_IN_PLACE (default 0): a staged gate/up pass of at most 16 rows and at most its tile's rows (a check
//   step's 9 to 16 on 16-row tiles, 3 to 8 on 8-row tiles) reads its rows of x in place, as Splash's narrow steps do
//   (moe_gguf.metal, MOE_NARROW_ROWS): no vv_pl_moe_gather (40 dispatches fewer a q36 check step), each routed staged
//   tile's matmul running all of the step's rows (8 or 16) and keeping its routes' (pl_moe_args::in_place). A row's
//   sums are the same bits on the 8- and 16-row matmuls (pl_live_rows) and x's rows are the bytes the gather copies, so
//   the same output bits. 1 for A/B timing until measured.
// LARCH_METAL_MOE_EXACT_GRID (default 0): the staged planes passes launch their live tiles alone, as Splash's MoE
//   passes do (MoeTileCount: indirect dispatches of its grouping's grids). vv_pl_moe_group writes each pass's grid
//   over the tiles it cut (pl_moe_grids) and the gather, gate/up and down passes dispatch from them, so no threadgroup
//   starts on a tile past the last: a 12-row check step's passes launch pl_max_tiles' 96 tiles a layer for about 50
//   to 80 live ones, and more of them empty where the rows share experts. The shared expert's tiles then come first
//   (pl_moe_args::sh_first). The same tiles and sums, so the same output bits. 1 for A/B timing until measured.
// LARCH_METAL_MOE_GROUP_PAIRS (default 8192; 4096 to 65536, a multiple of 4096 = PL_GROUP_MAX_PAIRS): the most
//   routes one staged planes expert call groups, so a prompt chunk of rows x slots routes runs in calls of this / slots
//   rows, each reading every expert it routes to once per tile. 8192 takes a q36 serve chunk beside decoding chats (512
//   rows plus check rows, 4,152 routes) and a 1,024-row chunk in one call, and a lone 2,048-row chunk in 2 calls of
//   1,024; 4096 (PL_GROUP_MAX_PAIRS, the earlier default) cut those into 2, 2 and 4; 16384 takes 2,048 rows in one, as
//   Splash's and MLX's prompt passes do. vv_pl_moe_group scans its routes in blocks of 4096. Scratch grows with it (q36
//   at 1,024 rows in one call: ~34 MB gathered rows, ~67 MB f32 down sums, inside the ~139 MB fit.rs's
//   grouped_scratch charges at 2,048 rows; ~200 MB at 16384, which fit does not charge). A row's sums are its own at
//   any tile, so only the tile size pl_tile picks for the larger call can move bits. Measured (M5, q36, 12 Dec, Mac job
//   GE1, 1,024-row chunks): pp1024 0.753 / 0.748 s per 1,024 tokens at 4096 against 0.711 / 0.708 at 8192 and 0.708 /
//   0.697 at 16384 (two halves); parity unchanged to the last digit.
// LARCH_METAL_MOE_GROUP_SCATTER (default 1): the staged calls' vv_pl_moe_group places its routes as Splash's
//   moe_group_routes_phase does (pl_group_args::scatter: each thread its own routes, by atomic cursors) instead of
//   every thread scanning every route for its experts' (0, pairs / 8 threadgroup reads a thread): q36 pp1024 (DK3, M5,
//   11 Dec) spent 9.07 ms in 80 groupings, 113 us each, against Splash's 0.62 ms in 40; GE1 (12 Dec) 19.9 -> 2.3 ms
//   of grouping a warm-up and prompt, pp1024 a further 2-5 ms per 1,024 tokens. Routes within an expert then come in
//   no fixed order; each row's sums are its own in any tile, so the outputs keep their bits (parity unchanged).
struct feed {
  bool concurrent = true, commit = true, profile = false, simd_kernels = true, moe_prefetch = true, gdn_wide = true,
       moe_narrow = true, gdn_chunk = true, gdn_few = true, attn_nax = true, attn_nax_hm = false, moe_nax = true,
       verify_one_row = false, row_share = false, expert_planes = true, profile_log = false, span_attn = true,
       dense_splash = true, fused_proj_add = true, fused_gdn = true, fused_moe_in = true, fused_gdn_in = true,
       quant_gemm = true, prefill_tile = false, gdn_scan = true, lazy_reads = true, gdn_conv_rows = false,
       gdn_conv_blocks = true, gdn_scan_v2 = true,
       dense_planes = true, sp_top16 = true, span_wide = true, mx_pad = true, gemv_mx = true, mx_join = true,
       moe_keep = true, norm_staged = true, moe_tail_reduce = true, shared_join = true, moe_shared = true,
       pf_whole = true, span_q8 = true, moe_in_place = false, moe_exact_grid = false, moe_group_scatter = true,
       pf_epilogue = false, pf_tail = true,
       attn_nax_q8 = true;
  uint32_t moe_staged_rows = 0, span_splits = 0, pl_tile_rows = 0, span_split_blocks = ATTN_SPAN_SPLIT_BLOCKS;
  uint32_t moe_group_pairs = 2 * PL_GROUP_MAX_PAIRS;  // LARCH_METAL_MOE_GROUP_PAIRS
};
static constexpr uint32_t first_commit = 32, commit_every = 128;
struct mtl_device : larch_device {
  id<MTLDevice> dev;
  larch_device_props props;
  kernels k;
  bool tensor_gemm;  // gemm uses vv_gemm_tensor (forced, or faster when timed at open)
  feed fed;          // read at open
  // Every buffer's allocation, on every stream's queue (see resident()); nil when it cannot be made.
  id<MTLResidencySet> resident = nil;
  uint32_t pl_wide_routes = 0;  // pl_wide_routes(dev), read at open
  // moe_store_route's pipeline, compiled at its first call (store_route_pipeline); nil with the reason when refused.
  mutable std::once_flag store_route_once{};
  mutable id<MTLComputePipelineState> store_route = nil;
  mutable std::string store_route_why{};
};
struct mtl_buffer : larch_buffer {
  id<MTLBuffer> buf;
  uint64_t bytes;         // what the caller asked for; buf.length may be rounded up to whole pages
  bool readonly = false;  // wrap_host's: the GGUF mapping is read-only, and a GPU write to it is lost
  id<MTLResidencySet> resident = nil;  // the device's set holding buf (see resident()); nil when none
};
struct mtl_stream : larch_stream {
  id<MTLCommandQueue> queue;
  id<MTLCommandBuffer> cb;                         // open, not committed; nil when nothing is encoded
  id<MTLCommandBuffer> last;                       // the last one committed; nil before the first
  NSMutableArray<id<MTLCommandBuffer>>* pending;  // committed since the last sync
  id<MTLBuffer> staging;                           // every copy's, made on the first; nil before
  uint64_t staged;                                 // blits not yet synced use [0, staged) of it
  const mtl_device* dev;
  id<MTLBuffer> scratch;  // sample_prep's penalised logits, grown on demand; nil before
  id<MTLBuffer> attn_scratch;  // split-K attention's f32 partials, grown on demand; nil before
  id<MTLBuffer> kv16_scratch;  // one layer of q8_0 pages decoded to f16 for NAX prefill, grown on demand; nil before
  id<MTLBuffer> sp_parts;      // sample_prep's partials (vv_sp_part), grown on demand; nil before
  id<MTLBuffer> moe_scratch;   // grouped mmvq_id's pair lists and weighted partials, grown on demand; nil before
  id<MTLBuffer> moe_ids;       // mmvq_id_mixed's remapped ids (vv_moe_remap), grown on demand; nil before
  // LARCH_METAL_MOE_KEEP: where staged gate/up passes keep their tiles, grouped routes and grouped activation
  // (moe_staged's layout of its scratch), from kept.used on; a pass that does not fit takes a new, larger buffer
  // (the chunks kept in the old one hold it). nil before.
  id<MTLBuffer> moe_keep;
  // One staged gate/up call's kept chunk: the activation it wrote (act_buf from act_off, f16 [rows, slots, n], rows rs
  // apart) from ids (ids_buf from ids_off, ids_rs apart) over `experts`, on `tile` (pl_tile's index, planes or not);
  // its tiles at `base` of buf, routes after them, the grouped activation at act_at.
  struct kept_route {
    bool planes = false;
    const void *act_buf = nullptr, *ids_buf = nullptr;
    uint64_t act_off = 0, act_end = 0, act_rs = 0, ids_off = 0, ids_end = 0, ids_rs = 0;
    int64_t rows = 0, slots = 0, n = 0, experts = 0;
    int tile = 0;
    id<MTLBuffer> buf;
    uint64_t base = 0, act_at = 0;
    // LARCH_METAL_MOE_EXACT_GRID: whether the plan holds pl_moe_grids, and its down grid's columns and shared tiles.
    bool grids = false;
    uint32_t down_columns = 0, sh_tiles = 0;
  };
  // The chunks of the last fused_moe_gate_up (one a staged call: a prompt chunk past LARCH_METAL_MOE_GROUP_PAIRS
  // routes takes several, contiguous), each for the down pass over it. encode and blit drop them all when anything
  // writes those activations or ids, a sync when the host may; any other staged call drops them too.
  struct kept_routes {
    std::vector<kept_route> chunks;
    uint64_t used = 0;  // bytes of moe_keep the chunks take
  } kept;
  id<MTLBuffer> qsa_scratch;   // qsa_attn's scores, picked blocks and split partials, grown on demand; nil before
  mtl_buffer fuse{};  // fused_moe_down's two f16 [rows, d] outputs, grown on demand; buf nil before
  id<MTLBuffer> st_parts, st_counters;  // mmvq_verify's K-split parts and per-tile counters (zero between calls); nil before
  id<MTLComputeCommandEncoder> enc;  // open on cb for every dispatch until a blit or commit; nil when none
  // A dequant this stream deferred (see dequant()): w's and out's buffers, offsets and row strides, w's shape and
  // format.
  struct lazy_dequant {
    id<MTLBuffer> w, out;
    bool w_readonly;
    uint64_t w_off, w_rs, out_off, out_rs;
    int64_t rows, cols;
    larch_dtype dtype;
    uint64_t out_end() const { return out_off + uint64_t(rows - 1) * out_rs + uint64_t(cols) * sizeof(uint16_t); }
  };
  std::vector<lazy_dequant> lazy;  // pending, outputs disjoint; none reads another's output or writes its w
  // A byte range a dispatch binds, [lo, hi) of buf; write unless the op marked it read-only (see arg).
  struct range {
    const void* buf;
    uint64_t lo, hi;
    bool write;
  };
  std::vector<range> since_barrier;  // concurrent encoder: what the dispatches since its last barrier bind
  uint32_t in_cb = 0;                // dispatches in cb, for the early commit
  bool committed_early = false;      // since the last sync: later command buffers take the longer run
  bool profiled = true;              // LARCH_METAL_PROFILE times its dispatches; pick_gemm's stream stays out
  // Drafter mode: the last dense GEMV was mmvq_verify (set there, cleared by mmvq and dequant), as in every step of a
  // guessing engine (larch.h's mmvq_verify) and none of a plain one; mmvq_id then runs per pair at any row count
  // (but LARCH_METAL_MOE_STAGED_ROWS').
  bool check = false;
  id<MTLBuffer> pf_tail = nil;  // LARCH_METAL_PF_TAIL's tail [PF_SG_ROWS, n] f16, grown on demand
  // The first command-buffer error a sync saw, which every later sync returns again, as CUDA's lost context does: the
  // work of a failed buffer is gone for good, and the caller that hears of it need not be the one that ends the
  // engine (D2). Empty on a healthy stream.
  std::string lost;
};
// An event sits between two command buffers: `prev`, the last one committed before it (nil if none),
// and `next`, the one later work encodes into. The time from a to b runs from the GPU starting a's next
// to it finishing b's prev, idle gaps between command buffers included, so the GPU waiting for the host
// counts, as in a CUDA event pair. a's next starts only once committed, so the time leaves out the host
// encoding it up to its early commit (feed), or all of it with LARCH_METAL_COMMIT=0.
struct mtl_event : larch_event {
  id<MTLCommandBuffer> prev, next;
};

// b as this backend's buffer, or nullptr for a null or foreign handle: a CPU reference buffer can reach
// a Metal stream, since section 15's tests keep both alive in one process.
static const mtl_buffer* as_mtl(const larch_buffer* b) {
  return b && b->ops == vv_metal_ops() ? static_cast<const mtl_buffer*>(b) : nullptr;
}

// feed's switches from the environment; INVALID_ARG names the first set to neither 0 nor 1.
static larch_status read_feed(feed* f) {
  for (const auto& [name, on] : {std::pair{"LARCH_METAL_CONCURRENT", &f->concurrent},
                                 std::pair{"LARCH_METAL_COMMIT", &f->commit},
                                 std::pair{"LARCH_METAL_PROFILE", &f->profile},
                                 std::pair{"LARCH_METAL_PROFILE_LOG", &f->profile_log},
                                 std::pair{"LARCH_METAL_SIMD_KERNELS", &f->simd_kernels},
                                 std::pair{"LARCH_METAL_MOE_PREFETCH", &f->moe_prefetch},
                                 std::pair{"LARCH_METAL_GDN_WIDE", &f->gdn_wide},
                                 std::pair{"LARCH_METAL_MOE_NARROW", &f->moe_narrow},
                                 std::pair{"LARCH_METAL_GDN_CHUNK", &f->gdn_chunk},
                                 std::pair{"LARCH_METAL_GDN_FEW", &f->gdn_few},
                                 std::pair{"LARCH_METAL_ATTN_NAX", &f->attn_nax},
                                 std::pair{"LARCH_METAL_ATTN_NAX_HM", &f->attn_nax_hm},
                                 std::pair{"LARCH_METAL_MOE_NAX", &f->moe_nax},
                                 std::pair{"LARCH_METAL_VERIFY_ONE_ROW", &f->verify_one_row},
                                 std::pair{"LARCH_METAL_ROW_SHARE", &f->row_share},
                                 std::pair{"LARCH_METAL_EXPERT_PLANES", &f->expert_planes},
                                 std::pair{"LARCH_METAL_SPAN_ATTN", &f->span_attn},
                                 std::pair{"LARCH_METAL_DENSE_SPLASH", &f->dense_splash},
                                 std::pair{"LARCH_METAL_FUSED_PROJ_ADD", &f->fused_proj_add},
                                 std::pair{"LARCH_METAL_FUSED_GDN", &f->fused_gdn},
                                 std::pair{"LARCH_METAL_FUSED_MOE_IN", &f->fused_moe_in},
                                 std::pair{"LARCH_METAL_FUSED_GDN_IN", &f->fused_gdn_in},
                                 std::pair{"LARCH_METAL_QUANT_GEMM", &f->quant_gemm},
                                 std::pair{"LARCH_METAL_PREFILL_TILE", &f->prefill_tile},
                                 std::pair{"LARCH_METAL_GDN_SCAN", &f->gdn_scan},
                                 std::pair{"LARCH_METAL_LAZY_READS", &f->lazy_reads},
                                 std::pair{"LARCH_METAL_GDN_CONV_ROWS", &f->gdn_conv_rows},
                                 std::pair{"LARCH_METAL_GDN_CONV_BLOCKS", &f->gdn_conv_blocks},
                                 std::pair{"LARCH_METAL_GDN_SCAN_V2", &f->gdn_scan_v2},
                                 std::pair{"LARCH_METAL_DENSE_PLANES", &f->dense_planes},
                                 std::pair{"LARCH_METAL_SP_TOP16", &f->sp_top16},
                                 std::pair{"LARCH_METAL_SPAN_WIDE", &f->span_wide},
                                 std::pair{"LARCH_METAL_MX_PAD", &f->mx_pad},
                                 std::pair{"LARCH_METAL_GEMV_MX", &f->gemv_mx},
                                 std::pair{"LARCH_METAL_MX_JOIN", &f->mx_join},
                                 std::pair{"LARCH_METAL_MOE_KEEP", &f->moe_keep},
                                 std::pair{"LARCH_METAL_NORM_STAGED", &f->norm_staged},
                                 std::pair{"LARCH_METAL_MOE_TAIL_REDUCE", &f->moe_tail_reduce},
                                 std::pair{"LARCH_METAL_SHARED_JOIN", &f->shared_join},
                                 std::pair{"LARCH_METAL_MOE_SHARED", &f->moe_shared},
                                 std::pair{"LARCH_METAL_PF_WHOLE", &f->pf_whole},
                                 std::pair{"LARCH_METAL_SPAN_Q8", &f->span_q8},
                                 std::pair{"LARCH_METAL_MOE_IN_PLACE", &f->moe_in_place},
                                 std::pair{"LARCH_METAL_MOE_EXACT_GRID", &f->moe_exact_grid},
                                 std::pair{"LARCH_METAL_MOE_GROUP_SCATTER", &f->moe_group_scatter},
                                 std::pair{"LARCH_METAL_PF_EPILOGUE", &f->pf_epilogue},
                                 std::pair{"LARCH_METAL_PF_TAIL", &f->pf_tail},
                                 std::pair{"LARCH_METAL_ATTN_NAX_Q8", &f->attn_nax_q8}}) {
    const char* c = std::getenv(name);
    if (c && std::strcmp(c, "0") && std::strcmp(c, "1"))
      return vv_fail(LARCH_ERR_INVALID_ARG, std::string(name) + " must be 0 or 1");
    if (c) *on = *c == '1';
  }
  if (const char* c = std::getenv("LARCH_METAL_MOE_STAGED_ROWS")) {
    char* end = nullptr;
    const long rows = std::strtol(c, &end, 10);
    if (end == c || *end || rows < 0 || rows > 16)
      return vv_fail(LARCH_ERR_INVALID_ARG, "LARCH_METAL_MOE_STAGED_ROWS must be 0 to 16");
    f->moe_staged_rows = uint32_t(rows);
  }
  if (const char* c = std::getenv("LARCH_METAL_PL_TILE_ROWS")) {
    char* end = nullptr;
    const long rows = std::strtol(c, &end, 10);
    if (end == c || *end || (rows != 0 && rows != 8 && rows != 16 && rows != 32 && rows != 64))
      return vv_fail(LARCH_ERR_INVALID_ARG, "LARCH_METAL_PL_TILE_ROWS must be 0, 8, 16, 32 or 64");
    f->pl_tile_rows = uint32_t(rows);
  }
  if (const char* c = std::getenv("LARCH_METAL_MOE_GROUP_PAIRS")) {
    char* end = nullptr;
    const long pairs = std::strtol(c, &end, 10);
    if (end == c || *end || pairs < long(PL_GROUP_MAX_PAIRS) || pairs > 65536 || pairs % long(PL_GROUP_MAX_PAIRS))
      return vv_fail(LARCH_ERR_INVALID_ARG,
                     "LARCH_METAL_MOE_GROUP_PAIRS must be a multiple of 4096 from 4096 to 65536");
    f->moe_group_pairs = uint32_t(pairs);
  }
  if (const char* c = std::getenv("LARCH_METAL_SPAN_SPLITS")) {
    char* end = nullptr;
    const long splits = std::strtol(c, &end, 10);
    if (end == c || *end || splits < 0 || splits > ATTN_MAX_SPLITS)
      return vv_fail(LARCH_ERR_INVALID_ARG, "LARCH_METAL_SPAN_SPLITS must be 0 to " + std::to_string(ATTN_MAX_SPLITS));
    f->span_splits = uint32_t(splits);
  }
  if (const char* c = std::getenv("LARCH_METAL_SPAN_SPLIT_BLOCKS")) {
    char* end = nullptr;
    const long blocks = std::strtol(c, &end, 10);
    if (end == c || *end || blocks < 0 || blocks > 4096)
      return vv_fail(LARCH_ERR_INVALID_ARG, "LARCH_METAL_SPAN_SPLIT_BLOCKS must be 0 to 4096");
    f->span_split_blocks = uint32_t(blocks);
  }
  return LARCH_OK;
}

// LARCH_METAL_PROFILE's table: per kernel name, calls and GPU seconds. Pipelines map to names at open.
struct profile_row {
  uint64_t calls = 0;
  double seconds = 0;
};
static std::mutex profile_lock;
static std::unordered_map<const void*, std::string>& pipeline_names() {
  static auto* m = new std::unordered_map<const void*, std::string>;
  return *m;
}
static std::unordered_map<std::string, profile_row>& profile_rows() {
  static auto* m = new std::unordered_map<std::string, profile_row>;
  return *m;
}
// Under LARCH_METAL_PROFILE, per grouped mmvq_id shape ("q3_k 768x2048, 2048 rows"): calls, and its experts
// by pairs (0, 1-31, 32-63, 64-127, 128-255, 256+) summed over the calls, with the 64-pair tile's fill (pairs
// over the rows its tiles multiply): the per-expert row counts a tile choice has to fit.
struct moe_hist_row {
  uint64_t calls = 0, pairs = 0, tile_rows = 0, bins[6] = {};
};
static std::map<std::string, moe_hist_row>& moe_hist_rows() {
  static auto* m = new std::map<std::string, moe_hist_row>;
  return *m;
}
static void print_moe_hist() {
  if (moe_hist_rows().empty()) return;
  std::fprintf(stderr, "larch metal moe pairs an expert (summed over calls)\n%-34s %6s %7s %7s %7s %7s %7s %7s %6s\n",
               "shape", "calls", "0", "1-31", "32-63", "64-127", "128-255", "256+", "fill64");
  for (const auto& [name, r] : moe_hist_rows())
    std::fprintf(stderr, "%-34s %6llu %7llu %7llu %7llu %7llu %7llu %7llu %5.1f%%\n", name.c_str(),
                 (unsigned long long)r.calls, (unsigned long long)r.bins[0], (unsigned long long)r.bins[1],
                 (unsigned long long)r.bins[2], (unsigned long long)r.bins[3], (unsigned long long)r.bins[4],
                 (unsigned long long)r.bins[5], r.tile_rows ? 100.0 * double(r.pairs) / double(r.tile_rows) : 0.0);
}
struct pair_hist_row {
  uint64_t calls = 0, pairs = 0, distinct = 0;
};
static std::map<std::string, pair_hist_row>& pair_hist_rows() {
  static auto* m = new std::map<std::string, pair_hist_row>;
  return *m;
}
static void print_pair_hist() {
  if (pair_hist_rows().empty()) return;
  std::fprintf(stderr, "larch metal per-pair mmvq_id: distinct experts (summed over calls)\n%-34s %8s %10s %10s %7s\n",
               "shape", "calls", "pairs", "distinct", "ratio");
  for (const auto& [name, r] : pair_hist_rows())
    std::fprintf(stderr, "%-34s %8llu %10llu %10llu %6.3f\n", name.c_str(), (unsigned long long)r.calls,
                 (unsigned long long)r.pairs, (unsigned long long)r.distinct,
                 r.pairs ? double(r.distinct) / double(r.pairs) : 0.0);
}

// LARCH_METAL_PROFILE's staged planes gate/up calls of 3 rows or more, per "fmt n x k, rows" bucket: the steps, the
// calls they ran in (LARCH_METAL_MOE_GROUP_PAIRS), routes, distinct experts summed over the steps, and the tiles they
// cut, now and if each step were one call. Each tile reads its expert's gate and up weights once (the down pass over
// the kept activation runs the same tiles), so tiles are the expert weight reads a step: the reread factor the cap
// costs a prompt chunk, counted on the real routes.
struct tile_hist_row {
  uint64_t steps = 0, calls = 0, pairs = 0, distinct = 0, tiles = 0, tiles_one = 0;
};
static std::map<std::string, tile_hist_row>& tile_hist_rows() {
  static auto* m = new std::map<std::string, tile_hist_row>;
  return *m;
}
static void print_tile_hist() {
  if (tile_hist_rows().empty()) return;
  std::fprintf(stderr,
               "larch metal staged expert tiles (weight reads; summed over steps)\n%-30s %7s %7s %10s %9s %9s %9s "
               "%7s\n",
               "shape", "steps", "calls", "routes", "distinct", "tiles", "one-call", "saved");
  for (const auto& [name, r] : tile_hist_rows())
    std::fprintf(stderr, "%-30s %7llu %7llu %10llu %9llu %9llu %9llu %6.1f%%\n", name.c_str(),
                 (unsigned long long)r.steps, (unsigned long long)r.calls, (unsigned long long)r.pairs,
                 (unsigned long long)r.distinct, (unsigned long long)r.tiles, (unsigned long long)r.tiles_one,
                 r.tiles ? 100.0 * (1.0 - double(r.tiles_one) / double(r.tiles)) : 0.0);
}

static void print_profile() {
  std::lock_guard<std::mutex> g(profile_lock);
  print_moe_hist();
  print_pair_hist();
  print_tile_hist();
  std::vector<std::pair<std::string, profile_row>> rows(profile_rows().begin(), profile_rows().end());
  std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.seconds > b.second.seconds; });
  double total = 0;
  uint64_t calls = 0;
  for (const auto& r : rows) total += r.second.seconds, calls += r.second.calls;
  std::fprintf(stderr, "larch metal profile: %llu dispatches, %.3f ms of kernel time\n%-36s %10s %12s %10s %7s\n",
               (unsigned long long)calls, total * 1e3, "kernel", "calls", "total ms", "us/call", "share");
  for (const auto& [name, r] : rows)
    std::fprintf(stderr, "%-36s %10llu %12.3f %10.2f %6.1f%%\n", name.c_str(), (unsigned long long)r.calls,
                 r.seconds * 1e3, r.seconds * 1e6 / double(std::max<uint64_t>(1, r.calls)),
                 total > 0 ? 100 * r.seconds / total : 0.0);
}

static uint32_t os_version() {  // 27.0 -> 27000, CUDA's encoding
  NSOperatingSystemVersion v = NSProcessInfo.processInfo.operatingSystemVersion;
  return uint32_t(v.majorVersion * 1000 + v.minorVersion * 10);
}

static larch_status backend_info(larch_backend* out, uint32_t* runtime_version, uint32_t* driver_version) {
  *out = LARCH_BACKEND_METAL;
  *runtime_version = *driver_version = os_version();  // the Metal runtime and driver ship with macOS
  return LARCH_OK;
}

// The devices at the 6.4 floor (Metal 4, unified memory); ordinals index this list.
static NSArray<id<MTLDevice>>* devices() {
  NSPredicate* floor = [NSPredicate predicateWithBlock:^BOOL(id<MTLDevice> d, NSDictionary*) {
    return [d supportsFamily:MTLGPUFamilyMetal4] && d.hasUnifiedMemory;
  }];
  return [MTLCopyAllDevices() filteredArrayUsingPredicate:floor];
}

static larch_status device_count(int32_t* out) {
  @autoreleasepool {
    *out = int32_t(devices().count);
  }
  return LARCH_OK;
}

// IORegistry's gpu-core-count, or 0 (unknown, like peak_gbps's 0) when the chip does not report it;
// launch shapes then derive their default from the other props (section 5).
static uint32_t gpu_cores(id<MTLDevice> dev) {
  io_registry_entry_t e = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(dev.registryID));
  id n = CFBridgingRelease(IORegistryEntrySearchCFProperty(e, kIOServicePlane, CFSTR("gpu-core-count"),
                                                           kCFAllocatorDefault,
                                                           kIORegistryIterateRecursively | kIORegistryIterateParents));
  IOObjectRelease(e);
  return [n isKindOfClass:NSNumber.class] ? [n unsignedIntValue] : 0;
}

// Splash's MoeCalibration::wideTileRoutes (KernelCalibration.hpp), which pl_tile reads: the routes an expert from
// which a prompt call's staged expert passes take 64-row tiles. On an M5 Pro (Apple GPU family 10 but not 11, 16 to
// 31 cores) 64 from 20 cores and 128 below; 0 (never) on every other GPU, the 10-core M5 included.
static uint32_t pl_wide_routes(id<MTLDevice> dev) {
  if (![dev supportsFamily:MTLGPUFamilyApple10] || [dev supportsFamily:MTLGPUFamily(MTLGPUFamilyApple10 + 1)])
    return 0;
  const uint32_t cores = gpu_cores(dev);
  return cores < 16 || cores >= 32 ? 0 : cores < 20 ? 128 : 64;
}

// The suffix of a per-dtype kernel's name in ops.metal.
static const char* const dtype_name[] = {"f32",  "f16",  "bf16", "i32",      "q4_k", "q5_k", "q6_k",
                                         "q8_0", "q4_0", "q5_0", "fp8_e4m3", "q3_k", "q2_k", "nvfp4"};
static_assert(std::size(dtype_name) == DTYPES, "one name per larch_dtype");

// Apple's figures (6.4); the Rust side reports them as Estimated. Unknown chips get 0 (Missing).
static float peak_gbps(NSString* name, uint32_t cores) {
  const auto is = [&](NSString* chip) { return [name isEqualToString:chip]; };
  if (is(@"Apple M1")) return 68;
  if (is(@"Apple M2") || is(@"Apple M3")) return 100;
  if (is(@"Apple M4")) return 120;
  if (is(@"Apple M5")) return 153;
  if (is(@"Apple M3 Pro")) return 150;
  if (is(@"Apple M1 Pro") || is(@"Apple M2 Pro")) return 200;
  if (is(@"Apple M4 Pro")) return 273;
  if (is(@"Apple M5 Pro")) return 307;
  if (is(@"Apple M1 Max") || is(@"Apple M2 Max")) return 400;
  // An M3, M4 or M5 Max with fewer GPU cores has fewer memory channels; 0 cores is unknown.
  if (is(@"Apple M3 Max")) return cores >= 40 ? 400 : cores ? 300 : 0;
  if (is(@"Apple M4 Max")) return cores >= 40 ? 546 : cores ? 410 : 0;
  if (is(@"Apple M5 Max")) return cores >= 40 ? 614 : cores ? 460 : 0;
  if (is(@"Apple M1 Ultra") || is(@"Apple M2 Ultra")) return 800;
  if (is(@"Apple M3 Ultra")) return 819;
  return 0;
}

// Architecture 6.4: time one f16 GEMM of a prefill shape (a 512-token chunk through a 2048-wide layer) on
// each path, through the public op so it times exactly what prefill runs, and keep the faster.
static larch_status pick_gemm(mtl_device* d) {
  constexpr int64_t rows[3] = {512, 2048, 512}, cols[3] = {2048, 2048, 2048};  // a, b_t, c
  const std::vector<uint8_t> zeros(size_t(rows[1] * cols[1] * 2));
  larch_stream* s = nullptr;
  larch_buffer* buf[3] = {};
  larch_event* ev[4] = {};
  larch_tensor t[3] = {};
  uint64_t ns[2] = {};
  larch_status st = larch_stream_create(d, &s);
  if (!st) static_cast<mtl_stream*>(s)->profiled = false;
  for (int i = 0; i < 3 && !st; ++i) {
    const uint64_t bytes = uint64_t(rows[i] * cols[i]) * 2;
    st = larch_buffer_alloc(d, bytes, &buf[i]);
    if (!st) st = larch_upload(s, buf[i], 0, zeros.data(), bytes);
    t[i] = {buf[i], 0, LARCH_F16, 2, {rows[i], cols[i]}, {cols[i], 1}};
  }
  for (int path = 0; path < 2 && !st; ++path) {  // simdgroup, then tensor; one warm-up each
    d->tensor_gemm = path == 1;
    st = larch_gemm(s, &t[0], &t[1], nullptr, &t[2], 1, 0);
    if (!st) st = larch_event_record(s, &ev[2 * path]);
    if (!st) st = larch_gemm(s, &t[0], &t[1], nullptr, &t[2], 1, 0);
    if (!st) st = larch_event_record(s, &ev[2 * path + 1]);
  }
  if (!st) st = larch_stream_sync(s);
  for (int path = 0; path < 2 && !st; ++path) st = larch_event_elapsed_ns(ev[2 * path], ev[2 * path + 1], &ns[path]);
  d->tensor_gemm = !st && ns[1] < ns[0];
  for (larch_event* e : ev)
    if (e) larch_event_destroy(e);
  for (larch_buffer* b : buf)
    if (b) larch_buffer_free(b);
  if (s) larch_stream_destroy(s);
  return st;
}

static larch_status device_open(int32_t ordinal, larch_device** out) {
  @autoreleasepool {
    NSArray<id<MTLDevice>>* all = devices();
    if (ordinal < 0 || ordinal >= int32_t(all.count))
      return vv_fail(LARCH_ERR_INVALID_ARG,
                     "no Metal device " + std::to_string(ordinal) + " with Metal 4 and unified memory");
    id<MTLDevice> dev = all[NSUInteger(ordinal)];
    // LARCH_METAL_TENSOR=0|1 forces a GEMM path, and 0 also turns off flash prefill, the other tensor-API
    // kernel; unset, a family-10 device times both GEMM paths below (6.4).
    const char* const tensor_env = std::getenv("LARCH_METAL_TENSOR");
    if (tensor_env && std::strcmp(tensor_env, "0") && std::strcmp(tensor_env, "1"))
      return vv_fail(LARCH_ERR_INVALID_ARG, "LARCH_METAL_TENSOR must be 0 or 1");
    feed fed;
    if (larch_status st = read_feed(&fed)) return st;
    const bool tensor_capable = [dev supportsFamily:MTLGPUFamilyApple10];
    const bool tensor_forced = tensor_env && *tensor_env == '1', tensor_timed = !tensor_env && tensor_capable;
    const bool tensor_off = tensor_env && *tensor_env == '0';
    if (tensor_forced && !tensor_capable)
      return vv_fail(LARCH_ERR_UNSUPPORTED, "Metal tensor GEMM needs Apple GPU family 10 or later");

    // The metallib is static data, so Metal reads it in place (empty destructor).
    dispatch_data_t data = dispatch_data_create(larch_metallib, larch_metallib_len, nullptr, ^{});
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
    if (!lib) return vv_fail(LARCH_ERR_DRIVER, std::string("larch.metallib: ") + err.localizedDescription.UTF8String);

    // Each kernel's pipeline, against the threadgroup size its launch below fixes. A missing kernel is a
    // build bug (a renamed or silently dropped instantiation). The first failure sticks.
    larch_status st = LARCH_OK;
    if (fed.profile) {
      static std::once_flag printer;
      std::call_once(printer, [] { std::atexit(print_profile); });
    }
    const auto named = [&fed](id<MTLComputePipelineState> ps, const std::string& name) {
      if (ps && fed.profile) {
        std::lock_guard<std::mutex> g(profile_lock);
        pipeline_names()[(__bridge const void*)ps] = name;
      }
      return ps;
    };
    // fc: the kernel's function constants, for MLX's attention; nil for ours, which have none.
    id<MTLLibrary> from = lib;  // the library pipe and opt take kernels from
    const auto fn = [&](const std::string& name, MTLFunctionConstantValues* fc) -> id<MTLFunction> {
      return fc ? [from newFunctionWithName:@(name.c_str()) constantValues:fc error:nil]
                : [from newFunctionWithName:@(name.c_str())];
    };
    const auto pipe = [&](const std::string& name, NSUInteger threads,
                          MTLFunctionConstantValues* fc = nil) -> id<MTLComputePipelineState> {
      if (st) return nil;
      id<MTLFunction> f = fn(name, fc);
      id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
      if (!f)
        st = vv_fail(LARCH_ERR_DRIVER, "larch.metallib has no kernel " + name);
      else if (!ps)
        st = vv_fail(LARCH_ERR_DRIVER, name + ": " + err.localizedDescription.UTF8String);
      else if (ps.maxTotalThreadsPerThreadgroup < threads)
        st = vv_fail(LARCH_ERR_UNSUPPORTED, "Metal: " + name + " allows " +
                                                 std::to_string(ps.maxTotalThreadsPerThreadgroup) +
                                                 " threads per group, its launch uses " + std::to_string(threads));
      return named(ps, name);
    };
    // An optional kernel: nil when the device cannot build it or launch `threads` threads of it in 32-lane
    // simdgroups, and its caller keeps a slower path. A missing one is still a build bug.
    const auto opt = [&](const std::string& name, NSUInteger threads,
                         MTLFunctionConstantValues* fc = nil) -> id<MTLComputePipelineState> {
      if (st) return nil;
      id<MTLFunction> f = fn(name, fc);
      if (!f) st = vv_fail(LARCH_ERR_DRIVER, "larch.metallib has no kernel " + name);
      id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:nil] : nil;
      const bool fits = ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads &&
                        dev.maxThreadsPerThreadgroup.width >= threads &&
                        ps.staticThreadgroupMemoryLength <= dev.maxThreadgroupMemoryLength;
      return fits ? named(ps, name) : nil;
    };
    kernels k{};
    for (const larch_dtype t :
         {LARCH_F32, LARCH_F16, LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0, LARCH_Q4_0, LARCH_Q5_0,
          LARCH_NVFP4}) {
      k.embed[t] = pipe(std::string("vv_embed_") + dtype_name[t], 256);  // each
      if (!cpu::is_quant(t)) continue;
      k.dequant[t] = pipe(std::string("vv_dequant_") + dtype_name[t], 256);  // each
      k.mmvq[t] = pipe(std::string("vv_mmvq_") + dtype_name[t], 128);
      k.mmvq_id[t] = pipe(std::string("vv_mmvq_id_") + dtype_name[t], 128);
      k.mmvq_id_grouped[t] = pipe(std::string("vv_mmvq_id_grouped_") + dtype_name[t], 128);
      if (t == LARCH_Q8_0) {
        k.mmvq1[t] = pipe("vv_mmvq1_q8_0", 32 * MMVQ1_Q8_SG);
        k.mmvq1_q8_split = pipe("vv_mmvq1_q8_0_split", 32 * MMVQ1_Q8_SG);
      }
      if (t == LARCH_Q3_K || t == LARCH_Q4_K || t == LARCH_Q5_K || t == LARCH_Q6_K) {
        k.mmvq1[t] = pipe(std::string("vv_mmvq1_") + dtype_name[t], 32 * MMVQ1_SG);
        k.mmvq_id1[t] = pipe(std::string("vv_mmvq_id1_") + dtype_name[t], 32 * MMVQ1_SG);
        if (fed.moe_narrow) k.mmvq_id1n[t] = opt(std::string("vv_mmvq_id1n_") + dtype_name[t], 32 * MMVQ1_SG);
        k.moe_gu[t] = pipe(std::string("vv_moe_gu_") + dtype_name[t], 32 * MMVQ1_SG);
        if (fed.moe_narrow) k.moe_gu_n[t] = opt(std::string("vv_moe_gu_n_") + dtype_name[t], 32 * MMVQ1_SG);
        if (fed.row_share) {
          k.mmvq_id1s[t] = pipe(std::string("vv_mmvq_id1s_") + dtype_name[t], 32 * MMVQ1_SG);
          if (fed.moe_narrow) k.mmvq_id1ns[t] = opt(std::string("vv_mmvq_id1ns_") + dtype_name[t], 32 * MMVQ1_SG);
          k.mmvq1r[t] = pipe(std::string("vv_mmvq1r_") + dtype_name[t], 32 * MMVQ1_SG);
        }
      }
      if (t == LARCH_NVFP4) k.mmvq_id1[t] = pipe("vv_mmvq_id1_nvfp4", 32 * MMVQ1_SG);
      // G1's best step (M5, 14 Nov): 32 inputs for the K-quants, 128 for Q8_0. All three row tiles or none, so a format
      // never changes kernel with the row count.
      if (tensor_capable && !tensor_off && t != LARCH_Q4_0 && t != LARCH_Q5_0 && t != LARCH_NVFP4) {
        auto& st_tiles = k.mmvq_st;
        for (int m = 0; m < 3; ++m)
          st_tiles[m][t] = opt(std::string("vv_mmvq_st") + (t == LARCH_Q8_0 ? "128" : "32") + "_m" +
                                   std::to_string(8 << m) + "_" + dtype_name[t],
                               32);
        if (!st_tiles[0][t] || !st_tiles[1][t] || !st_tiles[2][t]) st_tiles[0][t] = st_tiles[1][t] = st_tiles[2][t] = nil;
        if (fed.prefill_tile) k.gemm_pf[t] = opt(std::string("vv_gemm_pf_") + dtype_name[t], PF_SG * 32);
      }
      const bool k_quant = t == LARCH_Q3_K || t == LARCH_Q4_K || t == LARCH_Q5_K || t == LARCH_Q6_K;
      for (int wide = 0; wide < 2 && (k_quant || t == LARCH_Q8_0); ++wide)  // nil keeps the others
        k.mmvq_mma[wide][t] =
            opt(std::string(wide ? "vv_mmvq_mma16_" : "vv_mmvq_mma8_") + dtype_name[t], 32 * MMVQ_MMA_SG);
      for (int wide = 0; wide < 2; ++wide)
        k.mmvq_ext[wide][t] = pipe(std::string(wide ? "vv_mmvq_ext8_" : "vv_mmvq_ext4_") + dtype_name[t], 128);
      for (int tiles = 0; tiles < 2; ++tiles)  // nil keeps mmvq's one-column kernel
        k.mmvq_mm[tiles][t] = opt(std::string(tiles ? "vv_mmvq_mm16_" : "vv_mmvq_mm8_") + dtype_name[t], 128);
      if (fed.simd_kernels) {  // nil keeps dequant + vv_gemm, and mmvq_id_grouped
        k.gemm_qs[t] = opt(std::string("vv_gemm_qs_") + dtype_name[t], GEMM_QS_SG * 32);
        k.mmvq_id_mm_sg[t] = opt(std::string("vv_mmvq_id_mm_sg_") + dtype_name[t], GEMM_QS_SG * 32);
      }
    }
    k.gemm = pipe("vv_gemm", 128);
    k.gemv = pipe("vv_gemv", 32 * GEMV_SG);
    k.proj = opt("vv_proj", 32 * GEMV_SG);  // nil: fused_moe_in and fused_gdn_in answer UNSUPPORTED
    k.gemv16 = opt("vv_gemv16", 32 * GEMV_SG);
    k.proj16 = opt("vv_proj16", 32 * GEMV_SG);
    if (fed.gemv_mx) {
      k.gemv_mx = opt("vv_gemv_mx", 32 * GEMV_MX_SG);
      k.proj_mx = opt("vv_proj_mx", 32 * GEMV_MX_SG);
      if (!k.gemv_mx || !k.proj_mx) k.gemv_mx = k.proj_mx = nil;  // both or neither: vv_proj gives gemm's bytes
    }
    k.gemm_f32 = pipe("vv_gemm_f32", 128);
    k.gemv_f32 = pipe("vv_gemv_f32", 32 * GEMV_SG);
    k.gemv_f32_narrow = pipe("vv_gemv_f32_narrow", 32);
    if (tensor_forced || tensor_timed) {  // timed and nil: simdgroup GEMM without a race
      k.gemm_tensor = opt("vv_gemm_tensor", 32 * GEMM_TENSOR_SG);
      if (!st && !k.gemm_tensor && tensor_forced)
        st = vv_fail(LARCH_ERR_UNSUPPORTED,
                     "Metal tensor GEMM has no " + std::to_string(GEMM_TENSOR_SG) + "-simdgroup launch");
    }
    k.rmsnorm = pipe("vv_rmsnorm", 256);
    k.rmsnorm_f32 = pipe("vv_rmsnorm_f32", 256);
    if (fed.norm_staged) {
      k.rmsnorm_staged = opt("vv_rmsnorm_staged", 1024);
      k.rmsnorm_staged_f32 = opt("vv_rmsnorm_staged_f32", 1024);
    }
    k.qk_norm = pipe("vv_qk_norm", 256);
    k.rope = pipe("vv_rope", 256);  // each, as are the five below
    k.silu_mul = pipe("vv_silu_mul", 256);
    k.add = pipe("vv_add", 256);
    k.kv_write = pipe("vv_kv_write", 256);
    k.kv_copy = pipe("vv_kv_copy", 256);
    k.kv_write_q8 = pipe("vv_kv_write_q8", 256);
    k.kv_decode_q8 = pipe("vv_kv_decode_q8", 256);
    k.sp_copy = pipe("vv_sp_copy", 256);
    k.sp_penalty = pipe("vv_sp_penalty", 256);
    k.attn = pipe("vv_attn", 32);
    k.attn_split = pipe("vv_attn_split", 32);
    k.attn_split_tree = pipe("vv_attn_split_tree", 32);
    k.attn_q8 = pipe("vv_attn_q8", 32);
    k.attn_split_q8 = pipe("vv_attn_split_q8", 32);
    k.attn_split_tree_q8 = pipe("vv_attn_split_tree_q8", 32);
    k.attn_split_reduce = pipe("vv_attn_split_reduce", 32);
    k.sp_part = pipe("vv_sp_part", SP_THREADS);
    k.sp_merge = pipe("vv_sp_merge", 32);  // sized from its pipeline, in whole simdgroups
    if (fed.sp_top16) k.sp_top16 = opt("vv_sp_top16", SP16_THREADS);
    k.moe_route = pipe("vv_moe_route", 32);
    k.moe_group = pipe("vv_moe_group", 256);
    k.moe_gather = pipe("vv_moe_gather", 256);  // each
    k.moe_reduce = pipe("vv_moe_reduce", 256);
    k.moe_remap = pipe("vv_moe_remap", 256);  // each
    k.sigmoid_mul = pipe("vv_sigmoid_mul", 256);
    k.layernorm = pipe("vv_layernorm", 256);
    k.gelu = pipe("vv_gelu", 256);  // each
    k.gelu_erf = pipe("vv_gelu_erf", 256);  // each
    k.to_f16 = pipe("vv_to_f16", 256);  // each
    k.rope_multi = pipe("vv_rope_multi", 256);  // each
    k.draft_conv = pipe("vv_draft_conv", 256);  // each
    k.short_conv = pipe("vv_short_conv", 256);  // each, as are loop_gate, situ_mul and softcap
    k.short_conv_rows = pipe("vv_short_conv_rows", 256);  // each, as is short_conv_state
    k.short_conv_state = pipe("vv_short_conv_state", 256);
    k.loop_gate = pipe("vv_loop_gate", 256);
    k.situ_mul = pipe("vv_situ_mul", 256);
    k.softcap = pipe("vv_softcap", 256);
    k.clip_norm = pipe("vv_clip_norm", 32);
    k.depth_mix = pipe("vv_depth_mix", DEPTH_THREADS);
    k.depth_mix_reg = pipe("vv_depth_mix_reg", 32);  // its row width checked against the pipeline at each call
    k.moe_route_sigmoid = pipe("vv_moe_route_sigmoid", 32);
    k.attn_rel = pipe("vv_attn_rel", 32);
    k.attn_rel3 = pipe("vv_attn_rel3", 32);
    k.attn_rel_reduce = pipe("vv_attn_rel_reduce", 32);
    k.attn_in = pipe("vv_attn_in", 256);
    k.moe_down_tail = pipe("vv_moe_down_tail", 256);  // each
    if (fed.moe_tail_reduce) k.moe_down_tail_reduce = opt("vv_moe_down_tail_reduce", 256);  // each
    k.gdn_norm_gate = pipe("vv_gdn_norm_gate", 256);
    k.hc_norm = pipe("vv_hc_norm", 256);
    k.silu = pipe("vv_silu", 256);  // each, as are hc_mix, hc_post and qsa_write
    k.hc_mix = pipe("vv_hc_mix", 256);
    k.hc_post = pipe("vv_hc_post", 256);
    k.hc_post_norm = pipe("vv_hc_post_norm", 256);
    k.ple_gate = pipe("vv_ple_gate", 256);
    k.qsa_write = pipe("vv_qsa_write", 256);
    k.qsa_pool = pipe("vv_qsa_pool", 256);
    k.qsa_score = pipe("vv_qsa_score", QSA_THREADS);
    k.qsa_select = pipe("vv_qsa_select", QSA_THREADS);
    k.qsa_split = pipe("vv_qsa_split", 32);  // attention's walk, as vv_attn_split
    k.qsa_located = pipe("vv_qsa_located", 32);
    k.attn_in_q8 = pipe("vv_attn_in_q8", 256);
    // MLX attention's constants: no mask, causal, sinks, window or lse; unaligned, so the last query and key
    // blocks always take the bounds-checked loads (a uniform branch per block, nothing on whole blocks).
    MTLFunctionConstantValues* dense = [MTLFunctionConstantValues new];
    const bool no = false;
    const int no_window = 0;
    for (NSUInteger i : {200, 201, 300, 301, 302, 303}) [dense setConstantValue:&no type:MTLDataTypeBool atIndex:i];
    [dense setConstantValue:&no_window type:MTLDataTypeInt atIndex:304];
    k.attn_full_sg[0] = pipe("vv_attn_full_sg64", 32 * ATTN_FULL_SG, dense);
    k.attn_full_sg[1] = pipe("vv_attn_full_sg72", 32 * ATTN_FULL_SG, dense);
    if (@available(macOS 26.2, *)) {
      if (tensor_capable && !tensor_off) {
        dispatch_data_t nax = dispatch_data_create(larch_nax_metallib, larch_nax_metallib_len, nullptr, ^{});
        from = [dev newLibraryWithData:nax error:&err];
        if (!from) return vv_fail(LARCH_ERR_DRIVER, std::string("larch_nax.metallib: ") + err.localizedDescription.UTF8String);
        k.attn_full_nax = opt("vv_attn_full_nax64", 32 * ATTN_FULL_SG, dense);
        for (int wide = 0; wide < 3 && fed.attn_nax; ++wide) {  // 4, 4 and 2 x 4 simdgroups (attn_full_nax.metal)
          const std::string name = "vv_attn_paged_nax" + std::to_string(64 << wide) + (fed.attn_nax_hm ? "_hm" : "");
          k.attn_paged_nax[wide] = opt(name, wide == 2 ? 256 : 128);
          if (fed.attn_nax_q8) k.attn_paged_nax_q8[wide] = opt(name + "_q8", wide == 2 ? 256 : 128);
        }
        if (fed.attn_nax) k.qsa_paged_nax = opt("vv_qsa_paged_nax256", 256);
        for (int t : {LARCH_Q3_K, LARCH_Q4_K})
          if (fed.moe_nax) k.mmvq_id_nax[t] = opt(std::string("vv_mmvq_id_nax32_") + dtype_name[t], 128);
        from = lib;
      }
    }
    // LARCH_METAL_MOE_STAGED_ROWS's passes, LARCH_METAL_EXPERT_PLANES's and LARCH_METAL_DENSE_SPLASH's tile; each
    // switch goes off where its kernels cannot load.
    if (@available(macOS 26.4, *)) {
      if ((fed.moe_staged_rows || fed.expert_planes || fed.dense_splash || fed.dense_planes) && tensor_capable &&
          !tensor_off) {
        dispatch_data_t mpp = dispatch_data_create(larch_mpp_metallib, larch_mpp_metallib_len, nullptr, ^{});
        from = [dev newLibraryWithData:mpp error:nil];
        if (from && fed.dense_splash)  // nil keeps mmvq's other kernels for that format, and quant_gemm refuses it
          for (const larch_dtype t : {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0})
            for (int f = 0; f < MX_GROUP_ROWS / MX_ROWS; ++f) {
              const std::string r = std::to_string(MX_ROWS * (f + 1)) + "_" + dtype_name[t];
              k.mmvq_mx[f][t] = opt("vv_nat_mx" + r, 32 * MX_SG);
              if (fed.mx_pad && k.mmvq_mx[f][t]) k.mmvq_mxp[f][t] = opt("vv_nat_mxp" + r, 32 * MX_SG);
            }
        if (from && fed.dense_planes)
          for (const larch_dtype t : {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0}) {
            for (int f = 0; f < MX_GROUP_ROWS / MX_ROWS; ++f) {
              const std::string r = std::to_string(MX_ROWS * (f + 1)) + "_" + dtype_name[t];
              k.pl_mx[f][t] = opt("vv_pl_mx" + r, 32 * MX_SG);
              if (fed.mx_pad && k.pl_mx[f][t]) k.pl_mxp[f][t] = opt("vv_pl_mxp" + r, 32 * MX_SG);
            }
            k.pl_pf[t] = opt(std::string(fed.pf_whole ? "vv_pl_pfw_" : "vv_pl_pf_") + dtype_name[t], 32 * PF_SG);
            if (fed.pf_whole && fed.pf_epilogue && k.pl_pf[t]) {
              k.pl_pf_ep[0][t] = opt(std::string("vv_pl_pfwp_") + dtype_name[t], 32 * PF_SG);
              k.pl_pf_ep[1][t] = opt(std::string("vv_pl_pfwa_") + dtype_name[t], 32 * PF_SG);
            }
            if (fed.pf_whole && fed.pf_tail && k.pl_pf[t])
              k.pl_pf_tail[t] = opt(std::string("vv_pl_pfwt_") + dtype_name[t], 32 * PF_SG);
          }
        if (from && fed.dense_planes && fed.pf_whole && fed.pf_tail) k.pl_pf_tail_copy = opt("vv_pl_pf_tail", 256);
        if (!k.pl_pf_tail_copy)
          for (auto& t : k.pl_pf_tail) t = nil;
        k.pl_pf_whole = fed.pf_whole;
        if (from && fed.dense_planes && fed.mx_join)
          for (int i = 0; i < MXS_FORMATS; ++i)
            for (int j = i; j < MXS_FORMATS; ++j) {
              const std::string pair = std::string(dtype_name[mxs_formats[i]]) + "_" + dtype_name[mxs_formats[j]];
              k.pl_mxs[0][i][j] = opt("vv_pl_mxs_" + pair, 32 * MX_SG);
              if (fed.mx_pad && k.pl_mxs[0][i][j]) k.pl_mxs[1][i][j] = opt("vv_pl_mxsp_" + pair, 32 * MX_SG);
            }
        if (from && (fed.moe_staged_rows || fed.expert_planes)) {
          k.moe_st_group = opt("vv_pl_moe_group", 256);  // any whole simdgroups up to 1024
          k.moe_st_gather = opt("vv_pl_moe_gather", 256);
          if (fed.moe_staged_rows) {
            k.moe_st_gu = opt("vv_nat_moe_st_gu_k1", 64);
            k.moe_st_down = opt("vv_nat_moe_st_down_k1", 64);
          }
          if (fed.expert_planes) {
            k.pl_st_gu[0] = opt("vv_pl_moe_st_gu_k1", 64);
            k.pl_st_down[0] = opt("vv_pl_moe_st_down_k1", 64);
            // The wider tiles' pairs (pl_tile; 64 rows only where its rule or LARCH_METAL_PL_TILE_ROWS can pick
            // them): a pair that does not build (threadgroup memory) leaves its calls to the next smaller.
            for (int i = 1; i < 4; ++i) {
              if (i == 3 && !pl_wide_routes(dev) && fed.pl_tile_rows != 64) break;
              const std::string m = "_m" + std::to_string(8 << i) + "_k1";
              k.pl_st_gu[i] = opt("vv_pl_moe_st_gu" + m, 64);
              k.pl_st_down[i] = opt("vv_pl_moe_st_down" + m, 64);
              if (!k.pl_st_gu[i] || !k.pl_st_down[i]) k.pl_st_gu[i] = k.pl_st_down[i] = nil;
            }
          }
        }
        from = lib;
        if (fed.expert_planes && k.moe_st_group && k.moe_st_gather && k.pl_st_gu[0] && k.pl_st_down[0]) {
          k.pl_gu = opt("vv_pl_moe_gu_r2_k1", 64);  // planes.metal, in larch.metallib
          k.pl_down = opt("vv_pl_moe_down_r2_k1", 64);
        }
        if (fed.dense_planes && k.pl_pf[LARCH_Q4_K]) {  // planes.metal's, beside larch_mpp's
          for (const larch_dtype t : {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0})
            k.pl_dequant[t] = opt(std::string("vv_pl_dequant_") + dtype_name[t], 256);  // each
          k.pl_col[0] = opt("vv_pl_col_r1", PL_COLUMN_THREADS);
          k.pl_col[1] = opt("vv_pl_col_r2", PL_COLUMN_THREADS);
        }
      }
    }
    bool dense_planes = k.pl_col[0] && k.pl_col[1];
    for (const larch_dtype t : {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0}) {
      dense_planes = dense_planes && k.pl_pf[t] && k.pl_dequant[t];
      for (int f = 0; f < MX_GROUP_ROWS / MX_ROWS; ++f) dense_planes = dense_planes && k.pl_mx[f][t];
    }
    if (!dense_planes) {  // all or none
      for (auto& row : k.pl_mx)
        for (auto& p : row) p = nil;
      for (auto& row : k.pl_mxp)
        for (auto& p : row) p = nil;
      for (auto& pad : k.pl_mxs)
        for (auto& row : pad)
          for (auto& p : row) p = nil;
      for (const larch_dtype t : {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0})
        k.pl_pf[t] = k.pl_dequant[t] = k.pl_pf_ep[0][t] = k.pl_pf_ep[1][t] = k.pl_pf_tail[t] = nil;
      k.pl_col[0] = k.pl_col[1] = nil;
    }
    if (!k.moe_st_group || !k.moe_st_gather || !k.moe_st_gu || !k.moe_st_down)
      fed.moe_staged_rows = 0;
    if (!k.moe_st_group || !k.moe_st_gather || !k.pl_st_gu[0] || !k.pl_st_down[0] || !k.pl_gu || !k.pl_down) {
      for (int i = 0; i < 4; ++i) k.pl_st_gu[i] = k.pl_st_down[i] = nil;
      k.pl_gu = k.pl_down = nil;
    }
    k.gdn_conv = pipe("vv_gdn_conv", 256);
    if (fed.gdn_conv_rows) {  // both or neither: nil keeps vv_gdn_conv
      k.gdn_conv_rows = opt("vv_gdn_conv_rows", 256);
      k.gdn_conv_live = opt("vv_gdn_conv_live", 256);
      if (!k.gdn_conv_rows || !k.gdn_conv_live) k.gdn_conv_rows = k.gdn_conv_live = nil;
    }
    k.gdn = pipe("vv_gdn", 32 * GDN_SG);
    k.gdn1 = pipe("vv_gdn1", 32 * GDN_SG);
    k.gdn_conv_tree = pipe("vv_gdn_conv_tree", 256);
    k.gdn_tree = pipe("vv_gdn_tree", 32 * GDN_SG);
    for (int wide = 0; wide < 2 && fed.gdn_chunk; ++wide)
      k.gdn_chunk[wide] = opt("vv_gdn_chunk" + std::to_string(64 << wide), 32 * GDN_SG);
    if (fed.gdn_conv_blocks) {
      k.gdn_conv_blocks = opt("vv_gdn_conv_blocks", 256);
      k.gdn_conv_blocks4 = opt("vv_gdn_conv_blocks4", 256);
      if (!k.gdn_conv_blocks || !k.gdn_conv_blocks4) k.gdn_conv_blocks = k.gdn_conv_blocks4 = nil;
    }
    if (fed.gdn_scan)  // nil keeps vv_gdn_chunk
      k.gdn_scan = opt(fed.gdn_scan_v2 ? "vv_gdn_scan2_128" : "vv_gdn_scan128", 32 * GDN_SCAN_SG);
    for (int wide = 0; wide < 2 && fed.gdn_few; ++wide) {  // nil keeps vv_gdn1 (vv_gdn_tree for a fold entry)
      k.gdn_few[wide] = opt("vv_gdn_few" + std::to_string(64 << wide), 32 * GDN_FEW_SG);
      k.gdn_few_fold[wide] = opt("vv_gdn_few_fold" + std::to_string(64 << wide), 32 * GDN_FEW_SG);
    }
    for (int wide = 0; wide < 3 && tensor_capable && !tensor_off; ++wide) {  // nil keeps vv_attn
      k.attn_flash[wide] = opt("vv_attn_flash" + std::to_string(64 << wide), ATTN_FLASH_SG * 32);
      k.attn_flash_q8[wide] = opt("vv_attn_flash" + std::to_string(64 << wide) + "_q8", ATTN_FLASH_SG * 32);
    }
    for (int wide = 0; wide < 3 && tensor_capable && !tensor_off && fed.span_attn; ++wide) {  // nil: vv_attn_split
      k.attn_span[wide] =
          opt("vv_attn_span" + std::to_string(64 << wide) + (fed.span_wide ? "" : "_n"), ATTN_FLASH_SG * 32);
      if (fed.span_q8)  // nil keeps vv_attn_split_q8 for q8_0 pages
        k.attn_span_q8[wide] = opt("vv_attn_span" + std::to_string(64 << wide) + "_q8", ATTN_FLASH_SG * 32);
    }
    for (int wide = 0; wide < 3 && fed.simd_kernels; ++wide) {  // nil keeps vv_attn
      k.attn_flash_sg[wide] = opt("vv_attn_flash_sg" + std::to_string(64 << wide), ATTN_FLASH_SG * 32);
      k.attn_flash_sg_q8[wide] = opt("vv_attn_flash_sg" + std::to_string(64 << wide) + "_q8", ATTN_FLASH_SG * 32);
    }
    if (st) return st;
    if (k.attn.threadExecutionWidth != 32 || k.attn_split.threadExecutionWidth != 32 ||
        k.attn_split_tree.threadExecutionWidth != 32 || k.attn_q8.threadExecutionWidth != 32 ||
        k.attn_split_q8.threadExecutionWidth != 32 || k.attn_split_tree_q8.threadExecutionWidth != 32 ||
        k.attn_split_reduce.threadExecutionWidth != 32 || k.qsa_split.threadExecutionWidth != 32 ||
        k.qsa_located.threadExecutionWidth != 32)
      return vv_fail(LARCH_ERR_UNSUPPORTED, "Metal: attention SIMD width is not 32");

    larch_device_props p = {};
    std::strncpy(p.name, dev.name.UTF8String, sizeof p.name - 1);
    p.backend = LARCH_BACKEND_METAL;
    for (NSInteger f = MTLGPUFamilyApple1; [dev supportsFamily:MTLGPUFamily(f)]; ++f) p.arch_code = uint32_t(f);
    p.compute_units = gpu_cores(dev);
    p.warp_size = uint32_t(k.add.threadExecutionWidth);
    if (p.warp_size != 32)  // every kernel in ops.metal assumes 32 lanes, as on every Apple GPU so far
      return vv_fail(LARCH_ERR_UNSUPPORTED, "Metal: SIMD width " + std::to_string(p.warp_size) + ", not 32");
    p.max_threads_per_group = uint32_t(dev.maxThreadsPerThreadgroup.width);
    p.shared_mem_per_group = dev.maxThreadgroupMemoryLength;
    p.l2_bytes = 0;  // Metal does not expose it
    p.vram_total = p.recommended_working_set = dev.recommendedMaxWorkingSetSize;
    p.peak_gbps = peak_gbps(dev.name, p.compute_units);
    p.runtime_version = p.driver_version = os_version();
    p.flags = LARCH_CAP_UNIFIED | LARCH_CAP_BF16;
    auto* d = new mtl_device{{vv_metal_ops()}, dev, p, k, tensor_forced, fed};
    d->pl_wide_routes = pl_wide_routes(dev);
    d->resident = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
    // A lost device takes the fault path (D2, 6.4); any other failed timing keeps the simdgroup GEMM.
    const larch_status timed = tensor_timed && k.gemm_tensor ? pick_gemm(d) : LARCH_OK;
    if (timed == LARCH_ERR_DEVICE_LOST) {
      delete d;
      return timed;
    }
    if (timed) d->tensor_gemm = false;
    if (d->tensor_gemm) {  // only for the tensor path: nil keeps the shallow tile, and the deferred dequant
      d->k.gemm_tensor_deep = opt("vv_gemm_tensor_deep", 32 * GEMM_TENSOR_DEEP_SG);
      for (const larch_dtype t :
           {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0, LARCH_Q4_0, LARCH_Q5_0, LARCH_NVFP4})
        for (int v = 0; v < 4; ++v) {
          const int big = v / 2, narrow = v % 2;
          d->k.gemm_q[big][narrow][t] = opt(
              std::string(big ? "vv_gemm_q_" : "vv_gemm_q_small_") + (narrow ? "narrow_" : "") + dtype_name[t],
              GEMM_Q_SG * 32);
        }
      for (const larch_dtype t :
           {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0, LARCH_Q4_0, LARCH_Q5_0, LARCH_NVFP4})
        for (int tall = 0; tall < 2; ++tall)
          d->k.mmvq_id_mm[tall][t] =
              opt(std::string(tall ? "vv_mmvq_id_mm64x32_" : "vv_mmvq_id_mm_") + dtype_name[t], MOE_MM_SG * 32);
      // The prefetching Q3_K tile replaces the plain one where it builds.
      if (fed.moe_prefetch)
        if (id<MTLComputePipelineState> pf = opt("vv_mmvq_id_mm64x32p_q3_k", MOE_MM_SG * 32))
          d->k.mmvq_id_mm[1][LARCH_Q3_K] = pf;
      if (st) {
        delete d;
        return st;
      }
    }
    *out = d;
  }
  return LARCH_OK;
}

static larch_status device_props_get(const larch_device* vd, larch_device_props* out) {
  const auto* d = static_cast<const mtl_device*>(vd);
  *out = d->props;
  out->vram_free = out->vram_total - std::min<uint64_t>(d->dev.currentAllocatedSize, out->vram_total);
  return LARCH_OK;
}

static void device_close(larch_device* d) { delete static_cast<mtl_device*>(d); }

// Metal maps an allocation's pages when a command buffer first uses it: for m1's 2 x 4.3 GB KV pool and
// its 4.9 GB mapping, 220 to 270 ms inside the first step (TTFT 545 to 320 ms on 52 tokens, M5, 10 Oct).
// Requesting residency here moves that to load, as cudaMalloc commits memory up front. The set must also be on
// the queues (stream_create): requested alone, it let the driver unwire a 7.25 GiB file-map wrap that a long
// prefill's command buffers did not bind, and the next decode waited 88 to 440 ms while it was wired again
// (q36 after 2k-8k token prompts, Metal System Trace, M5, 30 Nov). Returns the set holding b, nil when the
// device has none: the buffer works as before and pays on first use.
static std::mutex residency_mu;  // a residency set is not documented as safe to change from two threads
static id<MTLResidencySet> resident(const mtl_device* d, id<MTLBuffer> b) {
  if (!d->resident) return nil;
  std::lock_guard<std::mutex> g(residency_mu);
  [d->resident addAllocation:b];
  [d->resident commit];
  [d->resident requestResidency];
  return d->resident;
}

static larch_status buffer_alloc(larch_device* vd, uint64_t bytes, larch_buffer** out) {
  auto* d = static_cast<mtl_device*>(vd);
  if (!bytes) return vv_fail(LARCH_ERR_INVALID_ARG, "buffer_alloc: 0 bytes");
  // Checked here: past maxBufferLength the validation layer aborts instead of returning nil.
  if (bytes > d->dev.maxBufferLength)
    return vv_fail(LARCH_ERR_OOM, "buffer_alloc: " + std::to_string(bytes) + " bytes > maxBufferLength " +
                                       std::to_string(d->dev.maxBufferLength));
  id<MTLBuffer> b = [d->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  if (!b) return vv_fail(LARCH_ERR_OOM, "buffer_alloc: " + std::to_string(bytes) + " bytes");
  *out = new mtl_buffer{{vv_metal_ops()}, b, bytes, false, resident(d, b)};
  return LARCH_OK;
}

// Link memory (larch_buffer_alloc_link): shared storage, at *host for the caller's threads.
static larch_status buffer_alloc_link(larch_device* vd, uint64_t bytes, larch_buffer** out, void** host) {
  auto* d = static_cast<mtl_device*>(vd);
  if (!bytes) return vv_fail(LARCH_ERR_INVALID_ARG, "buffer_alloc_link: 0 bytes");
  if (bytes > d->dev.maxBufferLength)
    return vv_fail(LARCH_ERR_OOM, "buffer_alloc_link: " + std::to_string(bytes) + " bytes > maxBufferLength " +
                                       std::to_string(d->dev.maxBufferLength));
  id<MTLBuffer> b = [d->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!b) return vv_fail(LARCH_ERR_OOM, "buffer_alloc_link: " + std::to_string(bytes) + " bytes");
  *out = new mtl_buffer{{vv_metal_ops()}, b, bytes, false, resident(d, b)};
  *host = b.contents;
  return LARCH_OK;
}

// Wraps a mapping without copying. `host` must be page-aligned (the start of an mmap); tensors in it
// are addressed by offset. The length is rounded up to whole pages, which the mapping already covers.
// The buffer is read-only: upload rejects it, and so must every op's output.
static larch_status buffer_wrap_host(larch_device* vd, void* host, uint64_t bytes, larch_buffer** out) {
  auto* d = static_cast<mtl_device*>(vd);
  const uint64_t page = uint64_t(getpagesize());
  if (!host || !bytes || uintptr_t(host) % page)
    return vv_fail(LARCH_ERR_INVALID_ARG, "wrap_host: needs a page-aligned address and a nonzero length");
  // ponytail: one buffer per mapping; split it like llama.cpp if a model exceeds maxBufferLength.
  const std::string what = "wrap_host: " + std::to_string(bytes) + " bytes (maxBufferLength " +
                           std::to_string(d->dev.maxBufferLength) + ")";
  if (bytes > d->dev.maxBufferLength) return vv_fail(LARCH_ERR_OOM, what);  // also keeps the rounding below
  id<MTLBuffer> b = [d->dev newBufferWithBytesNoCopy:host
                                              length:(bytes + page - 1) / page * page
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
  if (!b) return vv_fail(LARCH_ERR_OOM, what);
  *out = new mtl_buffer{{vv_metal_ops()}, b, bytes, true, resident(d, b)};
  return LARCH_OK;
}

static void buffer_free(larch_buffer* vb) {
  auto* b = static_cast<mtl_buffer*>(vb);
  if (b && b->resident) {
    std::lock_guard<std::mutex> g(residency_mu);
    [b->resident removeAllocation:b->buf];
    [b->resident commit];
  }
  delete b;
}

// b is ours, host is set when bytes are moved, and [off, off + bytes) lies inside what was allocated.
static bool in_range(const mtl_buffer* b, uint64_t off, const void* host, uint64_t bytes) {
  return b && (host || !bytes) && off <= b->bytes && bytes <= b->bytes - off;
}

static id<MTLCommandBuffer> current(mtl_stream* s) {
  if (!s->cb) s->cb = [s->queue commandBuffer];
  return s->cb;
}

// Ends the stream's compute encoder before a blit or a commit. One encoder per command buffer serves every
// dispatch: a serial one (LARCH_METAL_CONCURRENT=0) runs them in order, and in the default concurrent one only
// encode's barriers order them. +3 % decode tok/s on m1 (M5, 9 Oct), TTFT unchanged, against an encoder per
// dispatch.
static void end_compute(mtl_stream* s) {
  [s->enc endEncoding];
  s->enc = nil;
  s->since_barrier.clear();  // Metal orders encoders that share a tracked buffer
}

static void settle(mtl_stream* s);

// Whether a dispatch or copy that binds buffer b (and writes it, or only reads it) must run the deferred dequants
// first: b holds an output, or the binding writes a w (a dequant reads its w when it runs; a read beside it changes
// nothing, and a GGUF mapping is read-only). A load that uploads its weights (Splash's planes) puts them in a
// writable buffer that norms, convs and expert passes read every layer: testing reads too ran each deferred dequant
// whose gemm had already read w in place (gemm_q), 160 f16 copies nothing read in a 1024-token q36 prompt (M5).
static bool touches_lazy(const mtl_stream* s, id<MTLBuffer> b, bool writes) {
  const bool reads_count = !s->dev->fed.lazy_reads;
  for (const auto& l : s->lazy)
    if (b == l.out || (b == l.w && !l.w_readonly && (writes || reads_count))) return true;
  return false;
}

// Commits the open command buffer as it stands. The deferred dequants stay deferred: they encode into a later
// command buffer of the same queue, still before anything that binds their output (encode, blit).
static void commit(mtl_stream* s) {
  if (!s->cb) return;
  end_compute(s);
  [s->cb commit];
  [s->pending addObject:s->cb];
  s->last = s->cb;
  s->cb = nil;
  s->in_cb = 0;
}

// LARCH_METAL_PROFILE_LOG: waits for the dispatch just committed alone and prints its GPU time (see feed).
static void log_dispatch(mtl_stream* s, const char* name) {
  if (!s->dev->fed.profile_log || !s->last) return;
  [s->last waitUntilCompleted];
  if (s->last.status != MTLCommandBufferStatusCompleted) return;
  std::fprintf(stderr, "larch_disp,%s,%.2f\n", name, std::max(0.0, s->last.GPUEndTime - s->last.GPUStartTime) * 1e6);
}

// Commits the open command buffer, a deferred dequant included: another stream or the host sees the result.
static void flush(mtl_stream* s) {
  settle(s);
  commit(s);
}

static larch_status wait(id<MTLCommandBuffer> cb) {
  [cb waitUntilCompleted];
  if (cb.status == MTLCommandBufferStatusError)
    return vv_fail(LARCH_ERR_DEVICE_LOST,
                std::string("Metal command buffer: ") + cb.error.localizedDescription.UTF8String);
  return LARCH_OK;
}

static larch_status stream_create(larch_device* vd, larch_stream** out) {
  auto* d = static_cast<mtl_device*>(vd);
  id<MTLCommandQueue> q = [d->dev newCommandQueue];
  if (!q) return vv_fail(LARCH_ERR_DRIVER, "newCommandQueue failed");
  if (d->resident) [q addResidencySet:d->resident];
  *out = new mtl_stream{{vv_metal_ops()}, q, nil, nil, [NSMutableArray new], nil, 0, d, nil, nil, nil, nil, nil, nil,
                        nil, {}, nil, {}, nil, nil, nil, {}, {}, 0, false};
  return LARCH_OK;
}

static larch_status stream_sync(larch_stream* vs) {
  auto* s = static_cast<mtl_stream*>(vs);
  s->kept.chunks.clear();  // past a sync the host may write any shared buffer
  @autoreleasepool {
    flush(s);
    for (id<MTLCommandBuffer> cb in s->pending) {
      if (wait(cb) != LARCH_OK && s->lost.empty()) s->lost = larch_last_error(nullptr);
    }
    [s->pending removeAllObjects];
    s->staged = 0;
    s->committed_early = false;
  }
  return s->lost.empty() ? LARCH_OK : vv_fail(LARCH_ERR_DEVICE_LOST, s->lost);
}

static void stream_destroy(larch_stream* vs) {
  auto* s = static_cast<mtl_stream*>(vs);
  flush(s);  // encoded work still runs, as with a destroyed CUDA stream
  delete s;
}

// Copies through the stream's one 64 MiB staging buffer, filled from the front until the next sync. A
// copy that finds it full syncs the stream first, which waits for everything queued and returns any
// earlier fault. So a model loaded in many uploads holds 64 MiB of staging, not a second copy of
// itself, and no copy of any size needs a buffer near maxBufferLength.
static const uint64_t staging_cap = 64 << 20;

// Reserves n <= staging_cap bytes of the staging buffer, at *at.
static larch_status stage(mtl_stream* s, uint64_t n, uint64_t* at) {
  if (!s->staging) s->staging = [s->queue.device newBufferWithLength:staging_cap options:MTLResourceStorageModeShared];
  if (!s->staging) return vv_fail(LARCH_ERR_OOM, "staging buffer");
  if (s->staged + n > staging_cap) {
    if (larch_status st = stream_sync(s)) return st;
  }
  *at = s->staged;
  s->staged += n;
  return LARCH_OK;
}

static void blit(mtl_stream* s, id<MTLBuffer> from, uint64_t from_off, id<MTLBuffer> to, uint64_t to_off, uint64_t n) {
  s->kept.chunks.clear();  // a copy may land on the kept activations or ids
  if (touches_lazy(s, from, false) || touches_lazy(s, to, true)) settle(s);
  end_compute(s);
  id<MTLBlitCommandEncoder> e = [current(s) blitCommandEncoder];
  [e copyFromBuffer:from sourceOffset:from_off toBuffer:to destinationOffset:to_off size:n];
  [e endEncoding];
  // Under LARCH_METAL_PROFILE a copy commits alone too, so its time does not land on the next dispatch's row.
  if (s->dev->fed.profile && s->profiled) {
    const std::string name = n >= (1u << 20) ? "blit >= 1 MiB" : "blit < 1 MiB";
    [s->cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
      if (cb.status != MTLCommandBufferStatusCompleted) return;
      std::lock_guard<std::mutex> g(profile_lock);
      profile_row& r = profile_rows()[name];
      r.calls += 1;
      r.seconds += std::max(0.0, cb.GPUEndTime - cb.GPUStartTime);
    }];
    commit(s);
    log_dispatch(s, name.c_str());
  }
}

// Staged, so the copy lands in stream order and `src` can be reused on return (like cudaMemcpyAsync
// from pageable memory).
static larch_status upload(larch_stream* vs, larch_buffer* vb, uint64_t off, const void* src, uint64_t bytes) {
  auto* s = static_cast<mtl_stream*>(vs);
  const mtl_buffer* b = as_mtl(vb);
  if (!in_range(b, off, src, bytes) || b->readonly)
    return vv_fail(LARCH_ERR_INVALID_ARG, "upload: bad buffer, source or range, or a read-only wrapped buffer");
  @autoreleasepool {
    for (uint64_t at = 0; at < bytes;) {
      const uint64_t n = std::min(staging_cap, bytes - at);
      uint64_t st = 0;
      if (larch_status e = stage(s, n, &st)) return e;
      std::memcpy(static_cast<uint8_t*>(s->staging.contents) + st, static_cast<const uint8_t*>(src) + at, n);
      blit(s, s->staging, st, b->buf, off + at, n);
      at += n;
    }
  }
  return LARCH_OK;
}

// Synchronous: each chunk waits for everything queued on the stream, then is copied out.
static larch_status download(larch_stream* vs, const larch_buffer* vb, uint64_t off, void* dst, uint64_t bytes) {
  auto* s = static_cast<mtl_stream*>(vs);
  const mtl_buffer* b = as_mtl(vb);
  if (!in_range(b, off, dst, bytes)) return vv_fail(LARCH_ERR_INVALID_ARG, "download: bad buffer, target or range");
  @autoreleasepool {
    for (uint64_t at = 0; at < bytes;) {
      const uint64_t n = std::min(staging_cap, bytes - at);
      uint64_t st = 0;
      if (larch_status e = stage(s, n, &st)) return e;
      blit(s, b->buf, off + at, s->staging, st, n);
      if (larch_status e = stream_sync(s)) return e;
      std::memcpy(static_cast<uint8_t*>(dst) + at, static_cast<const uint8_t*>(s->staging.contents) + st, n);
      at += n;
    }
  }
  return LARCH_OK;
}

// ABI 17: a blit in stream order, like every op; the host does not wait (dispatch.cpp checked the ranges).
static larch_status buffer_copy(larch_stream* vs, const larch_buffer* vsrc, uint64_t src_off, larch_buffer* vdst,
                                uint64_t dst_off, uint64_t bytes) {
  auto* s = static_cast<mtl_stream*>(vs);
  const mtl_buffer* src = as_mtl(vsrc);
  const mtl_buffer* dst = as_mtl(vdst);
  if (!src || !dst || dst->readonly)
    return vv_fail(LARCH_ERR_INVALID_ARG, "buffer_copy: not Metal buffers, or a read-only wrapped target");
  if (!bytes) return LARCH_OK;
  @autoreleasepool {
    blit(s, src->buf, src_off, dst->buf, dst_off, bytes);
  }
  return LARCH_OK;
}

// Commits the stream's open command buffer and opens the next one (see mtl_event).
static larch_status event_record(larch_stream* vs, larch_event** out) {
  auto* s = static_cast<mtl_stream*>(vs);
  @autoreleasepool {
    flush(s);
    *out = new mtl_event{{vv_metal_ops()}, s->last, current(s)};
  }
  return LARCH_OK;
}

// Blocks until both ends are complete. a's next is committed once later work or b's record on the
// same stream flushed it; otherwise waiting would never return, so that is INVALID_ARG.
static larch_status event_elapsed_ns(const larch_event* va, const larch_event* vb, uint64_t* out) {
  const auto* a = static_cast<const mtl_event*>(va);
  const auto* b = static_cast<const mtl_event*>(vb);
  if (a == b) return *out = 0, LARCH_OK;
  if (b->ops != vv_metal_ops() || !b->prev || b->prev.commandQueue != a->next.commandQueue ||
      a->next.status < MTLCommandBufferStatusCommitted)
    return vv_fail(LARCH_ERR_INVALID_ARG, "event_elapsed_ns: b is not a later Metal event on a's stream");
  if (larch_status st = wait(a->next)) return st;
  if (larch_status st = wait(b->prev)) return st;
  const double s = b->prev.GPUEndTime - a->next.GPUStartTime;
  if (s < 0) return vv_fail(LARCH_ERR_INVALID_ARG, "event_elapsed_ns: b completed before a");
  *out = uint64_t(s * 1e9);
  return LARCH_OK;
}

static void event_destroy(larch_event* e) { delete static_cast<mtl_event*>(e); }

// Graphs are UNSUPPORTED on day 1 (6.4: indirect command buffers are a day-2 stretch). Parameters are
// deduced from the vv_ops slot each fills.
template <class... A>
static larch_status no_graphs(A...) {
  return vv_fail(LARCH_ERR_UNSUPPORTED, "Metal: no graphs");
}
static void graph_destroy(larch_graph*) {}  // graph_end never returns a graph

// Ops share the CPU reference's metadata checks, then apply Metal's refusals before encoding.

namespace {  // generic names (view, arg) that other translation units also define: keep them out of the link

struct unsupported : std::runtime_error {  // a valid call this backend cannot run: LARCH_ERR_UNSUPPORTED
  using std::runtime_error::runtime_error;
};

template <class F>
larch_status run(const char* op, F&& f) {
  try {
    f();
    return LARCH_OK;
  } catch (const cpu::bad_arg& e) {
    return vv_fail(LARCH_ERR_INVALID_ARG, std::string(op) + ": " + e.what());
  } catch (const unsupported& e) {
    return vv_fail(LARCH_ERR_UNSUPPORTED, std::string(op) + ": " + e.what());
  } catch (const std::bad_alloc&) {
    return vv_fail(LARCH_ERR_OOM, std::string(op) + ": out of memory");
  }
}

void need(bool ok, const char* what) {
  if (!ok) throw cpu::bad_arg(what);
}

// A checked tensor: rows x cols (cols = the product of the dims after the first), rows rs bytes apart.
struct view : cpu::meta {
  const mtl_buffer* b = nullptr;
  uint64_t off = 0, rs = 0;
  bool misaligned = false;  // offset not a multiple of the element size (2 bytes for quant blocks)

  view() = default;
  view(const cpu::meta& m)
      : cpu::meta(m), b(static_cast<const mtl_buffer*>(m.buf)), off(m.offset), rs(uint64_t(m.row_bytes)),
        misaligned(!m.aligned) {}
};

cpu::sizer sizer(larch_stream* vs) {
  const auto* s = static_cast<mtl_stream*>(vs);
  return [s](const larch_buffer* buf, const std::string& what) -> uint64_t {
    const mtl_buffer* b = as_mtl(buf);
    if (!b) throw cpu::bad_arg(what + " is null or not a Metal tensor");
    if (b->buf.device != s->dev->dev) throw cpu::bad_arg(what + " is on another Metal device");
    return b->bytes;
  };
}

void writable(const view& v) { need(!v.b->readonly, "an output is a read-only wrapped buffer"); }

// The plane format (planes_abi.h) of a planes dtype (larch.h's LARCH_PL_*: planes_abi.h's tile-local planes of the
// GGUF format's bytes), or PL_FORMATS for any other dtype.
uint32_t pl_planes_of(larch_dtype t) {
  switch (t) {
    case LARCH_PL_Q3_K: return PL_Q3K;
    case LARCH_PL_Q4_K: return PL_Q4K;
    case LARCH_PL_Q5_K: return PL_Q5K;
    case LARCH_PL_Q6_K: return PL_Q6K;
    case LARCH_PL_Q8_0: return PL_Q80;
    default: return PL_FORMATS;
  }
}

// Refuses planes weights in the ops that never read them (embed, mmvq_silu, mmvq_verify, fused_proj_add): the
// expert passes (moe_planes) and the dense ones (LARCH_METAL_DENSE_PLANES: mmvq, quant_gemm, dequant and its gemm)
// take them on their own kernels, and the per-dtype kernel tables run to LARCH_NVFP4.
void native_weights(const view& w, const char* op) {
  if (pl_planes_of(w.dtype) != PL_FORMATS) throw unsupported(std::string(op) + ": planes weights");
}

// The GGUF format a planes dtype holds, which indexes the dense planes kernels' tables; LARCH_F32 for any other dtype.
larch_dtype pl_native_of(larch_dtype t) {
  switch (t) {
    case LARCH_PL_Q3_K: return LARCH_Q3_K;
    case LARCH_PL_Q4_K: return LARCH_Q4_K;
    case LARCH_PL_Q5_K: return LARCH_Q5_K;
    case LARCH_PL_Q6_K: return LARCH_Q6_K;
    case LARCH_PL_Q8_0: return LARCH_Q8_0;
    default: return LARCH_F32;
  }
}

// A dense call on planes weights (LARCH_METAL_DENSE_PLANES): UNSUPPORTED, before anything is written, without the
// kernels or where they do not take w: rows not whole 64-row plane tiles (the column and matrix tiles' column groups,
// the prefill tile's 64 columns), k not whole 256-input units (the matrix tile's K split over groups a simdgroup, the
// prefill tile's 64-input steps), or w off 16-byte alignment (the plane regions' uint4 loads).
void pl_dense_takes(const mtl_stream* s, const view& w, const char* op) {
  if (!s->dev->k.pl_col[0])
    throw unsupported(std::string(op) + ": no dense planes kernels (LARCH_METAL_DENSE_PLANES=0, or before macOS 26.4 "
                                        "or Apple GPU family 10 and the tensor API)");
  if (w.rows % PL_TILE_ROWS || w.cols % 256 || w.off % 16)
    throw unsupported(std::string(op) + ": planes weights not whole 64-row tiles of 256-input units, 16-byte aligned");
}

struct arg {  // a kernel buffer argument: bytes [off, off + len) of buf, which the kernel writes unless ro
  id<MTLBuffer> buf;
  uint64_t off;
  uint64_t len = UINT64_MAX;  // the rest of the buffer
  bool ro = false;
};
// The kernels address tensors through typed pointers, so a misaligned offset would read and write the
// wrong bytes. larch.h has no alignment rule yet, so such a call is valid, and this backend cannot run it.
// Called only after every check, so a call that is also invalid still gets INVALID_ARG.
arg at(const view& v) {
  if (v.misaligned) throw unsupported("a tensor offset is not a multiple of its element size (2 bytes for quant)");
  return {v.b->buf, v.off, uint64_t(v.rows) * v.rs};  // whole row strides: never short of what the kernel touches
}
arg at_or(const view& v, const arg& unused) { return v.b ? at(v) : unused; }  // optional tensors
// An input: the op's kernel only reads these bytes, so dispatches that read them may overlap.
arg input(arg a) {
  a.ro = true;
  return a;
}
arg input(const view& v) { return input(at(v)); }
arg input_or(const view& v, const arg& unused) { return input(at_or(v, unused)); }

// Encodes one dispatch of pso: bufs at indices 0.., args after them. grid counts threads (per_thread) or
// threadgroups of tg threads. An empty grid encodes nothing. indirect: the grid is instead the
// MTLDispatchThreadgroupsIndirectArguments at those bytes (threadgroups), which an earlier dispatch may write, so the
// dispatch reads them as one of its inputs.
template <class A>
void encode(mtl_stream* s, id<MTLComputePipelineState> pso, std::initializer_list<arg> bufs, const A& args,
            MTLSize grid, MTLSize tg, bool per_thread, const arg* indirect = nullptr) {
  if (!grid.width || !grid.height || !grid.depth) return;
  for (const arg& b : bufs)
    if (touches_lazy(s, b.buf, !b.ro)) {
      settle(s);
      break;
    }
  if (indirect && touches_lazy(s, indirect->buf, false)) settle(s);
  // A dispatch that writes a kept activation or its ids ends what moe_keep stands for.
  for (size_t i = 0; i < s->kept.chunks.size(); ++i)
    for (const arg& b : bufs) {
      if (b.ro) continue;
      const void* p = (__bridge const void*)b.buf;
      const uint64_t lo = b.off, hi = b.len > UINT64_MAX - b.off ? UINT64_MAX : b.off + b.len;
      const auto& k = s->kept.chunks[i];
      if ((p == k.act_buf && lo < k.act_end && k.act_off < hi) || (p == k.ids_buf && lo < k.ids_end && k.ids_off < hi)) {
        s->kept.chunks.clear();
        break;
      }
    }
  const feed& f = s->dev->fed;
  @autoreleasepool {
    if (!s->enc)
      s->enc = f.concurrent ? [current(s) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                            : [current(s) computeCommandEncoder];
    id<MTLComputeCommandEncoder> e = s->enc;
    if (f.concurrent) {
      // A barrier where this dispatch binds bytes an earlier one since the last barrier writes, or writes
      // bytes one reads. An arg is a write unless its op marked it read-only (input), so a missed mark costs
      // concurrency, never a race.
      // ponytail: linear scan of the window; index it by buffer if it passes ~256 entries in a profile.
      const size_t before = s->since_barrier.size();
      bool hazard = false;
      const auto note = [&](const arg& b) {
        const mtl_stream::range m{(__bridge const void*)b.buf, b.off,
                                  b.len > UINT64_MAX - b.off ? UINT64_MAX : b.off + b.len, !b.ro};
        for (size_t i = 0; i < before && !hazard; ++i) {
          const auto& r = s->since_barrier[i];
          hazard = r.buf == m.buf && r.lo < m.hi && m.lo < r.hi && (r.write || m.write);
        }
        s->since_barrier.push_back(m);
      };
      for (const arg& b : bufs) note(b);
      if (indirect) note(input(*indirect));
      if (hazard) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        s->since_barrier.erase(s->since_barrier.begin(), s->since_barrier.begin() + ptrdiff_t(before));
      }
    }
    [e setComputePipelineState:pso];
    NSUInteger i = 0;
    for (const arg& b : bufs) [e setBuffer:b.buf offset:b.off atIndex:i++];
    [e setBytes:&args length:sizeof args atIndex:i];
    if (indirect)
      [e dispatchThreadgroupsWithIndirectBuffer:indirect->buf
                           indirectBufferOffset:indirect->off
                          threadsPerThreadgroup:tg];
    else if (per_thread)
      [e dispatchThreads:grid threadsPerThreadgroup:tg];
    else
      [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    ++s->in_cb;
    if (f.profile) {
      if (s->profiled) {
        const void* key = (__bridge const void*)pso;
        // On completion, so work still running at a sync-free destroy counts too; a faulted buffer's times don't.
        [s->cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
          if (cb.status != MTLCommandBufferStatusCompleted) return;
          std::lock_guard<std::mutex> g(profile_lock);
          profile_row& r = profile_rows()[pipeline_names()[key]];
          r.calls += 1;
          r.seconds += std::max(0.0, cb.GPUEndTime - cb.GPUStartTime);
        }];
        commit(s);
        if (f.profile_log) {
          std::string name;
          {
            std::lock_guard<std::mutex> g(profile_lock);
            name = pipeline_names()[key];
          }
          log_dispatch(s, name.c_str());
        }
      } else {
        commit(s);
      }
    } else if (f.commit && s->in_cb >= (s->committed_early ? commit_every : first_commit)) {
      commit(s);
      s->committed_early = true;
    }
  }
}

// One thread per point of grid (x, y, z), in threadgroups of up to 256.
template <class A>
void each(mtl_stream* s, id<MTLComputePipelineState> pso, std::initializer_list<arg> bufs, const A& args,
          int64_t x, int64_t y, int64_t z = 1) {
  const NSUInteger w = NSUInteger(std::clamp<int64_t>(x, 1, 256)), h = NSUInteger(std::clamp<int64_t>(y, 1, 256 / w));
  encode(s, pso, bufs, args, MTLSizeMake(NSUInteger(x), NSUInteger(y), NSUInteger(z)), MTLSizeMake(w, h, 1), true);
}

// n_groups threadgroups of `threads` threads along x (by y, by z).
template <class A>
void groups(mtl_stream* s, id<MTLComputePipelineState> pso, std::initializer_list<arg> bufs, const A& args,
            int64_t n_groups, NSUInteger threads, int64_t y = 1, int64_t z = 1) {
  encode(s, pso, bufs, args, MTLSizeMake(NSUInteger(n_groups), NSUInteger(y), NSUInteger(z)),
         MTLSizeMake(threads, 1, 1), false);
}
// As many threadgroups of `threads` threads as the MTLDispatchThreadgroupsIndirectArguments at grid (16 bytes, 4-byte
// aligned) hold, which an earlier dispatch in the stream writes (vv_pl_moe_group's pl_moe_grids).
template <class A>
void groups_indirect(mtl_stream* s, id<MTLComputePipelineState> pso, std::initializer_list<arg> bufs, const A& args,
                     const arg& grid, NSUInteger threads) {
  encode(s, pso, bufs, args, MTLSizeMake(1, 1, 1), MTLSizeMake(threads, 1, 1), false, &grid);
}

}  // namespace

// Encodes deferred dequant l where the stream now stands. The others stay pending: no output of theirs meets l's.
// A planes dtype's (dense planes) runs vv_pl_dequant from its tensor's first tile, rows along x.
static void run_lazy(mtl_stream* s, const mtl_stream::lazy_dequant& l) {
  auto rest = std::exchange(s->lazy, {});  // so that encode's hook does not run them too
  if (pl_planes_of(l.dtype) != PL_FORMATS)
    each(s, s->dev->k.pl_dequant[pl_native_of(l.dtype)], {input(arg{l.w, l.w_off}), {l.out, l.out_off}},
         ew_args{l.w_rs, l.out_rs, 0, u32(l.cols)}, l.rows, l.cols / 32);
  else
    each(s, s->dev->k.dequant[l.dtype], {input(arg{l.w, l.w_off}), {l.out, l.out_off}},
         ew_args{l.w_rs, l.out_rs, 0, 0}, l.cols / 32, l.rows);
  s->lazy = std::move(rest);
}

// Encodes every deferred dequant where the stream now stands.
static void settle(mtl_stream* s) {
  for (const auto& l : std::exchange(s->lazy, {})) run_lazy(s, l);
}

namespace {

// GPU cores: IORegistry's gpu-core-count; a chip that does not report it gets a derived stand-in, the
// simdgroups one threadgroup of pso can hold.
uint32_t core_count(const mtl_stream* s, id<MTLComputePipelineState> pso) {
  const NSUInteger limit = std::min(pso.maxTotalThreadsPerThreadgroup, s->dev->dev.maxThreadsPerThreadgroup.width);
  const uint32_t reported = s->dev->props.compute_units;
  return reported ? reported : uint32_t(std::max<NSUInteger>(1, limit / pso.threadExecutionWidth));
}

// The pipelines of the stream's device.
const kernels& ks(larch_stream* vs) { return static_cast<mtl_stream*>(vs)->dev->k; }

// The MPP tensors index in int: a tile's start (row * row stride) must fit, not just each factor.
bool tensor_gemm_eligible(const mtl_stream* stream, const view& a, const view& bt) {
  constexpr uint64_t max_int = uint64_t(std::numeric_limits<int>::max());
  const auto fits = [&](const view& v) {
    return v.rows <= int64_t(max_int) && !(v.rs % sizeof(uint16_t)) && v.rs / sizeof(uint16_t) <= max_int &&
           uint64_t(v.rows) * (v.rs / sizeof(uint16_t)) <= max_int;
  };
  return stream->dev->tensor_gemm && a.rows > 16 && a.cols <= int64_t(max_int) && fits(a) && fits(bt);
}

// Whether gemm of a by the f16 weight bt runs vv_gemv_mx (LARCH_METAL_GEMV_MX, args.h GEMV_MX_*), by shape alone, so
// a row's bytes never depend on where it sits: 1 to GEMV_MX_ROWS rows, up to GEMV_MX_WIDE_N columns (the narrow
// weights the tile was measured on; it re-reads a for every 8 columns), k a multiple of 8 (whole runs). vv_proj takes
// an f16 projection on the same test (proj_takes), so the fused entries keep gemm's bytes.
bool gemv_mx_takes(const mtl_stream* s, const view& a, const view& bt) {
  return s->dev->k.gemv_mx && a.rows >= 1 && a.rows <= GEMV_MX_ROWS && bt.rows <= GEMV_MX_WIDE_N && a.cols % 8 == 0;
}

// A norm's threadgroup: whole simdgroups, at most 256 threads, no more than n needs.
NSUInteger norm_threads(int64_t n) { return NSUInteger(std::min<int64_t>(256, (n + 31) / 32 * 32)); }

larch_status embed(larch_stream* vs, const larch_tensor* table, const larch_tensor* ids_i32,
                    const larch_tensor* out_f32) {
  return run("embed", [&] {
    const auto checked = cpu::check_embed(sizer(vs), table, ids_i32, out_f32);
    const view t = checked.table, ids = checked.ids, o = checked.out;
    native_weights(t, "embed");
    writable(o);
    const int64_t per_thread = cpu::is_quant(t.dtype) ? 32 : 1;
    each(static_cast<mtl_stream*>(vs), ks(vs).embed[t.dtype], {input(t), input(ids), at(o)},
         ew_args{t.rs, ids.rs, o.rs, 0}, t.cols / per_thread, ids.rows);
  });
}

// rmsnorm and rmsnorm_f32: vv_rmsnorm stores out_dtype.
larch_status rmsnorm_as(const char* op, larch_dtype out_dtype, larch_stream* vs, const larch_tensor* x,
                        const larch_tensor* w, float eps, const larch_tensor* out) {
  return run(op, [&] {
    const auto checked = cpu::check_rmsnorm(sizer(vs), x, w, out, out_dtype);
    const view xv = checked.x, wv = checked.w, o = checked.out;
    writable(o);
    const NSUInteger red = norm_threads(xv.cols);  // vv_rmsnorm's group, whose order the staged kernel sums in
    const id<MTLComputePipelineState> staged =
        out_dtype == LARCH_F32 ? ks(vs).rmsnorm_staged_f32 : ks(vs).rmsnorm_staged;
    if (staged && xv.rows <= RMS_STAGED_ROWS && xv.cols % 4 == 0 && xv.cols <= RMS_STAGED_MAX && xv.off % 16 == 0 &&
        xv.rs % 16 == 0 && red % 32 == 0) {
      const NSUInteger threads = std::max<NSUInteger>(red, NSUInteger((xv.cols / 4 + 31) / 32 * 32));
      groups(static_cast<mtl_stream*>(vs), staged, {input(xv), input(wv), at(o)},
             rms_args{xv.rs, wv.rs, o.rs, u32(xv.cols), u32(red), eps}, xv.rows, threads);
      return;
    }
    groups(static_cast<mtl_stream*>(vs), out_dtype == LARCH_F32 ? ks(vs).rmsnorm_f32 : ks(vs).rmsnorm,
           {input(xv), input(wv), at(o)}, rms_args{xv.rs, wv.rs, o.rs, u32(xv.cols), 1, eps}, xv.rows,
           norm_threads(xv.cols));
  });
}

larch_status rmsnorm(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, float eps,
                      const larch_tensor* out) {
  return rmsnorm_as("rmsnorm", LARCH_F16, vs, x, w, eps, out);
}

larch_status rmsnorm_f32(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, float eps,
                          const larch_tensor* out) {
  return rmsnorm_as("rmsnorm_f32", LARCH_F32, vs, x, w, eps, out);
}

// vv_rope's arguments: ggml's rope_yarn constants, computed as the CPU reference computes them.
rope_args rope_arguments(const cpu::rope_checked& c, const larch_rope_params* p) {
  const view q = c.qk, pos = c.pos, ff = c.freq_factors;
  const int64_t nd = p->n_dims;
  const auto corr_dim = [&](float n_rot) {
    return float(nd) * logf(float(p->n_ctx_orig) / (n_rot * 2 * float(M_PI))) / (2 * logf(p->freq_base));
  };
  const float lo = std::max(0.0f, floorf(corr_dim(p->beta_fast)));
  const float hi = std::min(float(nd - 1), ceilf(corr_dim(p->beta_slow)));
  float mscale = p->attn_factor;
  if (p->ext_factor != 0.0f) mscale *= 1.0f + 0.1f * logf(1.0f / p->freq_scale);
  return rope_args{q.rs, pos.rs, ff.rs, u32(q.shape[1]), u32(q.shape[2]), u32(nd), p->neox ? 1u : 0u,
                   p->freq_factors ? 1u : 0u, powf(p->freq_base, -2.0f / float(nd)), p->freq_scale,
                   p->ext_factor, mscale, lo, hi};
}

larch_status rope(larch_stream* vs, const larch_tensor* qk, const larch_tensor* pos_i32,
                   const larch_rope_params* p) {
  return run("rope", [&] {
    const auto checked = cpu::check_rope(sizer(vs), qk, pos_i32, p);
    const view q = checked.qk, pos = checked.pos, ff = checked.freq_factors;
    writable(q);
    each(static_cast<mtl_stream*>(vs), ks(vs).rope, {at(q), input(pos), input_or(ff, at(pos))},
         rope_arguments(checked, p), p->n_dims / 2, q.shape[1], q.rows);
  });
}

larch_status layernorm(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, const larch_tensor* b_or_null,
                        float eps, const larch_tensor* out) {
  return run("layernorm", [&] {
    const auto checked = cpu::check_layernorm(sizer(vs), x, w, b_or_null, out);
    const view xv = checked.x, wv = checked.w, bv = checked.b, o = checked.out;
    writable(o);
    groups(static_cast<mtl_stream*>(vs), ks(vs).layernorm, {input(xv), input(wv), input_or(bv, at(wv)), at(o)},
           ln_args{xv.rs, wv.rs, bv.rs, o.rs, u32(xv.cols), bv.b ? 1u : 0u, eps}, xv.rows, norm_threads(xv.cols));
  });
}

larch_status rope_multi(larch_stream* vs, const larch_tensor* qk, const larch_tensor* pos_i32,
                         const larch_rope_multi_params* p) {
  return run("rope_multi", [&] {
    const auto checked = cpu::check_rope_multi(sizer(vs), qk, pos_i32, p);
    const view q = checked.qk, pos = checked.pos, ff = checked.freq_factors;
    const larch_rope_params* r = &p->rope;
    const int64_t nd = r->n_dims, pairs = p->mode == LARCH_ROPE_VISION ? nd : nd / 2;
    writable(q);
    // rope's rope_yarn constants, as the CPU reference's yarn computes them.
    const auto corr_dim = [&](float n_rot) {
      return float(nd) * logf(float(r->n_ctx_orig) / (n_rot * 2 * float(M_PI))) / (2 * logf(r->freq_base));
    };
    const float lo = std::max(0.0f, floorf(corr_dim(r->beta_fast)));
    const float hi = std::min(float(nd - 1), ceilf(corr_dim(r->beta_slow)));
    float mscale = r->attn_factor;
    if (r->ext_factor != 0.0f) mscale *= 1.0f + 0.1f * logf(1.0f / r->freq_scale);
    const rope_multi_args a{q.rs, pos.rs, ff.rs, u32(q.shape[2]), u32(pairs), p->mode, r->freq_factors ? 1u : 0u,
                            {p->sections[0], p->sections[1], p->sections[2], p->sections[3]},
                            powf(r->freq_base, -2.0f / float(nd)), r->freq_scale, r->ext_factor, mscale, lo, hi};
    each(static_cast<mtl_stream*>(vs), ks(vs).rope_multi, {at(q), input(pos), input_or(ff, at(pos))}, a, pairs,
         q.shape[1], q.rows);
  });
}

larch_status gelu(larch_stream* vs, const larch_tensor* x, const larch_tensor* out) {
  return run("gelu", [&] {
    const auto checked = cpu::check_gelu(sizer(vs), x, out);
    const view xv = checked.a, o = checked.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).gelu, {input(xv), at(o)}, ew_args{xv.rs, 0, o.rs, 0}, xv.cols, xv.rows);
  });
}

larch_status gelu_erf(larch_stream* vs, const larch_tensor* x, const larch_tensor* out) {
  return run("gelu_erf", [&] {
    const auto checked = cpu::check_gelu(sizer(vs), x, out);
    const view xv = checked.a, o = checked.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).gelu_erf, {input(xv), at(o)}, ew_args{xv.rs, 0, o.rs, 0}, xv.cols,
         xv.rows);
  });
}

larch_status to_f16(larch_stream* vs, const larch_tensor* x, const larch_tensor* out) {
  return run("to_f16", [&] {
    const auto checked = cpu::check_to_f16(sizer(vs), x, out);
    const view xv = checked.a, o = checked.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).to_f16, {input(xv), at(o)}, ew_args{xv.rs, 0, o.rs, 0}, xv.cols, xv.rows);
  });
}

larch_status attn_full(larch_stream* vs, const larch_tensor* q, const larch_tensor* k, const larch_tensor* v,
                        uint32_t seg_len, float scale, const larch_tensor* out) {
  return run("attn_full", [&] {
    const auto checked = cpu::check_attn_full(sizer(vs), q, k, v, seg_len, out);
    const view qv = checked.q, kv = checked.k, vv = checked.v, o = checked.out;
    writable(o);
    const int64_t heads = qv.shape[1], hd = qv.shape[2];
    if (hd != 64 && hd != 72) throw unsupported("attn_full: head_dim other than 64 or 72");
    if (qv.rows > INT32_MAX || heads > 65535) throw unsupported("attn_full: 2^31 rows or 65536 heads or more");
    for (const view* t : {&qv, &kv, &vv, &o})
      if (t->rs % 2) throw unsupported("attn_full: a row stride that is not whole halves");
    const kernels& kk = ks(vs);
    const bool nax = hd == 64 && kk.attn_full_nax;
    const int bq = nax ? 64 : 32, bk = 32, n = int(seg_len);
    // MLX's batch is our segment, its sequence a segment's rows; strides in halves (B, H, L; D = 1).
    const auto strides = [&](const view& t, int64_t (&st)[3]) {
      st[0] = int64_t(seg_len) * int64_t(t.rs / 2), st[1] = hd, st[2] = int64_t(t.rs / 2);
    };
    mlx::steel::AttnParams p{};
    p.B = int(qv.rows / seg_len), p.H = int(heads), p.D = int(hd), p.qL = n, p.kL = n, p.gqa_factor = 1;
    p.scale = scale, p.NQ = (n + bq - 1) / bq, p.NK = (n + bk - 1) / bk, p.NQ_aligned = n / bq, p.NK_aligned = n / bk;
    p.qL_rem = n - p.NQ_aligned * bq, p.kL_rem = n - p.NK_aligned * bk, p.qL_off = 0;
    strides(qv, p.Q_strides), strides(kv, p.K_strides), strides(vv, p.V_strides), strides(o, p.O_strides);
    encode(static_cast<mtl_stream*>(vs), nax ? kk.attn_full_nax : kk.attn_full_sg[hd == 72],
           {input(qv), input(kv), input(vv), at(o)}, p, MTLSizeMake(NSUInteger(p.NQ), NSUInteger(p.H), NSUInteger(p.B)),
           MTLSizeMake(32 * ATTN_FULL_SG, 1, 1), false);
  });
}

// The K split's scratch of the staged and matrix tiles (32-column tiles both): [splits, rows, n] f32 parts and `tiles`
// counters (a column tile's, the matrix tile's a column tile's of each row group; zero between calls), grown on
// demand. Unsplit, both bind the unused binding: the weight buffer from offset 0, read-only so it costs no barrier.
// Offset 0, because validation wants typed buffer offsets aligned and w's may be 2-aligned.
// split_scratch_bytes: part_bytes of parts and counter_bytes of counters, as split_scratch sizes them for one call
// (LARCH_METAL_MX_JOIN's dispatch: its segments' together); none (both the unused binding) where part_bytes is 0.
static std::pair<arg, arg> split_scratch_bytes(mtl_stream* s, const view& w, uint64_t part_bytes,
                                               uint64_t counter_bytes) {
  const arg unused = input(arg{w.b->buf, 0});
  if (!part_bytes) return {unused, unused};
  // Work queued with an old buffer keeps it alive.
  if (part_bytes > s->dev->dev.maxBufferLength) throw std::bad_alloc();
  if (s->st_parts.length < part_bytes) {
    s->st_parts = [s->dev->dev newBufferWithLength:part_bytes options:MTLResourceStorageModePrivate];
    if (!s->st_parts) throw std::bad_alloc();
  }
  if (s->st_counters.length < counter_bytes) {  // the tiles leave them zero; a new buffer starts so
    s->st_counters = [s->dev->dev newBufferWithLength:counter_bytes options:MTLResourceStorageModeShared];
    if (!s->st_counters) throw std::bad_alloc();
    std::memset(s->st_counters.contents, 0, counter_bytes);
  }
  // Written: two split calls never share the counters without a barrier.
  // ponytail: one counter set a stream, so split calls run one after another; a ring of sets if a check
  // step's profile shows the barriers.
  return {arg{s->st_parts, 0, part_bytes}, arg{s->st_counters, 0, counter_bytes}};
}
static std::pair<arg, arg> split_scratch(mtl_stream* s, const view& w, uint32_t splits, int64_t rows, uint64_t n,
                                         uint64_t tiles) {
  if (splits <= 1) return split_scratch_bytes(s, w, 0, 0);
  return split_scratch_bytes(s, w, uint64_t(splits) * uint64_t(rows) * n * 4, tiles * 4);
}

// mmvq_mx's tile for w at x's rows, from `from` rows: nil where it does not take the call (see mmvq_mx).
static id<MTLComputePipelineState> mx_tile(mtl_stream* s, const view& w, const view& x, int64_t from) {
  const bool planes = pl_planes_of(w.dtype) != PL_FORMATS;
  // uint4 headers, word loads (every plane region: 16-byte aligned in a tile from a 16-byte aligned tensor)
  const bool wide_loads = planes || w.dtype == LARCH_Q4_K || w.dtype == LARCH_Q5_K;
  if (x.rows < from || x.rows > MX_MAX_ROWS || w.cols < 32 * MX_SG || w.cols % 32 || (wide_loads && w.off % 16) ||
      x.off % 16 || x.rs % 16)
    return nil;
  const int64_t row_groups = x.rows > MX_GROUP_ROWS ? 2 : 1, each = (x.rows + row_groups - 1) / row_groups;
  const int64_t fragments = (each + MX_ROWS - 1) / MX_ROWS;
  return planes ? s->dev->k.pl_mx[fragments - 1][pl_native_of(w.dtype)] : s->dev->k.mmvq_mx[fragments - 1][w.dtype];
}

// LARCH_METAL_DENSE_SPLASH's matrix tile (vv_nat_mx16_* to vv_nat_mx64_*) at from to MX_MAX_ROWS rows, as Splash's
// bf16Projection picks GgufMatrix on Apple10 for a decode plan of more than GGUF_COLUMN_ROWS (2) rows whose k holds a
// group a simdgroup: mmvq's 3 to 16 rows, quant_gemm's 1 to MX_MAX_ROWS. Its row groups are Splash's matrixRowGroups
// (args.h MX_GROUP_ROWS), its K split Splash's matrixSplits (args.h's mx_splits). False where it does not take the call
// (no tile for the format, rows outside [from, MX_MAX_ROWS], k under 256, a Q4_K or Q5_K w or any x off 16-byte
// alignment: mx_tile answers nil), and the caller's kernels run it.
// On a planes w (LARCH_METAL_DENSE_PLANES) it runs vv_pl_mx*, the same tile on Splash's own layout (pl_dense_takes'
// shapes).
static bool mmvq_mx(mtl_stream* s, const view& w, const view& x, const view& b, const view& o, int64_t from) {
  const id<MTLComputePipelineState> tile = mx_tile(s, w, x, from);
  if (!tile) return false;
  const bool planes = pl_planes_of(w.dtype) != PL_FORMATS;
  const int64_t row_groups = x.rows > MX_GROUP_ROWS ? 2 : 1, each = (x.rows + row_groups - 1) / row_groups;
  const int64_t fragments = (each + MX_ROWS - 1) / MX_ROWS;
  // LARCH_METAL_MX_PAD: the padded kernels read every row of each row group's fragments (row group z from row z
  // fragments MX_ROWS), past x's live rows, so the bytes x's buffer was made with must hold them all (not its length,
  // which whole pages round up: a call whose x ends its buffer keeps the bounded kernels, as their tests have it).
  const id<MTLComputePipelineState> padded = planes ? s->dev->k.pl_mxp[fragments - 1][pl_native_of(w.dtype)]
                                                    : s->dev->k.mmvq_mxp[fragments - 1][w.dtype];
  const uint64_t read_rows = uint64_t(row_groups * fragments * MX_ROWS);
  const bool pad = padded && x.off + (read_rows - 1) * x.rs + uint64_t(w.cols) * 2 <= x.b->bytes;
  const cpu::type_info q = cpu::info(w.dtype);
  const uint32_t n = u32(w.rows), k = u32(w.cols), bits16 = uint32_t(q.bytes * 128 / q.block);
  const uint32_t splits = mx_splits(n, k, bits16, core_count(s, tile));
  const uint64_t tiles = (n + MX_COLS - 1) / MX_COLS;
  const st_args a{{x.rs, w.rs, o.rs, b.rs, u32(x.rows), n, k, b.b ? 1u : 0u, o.dtype == LARCH_F32 ? 1u : 0u, 1.0f,
                   0.0f, 0, 0},
                  splits,
                  0};
  const auto [parts, counters] = split_scratch(s, w, splits, x.rows, n, tiles * uint64_t(row_groups));
  groups(s, pad ? padded : tile, {input(w), input(x), input_or(b, input(arg{w.b->buf, 0})), at(o), parts, counters},
         a, int64_t(tiles), 32 * MX_SG, splits, row_groups);
  return true;
}

// vv_mmvq1_* at x's rows (w's format has one), each row on its own: a threadgroup a row of each column group, or
// under LARCH_METAL_ROW_SHARE from 2 rows, vv_mmvq1r_*'s simdgroups each run their columns for every row.
static void mmvq1_each_row(mtl_stream* s, const view& w, const view& x, const view& b, const view& o, uint32_t c_f32,
                           u32 silu_n = 0) {
  const mm_args a{x.rs, w.rs, o.rs, b.rs, u32(x.rows), u32(w.rows), u32(w.cols), b.b ? 1u : 0u, c_f32, 1.0f, 0.0f, 0,
                  silu_n};
  const int64_t cols = MMVQ1_SG * MMVQ1_NR, col_groups = (w.rows + cols - 1) / cols;
  const id<MTLComputePipelineState> rows = x.rows >= 2 ? s->dev->k.mmvq1r[w.dtype] : nil;
  groups(s, rows ? rows : s->dev->k.mmvq1[w.dtype], {input(w), input(x), input_or(b, at(w)), at(o)}, a,
         rows ? col_groups : col_groups * x.rows, 32 * MMVQ1_SG);
}

// mmvq's dispatch on checked views. add (fused_proj_add, at most 2 rows): o is the f32 residual, and each kernel's
// store_c adds its product rounded to f16 onto it (c_f32 2), vv_add's sum of mmvq's f16 output. silu_n (mmvq_silu, at
// most 2 rows): o's columns below it stored as silu of their f16 value, vv_silu's. The matrix tile (mmvq_mx, 3 rows up)
// stores elsewhere, so it never takes either.
void mmvq_rows(larch_stream* vs, const view& w, const view& x, const view& b, const view& o, bool add = false,
               u32 silu_n = 0) {
  const uint32_t c_f32 = add ? 2u : o.dtype == LARCH_F32 ? 1u : 0u;
  const mm_args a{x.rs, w.rs, o.rs, b.rs, u32(x.rows), u32(w.rows), u32(w.cols), b.b ? 1u : 0u, c_f32, 1.0f, 0.0f, 0,
                  silu_n};
  auto* stream = static_cast<mtl_stream*>(vs);
  // Q8_0 at 1 row, Qwen 4's dense layers (356 calls a step in m18): 43 % of m18's 1-chat decode on mmvq's
  // one-column kernel (#48's profile, M5). From k MMVQ1_Q8_SPLIT_K a threadgroup's simdgroups split k for its
  // MMVQ1_Q8_NR columns; below it each simdgroup takes MMVQ1_Q8_NR of its own.
  if (x.rows == 1 && w.dtype == LARCH_Q8_0) {
    const bool split = w.cols >= MMVQ1_Q8_SPLIT_K;
    const int64_t cols = split ? MMVQ1_Q8_NR : MMVQ1_Q8_SG * MMVQ1_Q8_NR;
    groups(stream, split ? ks(vs).mmvq1_q8_split : ks(vs).mmvq1[w.dtype], {input(w), input(x), input_or(b, at(w)), at(o)},
           a, (w.rows + cols - 1) / cols, 32 * MMVQ1_Q8_SG);
    return;
  }
  if (x.rows == 1 && ks(vs).mmvq1[w.dtype]) {  // m1 decode 24.6 to 26.0 tok/s (M5, 10 Oct)
    mmvq1_each_row(stream, w, x, b, o, c_f32, silu_n);
    return;
  }
  // LARCH_METAL_DENSE_SPLASH from 3 rows; else the kernels below.
  if (!add && !silu_n && mmvq_mx(stream, w, x, b, o, 3)) return;
  // The K-quants from 3 rows (Q3_K from 2): the few-row MMA kernel beat the others at every m1 shape and row count
  // (M5, 10 Oct: 8 rows of 14336 x 4096 Q4_K 473 to 318 us, llama.cpp 319). At 2 rows the shared-x kernel won
  // for Q4_K, Q5_K and Q6_K (Q5_K 12288 x 2048: 140 vs 168 us), but on Q3_K it took 361 us to the MMA kernel's 138
  // (M5, 27 Nov; 8 rows 467 to 139). Q8_0 from 3 rows as the others, where k is whole 64-wide steps (the kernel's);
  // Qwen 4's dense Q8_0 layers took the shared-x and tile kernels 77 and 93 us a call at 4 and 8 rows against the
  // one-row kernel's 45 (M5, 5 Dec).
  // ponytail: Q8_0's threshold copied from the K-quants; measure 2 rows and the big shapes if a model shows them.
  const bool steps = w.dtype != LARCH_Q8_0 || w.cols % 64 == 0;
  if (x.rows >= (w.dtype == LARCH_Q3_K ? 2 : 3) && steps && ks(vs).mmvq_mma[x.rows > 8][w.dtype]) {
    const int64_t cols = 8 * MMVQ_MMA_NT;
    groups(stream, ks(vs).mmvq_mma[x.rows > 8][w.dtype], {input(w), input(x), input_or(b, at(w)), at(o)}, a,
           (w.rows + cols - 1) / cols, 32 * MMVQ_MMA_SG);
    return;
  }
  // The other formats, and 2 rows. Measured on an idle M5, 9 Oct, n 256-128256, rows 1-16. The shared-x
  // kernel (16 columns per threadgroup) beats the others at 2-4 rows, and at 5-7 rows where w is too narrow for
  // the tile kernel, once it has 4 threadgroups per core (n 256 lost, 512 tied, 1024 won). The tile kernel (32
  // columns per threadgroup) wins from 5 rows with 4 threadgroups per core, from 8 rows with 2. Otherwise the
  // one-column kernel.
  // A device whose tile pipeline cannot run 128 threads keeps the others (device_open).
  const id<MTLComputePipelineState> mm = ks(vs).mmvq_mm[x.rows > 8][w.dtype], one = ks(vs).mmvq[w.dtype],
                                    shared = ks(vs).mmvq_ext[x.rows > 4][w.dtype];
  const int64_t cores = core_count(stream, one), tiles = (w.rows + 31) / 32;
  const int64_t shared_groups = (w.rows + 4 * (32 / MMVQ_EXT_NX) - 1) / (4 * (32 / MMVQ_EXT_NX));
  const bool tiled = mm && x.rows >= 5 && tiles >= cores * (x.rows >= 8 ? 2 : 4);
  const bool shared_x = !tiled && x.rows >= 2 && x.rows <= 8 && shared_groups >= cores * 4;
  groups(stream, tiled ? mm : shared_x ? shared : one, {input(w), input(x), input_or(b, at(w)), at(o)}, a,
         tiled ? tiles : shared_x ? shared_groups : x.rows ? (w.rows + 3) / 4 : 0, 128);  // 4 simdgroups each
}

// Splash's column tile on a dense planes w (vv_pl_col_r1, _r2) at x's 1 or 2 rows: the PL_COLUMN_SPLITS simdgroups
// of a threadgroup over one K partition of 32 columns, the partitions Splash's columnSplits (its ColumnLaw: 72
// sixteenths of a bit a core in flight, partitions of at least 512 inputs, at most 8). False where it does not take
// the call (a bias, which it has no store for; x off 16-byte alignment, which it reads 16 bytes at a time).
static bool pl_col_rows(mtl_stream* s, const view& w, const view& x, const view& o) {
  if (x.rows < 1 || x.rows > 2 || x.off % 16 || x.rs % 16) return false;
  const id<MTLComputePipelineState> tile = s->dev->k.pl_col[x.rows - 1];
  const cpu::type_info q = cpu::info(w.dtype);
  const uint32_t n = u32(w.rows), k = u32(w.cols), bits16 = uint32_t(q.bytes * 128 / q.block);
  const uint64_t tiles = n / PL_COLUMN_COLUMNS, cores = core_count(s, tile);
  uint32_t splits = 1;
  while (splits < 8 && tiles * splits * bits16 < 72 * cores && k / (2 * splits) >= 512 && (k / 32) % (2 * splits) == 0)
    splits *= 2;
  const uint32_t fmt = pl_planes_of(w.dtype);
  const pl_offsets at_ = pl_layout(fmt, uint64_t(w.rows), uint64_t(w.cols));
  const pl_column_args a{x.rs, o.rs, u32(x.rows), k, n, fmt, splits, o.dtype == LARCH_F16 ? 1u : 0u, at_.plane1,
                         at_.meta};
  const auto [parts, counters] = split_scratch(s, w, splits, x.rows, n, tiles);
  groups(s, tile, {input(x), input(w), at(o), parts, counters}, a, int64_t(tiles), PL_COLUMN_THREADS, splits);
  return true;
}

// mmvq on a dense planes w (LARCH_METAL_DENSE_PLANES), as Splash's selection runs a decode plan: the column tile at 1
// and 2 rows, the matrix tile from 3 (and at 1 and 2 with a bias). UNSUPPORTED where neither takes it.
static void pl_mmvq(mtl_stream* s, const view& w, const view& x, const view& b, const view& o) {
  pl_dense_takes(s, w, "mmvq");
  if (!x.rows) return;
  if (!b.b && pl_col_rows(s, w, x, o)) return;
  if (!mmvq_mx(s, w, x, b, o, 1)) throw unsupported("mmvq: no planes tile for this row count or alignment");
}

// Whether pl_mmvq runs a planes w that pl_dense_takes at x's rows without a bias, as it picks: the column tile at 1 and
// 2 rows of 16-byte aligned x, else the matrix tile. A fused entry that runs such a w as its mmvq after it has written
// asks first, as larch.h has it refuse a valid call only before it writes anything.
static bool pl_mmvq_takes(mtl_stream* s, const view& w, const view& x) {
  return !x.rows || (x.rows <= 2 && x.off % 16 == 0 && x.rs % 16 == 0) || mx_tile(s, w, x, 1) != nil;
}

larch_status mmvq(larch_stream* vs, const larch_tensor* w_quant, const larch_tensor* x_f16,
                   const larch_tensor* bias_or_null, const larch_tensor* out) {
  return run("mmvq", [&] {
    const auto checked = cpu::check_mmvq(sizer(vs), w_quant, x_f16, bias_or_null, out);
    writable(checked.c);
    auto* s = static_cast<mtl_stream*>(vs);
    if (pl_planes_of(checked.b_t.dtype) != PL_FORMATS) {
      pl_mmvq(s, checked.b_t, checked.a, checked.bias, checked.c);
      s->check = false;
      return;
    }
    s->check = false;
    mmvq_rows(vs, checked.b_t, checked.a, checked.bias, checked.c);
  });
}

// larch.h's quant_gemm on LARCH_METAL_DENSE_SPLASH's matrix tile (mmvq_mx), 1 to MX_MAX_ROWS rows: each weight decoded
// to the f16 larch_dequant gives, times f16 x, summed in f32 (MPP's matmul2d, then the K split's parts in part order).
// UNSUPPORTED where the tile does not take the call (mmvq_mx's limits) or LARCH_METAL_QUANT_GEMM=0, before anything is
// written: the caller keeps dequant + gemm.
larch_status quant_gemm(larch_stream* vs, const larch_tensor* w_quant, const larch_tensor* x_f16,
                        const larch_tensor* bias_or_null, const larch_tensor* out) {
  return run("quant_gemm", [&] {
    const auto checked = cpu::check_quant_gemm(sizer(vs), w_quant, x_f16, bias_or_null, out);
    writable(checked.c);
    auto* s = static_cast<mtl_stream*>(vs);
    if (pl_planes_of(checked.b_t.dtype) != PL_FORMATS) pl_dense_takes(s, checked.b_t, "quant_gemm");
    if (!s->dev->fed.quant_gemm) throw unsupported("LARCH_METAL_QUANT_GEMM=0");
    if (!mmvq_mx(s, checked.b_t, checked.a, checked.bias, checked.c, 1))
      throw unsupported("quant_gemm: no matrix tile for this format, row count or alignment");
    s->check = false;  // as the dequant it stands in for
  });
}

// mmvq's kernels with silu in store_c for the first silu_cols columns: Splash's low step in its down projection's
// epilogue, one dispatch for mmvq then silu, so its bytes. UNSUPPORTED where mmvq would not store through store_c, before
// anything is written: a planes w (its own tiles) and more than 2 rows (the matrix tile from 3), which the caller runs as
// mmvq then silu.
// ponytail: the matrix tile's store has no silu; give it one if Qwen 4's 3-16 row plain steps show the mixes' launches.
larch_status mmvq_silu(larch_stream* vs, const larch_tensor* w_quant, const larch_tensor* x_f16, uint32_t silu_cols,
                        const larch_tensor* out) {
  return run("mmvq_silu", [&] {
    const auto checked = cpu::check_mmvq_silu(sizer(vs), w_quant, x_f16, silu_cols, out);
    native_weights(checked.b_t, "mmvq_silu");
    if (checked.a.rows > 2) throw unsupported("mmvq_silu: more than 2 rows (mmvq's matrix tile stores on its own)");
    writable(checked.c);
    static_cast<mtl_stream*>(vs)->check = false;
    mmvq_rows(vs, checked.b_t, checked.a, checked.bias, checked.c, false, silu_cols);
  });
}

// `rows` rows of v from row r0 (its first dimension's).
view rows_of(const view& v, int64_t r0, int64_t rows) {
  view r = v;
  r.off += uint64_t(r0) * v.rs;
  r.rows = r.shape[0] = rows;
  return r;
}

// mmvq_verify's kernels (below) on x's rows, which are 16-byte aligned all alike.
void verify_rows(larch_stream* vs, const view& w, const view& x, const view& b, const view& o) {
  auto* s = static_cast<mtl_stream*>(vs);
  const bool one_row = s->dev->fed.verify_one_row;
  // Q8_0's vv_mmvq1_q8_0 (llama.cpp's layout, from dev) runs one row a call, not mmvq1_each_row's grid: its rows
  // take the loop below, each on mmvq_rows' one-row Q8_0 route, so each row's bits are a one-row decode's.
  if (one_row && ks(vs).mmvq1[w.dtype] && w.dtype != LARCH_Q8_0) {
    mmvq1_each_row(s, w, x, b, o, o.dtype == LARCH_F32 ? 1u : 0u);
    return;
  }
  const id<MTLComputePipelineState> tile = ks(vs).mmvq_st[x.rows > 16 ? 2 : x.rows > 8][w.dtype];
  const bool wide_loads = w.dtype == LARCH_Q4_K || w.dtype == LARCH_Q5_K;  // uint4 loads of each block
  if (one_row || !tile || w.cols % ST_UNIT || (wide_loads && w.off % 16) || x.off % 16) {
    for (int64_t r = 0; r < x.rows; ++r) mmvq_rows(vs, w, rows_of(x, r, 1), b, rows_of(o, r, 1));
    return;
  }
  const uint32_t n = u32(w.rows), k = u32(w.cols), splits = st_splits(n, k, core_count(s, tile));
  const uint64_t tiles = (n + ST_N - 1) / ST_N;
  const st_args a{{x.rs, w.rs, o.rs, b.rs, u32(x.rows), n, k, b.b ? 1u : 0u, o.dtype == LARCH_F32 ? 1u : 0u, 1.0f,
                   0.0f, 0, 0},
                  splits,
                  1};
  const arg unused = input(arg{w.b->buf, 0});
  const auto [parts, counters] = split_scratch(s, w, splits, x.rows, n, tiles);
  groups(s, tile, {input(w), input(x), input_or(b, unused), at(o), parts, counters}, a, int64_t(tiles), 32, splits);
}

// larch.h's verify GEMV on the staged tile: one kernel at every row count, its K split from the shape and the core
// count alone, so a row's bits never depend on the rows beside it. A drafter's one-row decode runs it too (the engine's
// check steps), which keeps guessed output exact within that mode. A format or shape the tile does not take (Q4_0,
// Q5_0, k not a multiple of ST_UNIT, a Q4_K or Q5_K w or any x off 16-byte alignment) runs one-row mmvq row by row,
// which is row-independent too. UNSUPPORTED without the tile (no Apple GPU family 10), so the engine drops drafters.
// With LARCH_METAL_VERIFY_ONE_ROW=1 every row takes one-row mmvq, the kernel a drafter-off decode's row takes: the
// formats with vv_mmvq1_* all rows in one call, the others a call a row. Then no tile is needed.
larch_status mmvq_verify(larch_stream* vs, const larch_tensor* w_quant, const larch_tensor* x_f16,
                          const larch_tensor* bias_or_null, const larch_tensor* out) {
  return run("mmvq_verify", [&] {
    const auto checked = cpu::check_mmvq_verify(sizer(vs), w_quant, x_f16, bias_or_null, out);
    const view w = checked.b_t, x = checked.a, o = checked.c, b = checked.bias;
    native_weights(w, "mmvq_verify");
    writable(o);
    auto* s = static_cast<mtl_stream*>(vs);
    const bool one_row = s->dev->fed.verify_one_row;
    // Every family-10 device builds every format's tile; Q4_K stands for them.
    if (!one_row && !ks(vs).mmvq_st[0][LARCH_Q4_K])
      throw unsupported("no staged tile (Apple GPU family 10 and the tensor API)");
    s->check = true;
    if (!x.rows) return;
    // The tile takes a 16-byte aligned x. Rows on a stride that is not whole 16 bytes are not all aligned alike, so
    // each takes the route it would alone.
    if (x.rows > 1 && x.rs % 16) {
      for (int64_t r = 0; r < x.rows; ++r) verify_rows(vs, w, rows_of(x, r, 1), b, rows_of(o, r, 1));
      return;
    }
    verify_rows(vs, w, x, b, o);
  });
}

// LARCH_METAL_PROFILE's pairs an expert: copies vv_moe_group's offsets (experts + 1 at lists' start) to the host
// and adds them to moe_hist_rows()[name] when the copy completes. Profiling runs only: it commits a buffer.
static void moe_hist(mtl_stream* s, id<MTLBuffer> lists, uint32_t experts, std::string name) {
  const uint64_t bytes = uint64_t(experts + 1) * 4;
  id<MTLBuffer> h = [s->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!h) return;
  blit(s, lists, 0, h, 0, bytes);
  [current(s) addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    if (cb.status != MTLCommandBufferStatusCompleted) return;
    const uint32_t* g = static_cast<const uint32_t*>(h.contents);
    std::lock_guard<std::mutex> l(profile_lock);
    moe_hist_row& row = moe_hist_rows()[name];
    row.calls += 1;
    for (uint32_t e = 0; e < experts; ++e) {
      const uint64_t c = g[e + 1] - g[e];
      row.pairs += c;
      row.tile_rows += (c + 63) / 64 * 64;
      row.bins[c == 0 ? 0 : c < 32 ? 1 : c < 64 ? 2 : c < 128 ? 3 : c < 256 ? 4 : 5] += 1;
    }
  }];
  commit(s);
}

// LARCH_METAL_PROFILE's per-pair calls at 2 rows or more (check steps and few-row decode): copies the ids to the
// host and adds, per "dtype n x k, R rows" name, the calls, pairs and distinct experts when the copy completes, so
// a kernel that reads each expert once for all its rows can be sized. Profiling runs only: it commits a buffer.
static void pair_hist(mtl_stream* s, const arg& ids, uint64_t rs, uint32_t rows, uint32_t slots, std::string name) {
  const uint64_t bytes = uint64_t(rows - 1) * rs + uint64_t(slots) * 4;
  id<MTLBuffer> h = [s->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!h) return;
  blit(s, ids.buf, ids.off, h, 0, bytes);
  [current(s) addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    if (cb.status != MTLCommandBufferStatusCompleted) return;
    const uint8_t* g = static_cast<const uint8_t*>(h.contents);
    std::vector<int32_t> e;
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t j = 0; j < slots; ++j) e.push_back(reinterpret_cast<const int32_t*>(g + r * rs)[j]);
    const uint64_t pairs = e.size();
    std::sort(e.begin(), e.end());
    const uint64_t distinct = uint64_t(std::unique(e.begin(), e.end()) - e.begin());
    std::lock_guard<std::mutex> l(profile_lock);
    pair_hist_row& row = pair_hist_rows()[name];
    row.calls += 1, row.pairs += pairs, row.distinct += distinct;
  }];
  commit(s);
}

// LARCH_METAL_PROFILE's tile_hist for a staged gate/up step of `rows` rows (ids i32 [rows, slots], dense) over
// `experts`, run in calls of `per` rows whose tiles are tile_rows[i] rows: copies the ids to the host and, when the
// copy completes, adds the tiles each call cut and those one call of all the rows would (one_rows its tile rows).
// Profiling runs only: it commits a buffer.
static void tile_hist(mtl_stream* s, const view& ids, int64_t rows, int64_t slots, int64_t experts, int64_t per,
                      std::vector<uint32_t> tile_rows, uint32_t one_rows, std::string name) {
  const uint64_t bytes = uint64_t(rows * slots) * 4;
  id<MTLBuffer> h = [s->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!h) return;
  blit(s, ids.b->buf, ids.off, h, 0, bytes);
  [current(s) addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    if (cb.status != MTLCommandBufferStatusCompleted) return;
    const int32_t* e = static_cast<const int32_t*>(h.contents);
    std::vector<uint64_t> all(size_t(experts), 0), call(size_t(experts), 0);
    uint64_t tiles = 0, one = 0, distinct = 0;
    for (int64_t r0 = 0, i = 0; r0 < rows; r0 += per, ++i) {
      std::fill(call.begin(), call.end(), 0);
      for (int64_t p = r0 * slots; p < std::min(rows, r0 + per) * slots; ++p)
        if (e[p] >= 0 && e[p] < experts) ++call[size_t(e[p])], ++all[size_t(e[p])];
      for (const uint64_t c : call) tiles += (c + tile_rows[size_t(i)] - 1) / tile_rows[size_t(i)];
    }
    for (const uint64_t c : all) one += (c + one_rows - 1) / one_rows, distinct += c ? 1 : 0;
    std::lock_guard<std::mutex> l(profile_lock);
    tile_hist_row& row = tile_hist_rows()[name];
    row.steps += 1, row.calls += tile_rows.size(), row.pairs += uint64_t(rows * slots), row.distinct += distinct;
    row.tiles += tiles, row.tiles_one += one;
  }];
  commit(s);
}

// The stream's moe_scratch, grown to at least `bytes` (work queued with the old one keeps it alive).
id<MTLBuffer> moe_scratch(mtl_stream* s, uint64_t bytes) {
  if (s->moe_scratch.length < bytes) {
    if (bytes > s->dev->dev.maxBufferLength) throw std::bad_alloc();  // the validation layer aborts past it
    s->moe_scratch = [s->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (!s->moe_scratch) throw std::bad_alloc();
  }
  return s->moe_scratch;
}

// The plane format (planes_abi.h) of a dtype the staged passes decode, or PL_FORMATS.
uint32_t pl_format_of(larch_dtype t) {
  switch (t) {
    case LARCH_Q3_K: return PL_Q3K;
    case LARCH_Q4_K: return PL_Q4K;
    case LARCH_Q5_K: return PL_Q5K;
    case LARCH_Q6_K: return PL_Q6K;
    case LARCH_Q8_0: return PL_Q80;
    default: return PL_FORMATS;
  }
}

// Whether LARCH_METAL_MOE_STAGED_ROWS's passes take mmvq_id's call of w (no bias) on x and ids into o: its rows (up
// to 32, an engine check step's call), a format they decode, k whole gathers of 256 inputs, n whole down tiles of
// 64 columns, at most PL_GROUP_MAX_PAIRS routes and 512 experts, and the layouts they address: dense ids, x rows on
// 16 bytes (dense per slot), o's routes dense unless weighted, and Q4_K and Q5_K on 16 bytes (their blocks load 16
// bytes at a time).
bool staged_fits(const mtl_stream* s, const view& w, const view& x, const view& ids, const view& o, bool weighted) {
  const uint32_t from = s->dev->fed.moe_staged_rows;
  const int64_t slots = ids.cols, n = o.shape[o.ndim - 1], k = w.cols;
  const uint64_t elem = o.dtype == LARCH_F32 ? 4 : 2;
  const bool wide = w.dtype == LARCH_Q4_K || w.dtype == LARCH_Q5_K;
  return from && x.rows >= int64_t(from) && x.rows <= 32 && pl_format_of(w.dtype) != PL_FORMATS && k % 256 == 0 &&
         n % 64 == 0 && x.rows * slots <= int64_t(PL_GROUP_MAX_PAIRS) && w.rows / n <= MOE_ROUTE_MAX &&
         ids.rs == uint64_t(slots) * 4 && x.off % 16 == 0 && x.rs % 16 == 0 &&
         (x.ndim == 2 || x.rs == uint64_t(slots * k) * 2) && (weighted || o.rs == uint64_t(slots * n) * elem) &&
         !(wide && w.off % 16);
}

// The staged planes passes' tile for a call of `rows` rows and `pairs` routes over `experts`, as Splash's selectMoe
// picks its expert tiles: 9 to 16 rows (a check step's) take 16-row tiles, an expert taking at most a route a row, so
// each expert's routes are one tile and its weights read once (8-row tiles read them again for each further 8); at
// most a route an expert, 8; routes averaging the device's wide-tile routes an expert or more (pl_wide_routes: an M5
// Pro's long prompt chunks), 64; else 32. LARCH_METAL_PL_TILE_ROWS forces a size; one whose passes did not build takes
// the next smaller. The index i of kernels::pl_st_gu, tiles of 8 << i rows.
int pl_tile(const mtl_stream* s, int64_t rows, int64_t pairs, int64_t experts) {
  const mtl_device* d = s->dev;
  const int64_t wide = d->pl_wide_routes;
  const uint32_t want = d->fed.pl_tile_rows             ? d->fed.pl_tile_rows
                        : rows > 8 && rows <= 16          ? 16u
                        : pairs <= experts                ? 8u
                        : wide && pairs >= wide * experts ? 64u
                                                          : 32u;
  int i = want == 64 ? 3 : want == 32 ? 2 : want == 16 ? 1 : 0;
  while (i > 0 && !d->k.pl_st_gu[i]) --i;
  return i;
}

// LARCH_METAL_MOE_STAGED_ROWS's passes on a call staged_fits takes, u up's weights for fused_moe_gate_up's activation
// (else null): vv_pl_moe_group cuts each expert's (row, slot) routes into tiles of up to 8 (planes weights: pl_tile's
// rows), vv_pl_moe_gather copies the tiles' x rows into grouped order (tile rows past the last, of which a last tile's
// matmul reads up to tile rows - 1), then the gate/up pass stores each route's activation, or the down pass its sums,
// at the route's row of o (f16 or f32 as o is). The passes' grids hold pl_max_tiles tiles, not `pairs`, so a prompt
// chunk's passes launch no thousands of empty threadgroups. Weighted
// (wt), the down pass's f32 sums go to scratch [pairs, n] and vv_moe_reduce adds them by weight in ascending slot
// order (a: mmvq_id's arguments), as ROW_SHARE's weighted route does; with sums_out, the reduce is left to the caller
// and *sums_out is those sums (LARCH_METAL_MOE_TAIL_REDUCE). LARCH_METAL_MOE_KEEP: a gate/up pass (each chunk of a
// prompt step's too) groups into the stream's moe_keep and stores its activation there in grouped order too; a down
// pass over exactly that activation (a chunk of s->kept) skips its grouping and gather and reads them.
// One K partition: the 2-partition passes asked 33,792 bytes of threadgroup memory on the M5 (limit 32,768), and
// Splash measured them 0-8% apart (gguf-moe partitions). Planes weights (moe_planes) take the planes passes, args'
// plane1 and meta pl_layout's tile-relative offsets; GGUF rows the native passes, plane1 their row bytes.
// LARCH_METAL_MOE_SHARED: the shared expert's tiles in a staged pass (pl_moe_args' sh_* note), past the routed ones: x
// its input rows, read in place (f16 [rows, k], k halves a row, sh_room's rows readable past the last); w its gate
// (gate/up) or down weights and up its up, planes of one format, n rows of k; o its activation (gate/up: f16 [rows,
// n]). The down pass's f32 sums of its rows follow the routed ones in the sums the caller takes (sums_out).
struct sh_pass {
  view x, w, up, o;
};

// Whether sh's x holds the rows a staged pass's last shared tile reads past its live rows (64, the widest tile's).
static bool sh_room(const view& x) {
  return x.off + uint64_t(x.rows + 63) * x.rs + uint64_t(x.cols) * 2 <= x.b->bytes;
}

// Whether a staged pass of the routed planes weights rw (n rows an expert, of k) over x's rows, `slots` routes a row,
// takes the shared expert's weights w (and up, gate/up) on x in its own tiles (sh_pass): under LARCH_METAL_MOE_SHARED,
// at 3 rows or more in one call's routes, w planes of n rows of k (up of w's format and shape), x f16 of k halves a
// row with sh_room, 16-byte aligned. Else its callers run the shared expert as its ops.
static bool sh_takes(const mtl_stream* s, const view& w, const view* up, const view& x, const view& rw, int64_t n,
                     int64_t slots) {
  const int64_t k = rw.cols;
  return s->dev->fed.moe_shared && s->dev->k.pl_st_gu[0] && pl_planes_of(rw.dtype) != PL_FORMATS &&
         pl_planes_of(w.dtype) != PL_FORMATS && w.rows == n && w.cols == k && w.off % 16 == 0 &&
         (!up || (up->dtype == w.dtype && up->rows == w.rows && up->cols == k && up->off % 16 == 0)) &&
         x.dtype == LARCH_F16 && x.ndim == 2 && x.cols == k && x.rs == uint64_t(k) * 2 && x.off % 16 == 0 &&
         x.rows >= 3 && x.rows * slots <= int64_t(s->dev->fed.moe_group_pairs) && sh_room(x);
}

// vv_pl_moe_group's arguments for `pairs` routes over `experts` in tiles of tile_rows, a column tile where an expert
// has at most 2 routes, writing no grids (LARCH_METAL_MOE_EXACT_GRID's pl_group_args::grids).
pl_group_args pl_grouping(uint32_t pairs, uint32_t experts, uint32_t tile_rows) {
  pl_group_args g = {};
  g.pairs = pairs, g.experts = experts, g.tile_rows = tile_rows, g.column_rows = 2;
  return g;
}

// mmvq_id_mixed's places on planes (LARCH_STORE_PLANES): a's split and cold (id_args', expert_at's) as the planes
// passes take them (pl_moe_args' cold): experts from split on read cold - split experts' bytes further into w, so
// expert e >= split starts cold + (e - split) experts' bytes past w, as expert_at places it. Nothing outside the store.
void pl_cold(pl_moe_args& p, const id_args& a, const view& w) {
  if (!a.split) return;
  const uint64_t expert = uint64_t(a.n) * w.rs, before = uint64_t(a.split) * expert;
  if (a.cold < before) throw unsupported("mmvq_id_mixed: cold experts before the hot slots' end");
  p.split = a.split;
  p.cold = a.cold - before;
}

// mmvq_id_mixed's places (mmvq_id_mixed below): w binds every hot and cold slot's bytes (w_hot's start to w_cold's
// end), ids vv_moe_remap's places (ids_rs apart), cold w_cold's bytes past w_hot, experts the table's (the one tensor
// mmvq_id would read), places the hot and cold slots, split the hot ones; table its i32 entries, table_rs apart.
struct id_mixed {
  arg w, ids, table;
  uint64_t ids_rs, cold, table_rs;
  int64_t experts, places;
  uint32_t split;
};

// An expert pass's weights binding: w's rows, and with a cold part (mmvq_id_mixed on planes) every byte up to its last
// slot, which lies past a gap that w's own rows would not reach.
arg experts_of(const view& w, const id_args& a) {
  arg r = input(w);
  if (a.split) r.len = std::max(r.len, a.cold + (uint64_t(w.rows) - uint64_t(a.split) * a.n) * w.rs);
  return r;
}

// m (mmvq_id_mixed, GGUF rows): ids are the table's experts, which the grouping cuts into tiles as mmvq_id's on one
// tensor of them does, then points each tile at its expert's place (pl_group_args::remap) in w, the view of every
// place; the passes bind m's w, whose range holds the cold slots past a gap that w's places alone would not reach.
void moe_staged(mtl_stream* s, const view& w, const view* u, const view& x, const view& ids, const view& wt,
                const view& o, const id_args& a, arg* sums_out = nullptr, const sh_pass* sh = nullptr,
                const id_mixed* m = nullptr) {
  writable(o);
  // mmvq_id_mixed's places, on planes or GGUF rows (the passes' cold offset reads either): a layout pl_cold refuses
  // is refused here, before anything is kept or encoded.
  pl_moe_args p = {};
  pl_cold(p, a, w);
  const kernels& kk = s->dev->k;
  const bool weighted = wt.b != nullptr;
  const int64_t slots = ids.cols, n = o.shape[o.ndim - 1], k = w.cols, pairs = x.rows * slots,
                experts = m ? m->experts : w.rows / n;
  const bool planes = pl_planes_of(w.dtype) != PL_FORMATS;
  const arg wb = m ? m->w : experts_of(w, a);  // the weights' binding, which covers the cold slots past the gap
  const int tile = planes ? pl_tile(s, x.rows, pairs, experts) : 0;
  const uint32_t tile_rows = 8u << tile, max_tiles = pl_max_tiles(u32(pairs), u32(experts), tile_rows);
  // LARCH_METAL_MOE_IN_PLACE: a planes gate/up pass of at most 16 rows and at most its tiles' rows reads x's rows in
  // place (pl_moe_args::in_place) and skips the gather; each staged tile's matmul of `matmul` rows (pl_live_rows' 8 or
  // 16 for x's rows) holds every row of x and reads x up to that row, which x's buffer must hold (rows past x's give
  // sums no route keeps).
  const uint64_t matmul = x.rows <= 8 ? 8 : 16;
  const bool in_place = u && planes && s->dev->fed.moe_in_place && x.ndim == 2 && x.dtype == LARCH_F16 &&
                        x.rows <= 16 && x.rows <= int64_t(tile_rows) && x.rs == uint64_t(k) * 2 &&
                        x.off + matmul * x.rs <= x.b->bytes;
  const int64_t sh_rows = sh ? sh->x.rows : 0;  // LARCH_METAL_MOE_SHARED: the shared expert's rows, after the routes
  const uint32_t sh_tiles = u32((sh_rows + tile_rows - 1) / tile_rows);
  // LARCH_METAL_MOE_EXACT_GRID: the planes passes launch from the pl_moe_grids the grouping writes past its tiles.
  const bool exact = planes && s->dev->fed.moe_exact_grid;
  const uint64_t tiles = uint64_t(pairs) * sizeof(pl_moe_tile) + (exact ? sizeof(pl_moe_grids) : 0),
                 routes = (uint64_t(pairs) * 4 + 15) / 16 * 16,
                 grouped = (uint64_t(pairs) + tile_rows) * uint64_t(k) * 2,
                 sums = weighted ? uint64_t((pairs + sh_rows) * n) * 4 : 0;
  // LARCH_METAL_MOE_KEEP: a down pass over an activation a gate/up pass kept (x is that pass's out, [rows, slots, k]
  // from the same ids, its tiles), whose grouping and grouped rows moe_keep already holds.
  auto& kept = s->kept.chunks;
  const auto same = [&](const mtl_stream::kept_route& c) {
    return x.ndim == 3 && (__bridge const void*)x.b->buf == c.act_buf && x.off == c.act_off && x.rs == c.act_rs &&
           x.rows == c.rows && slots == c.slots && k == c.n && experts == c.experts && tile == c.tile &&
           planes == c.planes && (__bridge const void*)ids.b->buf == c.ids_buf && ids.off == c.ids_off &&
           ids.rs == c.ids_rs;
  };
  mtl_stream::kept_route kr;
  bool reuse = false;
  // A kept plan's tiles name the gate/up call's experts as w's rows, never remapped: a mixed call plans its own.
  if (!u && !m)
    for (size_t i = 0; i < kept.size() && !reuse; ++i)
      if (same(kept[i])) {
        kr = kept[i];
        kept.erase(kept.begin() + ptrdiff_t(i));
        reuse = true;
      }
  // A gate/up pass keeps its activation for the down pass that follows (fused_moe_gate_up's out: route order, dense).
  const bool keep = u && s->dev->fed.moe_keep && o.dtype == LARCH_F16 && o.ndim == 3 &&
                    o.rs == uint64_t(slots * n) * 2 && n % 256 == 0;
  // Any staged call but a kept chunk's down drops the others, unless it is the next chunk of the same gate/up call
  // (its activation and ids start where the last kept chunk's end).
  const bool next = keep && !kept.empty() && kept.back().act_buf == (__bridge const void*)o.b->buf &&
                    kept.back().act_end == o.off && kept.back().ids_buf == (__bridge const void*)ids.b->buf &&
                    kept.back().ids_end == ids.off;
  if (!reuse && !next) {
    kept.clear();
    s->kept.used = 0;
  }
  const uint64_t kept_act = keep ? (uint64_t(pairs) + tile_rows) * uint64_t(n) * 2 : 0,
                 kept_bytes = (tiles + routes + kept_act + 255) / 256 * 256;
  if (keep && (!s->moe_keep || s->moe_keep.length < s->kept.used + kept_bytes)) {
    const uint64_t len = std::max<uint64_t>(2 * (s->kept.used + kept_bytes), s->moe_keep.length);
    @autoreleasepool {
      s->moe_keep = [s->dev->dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    }
    if (!s->moe_keep) throw std::bad_alloc();
    s->kept.used = 0;  // the chunks kept so far hold the old buffer
  }
  const uint64_t base = keep ? s->kept.used : reuse ? kr.base : 0;
  id<MTLBuffer> scratch = moe_scratch(s, tiles + routes + (reuse ? 0 : grouped) + sums);
  id<MTLBuffer> plan = keep ? s->moe_keep : reuse ? kr.buf : scratch;  // the tiles and routes, the same layout
  const arg tl{plan, base, tiles}, rt{plan, base + tiles, routes},
      xg = reuse ? arg{kr.buf, kr.act_at, grouped} : arg{scratch, tiles + routes, grouped},
      part{scratch, tiles + routes + (reuse ? 0 : grouped), sums};
  // A grid of the plan's pl_moe_grids (exact), past its `pairs` tiles: field, pl_moe_grids' offset of the entry.
  const auto grid = [&](uint64_t field) {
    return input(arg{plan, base + uint64_t(pairs) * sizeof(pl_moe_tile) + field, 16});
  };
  if (!reuse) {
    pl_group_args ga = pl_grouping(u32(pairs), u32(experts), tile_rows);
    ga.scatter = s->dev->fed.moe_group_scatter ? 1u : 0u;
    if (exact) {
      ga.grids = 1;
      ga.gather_parts = u32(k / 256);
      ga.pass_columns = u32(u ? n / 32 : n / 64);
      ga.down_columns = u32(k / 64);  // the kept down pass's: this gate/up call's k is that pass's n
      ga.sh_tiles = sh_tiles;
    }
    if (m) {
      ga.remap = 1;
      ga.split = m->split;
      ga.table_rs = u32(m->table_rs);
    }
    groups(s, kk.moe_st_group, {input(ids), tl, rt, m ? m->table : input(ids)}, ga, 1, 256);
    p.x_rs = x.ndim == 3 ? uint64_t(k) * 2 : x.rs;  // x per slot: route r slots + j is x's row r slots + j
    p.k = u32(k);
    p.slots = x.ndim == 3 ? 1u : u32(slots);
    p.tiles = max_tiles;
    if (!in_place && exact)
      groups_indirect(s, kk.moe_st_gather, {input(x), input(tl), input(rt), xg}, p,
                      grid(offsetof(pl_moe_grids, gather)), 256);
    else if (!in_place)
      groups(s, kk.moe_st_gather, {input(x), input(tl), input(rt), xg}, p, max_tiles, 256, k / 256);
  }
  p.k = u32(k);
  p.tiles = max_tiles;
  p.out_rs = uint64_t(n) * ((weighted || o.dtype == LARCH_F32) ? 4 : 2);
  p.n = u32(n);
  p.fmt = planes ? pl_planes_of(w.dtype) : pl_format_of(w.dtype);
  p.slots = u32(slots);
  p.weighted = (!weighted && o.dtype == LARCH_F16) ? 2u : 0u;  // the down pass's f16 store
  p.plane1 = w.rs;  // the GGUF rows' bytes (planes_abi.h's native note)
  if (planes) {
    const pl_offsets l = pl_layout(p.fmt, uint64_t(w.rows), uint64_t(k));
    p.plane1 = l.plane1, p.meta = l.meta;
  }
  p.sh_first = exact ? 1u : 0u;  // the shared tiles before the routed ones, which the live grids end at
  // A pass of `columns` threadgroups a tile: over the live tiles from the plan's grid entry `live` where there is one
  // (exact), else over pl_max_tiles' grid.
  const auto pass = [&](id<MTLComputePipelineState> pso, std::initializer_list<arg> bufs, const arg* live,
                        int64_t columns) {
    if (live) groups_indirect(s, pso, bufs, p, *live, 64);
    else groups(s, pso, bufs, p, columns, 64, max_tiles + sh_tiles);
  };
  if (sh) {  // planes only (the callers' test)
    p.sh_tiles = sh_tiles;
    p.sh_rows = u32(sh_rows);
    p.sh_fmt = pl_planes_of(sh->w.dtype);
    const pl_offsets l = pl_layout(p.sh_fmt, uint64_t(sh->w.rows), uint64_t(k));
    p.sh_plane1 = l.plane1, p.sh_meta = l.meta;
    if (u) {
      const pl_offsets lu = pl_layout(p.sh_fmt, uint64_t(sh->up.rows), uint64_t(k));
      p.sh_up_plane1 = lu.plane1, p.sh_up_meta = lu.meta;
      p.sh_out_rs = sh->o.rs;
    } else {
      p.sh_out_at = uint64_t(pairs * n) * 4;
    }
  }
  if (u) {
    p.up_plane1 = u->rs;
    if (planes) {
      const pl_offsets l = pl_layout(p.fmt, uint64_t(u->rows), uint64_t(k));
      p.up_plane1 = l.plane1, p.up_meta = l.meta;
    }
    const arg ka = keep ? arg{s->moe_keep, base + tiles + routes, kept_act} : at(o);  // unkept: o, never stored to
    p.keep = keep ? 1u : 0u;
    p.in_place = in_place ? u32(x.rows) : 0u;
    const arg xs = in_place ? input(x) : input(xg);  // the routed tiles' rows: x in place, or the gathered rows
    // Without shared tiles their four bindings repeat ones the pass already has, unread.
    const arg gu_grid = grid(offsetof(pl_moe_grids, pass));
    pass(planes ? kk.pl_st_gu[tile] : kk.moe_st_gu,
         {xs, wb, input(*u), input(tl), input(rt), at(o), ka, sh ? input(sh->x) : xs,
          sh ? input(sh->w) : wb, sh ? input(sh->up) : input(*u), sh ? at(sh->o) : ka},
         exact ? &gu_grid : nullptr, n / 32);
    if (keep) {
      mtl_stream::kept_route c;
      c.planes = planes;
      c.act_buf = (__bridge const void*)o.b->buf;
      c.act_off = o.off;
      c.act_end = o.off + uint64_t(o.rows) * o.rs;
      c.act_rs = o.rs;
      c.ids_buf = (__bridge const void*)ids.b->buf;
      c.ids_off = ids.off;
      c.ids_end = ids.off + uint64_t(ids.rows) * ids.rs;
      c.ids_rs = ids.rs;
      c.rows = x.rows, c.slots = slots, c.n = n, c.experts = experts, c.tile = tile;
      c.buf = s->moe_keep;
      c.base = base;
      c.act_at = base + tiles + routes;
      c.grids = exact;
      c.down_columns = u32(k / 64);
      c.sh_tiles = sh_tiles;
      kept.push_back(c);
      s->kept.used = base + kept_bytes;
    }
    return;
  }
  // The down pass's grid: its own grouping's pass entry, or a kept gate/up plan's down entry where that holds this
  // pass's columns and shared tiles (else pl_max_tiles' grid, on which sh_first places the shared tiles alike).
  const bool down_live = exact && (!reuse || (kr.grids && kr.down_columns == u32(n / 64) && kr.sh_tiles == sh_tiles));
  const arg down_grid = grid(reuse ? offsetof(pl_moe_grids, down) : offsetof(pl_moe_grids, pass));
  pass(planes ? kk.pl_st_down[tile] : kk.moe_st_down,
       {input(xg), wb, input(tl), input(rt), weighted ? part : at(o), sh ? input(sh->x) : input(xg),
        sh ? input(sh->w) : wb},
       down_live ? &down_grid : nullptr, n / 64);
  if (weighted && sums_out) {  // the caller adds them by weight itself (fused_moe_down's tail)
    *sums_out = part;
    return;
  }
  if (weighted) each(s, kk.moe_reduce, {input(part), input(wt), at(o)}, a, n, x.rows);
}

// LARCH_METAL_EXPERT_PLANES: mmvq_id's call (u null, no bias) or fused_moe_gate_up's (u up's weights, the same planes
// dtype) on planes weights, which no other kernel reads, so a call the passes cannot take is UNSUPPORTED (the loader
// converts only experts of k whole 256-input gathers, n whole 64-row tiles and at most 512 experts). Calls of 1 or 2
// rows take the column passes (vv_pl_moe_gu_r2_k1, vv_pl_moe_down_r2_k1: each expert's routes in tiles of 2 that read
// its weights once, then vv_moe_reduce when weighted), the planes path metal_perf pl-id timed there (7 Dec, M5, q36
// shapes: ~150 us a layer at 1 row and 1.3-1.5x today's at 2, against ~87 us on today's per-pair GGUF kernels); a down
// pass reads x a route a row, so mmvq_id on one x row a row of several slots takes the staged passes, whose tiles of at
// most 2 routes run that column tile too. 3 rows or more take the staged passes (moe_staged) as Splash runs its check
// rows and prompt chunks, on pl_tile's tiles, in calls of at most LARCH_METAL_MOE_GROUP_PAIRS routes (default 8192: a
// q36 chunk of 2,048 rows in 2 calls of 1,024, each reading the experts it routes to again). On 8-row tiles in calls of
// 1024 routes, q36's prompt steps ran 16-21% slower than on the GGUF kernels (M5), each expert's weights read once per
// 8 of a call's routes (LARCH_METAL_PL_TILE_ROWS=8 keeps those tiles, in the larger calls). ponytail: Splash's int8
// prefill passes are not ported; port them if a prompt step still loses to the GGUF kernels.
void moe_planes(mtl_stream* s, const view& w, const view* u, const view& x, const view& ids, const view& wt,
                const view& o, const id_args& a, const sh_pass* sh = nullptr) {
  const kernels& kk = s->dev->k;
  if (!kk.pl_st_gu[0])
    throw unsupported("planes weights need LARCH_METAL_EXPERT_PLANES=1, macOS 26.4, Apple GPU family 10 and the "
                      "tensor API");
  writable(o);
  const bool weighted = wt.b != nullptr;
  const int64_t slots = ids.cols, n = o.shape[o.ndim - 1], k = w.cols;
  const uint64_t elem = o.dtype == LARCH_F32 ? 4 : 2;
  const uint32_t fmt = pl_planes_of(w.dtype);
  // staged_fits' layouts, and the planes' 16-byte parts from a 16-byte w.
  if (n <= 0 || k % 256 || n % 64 || w.rows % n || w.rows / n > MOE_ROUTE_MAX || slots > int64_t(PL_GROUP_MAX_PAIRS) ||
      ids.rs != uint64_t(slots) * 4 || x.off % 16 || x.rs % 16 || (x.ndim == 3 && x.rs != uint64_t(slots * k) * 2) ||
      (!weighted && o.rs != uint64_t(slots * n) * elem) || w.off % 16 ||
      (u && (u->dtype != w.dtype || u->rows != w.rows || u->off % 16)))
    throw unsupported("planes experts: a shape or layout the planes passes do not take");
  if (!x.rows) return;
  if (x.rows <= 2 && x.rows * slots <= int64_t(PL_GROUP_MAX_PAIRS) && (u || x.ndim == 3 || slots == 1)) {
    const int64_t pairs = x.rows * slots;
    const uint64_t tiles = uint64_t(pairs) * sizeof(pl_moe_tile), routes = (uint64_t(pairs) * 4 + 15) / 16 * 16,
                   sums = weighted ? uint64_t(pairs * n) * 4 : 0;
    id<MTLBuffer> scratch = moe_scratch(s, tiles + routes + sums);
    const arg tl{scratch, 0, tiles}, rt{scratch, tiles, routes}, part{scratch, tiles + routes, sums};
    groups(s, kk.moe_st_group, {input(ids), tl, rt, input(ids)}, pl_grouping(u32(pairs), u32(w.rows / n), 2), 1,
           256);
    pl_moe_args p = {};
    p.x_rs = x.ndim == 3 ? uint64_t(k) * 2 : x.rs;  // the gate/up pass reads row route / slots, the down pass route
    p.out_rs = uint64_t(n) * ((weighted || o.dtype == LARCH_F32) ? 4 : 2);
    p.n = u32(n);
    p.k = u32(k);
    p.fmt = fmt;
    p.slots = x.ndim == 3 ? 1u : u32(slots);
    p.tiles = u32(pairs);
    p.weighted = (!weighted && o.dtype == LARCH_F16) ? 2u : 0u;  // the down pass's f16 store
    const pl_offsets lw = pl_layout(fmt, uint64_t(w.rows), uint64_t(k));
    p.plane1 = lw.plane1, p.meta = lw.meta;
    pl_cold(p, a, w);
    if (u) {
      const pl_offsets lu = pl_layout(fmt, uint64_t(u->rows), uint64_t(k));
      p.up_plane1 = lu.plane1, p.up_meta = lu.meta;
      groups(s, kk.pl_gu, {input(x), experts_of(w, a), input(*u), input(tl), input(rt), at(o)}, p, n / 32, 64, pairs);
      return;
    }
    groups(s, kk.pl_down, {input(x), experts_of(w, a), input(tl), input(rt), weighted ? part : at(o)}, p, n / 64, 64,
           pairs);
    if (weighted) each(s, kk.moe_reduce, {input(part), input(wt), at(o)}, a, n, x.rows);
    return;
  }
  const int64_t per = int64_t(s->dev->fed.moe_group_pairs) / slots;
  if (u && s->dev->fed.profile && s->profiled) {  // the reread factor of these calls (tile_hist)
    const int64_t experts = w.rows / n;
    std::vector<uint32_t> tr;
    for (int64_t r0 = 0; r0 < x.rows; r0 += per) {
      const int64_t r = std::min(per, x.rows - r0);
      tr.push_back(8u << pl_tile(s, r, r * slots, experts));
    }
    const int64_t r = x.rows;
    const char* bucket = r <= 16 ? "3-16" : r <= 512 ? "17-512" : r <= 1024 ? "513-1024" : r <= 2048 ? "1025-2048"
                                                                                                     : "2049+";
    tile_hist(s, ids, r, slots, experts, per, std::move(tr), 8u << pl_tile(s, r, r * slots, experts),
              "fmt " + std::to_string(fmt) + " " + std::to_string(n) + "x" + std::to_string(k) + ", " + bucket +
                  " rows");
  }
  for (int64_t r0 = 0; r0 < x.rows; r0 += per) {
    const int64_t r = std::min(per, x.rows - r0);
    id_args ar = a;
    ar.rows = u32(r);
    // sh: one call (fused_moe_gate_up_shared's test: 3 rows or more, one call's routes).
    moe_staged(s, w, u, rows_of(x, r0, r), rows_of(ids, r0, r), weighted ? rows_of(wt, r0, r) : wt,
               rows_of(o, r0, r), ar, nullptr, sh);
  }
}

// Q3_K and Q6_K blocks of 64 pairs an expert take the 64 x 32 grouped tile.
static bool tall_tile(larch_dtype t) { return t == LARCH_Q3_K || t == LARCH_Q6_K; }

// Whether mmvq_id runs these pairs one at a time on a GGUF w, rather than grouped by expert: fused_moe_gate_up asks
// too, so that it takes the kernel its sequence would.
// ponytail: grouped only up to k = 1024 MOE_GROUP_T (qwen3moe's 2048); raise MOE_GROUP_T when a model's k does.
// Drafter mode runs per pair at any other row count, 1-row decode included, so a row's bits never depend on the
// rows beside it (the engine's check steps send up to 32 rows a call).
// The tiles walk k in steps (any width). tall_tile's formats fall to the simdgroup tile or mmvq_id_grouped without
// their 64 x 32 tile, so they count only with one of those two.
static bool id_per_pair(const mtl_stream* s, larch_dtype t, int64_t k, int64_t experts, int64_t pairs) {
  const kernels& kk = s->dev->k;
  const bool tiled = (kk.mmvq_id_mm[0][t] && (!tall_tile(t) || kk.mmvq_id_mm[1][t])) || kk.mmvq_id_mm_sg[t];
  return s->check || pairs < MOE_GROUP_PAIRS * experts || experts > MOE_ROUTE_MAX ||
         (k > 1024 * MOE_GROUP_T && !tiled);
}

// mmvq_id_mixed's id_mixed (above moe_staged) for mmvq_id's kernels: experts (the table's) picks the kernels as
// mmvq_id picks them on one tensor of that many experts; places sizes the grouped kernels' lists.
// 4 simdgroups per threadgroup over w's columns, by (row, slot) pairs, or by rows when weighted. m: mmvq_id_mixed's
// places, null for mmvq_id.
static void id_run(larch_stream* vs, const cpu::mmvq_id_checked& c, const id_mixed* m) {
  const view w = c.w, x = c.x, ids = c.ids, b = c.bias, wt = c.weights, o = c.out;
  writable(o);
  const int64_t slots = ids.cols, n = o.shape[o.ndim - 1];
  // The shader indexes rows (expert * n + column), k, slots and (row, slot) pairs in 32 bits.
  if (w.rows > UINT32_MAX || w.cols > UINT32_MAX || slots > UINT32_MAX || x.rows * slots > int64_t(UINT32_MAX))
    throw unsupported("mmvq_id: a dimension or rows x slots of 2^32 or more");
  const bool weighted = wt.b != nullptr;
  const uint64_t elem = o.dtype == LARCH_F32 ? 4 : 2;
  const int64_t experts = m ? m->experts : w.rows / n, places = m ? m->places : experts, pairs = x.rows * slots;
  const arg wa = m ? m->w : input(w), ida = m ? m->ids : input(ids);
  const uint64_t ids_rs = m ? m->ids_rs : ids.rs;
  const id_args a{x.rs, x.ndim == 3 ? uint64_t(w.cols) * 2 : 0, w.rs, ids_rs, weighted ? wt.rs : 0, o.rs,
                  weighted ? 0 : uint64_t(n) * elem, b.rs, u32(n), u32(w.cols), u32(slots), b.b ? 1u : 0u,
                  o.dtype == LARCH_F32 ? 1u : 0u, weighted ? 1u : 0u, u32(places), u32(x.rows),
                  m ? m->cold : 0, m ? m->split : 0u, 0u};
  mtl_stream* s = static_cast<mtl_stream*>(vs);
  if (pl_planes_of(w.dtype) != PL_FORMATS) {  // LARCH_METAL_EXPERT_PLANES
    if (b.b) throw unsupported("mmvq_id: planes weights with a bias");
    if (m) {  // the store's mixed places (LARCH_STORE_PLANES): places rows of w, ids the remapped ones, a's cold
      mtl_buffer idb{};
      idb.buf = m->ids.buf;
      idb.bytes = m->ids.off + m->ids.len;
      view iv = ids, wv = w;
      iv.b = &idb, iv.off = m->ids.off, iv.rs = m->ids_rs;
      wv.rows = wv.shape[0] = m->places * n;
      moe_planes(s, wv, nullptr, x, iv, wt, o, a);
      return;
    }
    moe_planes(s, w, nullptr, x, ids, wt, o, a);
    return;
  }
  // LARCH_METAL_MOE_STAGED_ROWS: the staged passes where mmvq_id on one tensor of the table's experts takes them, so
  // mmvq_id_mixed keeps mmvq_id's bytes (larch.h) though the passes are not row-invariant. Mixed, the routes are
  // grouped by the table's experts, as on that tensor, so experts sharing a slot keep their own tiles (and so the
  // column tile or the matrix tile mmvq_id gives them), and each tile reads its expert's place (moe_staged's m).
  // Mixed calls the passes cannot read are UNSUPPORTED, never another kernel's bytes: Q4_K and Q5_K load 16 bytes at
  // a time (staged_fits' w.off test), from the cold slots too, and pl_cold (moe_staged's first step) takes no w_cold
  // that starts before the hot slots' end. The store's slots and temporary area are whole 16-byte copies, one after the other (store.rs).
  view sw = w;
  if (m) sw.rows = sw.shape[0] = m->experts * n;
  if (!b.b && staged_fits(s, sw, x, ids, o, weighted)) {
    if (m) {
      if ((w.dtype == LARCH_Q4_K || w.dtype == LARCH_Q5_K) && m->cold % 16)
        throw unsupported("mmvq_id_mixed: staged cold slots off 16-byte alignment");
      if (m->table_rs > UINT32_MAX)  // pl_group_args::table_rs is 32 bits
        throw unsupported("mmvq_id_mixed: staged over a table of entries 4 GiB or more apart");
      sw.rows = sw.shape[0] = m->places * n;  // the view of every place, which the tiles address
    }
    moe_staged(s, sw, nullptr, x, ids, wt, o, a, nullptr, nullptr, m);
    return;
  }
  const bool tall_fmt = tall_tile(w.dtype);
  if (id_per_pair(s, w.dtype, w.cols, experts, pairs)) {
    if (s->dev->fed.profile && s->profiled && x.rows >= 2)
      pair_hist(s, ida, ids_rs, u32(x.rows), u32(slots),
                std::string(s->check ? "check " : "") + dtype_name[w.dtype] + " " + std::to_string(n) + "x" +
                    std::to_string(w.cols) + ", " + std::to_string(x.rows) + " rows");
    id<MTLComputePipelineState> narrow = w.cols < 1024 ? ks(vs).mmvq_id1n[w.dtype] : nil;
    const int64_t cols = MMVQ1_SG * (narrow ? MMVQ1N_C : MMVQ1_NR);
    // LARCH_METAL_ROW_SHARE: the kernel just below with the pairs of an expert in one threadgroup, grid row = pair.
    // Weighted, each pair's f32 sums (with the bias, as the weighted kernel's v) go to scratch [pairs, n], and
    // vv_moe_reduce adds them by weight in ascending slot order from 0, the weighted kernel's sum. Mixed, the pairs
    // share by place (vv_moe_remap's ids), which expert_at reads as the per-pair kernel does.
    if (id<MTLComputePipelineState> share =
            x.rows < 2 ? nil : narrow ? ks(vs).mmvq_id1ns[w.dtype] : ks(vs).mmvq_id1s[w.dtype]) {
      if (!weighted) {
        groups(s, share, {wa, input(x), ida, input_or(b, at(w)), input_or(wt, at(w)), at(o)}, a,
               (n + cols - 1) / cols, 32 * MMVQ1_SG, pairs);
        return;
      }
      const uint64_t bytes = (uint64_t(pairs * n) * 4 + 15) / 16 * 16;
      const arg part{moe_scratch(s, bytes), 0, bytes};
      id_args ap = a;
      ap.out_rs = uint64_t(slots * n) * 4;
      ap.out_slot_rs = uint64_t(n) * 4;
      ap.out_f32 = 1;
      ap.weighted = 0;
      groups(s, share, {wa, input(x), ida, input_or(b, at(w)), input(wt), part}, ap, (n + cols - 1) / cols,
             32 * MMVQ1_SG, pairs);
      each(s, ks(vs).moe_reduce, {input(part), input(wt), at(o)}, a, n, x.rows);
      return;
    }
    // vv_mmvq_id1_nvfp4 reads whole 32-bit words, so off 4-byte alignment NVFP4 takes the byte-wise kernel.
    const bool words = w.dtype != LARCH_NVFP4 || (w.off % 4 == 0 && a.cold % 4 == 0);
    if (id<MTLComputePipelineState> one = !words ? nil : narrow ? narrow : ks(vs).mmvq_id1[w.dtype])
      groups(s, one, {wa, input(x), ida, input_or(b, at(w)), input_or(wt, at(w)), at(o)}, a, (n + cols - 1) / cols,
             32 * MMVQ1_SG, weighted ? x.rows : pairs);
    else
      groups(s, ks(vs).mmvq_id[w.dtype], {wa, input(x), ida, input_or(b, at(w)), input_or(wt, at(w)), at(o)}, a,
             (n + 3) / 4, 128, weighted ? x.rows : pairs);
    return;
  }
  // Only mixed lists can pass vv_moe_group's MOE_ROUTE_MAX counters here: mmvq_id's experts took the branch above.
  if (places > MOE_ROUTE_MAX) throw unsupported("mmvq_id_mixed: grouped over more than 512 hot and cold slots");
  // Weighted, the f32 partials of up to MOE_PARTIAL_BYTES at a time: blocks of rows, each grouped on its own,
  // so the scratch the engine's fit charges (larch-engine fit.rs) bounds every shape. The tensor path adds
  // the block's x rows in expert order, which its 32 x 64 tile reads.
  const int64_t block = weighted ? std::max<int64_t>(1, MOE_PARTIAL_BYTES / (slots * n * 4)) : x.rows;
  const int64_t kp = (w.cols + MOE_MM_K - 1) / MOE_MM_K * MOE_MM_K, pairs_max = std::min(x.rows, block) * slots;
  // ponytail: gate and up's gathered x is not blocked: 256 MiB at the 8,192-token chunk maximum for k 2048. Block
  // it under MOE_PARTIAL_BYTES too if a 16 GB Mac's fit shows it.
  // The NAX tile (MLX's 32-row one) under 32 pairs an expert, where it won. FW5, M5, 256 experts of the hybrid
  // MoE, 8 slots: 400 and 512 rows gate/up 0.84-0.92x the MPP tile's time, down 0.96-1.00x; prompt 512 and 2048
  // tokens +8.9 and +10.6 %. At 32 and 64 pairs an expert (a 1024-row down block, a 2048-row gate/up on MLX's
  // 64-row tile) Q3_K took 1.15 and 1.08x.
  // ponytail: the 64-row NAX tile (MLX's past 64 pairs) lost on Q3_K against the prefetching 64 x 32 MPP tile and
  // won on Q4_K gate/up (0.80x); instantiate it for Q4_K if a long-prompt profile shows Q4_K experts leading.
  const id<MTLComputePipelineState> nax = pairs_max < 32 * experts ? ks(vs).mmvq_id_nax[w.dtype] : nil;
  const bool gathered = ks(vs).mmvq_id_mm[0][w.dtype] || nax;  // the 32 x 64 tile and the NAX tile read it
  const uint64_t lists = (uint64_t(places + 1 + pairs_max) * 4 + 15) / 16 * 16;
  const uint64_t parts = weighted ? (uint64_t(pairs_max * n) * 4 + 15) / 16 * 16 : 0;
  const uint64_t bytes = lists + parts + (gathered ? uint64_t(pairs_max * kp) * 2 : 0);
  moe_scratch(s, bytes);
  const arg lst{s->moe_scratch, 0, lists}, part{s->moe_scratch, lists, parts}, xsort{s->moe_scratch, lists + parts};
  for (int64_t r0 = 0; r0 < x.rows; r0 += block) {
    const int64_t r = std::min(block, x.rows - r0);
    id_args ab = a;
    ab.rows = u32(r);
    const auto from = [&](const view& v, uint64_t rs) { return arg{at(v).buf, at(v).off + uint64_t(r0) * rs}; };
    const arg xa = input(from(x, x.rs)), ia = input(arg{ida.buf, ida.off + uint64_t(r0) * ids_rs}), oa = from(o, o.rs);
    groups(s, ks(vs).moe_group, {ia, lst}, ab, 1, 256);
    if (s->dev->fed.profile && s->profiled)
      moe_hist(s, s->moe_scratch, ab.experts,
               std::string(dtype_name[w.dtype]) + " " + std::to_string(n) + "x" + std::to_string(w.cols) + ", " +
                   std::to_string(r) + " rows");
    // 64 pairs x 32 columns where the decode outweighs the half-empty tiles. M5, 128 experts, 8 slots, 2048 rows:
    // Q3_K 768 x 2048 17.18 -> 14.71 ms, Q6_K 2048 x 768 21.34 -> 17.48 ms; Q4_K and Q5_K stay 32 x 64 (8.34 vs
    // 9.31, 12.21 vs 14.03 ms), as does Q3_K at 512 rows (6.46 vs 9.10 ms).
    const bool tall = tall_fmt && r * slots >= 64 * experts;
    if (nax) {
      const int64_t tiles = std::min<int64_t>(r * slots, (r * slots + 31) / 32 + places - 1);
      each(s, ks(vs).moe_gather, {xa, input(lst), xsort}, ab, kp / 4, r * slots);
      groups(s, nax, {wa, input(xsort), input(lst), input_or(b, at(w)), weighted ? part : oa}, ab, (n + 63) / 64,
             128, tiles);
    } else if (id<MTLComputePipelineState> mm = ks(vs).mmvq_id_mm[tall][w.dtype]) {
      if (!tall) each(s, ks(vs).moe_gather, {xa, input(lst), xsort}, ab, kp / 4, r * slots);  // tall stages x
      groups(s, mm, {wa, tall ? xa : input(xsort), input(lst), input_or(b, at(w)), weighted ? part : oa}, ab,
             (n + (tall ? 31 : 63)) / (tall ? 32 : 64), MOE_MM_SG * 32, places);
    } else if (id<MTLComputePipelineState> sg = ks(vs).mmvq_id_mm_sg[w.dtype])  // no tensor API
      groups(s, sg, {wa, xa, lst, input_or(b, at(w)), weighted ? part : oa}, ab,
             (n + GEMM_QS_N - 1) / GEMM_QS_N, GEMM_QS_SG * 32, places);
    else
      groups(s, ks(vs).mmvq_id_grouped[w.dtype], {wa, xa, lst, input_or(b, at(w)), weighted ? part : oa}, ab,
             (n + 3) / 4, 128, places);
    if (weighted) each(s, ks(vs).moe_reduce, {part, input(from(wt, wt.rs)), oa}, ab, n, r);
  }
}

larch_status mmvq_id(larch_stream* vs, const larch_tensor* w_quant, const larch_tensor* x_f16,
                      const larch_tensor* ids_i32, const larch_tensor* bias_or_null,
                      const larch_tensor* weights_or_null, const larch_tensor* out) {
  return run("mmvq_id", [&] {
    id_run(vs, cpu::check_mmvq_id(sizer(vs), w_quant, x_f16, ids_i32, bias_or_null, weights_or_null, out), nullptr);
  });
}

// mmvq_id over w_hot's slots and w_cold's, which lie in one buffer at one dtype and row stride, w_cold no earlier
// than w_hot (the expert store's slots and its temporary area): vv_moe_remap gives each pair its expert's place (hot
// slot s at id s, cold slot c at id hot + c), and mmvq_id's kernels, picked by the table's experts as mmvq_id picks
// them on one tensor of that many, read its rows there (expert_at). So each pair gives that mmvq_id's bytes.
// ponytail: w_cold in another buffer (a host view) or at another dtype is UNSUPPORTED; bind it as a second w when
// a mixed layer of that kind must run on Metal.
larch_status mmvq_id_mixed(larch_stream* vs, const larch_tensor* w_hot, const larch_tensor* w_cold,
                            const larch_tensor* table_i32, const larch_tensor* x_f16, const larch_tensor* ids_i32,
                            const larch_tensor* weights_or_null, const larch_tensor* out) {
  return run("mmvq_id_mixed", [&] {
    const auto c = cpu::check_mmvq_id_mixed(sizer(vs), w_hot, w_cold, table_i32, x_f16, ids_i32, weights_or_null,
                                            out);
    const view w = c.id.w, cold = c.cold, table = c.table, ids = c.id.ids;
    // The store's slots hold GGUF rows, or planes under LARCH_STORE_PLANES (id_run's moe_planes, at its places).
    const int64_t n = c.id.out.shape[c.id.out.ndim - 1], hot = w.rows / n, slots = ids.cols;
    if (cold.b != w.b || cold.dtype != w.dtype || cold.rs != w.rs || cold.off < w.off)
      throw unsupported("mmvq_id_mixed: w_cold not after w_hot in its buffer at its dtype and row stride");
    if (table.rows > UINT32_MAX || hot + cold.rows / n > int64_t(UINT32_MAX))
      throw unsupported("mmvq_id_mixed: 2^32 experts or slots or more");
    const arg ca = at(cold);  // throws on a misaligned w_cold, as at(w_hot) does in id_run
    mtl_stream* s = static_cast<mtl_stream*>(vs);
    const uint64_t bytes = std::max<uint64_t>(4, uint64_t(c.id.x.rows * slots) * 4);
    if (!s->moe_ids || s->moe_ids.length < bytes) {  // work queued with the old one keeps it alive
      if (bytes > s->dev->dev.maxBufferLength) throw std::bad_alloc();  // the validation layer aborts past it
      s->moe_ids = [s->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
      if (!s->moe_ids) throw std::bad_alloc();
    }
    const arg idx{s->moe_ids, 0, bytes};
    each(s, ks(vs).moe_remap, {input(ids), input(table), idx}, remap_args{ids.rs, table.rs, u32(slots), u32(hot)},
         slots, c.id.x.rows);
    const id_mixed m{input(arg{w.b->buf, w.off, ca.off + ca.len - w.off}), input(idx), input(table),
                     uint64_t(slots) * 4, cold.off - w.off, table.rs, table.rows, hot + cold.rows / n, u32(hot)};
    id_run(vs, c.id, &m);
  });
}

// moe_store_route's kernel, compiled from this source at the first call: the system scope needs Metal's internals
// pragma (as Splash's runtime/metal/kernels/host_step.metal), under which a running kernel sees the host's stores
// and the host sees its stores. One threadgroup: it writes the picks and routed, maps the picks through the table,
// and on a miss thread 0 asks and spins on the answer; then every thread runs its share of the copies, from staging
// read under the system scope (the host wrote it after the kernel started) into the slots, which later dispatches
// read as any device write.
static const char* const store_route_src = R"(
#pragma METAL internals : enable
#include <metal_stdlib>
using namespace metal;
constexpr constant thread_scope kSys = static_cast<thread_scope>(3);
struct store_route_args {
  ulong staging_bytes, slots_bytes, copies_at;
  uint rows_used, live_used, experts, max_copies, value, spin;
};
static inline void sys_fence() { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSys); }
static inline ulong u64_at(volatile coherent(system) device uint* w, uint i) {
  return ulong(w[i]) | ulong(w[i + 1]) << 32;
}
kernel void vv_store_route(device const int* ids [[buffer(0)]],
                           volatile coherent(system) device const int* table [[buffer(1)]],
                           device int* out [[buffer(2)]],
                           volatile coherent(system) device uint* link [[buffer(3)]],
                           coherent(system) device const uint4* staging [[buffer(4)]],
                           device uint4* slots [[buffer(5)]],
                           constant store_route_args& a [[buffer(6)]],
                           uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup atomic_uint missing;
  threadgroup uint state;
  for (uint i = t; i < a.live_used; i += nt) link[8 + i] = uint(ids[i]);
  sys_fence();
  threadgroup_barrier(mem_flags::mem_device);
  if (t == 0) {
    link[5] = a.live_used;
    sys_fence();
  }
  for (uint round = 0;; ++round) {
    if (t == 0) atomic_store_explicit(&missing, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < a.rows_used; i += nt) {
      const int e = ids[i];
      int slot = 0;
      if (i < a.live_used && e >= 0 && uint(e) < a.experts) {
        slot = table[e];
        if (slot < 0) {
          atomic_store_explicit(&missing, 1u, memory_order_relaxed);
          slot = 0;
        }
      }
      out[i] = slot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!atomic_load_explicit(&missing, memory_order_relaxed)) break;
    if (t == 0) {
      uint st = 0u;
      if (round > 255u) {
        st = 2u;
      } else if (link[2] != 0u) {
        st = 4u;
      } else {
        const uint ask = a.value + round;
        link[0] = ask;
        sys_fence();
        st = 1u;
        for (uint n = 0; n < a.spin; ++n) {
          sys_fence();
          if (link[1] == ask) {
            st = 0u;
            break;
          }
        }
        sys_fence();
        if (st == 0u && link[2] != 0u) st = 4u;
      }
      if (st == 0u) {
        const uint nc = link[3];
        if (nc > a.max_copies) st = 3u;
        for (uint c = 0; c < nc && st == 0u; ++c) {
          const uint w = uint(a.copies_at / 4) + 6u * c;
          const ulong src = u64_at(link, w), dst = u64_at(link, w + 2), bytes = u64_at(link, w + 4);
          if ((src | dst | bytes) % 16 != 0 || src > a.staging_bytes || bytes > a.staging_bytes - src ||
              dst > a.slots_bytes || bytes > a.slots_bytes - dst)
            st = 3u;
        }
      }
      if (st != 0u && st != 4u && link[2] == 0u) link[2] = st;
      sys_fence();
      state = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (state != 0u) break;
    sys_fence();
    const uint nc = link[3];
    for (uint c = 0; c < nc; ++c) {
      const uint w = uint(a.copies_at / 4) + 6u * c;
      const ulong src = u64_at(link, w) / 16, dst = u64_at(link, w + 2) / 16, n16 = u64_at(link, w + 4) / 16;
      for (ulong k = t; k < n16; k += nt) slots[dst + k] = staging[src + k];
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
  // routed, last: the call is over.
  threadgroup_barrier(mem_flags::mem_device);
  if (t == 0) {
    sys_fence();
    link[4] = a.value;
    sys_fence();
  }
}
)";
struct store_route_args {
  uint64_t staging_bytes, slots_bytes, copies_at;
  uint32_t rows_used, live_used, experts, max_copies, value, spin;
};

// The device's store route pipeline, compiled once; nil, with the compiler's reason in *why, when refused.
id<MTLComputePipelineState> store_route_pipeline(const mtl_device* d, std::string* why) {
  std::call_once(d->store_route_once, [d] {
    NSError* err = nil;
    id<MTLLibrary> lib = [d->dev newLibraryWithSource:@(store_route_src) options:nil error:&err];
    id<MTLFunction> f = lib ? [lib newFunctionWithName:@"vv_store_route"] : nil;
    d->store_route = f ? [d->dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!d->store_route)
      d->store_route_why = std::string("the store route kernel does not build: ") +
                           (err ? err.localizedDescription.UTF8String : "no function vv_store_route");
  });
  *why = d->store_route_why;
  return d->store_route;
}

larch_status moe_store_route(larch_stream* vs, const larch_store_route* r, const larch_tensor* ids_i32, uint32_t live,
                              const larch_tensor* table_i32, const larch_tensor* out_i32) {
  return run("moe_store_route", [&] {
    const auto c = cpu::check_moe_store_route(sizer(vs), r, ids_i32, live, table_i32, out_i32);
    const view ids = c.ids, table = c.table, out = c.out;
    writable(out);
    const auto* link = static_cast<const mtl_buffer*>(r->link);
    const auto* staging = static_cast<const mtl_buffer*>(r->staging);
    const auto* slots = static_cast<const mtl_buffer*>(r->slots);
    need(!slots->readonly, "slots is a read-only wrapped buffer");
    const auto shared = [](const mtl_buffer* b) { return b->buf.storageMode == MTLStorageModeShared && !b->readonly; };
    if (!shared(link) || !shared(staging) || !shared(table.b))
      throw unsupported("link, staging and the table must be link memory (larch_buffer_alloc_link)");
    if (ids.rows * ids.cols > int64_t(UINT32_MAX) || table.rows > int64_t(UINT32_MAX))
      throw unsupported("2^32 picks or experts or more");
    mtl_stream* s = static_cast<mtl_stream*>(vs);
    std::string why;
    id<MTLComputePipelineState> pso = store_route_pipeline(s->dev, &why);
    if (!pso) throw unsupported(why);
    const uint64_t copies_at = LARCH_STORE_COPIES_AT(r->max_picks);
    const store_route_args a{c.staging_bytes, c.slots_bytes, copies_at, u32(ids.rows * ids.cols),
                             live * u32(ids.cols), u32(table.rows), r->max_copies, r->value, r->spin};
    const NSUInteger threads = std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 1024);
    // The link to its end, not only this call's header and copies: then calls that share a link overlap in what they
    // bind, and the concurrent encoder runs them in stream order. Their host needs that order (it can answer a call
    // with what it staged for the one before), and a call's bytes alone do not show it.
    const arg link_arg{link->buf, r->off};
    encode(s, pso,
           {input(ids), input(table), at(out), link_arg, input(arg{staging->buf, 0, c.staging_bytes}),
            arg{slots->buf, 0, c.slots_bytes}},
           a, MTLSizeMake(1, 1, 1), MTLSizeMake(threads, 1, 1), false);
  });
}

larch_status moe_route(larch_stream* vs, const larch_tensor* logits_f32, float scale,
                        const larch_tensor* out_ids_i32, const larch_tensor* out_weights_f32) {
  return run("moe_route", [&] {
    const auto c = cpu::check_moe_route(sizer(vs), logits_f32, scale, out_ids_i32, out_weights_f32);
    const view lg = c.logits, ids = c.ids, w = c.weights;
    writable(ids);
    writable(w);
    if (lg.cols > MOE_ROUTE_MAX) throw unsupported("moe_route: more than 512 experts");
    groups(static_cast<mtl_stream*>(vs), ks(vs).moe_route, {input(lg), at(ids), at(w)},
           route_args{lg.rs, ids.rs, w.rs, u32(lg.cols), u32(ids.cols), scale}, lg.rows, 32);
  });
}

larch_status dequant(larch_stream* vs, const larch_tensor* w_quant, const larch_tensor* out_f16) {
  return run("dequant", [&] {
    const auto checked = cpu::check_dequant(sizer(vs), w_quant, out_f16);
    const view w = checked.w, o = checked.out;
    writable(o);
    auto* s = static_cast<mtl_stream*>(vs);
    // A planes w (dense planes) defers as the others; its gemm reads it on the prefill tile, anything else runs
    // vv_pl_dequant (run_lazy), on whole 64-row tiles only: the kernel finds a row's tile from where w starts.
    const bool planes = pl_planes_of(w.dtype) != PL_FORMATS;
    if (planes) pl_dense_takes(s, w, "dequant");
    const arg wa = at(w), oa = at(o);
    s->check = false;
    if (!w.rows) return;
    // Deferred: the gemm that reads out next can read w instead (gemm_q), never writing the f16 copy. Anything
    // else that binds out's buffer, or w's when writable, runs it first (encode, blit), and so does every flush
    // (sync, download, event_record); an early commit leaves it deferred. A later dequant replaces the rows of it
    // that its gapless output covers: the model's chain of dequants into one scratch (q k v o gate up down, then
    // q again) runs none but a row across an end. m1 TTFT (M5, 10 Oct): 52 tokens 316 to 115 ms, 1594 tokens 3.1
    // to 2.1 s (164 ms and 2.3 s with one pending).
    const mtl_stream::lazy_dequant n{wa.buf, oa.buf, w.b->readonly, wa.off, w.rs, oa.off, o.rs, w.rows, w.cols, w.dtype};
    const uint64_t start = n.out_off, end = n.out_end();
    bool all = s->lazy.size() >= 8;  // ponytail: 8 pending at most; the model keeps 3
    for (const auto& l : s->lazy) all |= l.out == wa.buf || (l.w == oa.buf && !l.w_readonly);
    if (all) settle(s);
    const bool dense = o.rs == uint64_t(o.cols) * sizeof(uint16_t);
    std::vector<mtl_stream::lazy_dequant> keep;
    for (auto l : std::exchange(s->lazy, {})) {
      const uint64_t from = l.out_off, to = l.out_end();
      const bool l_planes = pl_planes_of(l.dtype) != PL_FORMATS;
      if (l.out != oa.buf || to <= start || from >= end) {  // disjoint
        keep.push_back(l);
      } else if (dense && start <= from && to > end) {  // rows r0 on lie past end and stay
        // The row across end runs now. A planes l splits only between 64-row tiles: the tile that holds that row,
        // or rows past end short of a whole tile, runs now, and its whole tiles past end stay. Running the whole
        // of it cost 182 vv_pl_dequant calls, ~156 ms, in a profiled q36 pp1024 bench (M5, 9 Dec; native: 6).
        const int64_t r0 = int64_t((end - from + l.out_rs - 1) / l.out_rs);
        const int64_t tile = l_planes ? int64_t(PL_TILE_ROWS) : 1;
        const bool crosses = from + uint64_t(r0 - 1) * l.out_rs + uint64_t(l.cols) * sizeof(uint16_t) > end;
        const int64_t kept = std::min((r0 + tile - 1) / tile * tile, l.rows);
        const int64_t ran = (crosses ? r0 - 1 : r0) / tile * tile;
        // A planes l's row bytes: ran and kept are whole tiles of it, and a tile is 64 GGUF rows' bytes.
        const uint64_t w_rs =
            l_planes ? pl_layout(pl_planes_of(l.dtype), 0, uint64_t(l.cols)).tile_bytes / PL_TILE_ROWS : l.w_rs;
        if (ran < kept) {
          auto part = l;
          part.w_off += uint64_t(ran) * w_rs, part.out_off += uint64_t(ran) * l.out_rs, part.rows = kept - ran;
          run_lazy(s, part);
        }
        l.w_off += uint64_t(kept) * w_rs, l.out_off += uint64_t(kept) * l.out_rs, l.rows -= kept;
        if (l.rows > 0) keep.push_back(l);
      } else if (!dense || start > from || to > end) {  // overlapped some other way: runs now
        run_lazy(s, l);
      }  // else covered: replaced unrun
    }
    keep.push_back(n);
    s->lazy = std::move(keep);
  });
}

larch_status gemm(larch_stream* vs, const larch_tensor* a_f16, const larch_tensor* b_f16_t,
                   const larch_tensor* bias_or_null, const larch_tensor* c, float alpha, float beta) {
  return run("gemm", [&] {
    const auto checked = cpu::check_gemm(sizer(vs), a_f16, b_f16_t, bias_or_null, c);
    const view a = checked.a, bt = checked.b_t, cv = checked.c, b = checked.bias;
    writable(cv);
    // Threadgroups run x first. With x on c's rows, every row tile of one b_t (weight) tile runs together
    // and shares it from cache; with x on c's columns, a's row tile is shared instead. The deeper k's tile
    // is the bigger, so x goes to rows when k <= n (M5, 9 Oct, m 512: 14336 x 4096 5.0 -> 11.4 TFLOP/s and
    // 4096 x 4096 5.8 -> 11.3 with rows; 4096 x 14336 3.4 with rows, 3.9 with columns).
    const uint32_t m_fast = a.cols <= bt.rows ? 1u : 0u;
    const mm_args p{a.rs, bt.rs, cv.rs, b.rs, u32(a.rows), u32(bt.rows), u32(a.cols), b.b ? 1u : 0u,
                    cv.dtype == LARCH_F32 ? 1u : 0u, alpha, beta, m_fast, 0};
    auto* stream = static_cast<mtl_stream*>(vs);
    const arg aa = input(a), bb = input(bt), bias = input_or(b, aa), cc = at(cv);
    const bool tensor = tensor_gemm_eligible(stream, a, bt);
    // b_t is exactly a deferred dequant's output, and nothing else here touches one: read w in place, where the
    // dequant would write its f16 copy for the GEMM to read back. The tensor path takes gemm_q when k is whole
    // GEMM_Q_K tiles; a device without tensor GEMM takes vv_gemm_qs past GEMV_M rows.
    const auto& lazy = stream->lazy;
    const auto l = std::find_if(lazy.begin(), lazy.end(), [&](const auto& e) {
      return e.out == bb.buf && e.out_off == bb.off && e.out_rs == bt.rs && e.rows == bt.rows && e.cols == bt.cols;
    });
    const bool alone = l != lazy.end() && !touches_lazy(stream, aa.buf, false) &&
                       !touches_lazy(stream, bias.buf, false) && !touches_lazy(stream, cc.buf, true);
    // A dense planes dtype's (LARCH_METAL_DENSE_PLANES) gemm runs Splash's prefill tile on the planes (vv_pl_pf; its
    // dequant checked the shapes), and nothing else of the per-dtype tables, which stop at LARCH_NVFP4: without the
    // tile (no tensor API, an unaligned a, or under PF_SG_ROWS rows on the whole tile) its dequant runs and the gemm
    // reads the f16 copy below.
    const bool planes = alone && pl_planes_of(l->dtype) != PL_FORMATS;
    const bool q = alone && tensor && l->cols % GEMM_Q_K == 0;
    const bool qs = alone && !planes && !stream->dev->tensor_gemm && a.rows > GEMV_M;
    // Splash's prefill tile in gemm_q's place (LARCH_METAL_PREFILL_TILE), where its Q4_K and Q5_K uint4 loads
    // find 16-byte aligned rows.
    const bool wide_loads = q && (l->dtype == LARCH_Q4_K || l->dtype == LARCH_Q5_K);
    // The whole tile's store specializations (LARCH_METAL_PF_EPILOGUE) where the call is theirs.
    const int ep = alpha == 1.0f && !b.b ? (beta == 0.0f && cv.dtype == LARCH_F16   ? 0
                                            : beta == 1.0f && cv.dtype == LARCH_F32 ? 1
                                                                                    : -1)
                                         : -1;
    const id<MTLComputePipelineState> pf_ep = planes && ep >= 0 ? ks(vs).pl_pf_ep[ep][pl_native_of(l->dtype)] : nil;
    // The plain store with no test of each element (LARCH_METAL_PF_TAIL), its short simdgroup's rows through the tail.
    const id<MTLComputePipelineState> pf_tail =
        planes && ep == 0 && cc.off % 16 == 0 && cv.rs % 16 == 0 ? ks(vs).pl_pf_tail[pl_native_of(l->dtype)] : nil;
    const id<MTLComputePipelineState> pf =
        planes ? (q && l->cols % PF_K == 0 && aa.off % 16 == 0 && a.rs % 16 == 0 &&
                          (!ks(vs).pl_pf_whole || a.rows >= PF_SG_ROWS)
                      ? (pf_tail ? pf_tail : pf_ep ? pf_ep : ks(vs).pl_pf[pl_native_of(l->dtype)])
                      : nil)
        : q && !(wide_loads && (l->w_off % 16 || l->w_rs % 16)) ? ks(vs).gemm_pf[l->dtype]
                                                                 : nil;
    const id<MTLComputePipelineState> fused = pf       ? pf
                                              : planes ? nil
                                              : q      ? ks(vs).gemm_q[a.rows > GEMM_Q_M_SMALL][m_fast][l->dtype]
                                              : qs     ? ks(vs).gemm_qs[l->dtype]
                                                       : nil;
    if (fused) {
      // gemm_q, k <= n: half-width tiles, twice as many threadgroups (M5: 4096 x 4096 at 512 rows 1450 to 1330
      // us); k > n keeps the full width, which reads a half as often (4096 x 14336: 4930 against 7800 us).
      const int64_t tm = pf ? PF_M : !q ? GEMM_QS_M : a.rows > GEMM_Q_M_SMALL ? GEMM_Q_M : GEMM_Q_M_SMALL;
      const int64_t tn = pf ? PF_N : !q ? GEMM_QS_N : m_fast ? GEMM_Q_N / 2 : GEMM_Q_N;
      const int64_t rows = (a.rows + tm - 1) / tm, cols = (bt.rows + tn - 1) / tn;
      mm_args pw = p;
      pw.b_rs = l->w_rs;
      const arg wq = input(arg{l->w, l->w_off});
      const int64_t short_rows = fused == pf_tail ? a.rows % PF_SG_ROWS : 0;
      arg tail = bias;  // vv_pl_pfwt_* stores the short simdgroup's rows at its bias binding
      if (short_rows) {  // before the deferred dequants leave the stream: a failed allocation keeps them queued
        const uint64_t tail_bytes = uint64_t(PF_SG_ROWS) * uint64_t(bt.rows) * 2;
        if (tail_bytes > stream->dev->dev.maxBufferLength) throw std::bad_alloc();
        if (stream->pf_tail.length < tail_bytes) {  // work queued with an old buffer keeps it alive
          stream->pf_tail = [stream->dev->dev newBufferWithLength:tail_bytes options:MTLResourceStorageModePrivate];
          if (!stream->pf_tail) throw std::bad_alloc();
        }
        tail = arg{stream->pf_tail, 0, tail_bytes};
      }
      auto keep = std::exchange(stream->lazy, {});  // the kernel reads w, as the dequant will: it stays deferred
      groups(stream, fused, {aa, wq, tail, cc}, pw, m_fast ? rows : cols,
             (pf ? PF_SG : q ? GEMM_Q_SG : GEMM_QS_SG) * 32, m_fast ? cols : rows);
      if (short_rows) each(stream, ks(vs).pl_pf_tail_copy, {input(tail), cc}, pw, bt.rows / 8, short_rows);
      stream->lazy = std::move(keep);
      return;
    }
    // Splash's float tile (LARCH_METAL_GEMV_MX), else vv_gemv to GEMV_M rows and vv_gemv16 to GEMV_WIDE_M (args.h):
    // every row's sum the same as at one row on either.
    if (a.rows > 0 && gemv_mx_takes(stream, a, bt)) {
      groups(stream, ks(vs).gemv_mx, {aa, bb, bias, cc}, p, (bt.rows + 7) / 8, 32 * GEMV_MX_SG,
             (a.rows + GEMV_MX_TILE - 1) / GEMV_MX_TILE);
      return;
    }
    const id<MTLComputePipelineState> gemv =
        a.rows <= GEMV_M ? ks(vs).gemv : a.rows <= GEMV_WIDE_M ? ks(vs).gemv16 : nil;
    if (a.rows > 0 && gemv) {  // 0 rows keeps the empty-grid gemm below: no dispatch
      groups(stream, gemv, {aa, bb, bias, cc}, p, bt.rows, 32 * GEMV_SG);
      return;
    }
    // An f16 weight (no deferred dequant: a projector's): the tensor tiles run x on rows whatever k, and the
    // deep tile only under 1024 rows (M5, 11 Nov, metal_perf: 3680 x 4096 -> 1024 6.4 -> 14.7 TFLOP/s, 6400
    // rows 6.0 -> 14.5). A dequantized text weight keeps the old order: on it this cost serve ttft p99 18-21 %.
    // ponytail: f16 weights only; retry for dequantized ones with a serve A/B that isolates the ttft tail.
    const bool f16_weight = l == lazy.end();
    const bool deep = tensor && !m_fast && a.rows >= GEMM_TENSOR_DEEP_M && (!f16_weight || a.rows < 1024) &&
                      ks(vs).gemm_tensor_deep;
    mm_args pt = p;
    pt.m_fast = tensor && f16_weight ? 1u : m_fast;
    const int64_t tm = deep ? GEMM_TENSOR_DEEP_M : tensor ? GEMM_TENSOR_M : 32, tn = tensor ? GEMM_TENSOR_N : 32;
    const int64_t rows = (a.rows + tm - 1) / tm, cols = (bt.rows + tn - 1) / tn;
    const id<MTLComputePipelineState> pipeline = deep ? ks(vs).gemm_tensor_deep : tensor ? ks(vs).gemm_tensor : ks(vs).gemm;
    groups(stream, pipeline, {aa, bb, bias, cc}, pt, pt.m_fast ? rows : cols,
           tensor ? pipeline.threadExecutionWidth * (deep ? GEMM_TENSOR_DEEP_SG : GEMM_TENSOR_SG) : 128,
           pt.m_fast ? cols : rows);
  });
}

// c = alpha a b^T + beta c, all f32: vv_gemv_f32 to GEMV_F32_M rows (each weight read once for every row), else
// vv_gemm_f32's tiles. shortcut: no transposed a or untransposed b (only Inkling's router and controllers call it),
// UNSUPPORTED as the contract allows; add them when a Metal training path needs them.
larch_status gemm_ex(larch_stream* vs, const larch_tensor* a, const larch_tensor* b, const larch_tensor* c,
                     uint32_t trans_a, uint32_t trans_b, float alpha, float beta) {
  return run("gemm_ex", [&] {
    const auto checked = cpu::check_gemm_ex(sizer(vs), a, b, c, trans_a, trans_b);
    if (trans_a || !trans_b) throw unsupported("Metal has c = alpha a b^T + beta c only");
    const view av = checked.a, bv = checked.b, cv = checked.c;
    writable(cv);
    const uint32_t m_fast = av.cols <= bv.rows ? 1u : 0u;  // as gemm()
    const mm_args p{av.rs, bv.rs, cv.rs, 0, u32(av.rows), u32(bv.rows), u32(av.cols), 0, 1, alpha, beta, m_fast,
                    0};
    auto* stream = static_cast<mtl_stream*>(vs);
    const arg aa = input(av), bb = input(bv), cc = at(cv);
    if (av.rows <= GEMV_F32_M) {
      const bool narrow = av.cols <= GEMV_NARROW_K;
      if (av.rows > 0)
        groups(stream, narrow ? ks(vs).gemv_f32_narrow : ks(vs).gemv_f32, {aa, bb, aa, cc}, p, bv.rows,
               narrow ? 32 : 32 * GEMV_SG);
      return;
    }
    const int64_t rows = (av.rows + 31) / 32, cols = (bv.rows + 31) / 32;
    groups(stream, ks(vs).gemm_f32, {aa, bb, aa, cc}, p, m_fast ? rows : cols, 128, m_fast ? cols : rows);
  });
}

larch_status silu_mul(larch_stream* vs, const larch_tensor* gate, const larch_tensor* up,
                       const larch_tensor* out) {
  return run("silu_mul", [&] {
    const auto checked = cpu::check_silu_mul(sizer(vs), gate, up, out);
    const view g = checked.a, u = checked.b, o = checked.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).silu_mul, {input(g), input(u), at(o)}, ew_args{g.rs, u.rs, o.rs, 0}, g.cols, g.rows);
  });
}

larch_status add(larch_stream* vs, const larch_tensor* a_f32, const larch_tensor* b_f16,
                  const larch_tensor* out) {
  return run("add", [&] {
    const auto checked = cpu::check_add(sizer(vs), a_f32, b_f16, out);
    const view a = checked.a, b = checked.b, o = checked.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).add, {input(a), input(b), at(o)}, ew_args{a.rs, b.rs, o.rs, 0}, a.cols, a.rows);
  });
}

larch_status sigmoid_mul(larch_stream* vs, const larch_tensor* x, const larch_tensor* gate,
                          const larch_tensor* out) {
  return run("sigmoid_mul", [&] {
    const auto checked = cpu::check_sigmoid_mul(sizer(vs), x, gate, out);
    const view xv = checked.a, g = checked.b, o = checked.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).sigmoid_mul, {input(xv), input(g), at(o)},
         ew_args{xv.rs, g.rs, o.rs, u32(g.cols)}, xv.cols, xv.rows);
  });
}

larch_status draft_conv(larch_stream* vs, const larch_tensor* x, const larch_tensor* dyn, const larch_tensor* base,
                         uint32_t stage, uint32_t block, const larch_tensor* out) {
  return run("draft_conv", [&] {
    const auto checked = cpu::check_draft_conv(sizer(vs), x, dyn, base, stage, block, out);
    const view xv = checked.x, dv = checked.dyn, bv = checked.base, o = checked.out;
    writable(o);
    const u32 groups = u32(dv.shape[2]);
    each(static_cast<mtl_stream*>(vs), ks(vs).draft_conv, {input(xv), input(dv), input(bv), at(o)},
         draft_conv_args{xv.rs, dv.rs, bv.rs, o.rs, u32(xv.cols), u32(xv.cols) / groups, groups, 2 * stage,
                         o.dtype == LARCH_F32 ? 1u : 0u, block},
         xv.cols, xv.rows);
  });
}

// Gated DeltaNet's arguments from the shared checks: the state view is the layer's [n_slots, per slot].
gdn_args gdn_arguments(const cpu::gdn_checked& c, const larch_gdn_state* state, float eps) {
  const view in = c.in, out = c.out, w = c.w, al = c.alpha, be = c.beta, dt = c.dt_bias, av = c.a, st = c.state,
             slots = c.slots, lens = c.lens, snaps = c.snaps;
  return {in.rs, out.rs, w.rs, al.rs, be.rs, dt.rs, av.rs, slots.rs, lens.rs, snaps.rs, st.rs, u32(slots.rows),
          u32(in.cols), state->kernel, state->k_heads, state->v_heads, state->head_dim, snaps.b ? 1u : 0u, eps,
          1.0f / sqrtf(float(state->head_dim)), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
}

larch_status gdn_conv(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, const larch_gdn_state* state,
                       const larch_tensor* slots_i32, const larch_tensor* q_lens_i32,
                       const larch_tensor* snap_slots_or_null, const larch_tensor* out) {
  return run("gdn_conv", [&] {
    const cpu::gdn_checked c =
        cpu::check_gdn_conv(sizer(vs), x, w, state, slots_i32, q_lens_i32, snap_slots_or_null, out);
    const view xv = c.in, wv = c.w, o = c.out, st = c.state, slots = c.slots, lens = c.lens, snaps = c.snaps;
    writable(o);
    writable(st);
    if (state->kernel > GDN_MAX_TAPS)
      throw unsupported("gdn_conv: a conv kernel wider than " + std::to_string(GDN_MAX_TAPS));
    auto* s = static_cast<mtl_stream*>(vs);
    const gdn_args a = gdn_arguments(c, state, 0.0f);
    if (ks(vs).gdn_conv_blocks && xv.rows > GDN_WIDE_ROWS * slots.rows) {
      // At most a block more than rows / GDN_CONV_BLOCK a sequence; the threads past the call's blocks return.
      each(s, state->kernel == 4 ? ks(vs).gdn_conv_blocks4 : ks(vs).gdn_conv_blocks,
           {input(xv), input(wv), at(st), input(slots), input(lens), input_or(snaps, at(lens)), at(o)}, a, xv.cols,
           (xv.rows + GDN_CONV_BLOCK - 1) / GDN_CONV_BLOCK + slots.rows);
      return;
    }
    if (ks(vs).gdn_conv_rows && xv.rows > GDN_WIDE_ROWS * slots.rows) {
      each(s, ks(vs).gdn_conv_rows,
           {input(xv), input(wv), at(st), input(slots), input(lens), input_or(snaps, at(lens)), at(o)}, a, xv.cols,
           xv.rows);
      each(s, ks(vs).gdn_conv_live, {input(xv), at(st), input(slots), input(lens)}, a, xv.cols, slots.rows);
      return;
    }
    each(s, ks(vs).gdn_conv,
         {input(xv), input(wv), at(st), input(slots), input(lens), input_or(snaps, at(lens)), at(o)}, a, xv.cols,
         slots.rows);
  });
}

larch_status gdn(larch_stream* vs, const larch_tensor* qkv, const larch_tensor* alpha, const larch_tensor* beta,
                  const larch_tensor* dt_bias, const larch_tensor* a_log, float eps, const larch_gdn_state* state,
                  const larch_tensor* slots_i32, const larch_tensor* q_lens_i32,
                  const larch_tensor* snap_slots_or_null, const larch_tensor* out) {
  return run("gdn", [&] {
    const cpu::gdn_checked c = cpu::check_gdn(sizer(vs), qkv, alpha, beta, dt_bias, a_log, eps, state, slots_i32,
                                              q_lens_i32, snap_slots_or_null, out);
    const view in = c.in, al = c.alpha, be = c.beta, dt = c.dt_bias, av = c.a, o = c.out, st = c.state,
               slots = c.slots, lens = c.lens, snaps = c.snaps;
    writable(o);
    writable(st);
    if (state->head_dim % 32 || state->head_dim > GDN_MAX_HD)
      throw unsupported("gdn: head_dim not a multiple of 32 up to 256");
    mtl_stream* s = static_cast<mtl_stream*>(vs);
    // ponytail: by the call's average rows a sequence, so a prefill batched with many decodes walks rows one
    // simdgroup a row; split the call by sequence length when mixed batches show gdn in a profile.
    const bool few = in.rows <= GDN_WIDE_ROWS * slots.rows, wide = few && s->dev->fed.gdn_wide;
    const bool hd64_128 = state->head_dim == 64 || state->head_dim == 128;
    // Check steps: vv_gdn_few, a threadgroup a v head (split GDN_FEW_SPLIT ways) and sequence; a sequence of other
    // lengths in the same call takes its rows in chunks. One row a sequence keeps vv_gdn1, faster there.
    if (id<MTLComputePipelineState> few_rows =
            in.rows > slots.rows && in.rows <= GDN_FEW_MAX * slots.rows && hd64_128
                ? ks(vs).gdn_few[state->head_dim / 128]
                : nil) {
      encode(s, few_rows,
             {input(in), input(al), input(be), input(dt), input(av), at(st), input(slots), input(lens),
              input_or(snaps, at(lens)), at(o), input(lens), input(lens), input(lens), input(lens), input(lens),
              input(lens)},  // no parents or pending rows: lens stands in, unread
             gdn_arguments(c, state, eps), MTLSizeMake(GDN_FEW_SPLIT, state->v_heads, NSUInteger(slots.rows)),
             MTLSizeMake(32, GDN_FEW_SG, 1), false);
      return;
    }
    // Prefill at head_dim 128 under LARCH_METAL_GDN_SCAN: Splash's scan, a threadgroup GDN_SCAN_ROWS rows of a v head.
    if (id<MTLComputePipelineState> scan = few || state->head_dim != 128 ? nil : ks(vs).gdn_scan) {
      encode(s, scan,
             {input(in), input(al), input(be), input(dt), input(av), at(st), input(slots), input(lens),
              input_or(snaps, at(lens)), at(o)},
             gdn_arguments(c, state, eps), MTLSizeMake(128 / GDN_SCAN_ROWS, state->v_heads, NSUInteger(slots.rows)),
             MTLSizeMake(32, GDN_SCAN_SG, 1), false);
      return;
    }
    id<MTLComputePipelineState> chunk = few || !hd64_128 ? nil : ks(vs).gdn_chunk[state->head_dim / 128];
    const uint32_t rows_per_group = (chunk ? 8 : wide ? 1 : GDN_ROWS) * GDN_SG;
    encode(s, chunk ? chunk : wide ? ks(vs).gdn1 : ks(vs).gdn,
           {input(in), input(al), input(be), input(dt), input(av), at(st), input(slots), input(lens),
            input_or(snaps, at(lens)), at(o)},
           gdn_arguments(c, state, eps),
           MTLSizeMake((state->head_dim + rows_per_group - 1) / rows_per_group, state->v_heads, NSUInteger(slots.rows)),
           MTLSizeMake(32, GDN_SG, 1), false);
  });
}

// The tree entries' parents and keeps in their kernels' arguments (keeps optional: none keeps no row).
gdn_args tree_arguments(gdn_args args, const cpu::gdn_tree_checked& t) {
  const view par = t.parents, keeps = t.keeps;
  args.parents_rs = par.rs;
  args.keeps_rs = keeps.rs;
  args.has_keeps = keeps.b ? 1u : 0u;
  args.tree = 1;
  return args;
}

// vv_gdn_conv_tree: gdn_conv's threads, each walking its sequence's tree.
larch_status gdn_conv_tree(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, const larch_gdn_state* state,
                            const larch_tensor* slots_i32, const larch_tensor* q_lens_i32,
                            const larch_tensor* parents_i32, const larch_tensor* keeps_i32_or_null,
                            const larch_tensor* out) {
  return run("gdn_conv_tree", [&] {
    const cpu::gdn_checked c = cpu::check_gdn_conv(sizer(vs), x, w, state, slots_i32, q_lens_i32, nullptr, out);
    const cpu::gdn_tree_checked t = cpu::check_gdn_tree(sizer(vs), c, parents_i32, keeps_i32_or_null);
    const view xv = c.in, wv = c.w, o = c.out, st = c.state, slots = c.slots, lens = c.lens, par = t.parents,
               keeps = t.keeps;
    writable(o);
    writable(st);
    if (state->kernel > GDN_MAX_TAPS)
      throw unsupported("gdn_conv_tree: a conv kernel wider than " + std::to_string(GDN_MAX_TAPS));
    each(static_cast<mtl_stream*>(vs), ks(vs).gdn_conv_tree,
         {input(xv), input(wv), at(st), input(slots), input(lens), input_or(keeps, at(lens)), at(o), input(par),
          input(lens), input(lens), input(lens), input(lens)},  // no pending rows: lens stands in, unread
         tree_arguments(gdn_arguments(c, state, 0.0f), t), xv.cols, slots.rows);
  });
}

// The fold entries' pending tensors in their kernels' arguments (ABI 15).
gdn_args fold_arguments(gdn_args args, const cpu::gdn_fold_checked& p) {
  const view x = p.x, out = p.out, al = p.alpha, be = p.beta, lens = p.lens, rows = p.rows;
  args.pending_in_rs = x.rs;
  args.pending_out_rs = out.rs;
  args.pending_alpha_rs = al.rs;
  args.pending_beta_rs = be.rs;
  args.pending_lens_rs = lens.rs;
  args.pending_rows_rs = rows.rs;
  args.pending = 1;
  args.pending_n = u32(rows.rows);
  args.pending_p = u32(x.rows);
  return args;
}

// vv_gdn_conv_tree with its pending buffers bound: each thread first walks its sequence's pending rows.
larch_status gdn_conv_tree_fold(larch_stream* vs, const larch_tensor* x, const larch_tensor* w,
                                 const larch_gdn_state* state, const larch_tensor* slots_i32,
                                 const larch_tensor* q_lens_i32, const larch_tensor* parents_i32,
                                 const larch_tensor* keeps_i32_or_null, const larch_tensor* pending_x,
                                 const larch_tensor* pending_lens_i32, const larch_tensor* pending_rows_i32,
                                 const larch_tensor* pending_out, const larch_tensor* out) {
  return run("gdn_conv_tree_fold", [&] {
    const cpu::gdn_checked c = cpu::check_gdn_conv(sizer(vs), x, w, state, slots_i32, q_lens_i32, nullptr, out);
    const cpu::gdn_tree_checked t = cpu::check_gdn_tree(sizer(vs), c, parents_i32, keeps_i32_or_null);
    const cpu::gdn_fold_checked p =
        cpu::check_gdn_conv_fold(sizer(vs), c, pending_x, pending_lens_i32, pending_rows_i32, pending_out);
    const view xv = c.in, wv = c.w, o = c.out, st = c.state, slots = c.slots, lens = c.lens, par = t.parents,
               keeps = t.keeps, px = p.x, po = p.out, plens = p.lens, prows = p.rows;
    writable(o);
    writable(st);
    writable(po);
    if (state->kernel > GDN_MAX_TAPS)
      throw unsupported("gdn_conv_tree_fold: a conv kernel wider than " + std::to_string(GDN_MAX_TAPS));
    each(static_cast<mtl_stream*>(vs), ks(vs).gdn_conv_tree,
         {input(xv), input(wv), at(st), input(slots), input(lens), input_or(keeps, at(lens)), at(o), input(par),
          input(px), at(po), input(plens), input(prows)},
         fold_arguments(tree_arguments(gdn_arguments(c, state, 0.0f), t), p), xv.cols, slots.rows);
  });
}

// One simdgroup a state row (vv_gdn1's layout, R = 1), whatever the rows: a branch's rows alone (at most 32 a sequence,
// larch.h's tree mask) run on vv_gdn1, and a row's math is vv_gdn's at every R; the slot's state kept beside the live
// one (m0) fits at one row. A folding check step's rows (gdn's few-row case) take vv_gdn_few in its tree mode
// instead: its chains of up to a chunk run Splash's verify layout, the rest the same walk; vv_gdn1's bits either way.
larch_status gdn_tree(larch_stream* vs, const larch_tensor* qkv, const larch_tensor* alpha, const larch_tensor* beta,
                       const larch_tensor* dt_bias, const larch_tensor* a_log, float eps, const larch_gdn_state* state,
                       const larch_tensor* slots_i32, const larch_tensor* q_lens_i32, const larch_tensor* parents_i32,
                       const larch_tensor* keeps_i32_or_null, const larch_tensor* out) {
  return run("gdn_tree", [&] {
    const cpu::gdn_checked c = cpu::check_gdn(sizer(vs), qkv, alpha, beta, dt_bias, a_log, eps, state, slots_i32,
                                              q_lens_i32, nullptr, out);
    const cpu::gdn_tree_checked t = cpu::check_gdn_tree(sizer(vs), c, parents_i32, keeps_i32_or_null);
    const view in = c.in, al = c.alpha, be = c.beta, dt = c.dt_bias, av = c.a, o = c.out, st = c.state,
               slots = c.slots, lens = c.lens, par = t.parents, keeps = t.keeps;
    writable(o);
    writable(st);
    if (state->head_dim % 32 || state->head_dim > GDN_MAX_HD)
      throw unsupported("gdn_tree: head_dim not a multiple of 32 up to 256");
    // ponytail: by the call's average rows a sequence (a chain check's, up to a chunk); a draft tree's sequence in
    // such a call walks its state rows 8 a simdgroup (vv_gdn_few's tree fallback). Split trees out to vv_gdn_tree
    // when LARCH_DRAFT_TREE runs on Metal by default.
    const bool hd64_128 = state->head_dim == 64 || state->head_dim == 128;
    if (id<MTLComputePipelineState> few_rows =
            in.rows > slots.rows && in.rows <= GDN_FEW_ROWS * slots.rows && hd64_128
                ? ks(vs).gdn_few[state->head_dim / 128]
                : nil) {
      encode(static_cast<mtl_stream*>(vs), few_rows,
             {input(in), input(al), input(be), input(dt), input(av), at(st), input(slots), input(lens),
              input_or(keeps, at(lens)), at(o), input(par), input(lens), input(lens), input(lens), input(lens),
              input(lens)},  // no pending rows: lens stands in, unread
             tree_arguments(gdn_arguments(c, state, eps), t),
             MTLSizeMake(GDN_FEW_SPLIT, state->v_heads, NSUInteger(slots.rows)), MTLSizeMake(32, GDN_FEW_SG, 1),
             false);
      return;
    }
    encode(static_cast<mtl_stream*>(vs), ks(vs).gdn_tree,
           {input(in), input(al), input(be), input(dt), input(av), at(st), input(slots), input(lens),
            input_or(keeps, at(lens)), at(o), input(par), input(lens), input(lens), input(lens), input(lens),
            input(lens)},  // no pending rows: lens stands in, unread
           tree_arguments(gdn_arguments(c, state, eps), t),
           MTLSizeMake((state->head_dim + GDN_SG - 1) / GDN_SG, state->v_heads, NSUInteger(slots.rows)),
           MTLSizeMake(32, GDN_SG, 1), false);
  });
}

// gdn_tree's kernels with the pending buffers bound: a check step's chains of up to a chunk, each with up to a chunk
// of pending rows, on vv_gdn_few_fold, which stages the pending rows beside the chunk's; the rest on gdn_tree_row,
// which folds a simdgroup's state row first. vv_gdn1's bits either way.
larch_status gdn_tree_fold(larch_stream* vs, const larch_tensor* qkv, const larch_tensor* alpha,
                            const larch_tensor* beta, const larch_tensor* dt_bias, const larch_tensor* a_log, float eps,
                            const larch_gdn_state* state, const larch_tensor* slots_i32,
                            const larch_tensor* q_lens_i32, const larch_tensor* parents_i32,
                            const larch_tensor* keeps_i32_or_null, const larch_tensor* pending_qkv,
                            const larch_tensor* pending_alpha, const larch_tensor* pending_beta,
                            const larch_tensor* pending_lens_i32, const larch_tensor* pending_rows_i32,
                            const larch_tensor* out) {
  return run("gdn_tree_fold", [&] {
    const cpu::gdn_checked c = cpu::check_gdn(sizer(vs), qkv, alpha, beta, dt_bias, a_log, eps, state, slots_i32,
                                              q_lens_i32, nullptr, out);
    const cpu::gdn_tree_checked t = cpu::check_gdn_tree(sizer(vs), c, parents_i32, keeps_i32_or_null);
    const cpu::gdn_fold_checked p = cpu::check_gdn_fold(sizer(vs), c, pending_qkv, pending_alpha, pending_beta,
                                                        pending_lens_i32, pending_rows_i32);
    const view in = c.in, al = c.alpha, be = c.beta, dt = c.dt_bias, av = c.a, o = c.out, st = c.state,
               slots = c.slots, lens = c.lens, par = t.parents, keeps = t.keeps, pq = p.x, pa = p.alpha, pb = p.beta,
               plens = p.lens, prows = p.rows;
    writable(o);
    writable(st);
    if (state->head_dim % 32 || state->head_dim > GDN_MAX_HD)
      throw unsupported("gdn_tree_fold: head_dim not a multiple of 32 up to 256");
    const bool hd64_128 = state->head_dim == 64 || state->head_dim == 128;
    const gdn_args args = fold_arguments(tree_arguments(gdn_arguments(c, state, eps), t), p);
    if (id<MTLComputePipelineState> few_rows =
            in.rows > slots.rows && in.rows <= GDN_FEW_ROWS * slots.rows && hd64_128
                ? ks(vs).gdn_few_fold[state->head_dim / 128]
                : nil) {
      encode(static_cast<mtl_stream*>(vs), few_rows,
             {input(in), input(al), input(be), input(dt), input(av), at(st), input(slots), input(lens),
              input_or(keeps, at(lens)), at(o), input(par), input(pq), input(pa), input(pb), input(plens),
              input(prows)},
             args, MTLSizeMake(GDN_FEW_SPLIT, state->v_heads, NSUInteger(slots.rows)), MTLSizeMake(32, GDN_FEW_SG, 1),
             false);
      return;
    }
    encode(static_cast<mtl_stream*>(vs), ks(vs).gdn_tree,
           {input(in), input(al), input(be), input(dt), input(av), at(st), input(slots), input(lens),
            input_or(keeps, at(lens)), at(o), input(par), input(pq), input(pa), input(pb), input(plens), input(prows)},
           args, MTLSizeMake((state->head_dim + GDN_SG - 1) / GDN_SG, state->v_heads, NSUInteger(slots.rows)),
           MTLSizeMake(32, GDN_SG, 1), false);
  });
}

// Every layer's K and V of each slot pair in one dispatch: z is the layer and K or V.
larch_status kv_copy(larch_stream* vs, const larch_tensor* from_i32, const larch_tensor* to_i32,
                      const larch_kv_pool* pool) {
  return run("kv_copy", [&] {
    const cpu::kv_copy_checked checked = cpu::check_kv_copy(sizer(vs), from_i32, to_i32, pool);
    const view from = checked.from, to = checked.to;
    // Layers 0 and 1 (or 0 twice) give the layer stride; the checks above already took the pool's geometry.
    larch_kv_pool first = *pool, second = *pool;
    first.layer = 0;
    second.layer = pool->n_layers > 1 ? 1 : 0;
    const cpu::kv_copy_checked l0 = cpu::check_kv_copy(sizer(vs), from_i32, to_i32, &first),
                               l1 = cpu::check_kv_copy(sizer(vs), from_i32, to_i32, &second);
    const view pk = l0.pool_k, pv = l0.pool_v, pk1 = l1.pool_k, pv1 = l1.pool_v;
    need(!pk.b->readonly && !pv.b->readonly, "the pool is a read-only wrapped buffer");
    need(pk1.off - pk.off == pv1.off - pv.off, "K and V layers a different size apart");
    const kv_copy_args args{from.rs, to.rs, pk.rs, pk1.off - pk.off, u32(pk.rows)};
    // Every layer's bytes, so the barrier tracker orders this against the attention that reads any of them (at()
    // spans one layer).
    const uint64_t span = args.layer_bytes * (pool->n_layers - 1) + uint64_t(pk.rows) * pk.rs;
    const arg k = at(pk), v = at(pv);
    each(static_cast<mtl_stream*>(vs), ks(vs).kv_copy,
         {input(from), input(to), {k.buf, k.off, span}, {v.buf, v.off, span}}, args, int64_t(pk.rs), from.rows,
         int64_t(pool->n_layers) * 2);
  });
}

larch_status kv_write(larch_stream* vs, const larch_tensor* k, const larch_tensor* v,
                       const larch_tensor* slots_i32, const larch_kv_pool* pool) {
  return run("kv_write", [&] {
    const auto checked = cpu::check_kv_write(sizer(vs), k, v, slots_i32, pool);
    const view kv = checked.k, vv = checked.v, slots = checked.slots, pk = checked.pool_k, pv = checked.pool_v;
    need(!pk.b->readonly && !pv.b->readonly, "the pool is a read-only wrapped buffer");
    const bool q8 = pool->dtype == LARCH_Q8_0;  // the dispatch's kv_dtypes admit f16 and q8_0 only
    each(static_cast<mtl_stream*>(vs), q8 ? ks(vs).kv_write_q8 : ks(vs).kv_write,
         {input(kv), input(vv), input(slots), at(pk), at(pv)}, ew_args{kv.rs, vv.rs, slots.rs, u32(kv.cols)},
         q8 ? kv.cols / 32 : kv.cols, kv.rows);
  });
}

// The stream's fused-entry scratch (fuse) of at least bytes, for the entries' intermediates the sequence keeps in
// buffers of its own.
void grow_fuse(mtl_stream* s, uint64_t bytes) {
  if (s->fuse.buf && s->fuse.bytes >= bytes) return;  // work queued with the old buffer keeps it alive
  if (bytes > s->dev->dev.maxBufferLength) throw std::bad_alloc();
  s->fuse.buf = [s->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  if (!s->fuse.buf) throw std::bad_alloc();
  s->fuse.ops = vv_metal_ops();
  s->fuse.bytes = static_cast<larch_buffer&>(s->fuse).bytes = bytes;
}

// mmvq_id of gate_w and of up_w and their silu_mul in one kernel where mmvq_id would run per (row, slot) pair: the
// same kernel's sums for each, each rounded to f16 as mmvq_id stores it, then silu_mul's expression, so the bytes are
// the sequence's. Elsewhere (a prefill, mixed formats, formats without the kernel) UNSUPPORTED: the sequence runs.
larch_status fused_moe_gate_up(larch_stream* vs, const larch_tensor* gate_w, const larch_tensor* up_w,
                               const larch_tensor* x_f16, const larch_tensor* ids_i32, const larch_tensor* out) {
  return run("fused_moe_gate_up", [&] {
    const auto c = cpu::check_fused_moe_gate_up(sizer(vs), gate_w, up_w, x_f16, ids_i32, out);
    const view g = c.gate.w, u = c.up.w, x = c.gate.x, ids = c.gate.ids, o = c.gate.out;
    const int64_t slots = ids.cols, n = o.shape[o.ndim - 1], experts = g.rows / n, pairs = x.rows * slots;
    if (g.rows > UINT32_MAX || g.cols > UINT32_MAX || pairs > int64_t(UINT32_MAX))
      throw unsupported("fused_moe_gate_up: a dimension or rows x slots of 2^32 or more");
    mtl_stream* s = static_cast<mtl_stream*>(vs);
    // Planes gate and up (LARCH_METAL_EXPERT_PLANES) take the planes passes; with one of them planes, the sequence
    // runs.
    const bool planes_g = pl_planes_of(g.dtype) != PL_FORMATS, planes_u = pl_planes_of(u.dtype) != PL_FORMATS;
    if (planes_g && planes_u && g.dtype == u.dtype) {
      moe_planes(s, g, &u, x, ids, view(), o, id_args{});
      return;
    }
    if (planes_g || planes_u) throw unsupported("fused_moe_gate_up: one of gate and up in planes");
    // Where mmvq_id takes LARCH_METAL_MOE_STAGED_ROWS's passes for gate and up, so does this (their sums, then
    // silu_mul's expression: the sequence's bytes); where it takes them for one or in two formats, the sequence runs.
    const bool staged_g = staged_fits(s, g, x, ids, o, false), staged_u = staged_fits(s, u, x, ids, o, false);
    if (staged_g && staged_u && g.dtype == u.dtype) {
      moe_staged(s, g, &u, x, ids, view(), o, id_args{});
      return;
    }
    if (staged_g || staged_u) throw unsupported("fused_moe_gate_up: the sequence takes the staged passes");
    // mmvq_id's per-pair test, so the fused call takes the kernel the sequence would.
    if (!id_per_pair(s, g.dtype, g.cols, experts, pairs) || g.dtype != u.dtype || g.rs != u.rs)
      throw unsupported("fused_moe_gate_up: not one per-pair format");
    const id<MTLComputePipelineState> narrow = g.cols < 1024 ? ks(vs).moe_gu_n[g.dtype] : nil;
    const id<MTLComputePipelineState> pso = narrow ? narrow : ks(vs).moe_gu[g.dtype];
    if (!pso) throw unsupported("fused_moe_gate_up: no fused kernel for this format");
    writable(o);
    const id_args a{x.rs, x.ndim == 3 ? uint64_t(g.cols) * 2 : 0, g.rs, ids.rs, 0, o.rs, uint64_t(n) * 2, 0, u32(n),
                    u32(g.cols), u32(slots), 0, 0, 0, u32(experts), u32(x.rows), 0, 0, 0};
    const int64_t cols = MMVQ1_SG * (narrow ? MMVQ1N_C : MMVQ1_NR);
    groups(s, pso, {input(g), input(x), input(ids), input(g), input(u), at(o)}, a, (n + cols - 1) / cols,
           32 * MMVQ1_SG, pairs);
  });
}

// ABI 16 under LARCH_METAL_MOE_SHARED: fused_moe_gate_up's planes passes (moe_planes) with the shared expert's gate and
// up as more tiles of the staged gate/up pass, read on x in place, its activation stored as the routes' (sh_takes:
// 3 rows or more, one call's routes). Elsewhere, and at 0, UNSUPPORTED before anything is written: the caller runs
// fused_moe_gate_up and the shared expert's ops.
larch_status fused_moe_gate_up_shared(larch_stream* vs, const larch_tensor* gate_w, const larch_tensor* up_w,
                                      const larch_tensor* x_f16, const larch_tensor* ids_i32, const larch_tensor* out,
                                      const larch_tensor* shared_gate_w, const larch_tensor* shared_up_w,
                                      const larch_tensor* shared_act) {
  return run("fused_moe_gate_up_shared", [&] {
    const auto c = cpu::check_fused_moe_gate_up_shared(sizer(vs), gate_w, up_w, x_f16, ids_i32, out, shared_gate_w,
                                                       shared_up_w, shared_act);
    const view g = c.routed.gate.w, u = c.routed.up.w, x = c.routed.gate.x, ids = c.routed.gate.ids,
               o = c.routed.gate.out, sg = c.shared_gate.b_t, su = c.shared_up.b_t, act = c.shared_gate.c;
    auto* s = static_cast<mtl_stream*>(vs);
    const int64_t n = o.shape[o.ndim - 1];
    if (pl_planes_of(g.dtype) == PL_FORMATS || g.dtype != u.dtype || g.rows > UINT32_MAX || g.cols > UINT32_MAX ||
        !sh_takes(s, sg, &su, x, g, n, ids.cols))
      throw unsupported("fused_moe_gate_up_shared: not planes experts and a shared expert the staged pass takes "
                        "(LARCH_METAL_MOE_SHARED, 3 rows or more, the expert's shape)");
    at(act);
    writable(act);
    const sh_pass p{x, sg, su, act};
    moe_planes(s, g, &u, x, ids, view(), o, id_args{}, &p);
  });
}

// LARCH_METAL_MOE_TAIL_REDUCE: where mmvq_id's call c (weighted, on planes experts) takes the staged passes (moe_planes
// from 3 rows), runs them as moe_planes does, in calls of at most LARCH_METAL_MOE_GROUP_PAIRS routes, each without
// vv_moe_reduce and followed by fused_moe_down's tail on its rows (vv_moe_down_tail_reduce: the shared expert's gated
// output in sh, f16 [rows, d] at sh_off of s->fuse, by gate when `shared`, then the weighted sums), onto x: true.
// False, having encoded nothing, where it does not (mmvq_id and vv_moe_down_tail run). With sh (LARCH_METAL_MOE_SHARED:
// one call, `shared`), the shared expert's down runs in the pass's own tiles and the tail reads its f32 sums, not
// s->fuse.
bool staged_down_tail(mtl_stream* s, const cpu::mmvq_id_checked& c, const view& x, const view& gate, bool shared,
                      const sh_pass* sh = nullptr) {
  const view w = c.w, a = c.x, ids = c.ids, wt = c.weights, o = c.out;
  const kernels& kk = s->dev->k;
  const int64_t slots = ids.cols, n = o.shape[o.ndim - 1], k = w.cols;
  if (!s->dev->fed.moe_tail_reduce || !kk.moe_down_tail_reduce || !kk.pl_st_gu[0] || !wt.b || c.bias.buf ||
      pl_planes_of(w.dtype) == PL_FORMATS || a.rows < 3 || slots > int64_t(PL_GROUP_MAX_PAIRS))
    return false;
  // moe_planes' own layout test, so the passes run as its staged calls would.
  if (n <= 0 || k % 256 || n % 64 || w.rows % n || w.rows / n > MOE_ROUTE_MAX || ids.rs != uint64_t(slots) * 4 ||
      a.off % 16 || a.rs % 16 || (a.ndim == 3 && a.rs != uint64_t(slots * k) * 2) || w.off % 16 ||
      w.rows > UINT32_MAX || k > UINT32_MAX)
    return false;
  const int64_t per = int64_t(s->dev->fed.moe_group_pairs) / slots, d = x.cols;
  if (sh && a.rows > per) return false;
  for (int64_t r0 = 0; r0 < a.rows; r0 += per) {
    const int64_t r = std::min(per, a.rows - r0);
    const view xr = rows_of(x, r0, r), wr = rows_of(wt, r0, r);
    arg sums{};
    moe_staged(s, w, nullptr, rows_of(a, r0, r), rows_of(ids, r0, r), wr, rows_of(o, r0, r), id_args{}, &sums, sh);
    // The shared expert's output: its f32 sums past the routes' (sh), else mmvq's f16 rows in s->fuse.
    const arg sa = sh ? arg{sums.buf, sums.off + uint64_t(r * slots * d) * 4, uint64_t(r * d) * 4}
                      : arg{s->fuse.buf, uint64_t(r0 * d) * 2, uint64_t(r * d) * 2};
    each(s, kk.moe_down_tail_reduce,
         {at(xr), input(sa), shared ? input(rows_of(gate, r0, r)) : input(sa), input(sums), input(wr)},
         moe_tail_reduce_args{xr.rs, uint64_t(d) * (sh ? 4 : 2), shared ? gate.rs : 0, wr.rs,
                              sh ? 2u : shared ? 1u : 0u, u32(d), u32(slots), 0},
         d, r);
  }
  return true;
}

// The shared expert's mmvq and the routed experts' weighted mmvq_id into scratch, then one vv_moe_down_tail for the
// shared gate's sigmoid_mul and both adds: the sequence's kernels and arithmetic, so its bytes, in 3 dispatches of 5.
larch_status fused_moe_down(larch_stream* vs, const larch_tensor* down_w, const larch_tensor* act,
                            const larch_tensor* ids, const larch_tensor* weights, const larch_tensor* shared_w,
                            const larch_tensor* shared_act, const larch_tensor* shared_gate, const larch_tensor* x) {
  auto* s = static_cast<mtl_stream*>(vs);
  cpu::fused_down_checked c;
  int64_t rows = 0, d = 0;
  bool written = false;  // ABI 6: an f16 x (no shared expert) is written with the routed down alone
  larch_status st = run("fused_moe_down", [&] {
    c = cpu::check_fused_moe_down(sizer(vs), down_w, act, ids, weights, shared_w, shared_act, shared_gate, x);
    writable(view(c.x));
    if ((written = c.x.dtype == LARCH_F16)) return;
    rows = c.x.rows, d = c.x.cols;
    if (rows) grow_fuse(s, uint64_t(rows * d) * 4);  // two f16 [rows, d]
  });
  if (st) return st;
  if (written) return mmvq_id(vs, down_w, act, ids, nullptr, weights, x);  // the written form is mmvq_id's bytes
  if (!rows) return st;
  const uint64_t one = uint64_t(rows * d) * 2;
  const larch_tensor sh{&s->fuse, 0, LARCH_F16, 2, {rows, d}, {d, 1}}, t{&s->fuse, one, LARCH_F16, 2, {rows, d}, {d, 1}};
  bool tailed = false;
  // LARCH_METAL_MOE_SHARED: the shared expert's down in the routed pass's tiles, its sums read by the tail.
  if (shared_w && s->dev->fed.moe_shared) {
    st = run("fused_moe_down", [&] {
      const view sw = c.shared.b_t, sa = c.shared.a, dout = c.down.out;
      if (sh_takes(s, sw, nullptr, sa, view(c.down.w), dout.shape[dout.ndim - 1], view(c.down.ids).cols)) {
        const sh_pass p{sa, sw, view(), view()};
        tailed = staged_down_tail(s, c.down, view(c.x), view(c.shared_gate), true, &p);
      }
    });
    if (st || tailed) return st;
  }
  if (shared_w && (st = mmvq(vs, shared_w, shared_act, nullptr, &sh))) return st;
  // LARCH_METAL_MOE_TAIL_REDUCE: the routed down's f32 sums go straight to the tail, a call at a time.
  st = run("fused_moe_down", [&] {
    tailed = staged_down_tail(s, c.down, view(c.x), shared_w ? view(c.shared_gate) : view(), shared_w != nullptr);
  });
  if (st || tailed) return st;
  if ((st = mmvq_id(vs, down_w, act, ids, nullptr, weights, &t))) return st;
  return run("fused_moe_down", [&] {
    const view xv = c.x;
    const arg sa{s->fuse.buf, 0, one}, ta{s->fuse.buf, one, one};
    each(s, ks(vs).moe_down_tail, {at(xv), input(sa), shared_w ? input(view(c.shared_gate)) : input(sa), input(ta)},
         moe_tail_args{xv.rs, uint64_t(d) * 2, shared_w ? uint64_t(c.shared_gate.row_bytes) : 0, uint64_t(d) * 2,
                       shared_w ? 1u : 0u},
         d, rows);
  });
}

// The gate's sigmoid_mul (into fuse), then mmvq's own kernel with the residual add in its store (mmvq_rows' add): the
// sequence's kernels and arithmetic, so its bytes, in 1 dispatch of 2 (2 of 3 gated). At 1 and 2 rows only, where
// mmvq takes the vv_mmvq* kernels that store through store_c; elsewhere, and under LARCH_METAL_FUSED_PROJ_ADD=0,
// UNSUPPORTED before anything is written.
larch_status fused_proj_add(larch_stream* vs, const larch_tensor* w_quant, const larch_tensor* in,
                            const larch_tensor* gate, const larch_tensor* x) {
  auto* s = static_cast<mtl_stream*>(vs);
  int64_t rows = 0, k = 0;
  larch_status st = run("fused_proj_add", [&] {
    const auto c = cpu::check_fused_proj_add(sizer(vs), w_quant, in, gate, x);
    native_weights(c.proj.b_t, "fused_proj_add");
    writable(c.proj.c);
    if (!s->dev->fed.fused_proj_add) throw unsupported("fused_proj_add: LARCH_METAL_FUSED_PROJ_ADD=0");
    rows = c.proj.a.rows, k = c.proj.a.cols;
    if (rows > 2) throw unsupported("fused_proj_add: more than 2 rows (mmvq's matrix tile stores on its own)");
    if (gate && rows) grow_fuse(s, uint64_t(rows * k) * 2);  // g, f16 [rows, k]
  });
  if (st || !rows) return st;
  const larch_tensor g{&s->fuse, 0, LARCH_F16, 2, {rows, k}, {k, 1}};
  if (gate && (st = sigmoid_mul(vs, in, gate, &g))) return st;
  return run("fused_proj_add", [&] {
    const auto c = cpu::check_mmvq(sizer(vs), w_quant, gate ? &g : in, nullptr, x);
    s->check = false;  // mmvq's drafter-mode mark, as the sequence's mmvq leaves it
    mmvq_rows(vs, c.b_t, c.a, c.bias, c.c, true);
  });
}

// gdn_conv, gdn with out for o, then one vv_gdn_norm_gate for the per-head qk_norm and silu_mul by z in place: the
// sequence's kernels and arithmetic, so its bytes, in 3 dispatches of 4. The ops' own refusals (a conv wider than
// GDN_MAX_TAPS, head_dim not a multiple of 32 up to GDN_MAX_HD, a tensor off its element size's alignment) and
// LARCH_METAL_FUSED_GDN=0 answer UNSUPPORTED before anything is written.
larch_status fused_gdn(larch_stream* vs, const larch_tensor* qkv, const larch_tensor* conv_w, const larch_tensor* alpha,
                       const larch_tensor* beta, const larch_tensor* dt_bias, const larch_tensor* a, float eps,
                       const larch_gdn_state* state, const larch_tensor* slots, const larch_tensor* q_lens,
                       const larch_tensor* snaps, const larch_tensor* norm_w, const larch_tensor* z,
                       const larch_tensor* conv, const larch_tensor* out) {
  auto* s = static_cast<mtl_stream*>(vs);
  larch_status st = run("fused_gdn", [&] {
    cpu::check_fused_gdn(sizer(vs), qkv, conv_w, alpha, beta, dt_bias, a, eps, state, slots, q_lens, snaps, norm_w, z,
                         conv, out);
    if (!s->dev->fed.fused_gdn) throw unsupported("fused_gdn: LARCH_METAL_FUSED_GDN=0");
    if (state->kernel > GDN_MAX_TAPS)
      throw unsupported("fused_gdn: a conv kernel wider than " + std::to_string(GDN_MAX_TAPS));
    if (state->head_dim % 32 || state->head_dim > GDN_MAX_HD)
      throw unsupported("fused_gdn: head_dim not a multiple of 32 up to 256");
    // Every tensor the three dispatches bind, as they bind it (its alignment, an output's buffer): a refusal comes
    // here, before gdn_conv and gdn write the state, which the caller's sequence then runs from as it stood.
    const cpu::gdn_checked cv = cpu::check_gdn_conv(sizer(vs), qkv, conv_w, state, slots, q_lens, snaps, conv);
    const cpu::gdn_checked d =
        cpu::check_gdn(sizer(vs), conv, alpha, beta, dt_bias, a, eps, state, slots, q_lens, snaps, out);
    const auto gate = cpu::check_silu_mul(sizer(vs), z, out, out);
    const view nw = view(cpu::check_tensor(sizer(vs), norm_w, "norm_w"));
    for (const view& v : {view(cv.in), view(cv.w), view(cv.state), view(cv.slots), view(cv.lens), view(cv.snaps),
                          view(cv.out), view(d.alpha), view(d.beta), view(d.dt_bias), view(d.a), view(d.state),
                          view(d.out), view(gate.a), nw})
      if (v.b) at(v);
    for (const view& v : {view(cv.out), view(cv.state), view(d.state), view(d.out)}) writable(v);
  });
  if (st) return st;
  if ((st = gdn_conv(vs, qkv, conv_w, state, slots, q_lens, snaps, conv))) return st;
  if ((st = gdn(vs, conv, alpha, beta, dt_bias, a, eps, state, slots, q_lens, snaps, out))) return st;
  return run("fused_gdn", [&] {
    const auto c = cpu::check_silu_mul(sizer(vs), z, out, out);
    const auto n = cpu::check_tensor(sizer(vs), norm_w, "norm_w");
    const view o = c.out, zv = c.a, wv = view(n);
    const int64_t heads = state->v_heads, hd = state->head_dim, per = o.rows < 16 ? 1 : std::min<int64_t>(heads, 8);
    groups(s, ks(vs).gdn_norm_gate, {at(o), input(wv), input(zv)},
           gate_norm_args{o.rs, wv.rs, zv.rs, u32(hd), u32(heads), eps}, o.rows * ((heads + per - 1) / per),
           NSUInteger(per * 32));
  });
}

// One projection vv_proj runs: w's product of x into o, as gemm (an f16 w) or mmvq (a K-quant w) stores it; with up
// (a gu segment), w is a gate and o gets silu_mul of the gate's and up's products.
struct proj_part {
  view w, o, up;
};

// Whether vv_proj gives w's product of x (rows rows) the bytes of the op the sequence runs: an f16 w where gemm takes
// vv_gemv_mx (LARCH_METAL_GEMV_MX: vv_proj_mx runs every segment, to GEMV_WIDE_M rows) or, without it, vv_gemv (to
// GEMV_M rows) or, where s has vv_proj16, vv_gemv16 (to GEMV_WIDE_M); a Q3_K to Q6_K w at 1 row (mmvq's vv_mmvq1_*;
// from 2 rows mmvq picks other kernels).
bool proj_takes(const mtl_stream* s, const view& x, const view& w, int64_t rows) {
  if (w.dtype == LARCH_F16 && s->dev->k.proj_mx) return rows <= GEMV_WIDE_M && gemv_mx_takes(s, x, w);
  if (w.dtype == LARCH_F16) return rows <= (s->dev->k.proj16 && s->dev->k.gemv16 ? GEMV_WIDE_M : GEMV_M);
  return rows == 1 && (w.dtype == LARCH_Q3_K || w.dtype == LARCH_Q4_K || w.dtype == LARCH_Q5_K || w.dtype == LARCH_Q6_K);
}

// vv_proj of x (rows > 0) over parts (2 to PROJ_SEGS, each proj_takes at x's rows, at most one with up): one dispatch.
void proj(mtl_stream* s, const view& x, const std::vector<proj_part>& parts) {
  proj_args a{};
  a.segs = u32(parts.size());
  const arg xa = input(x);
  arg w[PROJ_SEGS] = {xa, xa, xa, xa}, o[PROJ_SEGS] = {xa, xa, xa, xa}, up = xa;  // unused bindings read x
  int64_t first = 0;
  // vv_proj_mx: kind 0 on vv_gemv_mx's 8-column tiles, a K-quant on GEMV_MX_SG simdgroups a threadgroup.
  const bool mx = s->dev->k.proj_mx;
  const int64_t sg = mx ? GEMV_MX_SG : GEMV_SG;
  for (size_t i = 0; i < parts.size(); ++i) {
    const view &wv = parts[i].w, &ov = parts[i].o, &uv = parts[i].up;
    proj_seg& g = a.seg[i];
    g.p = mm_args{x.rs, wv.rs, ov.rs, 0, u32(x.rows), u32(wv.rows), u32(wv.cols), 0, ov.dtype == LARCH_F32 ? 1u : 0u,
                  1.0f, 0.0f, 0, 0};
    g.kind = wv.dtype == LARCH_F16 ? 0u : u32(cpu::info(wv.dtype).bytes);  // 110, 144, 176 or 210
    g.first = u32(first);
    g.gu = uv.b ? 1u : 0u;
    g.up_rs = uv.rs;
    w[i] = input(wv);
    o[i] = at(ov);
    if (uv.b) up = input(uv);
    first += !g.kind ? (mx ? (wv.rows + 7) / 8 : wv.rows) : (wv.rows + sg * MMVQ1_NR - 1) / (sg * MMVQ1_NR);
  }
  const id<MTLComputePipelineState> pso = mx ? s->dev->k.proj_mx : x.rows > GEMV_M ? s->dev->k.proj16 : s->dev->k.proj;
  groups(s, pso, {xa, w[0], w[1], w[2], w[3], up, o[0], o[1], o[2], o[3]}, a, first, NSUInteger(32 * sg));
}

static bool mmvq_mx_join(mtl_stream* s, const view& x, const proj_part* parts, size_t count);

// rmsnorm, then one vv_proj for the router's and the shared gate input's gemms and, at 1 row on a Q3_K to Q6_K shared
// gate and up of one format, the shared expert's gate, up and silu_mul (fused_moe_gate_up's arithmetic on mmvq's
// one-row sums), then moe_route: 3 dispatches of 7 at a decode row. At 2 to 16 rows the shared gate, up and silu_mul
// run as their ops (mmvq leaves its one-row kernel there): 6 of 7, or 5 where LARCH_METAL_SHARED_JOIN runs the gate and
// up in one vv_pl_mxs dispatch. Every output is its op's bytes; the two gemms the
// entry replaces are gemm's own columns (vv_gemv_mx's, else vv_gemv's: proj_takes). Fewer than two projections to join
// (no shared expert, more than 16 rows, an f16 weight gemm would not run on the tile vv_proj has) and
// LARCH_METAL_FUSED_MOE_IN=0 answer UNSUPPORTED before anything is written, as does any refusal of the ops it runs.
larch_status fused_moe_in(larch_stream* vs, const larch_tensor* x, const larch_tensor* norm_w, float eps,
                          const larch_tensor* h, const larch_tensor* router, const larch_tensor* logits,
                          const larch_tensor* ids, const larch_tensor* weights, const larch_tensor* shared_gate_w,
                          const larch_tensor* shared_up_w, const larch_tensor* shared_act,
                          const larch_tensor* gate_inp, const larch_tensor* shared_gate) {
  auto* s = static_cast<mtl_stream*>(vs);
  cpu::fused_moe_in_checked c;
  std::vector<proj_part> parts;
  bool joint = false;  // the shared gate, up and silu_mul join vv_proj
  int64_t rows = 0, sf = 0;
  larch_status st = run("fused_moe_in", [&] {
    c = cpu::check_fused_moe_in(sizer(vs), x, norm_w, h, router, logits, ids, weights, shared_gate_w, shared_up_w,
                                shared_act, gate_inp, shared_gate);
    const view hv = c.norm.out, lg = c.route.logits;
    rows = hv.rows;
    if (!s->dev->fed.fused_moe_in) throw unsupported("fused_moe_in: LARCH_METAL_FUSED_MOE_IN=0");
    if (!s->dev->k.proj) throw unsupported("fused_moe_in: no vv_proj pipeline on this device");
    // The ops' own refusals, before the norm writes h: every tensor's alignment (at), outputs, formats, expert count.
    for (const view& v : {view(c.norm.x), view(c.norm.w), hv, view(c.router.b_t), lg, view(c.route.ids),
                          view(c.route.weights)})
      if (v.b) at(v);
    if (x) writable(hv);
    writable(lg);
    writable(view(c.route.ids));
    writable(view(c.route.weights));
    if (lg.cols > MOE_ROUTE_MAX) throw unsupported("fused_moe_in: more than 512 experts (moe_route)");
    if (gate_inp) {  // ABI 16: it may come without the shared gate and up (fused_moe_gate_up_shared runs them)
      for (const view& v : {view(c.gate_inp.b_t), view(c.gate_inp.c)}) at(v);
      writable(view(c.gate_inp.c));
    }
    if (shared_gate_w) {
      const view g = c.shared_gate.b_t, u = c.shared_up.b_t, act = c.shared_gate.c;
      // A planes shared gate and up (dense planes) never join vv_proj (proj_takes): they run as their mmvq.
      for (const view& v : {g, u, act}) at(v);
      writable(act);
      sf = act.cols;
      joint = g.dtype != LARCH_F16 && g.dtype == u.dtype && proj_takes(s, hv, g, rows);
      // Not joined, they run as their own mmvq on h once the norm and the route have written: a planes gate or up
      // that mmvq would refuse (pl_mmvq) refuses the call here, before anything is written.
      if (!joint && rows)
        for (const view& w : {g, u})
          if (pl_planes_of(w.dtype) != PL_FORMATS) {
            pl_dense_takes(s, w, "fused_moe_in");
            if (!pl_mmvq_takes(s, w, hv))
              throw unsupported("fused_moe_in: no planes tile for the shared gate or up at these rows or alignment");
          }
    }
    if (!rows) return;
    // Both gemms are f16 (check_gemm); they join together or not at all (under LARCH_METAL_GEMV_MX the tile takes
    // each by its shape), and the shared gate and up only with them.
    const bool gemms = proj_takes(s, hv, view(c.router.b_t), rows) &&
                       (!gate_inp || proj_takes(s, hv, view(c.gate_inp.b_t), rows));
    if (gemms) parts.push_back({c.router.b_t, lg, view()});
    if (gemms && gate_inp) parts.push_back({c.gate_inp.b_t, c.gate_inp.c, view()});
    if (gemms && joint) parts.push_back({c.shared_gate.b_t, c.shared_gate.c, c.shared_up.b_t});
    if (parts.size() < 2) throw unsupported("fused_moe_in: fewer than two projections to join (no shared expert, or "
                                            "more rows than vv_proj takes)");
    if (shared_gate_w && !joint) grow_fuse(s, uint64_t(rows * sf) * 4);  // the shared gate and up, f16 [rows, sf] each
  });
  if (st || !rows) return st;
  if (x && (st = rmsnorm(vs, x, norm_w, eps, h))) return st;
  st = run("fused_moe_in", [&] {
    if (shared_gate_w) s->check = false;  // mmvq's drafter-mode mark, as the sequence's mmvq leaves it
    proj(s, view(c.norm.out), parts);
  });
  if (st || (st = moe_route(vs, logits, 0.0f, ids, weights)) || !shared_gate_w || joint) return st;
  const larch_tensor g{&s->fuse, 0, LARCH_F16, 2, {rows, sf}, {sf, 1}},
      u{&s->fuse, uint64_t(rows * sf) * 2, LARCH_F16, 2, {rows, sf}, {sf, 1}};
  // LARCH_METAL_SHARED_JOIN: the shared gate and up in one vv_pl_mxs dispatch where the matrix tile runs both.
  bool joined = false;
  st = run("fused_moe_in", [&] {
    if (!s->dev->fed.shared_join) return;
    const proj_part pp[2] = {{c.shared_gate.b_t, view(cpu::check_tensor(sizer(vs), &g, "g")), view()},
                             {c.shared_up.b_t, view(cpu::check_tensor(sizer(vs), &u, "u")), view()}};
    joined = mmvq_mx_join(s, view(c.norm.out), pp, 2);
  });
  if (st) return st;
  if (!joined && ((st = mmvq(vs, shared_gate_w, h, nullptr, &g)) || (st = mmvq(vs, shared_up_w, h, nullptr, &u))))
    return st;
  return silu_mul(vs, &g, &u, shared_act);
}

// LARCH_METAL_MX_JOIN: count (2 to MXS_SEGS) projections of x, each a planes w that mmvq runs on the matrix tile at
// x's rows (pl_mmvq's mmvq_mx from 3 rows to MX_ROWS: one fragment), in one vv_pl_mxs dispatch; each segment as its
// own call runs it (its format's tile, its K split on that tile's core count, the padded or bounded x mmvq_mx would
// pick), so each output holds that call's bytes. False before anything is encoded where any projection would leave
// that tile or fail its call (pl_dense_takes' and mmvq_mx's limits, a gu part), the projections hold more than two
// formats, or a kernel is nil: the caller runs each as its mmvq.
static bool mmvq_mx_join(mtl_stream* s, const view& x, const proj_part* parts, size_t count) {
  const kernels& kk = s->dev->k;
  if (!s->dev->fed.mx_join || count < 2 || count > MXS_SEGS || x.rows < 3 || x.rows > MX_ROWS || x.off % 16 ||
      x.rs % 16)
    return false;
  int fmt[MXS_SEGS] = {}, lo = MXS_FORMATS, hi = -1;
  for (size_t i = 0; i < count; ++i) {
    const view &w = parts[i].w, &o = parts[i].o;
    const larch_dtype native = pl_planes_of(w.dtype) != PL_FORMATS ? pl_native_of(w.dtype) : LARCH_F32;
    fmt[i] = mxs_format(native);
    if (fmt[i] < 0 || parts[i].up.b || w.cols != x.cols || w.rows % PL_TILE_ROWS || w.cols % 256 || w.off % 16 ||
        w.cols < 32 * MX_SG || !kk.pl_col[0] || !kk.pl_mx[0][native] || (o.dtype != LARCH_F16 && o.dtype != LARCH_F32))
      return false;
    lo = std::min(lo, fmt[i]);
    hi = std::max(hi, fmt[i]);
  }
  for (size_t i = 0; i < count; ++i)
    if (fmt[i] != lo && fmt[i] != hi) return false;  // a third format
  // mmvq_mx's padded x: every call here reads one fragment of MX_ROWS rows of the same x.
  const bool room = x.off + uint64_t(MX_ROWS - 1) * x.rs + uint64_t(x.cols) * 2 <= x.b->bytes;
  size_t padded = 0;
  for (size_t i = 0; i < count; ++i) padded += kk.pl_mxp[0][mxs_formats[fmt[i]]] != nil;
  if (room && padded && padded != count) return false;  // some calls would read padded x, some bounded
  const bool pad = room && padded;
  const id<MTLComputePipelineState> pso = kk.pl_mxs[pad ? 1 : 0][lo][hi];
  if (!pso) return false;
  mxs_args a{};
  uint64_t first = 0, part_floats = 0, counter_words = 0;
  uint32_t most = 1;
  for (size_t i = 0; i < count; ++i) {
    const view &w = parts[i].w, &o = parts[i].o;
    const cpu::type_info q = cpu::info(w.dtype);
    const uint32_t n = u32(w.rows), k = u32(w.cols), bits16 = uint32_t(q.bytes * 128 / q.block);
    const uint32_t splits = mx_splits(n, k, bits16, core_count(s, kk.pl_mx[0][mxs_formats[fmt[i]]]));
    const uint64_t tiles = (n + MX_COLS - 1) / MX_COLS;
    mxs_seg& g = a.seg[i];
    const uint32_t c_f32 = o.dtype == LARCH_F32 ? 1u : 0u;
    g.a = st_args{{x.rs, w.rs, o.rs, 0, u32(x.rows), n, k, 0u, c_f32, 1.0f, 0.0f, 0, 0}, splits, 0};
    g.first = u32(first);
    g.fmt = fmt[i] == lo ? 0u : 1u;
    g.parts_at = u32(part_floats);
    g.counters_at = u32(counter_words);
    first += tiles;
    if (splits > 1) part_floats += uint64_t(splits) * uint64_t(x.rows) * n, counter_words += tiles;
    most = std::max(most, splits);
  }
  a.segs = u32(count);
  if (part_floats > UINT32_MAX) return false;
  const arg xa = input(x);
  arg ws[MXS_SEGS] = {xa, xa, xa, xa}, os[MXS_SEGS] = {xa, xa, xa, xa};  // unused bindings read x
  for (size_t i = 0; i < count; ++i) ws[i] = input(parts[i].w), os[i] = at(parts[i].o);
  const auto [ps, cs] = split_scratch_bytes(s, parts[0].w, part_floats * 4, counter_words * 4);
  groups(s, pso, {ws[0], ws[1], ws[2], ws[3], xa, os[0], os[1], os[2], os[3], ps, cs}, a, int64_t(first), 32 * MX_SG,
         most);
  return true;
}

// rmsnorm, then one vv_proj for the projections it gives the op's bytes (proj_takes: f16 alpha and beta to 16 rows, the
// K-quants at 1 row), and the others (Q8_0, Q4_0, Q5_0 or NVFP4 weights, quants past 1 row) as their mmvq: 2
// dispatches of 5 a Gated DeltaNet layer at a decode row on K-quant qkv and z with f16 or K-quant alpha and beta, 4 of
// 5 at 2 to 16 rows with f16 alpha and beta. Under LARCH_METAL_MX_JOIN those mmvq on planes weights at 3 to 16 rows
// (a check step's qkv and z) run in one dispatch (mmvq_mx_join): 3 of 5. Fewer than two projections to join and
// LARCH_METAL_FUSED_GDN_IN=0 answer UNSUPPORTED before anything is written, as does any refusal of the ops it runs.
larch_status fused_gdn_in(larch_stream* vs, const larch_tensor* x, const larch_tensor* norm_w, float eps,
                          const larch_tensor* h, const larch_tensor* qkv_w, const larch_tensor* z_w,
                          const larch_tensor* alpha_w, const larch_tensor* beta_w, const larch_tensor* qkv,
                          const larch_tensor* z, const larch_tensor* alpha, const larch_tensor* beta) {
  auto* s = static_cast<mtl_stream*>(vs);
  cpu::fused_gdn_in_checked c;
  std::vector<proj_part> parts;
  bool joined[4] = {};
  bool quant = false;  // the sequence runs an mmvq
  int64_t rows = 0;
  larch_status st = run("fused_gdn_in", [&] {
    c = cpu::check_fused_gdn_in(sizer(vs), x, norm_w, h, qkv_w, z_w, alpha_w, beta_w, qkv, z, alpha, beta);
    const view hv = c.norm.out;
    rows = hv.rows;
    if (!s->dev->fed.fused_gdn_in) throw unsupported("fused_gdn_in: LARCH_METAL_FUSED_GDN_IN=0");
    if (!s->dev->k.proj) throw unsupported("fused_gdn_in: no vv_proj pipeline on this device");
    for (const view& v : {view(c.norm.x), view(c.norm.w), hv}) at(v);
    writable(hv);
    for (int i = 0; i < 4; ++i) {
      const view w = c.proj[i].b_t, o = c.proj[i].c;  // a planes w (dense planes) runs as its mmvq (proj_takes)
      at(w);
      at(o);
      writable(o);
      quant |= w.dtype != LARCH_F16;
      if ((joined[i] = proj_takes(s, hv, w, rows))) {
        parts.push_back({w, o, view()});
      } else if (rows && pl_planes_of(w.dtype) != PL_FORMATS) {
        // It runs as its own mmvq on h once the norm has written: one that mmvq would refuse (pl_mmvq) refuses the
        // call here, before anything is written.
        pl_dense_takes(s, w, "fused_gdn_in");
        if (!pl_mmvq_takes(s, w, hv))
          throw unsupported("fused_gdn_in: no planes tile for a projection at these rows or alignment");
      }
    }
    if (!rows) return;
    if (parts.size() < 2) throw unsupported("fused_gdn_in: fewer than two projections to join");
  });
  if (st || !rows) return st;
  if ((st = rmsnorm(vs, x, norm_w, eps, h))) return st;
  st = run("fused_gdn_in", [&] {
    if (quant) s->check = false;  // mmvq's drafter-mode mark, as the sequence's mmvq leaves it
    proj(s, view(c.norm.out), parts);
    // LARCH_METAL_MX_JOIN: the planes projections vv_proj left, in one more dispatch where the matrix tile runs them.
    std::vector<proj_part> rest;
    std::vector<int> which;  // rest's projections
    for (int i = 0; i < 4; ++i)
      if (!joined[i] && pl_planes_of(c.proj[i].b_t.dtype) != PL_FORMATS) {
        rest.push_back({c.proj[i].b_t, c.proj[i].c, view()});
        which.push_back(i);
      }
    if (mmvq_mx_join(s, view(c.norm.out), rest.data(), rest.size()))
      for (const int i : which) joined[i] = true;
  });
  const larch_tensor* ws[4] = {qkv_w, z_w, alpha_w, beta_w};
  const larch_tensor* os[4] = {qkv, z, alpha, beta};
  for (int i = 0; i < 4 && !st; ++i)  // the sequence's op for each projection vv_proj left
    if (!joined[i])
      st = ws[i]->dtype == LARCH_F16 ? gemm(vs, h, ws[i], nullptr, os[i], 1.0f, 0.0f) : mmvq(vs, ws[i], h, nullptr, os[i]);
  return st;
}

// The gated split, both norms, rope and the KV write in one vv_attn_in, which takes each step's arithmetic, so its
// bytes are the sequence's. Head dims past ATTN_IN_HD answer UNSUPPORTED.
larch_status fused_attn_in(larch_stream* vs, const larch_tensor* q_in, const larch_tensor* k, const larch_tensor* v,
                            const larch_tensor* q_norm, const larch_tensor* k_norm, float eps,
                            const larch_tensor* pos, const larch_rope_params* p, const larch_tensor* slots,
                            const larch_kv_pool* pool, const larch_tensor* q, const larch_tensor* gate) {
  return run("fused_attn_in", [&] {
    const auto c = cpu::check_fused_attn_in(sizer(vs), q_in, k, v, q_norm, k_norm, pos, p, slots, pool, q, gate);
    const view qi = c.q_in, qo = c.q_rope.qk, g = c.gate, kv = c.kv.k, vv = c.kv.v, sl = c.kv.slots, pk = c.kv.pool_k,
               pv = c.kv.pool_v, ps = c.q_rope.pos, ff = c.q_rope.freq_factors, qn = c.q_norm.w, kn = c.k_norm.w;
    writable(qo);
    if (gate) writable(g);
    need(!pk.b->readonly && !pv.b->readonly, "the pool is a read-only wrapped buffer");
    const int64_t heads = qo.shape[1], kv_heads = kv.shape[1], hd = qo.shape[2];
    if (hd > ATTN_IN_HD) throw unsupported("head_dim past " + std::to_string(ATTN_IN_HD));
    // vv_attn_in writes f16 pages, vv_attn_in_q8 q8_0 ones (the dispatch's kv_dtypes admit only these two).
    const bool q8 = pool->dtype == LARCH_Q8_0;
    const attn_in_args a{qi.rs, qo.rs, g.rs, kv.rs, vv.rs, sl.rs, qn.rs, kn.rs, u32(heads), u32(kv_heads), u32(hd),
                         gate ? 1u : 0u, q_norm ? 1u : 0u, eps, rope_arguments(c.q_rope, p)};
    // As qk_norm: a simdgroup a head, one a threadgroup under 16 rows, up to 8 from 16.
    const int64_t total = heads + kv_heads, per = qo.rows < 16 ? 1 : std::min<int64_t>(total, 8);
    groups(static_cast<mtl_stream*>(vs), q8 ? ks(vs).attn_in_q8 : ks(vs).attn_in,
           {input(qi), at(qo), at_or(g, at(qo)), input(kv), input(vv), input(sl), input(ps), input_or(ff, at(ps)),
            input_or(qn, at(ps)), input_or(kn, at(ps)), at(pk), at(pv)},
           a, qo.rows * ((total + per - 1) / per), NSUInteger(per * 32));
  });
}

// Both attention ops use the same Metal views of the shared checker's result.
struct attn_view {
  view q, out, table, k, v, start, lens, mask;

  attn_view(const cpu::attn_checked& a)
      : q(a.q), out(a.out), table(a.table), k(a.k), v(a.v), start(a.start), lens(a.lens), mask(a.mask) {}
};

// The attention kernels' simdgroups per row: each kv head's q heads in groups of ATTN_GROUP (ops.metal head_group).
int64_t head_groups(const attn_view& a, const larch_kv_pool* pool) {
  return int64_t(pool->n_kv_heads) * ((a.q.shape[1] / pool->n_kv_heads + ATTN_GROUP - 1) / ATTN_GROUP);
}

// Called by both ops after all their checks, so an invalid call gets INVALID_ARG, never UNSUPPORTED. flash false keeps
// a prefill on vv_attn, decode's kernel (larch_attn's spans).
void attend(larch_stream* vs, const attn_view& a, const larch_kv_pool* pool, uint32_t prefill, float scale,
            bool flash_ok = true) {
  writable(a.out);
  // ponytail: each lane holds 2 chunks of 4 dims per head; add chunks if a model with head_dim > 256 lands.
  if (pool->head_dim > ATTN_MAX_HEAD_DIM) throw unsupported("head_dim > 256");
  const attn_args args{a.q.rs, a.out.rs, a.table.rs, a.lens.rs, a.start.rs, u32(a.q.shape[1]), pool->n_kv_heads,
                       pool->head_dim, pool->block_tokens, u32(a.table.rows), prefill, 1, 0, scale, u32(a.q.rows), 0,
                       0, 0, 0};
  const std::initializer_list<arg> bufs = {input(a.q),     input(a.k),    input(a.v),
                                           input(a.table), input(a.lens), input_or(a.start, at(a.lens)),
                                           at(a.out)};
  auto* stream = static_cast<mtl_stream*>(vs);
  // Flash prefill reads K and V in place as tensors of whole blocks with 16-byte aligned rows (head_dim a
  // multiple of 8, aligned pool offsets); every other prefill keeps vv_attn. Flash was faster at every chunk
  // of one sequence (M5, 9 Oct, m1 heads, 512-2048 tokens): 1.5x at 1 row, 3.2x at 32, 3.6x at 512.
  // ponytail: a batch of many 1-row sequences leaves 31 of 32 tile rows idle; send it to vv_attn if mixed
  // prefill batches show attention in the profile.
  // Without the tensor API, the simdgroup-matrix flash kernel takes the same calls.
  // q8_0 pages take attn_flash_q8 or the simdgroup kernel, which stage each block and so need no alignment past the
  // pages' 2 bytes.
  const int wide = pool->head_dim <= 64 ? 0 : pool->head_dim <= 128 ? 1 : 2;
  const bool q8 = pool->dtype == LARCH_Q8_0;
  const auto& k = ks(vs);
  const id<MTLComputePipelineState> flash = q8 ? (k.attn_flash_q8[wide] ? k.attn_flash_q8[wide] : k.attn_flash_sg_q8[wide])
                                            : k.attn_flash[wide] ? k.attn_flash[wide]
                                                                 : k.attn_flash_sg[wide];
  if (prefill && flash_ok && flash && pool->block_tokens == ATTN_FLASH_BLOCK && pool->head_dim % 8 == 0 &&
      (q8 || (!(a.k.off % 16) && !(a.v.off % 16)))) {
    // Each sequence's rows in tiles: at most one partial tile per sequence.
    // head_dim exactly 64, 128 or 256 on NAX: 64 q rows a tile (32 at 256), K and V read in place, no staging.
    // At 512 rows and 8,192 positions vv_attn_flash took 3.2x MLX's time (21.1 vs 6.5 ms at 16 q / 2 kv heads,
    // d256, M5, 27 Nov).
    // q8_0 pages on NAX (at least Q8_NAX_ROWS rows, where the decode pass is small beside the attention): the
    // blocks the call reads decode to an f16 layer (vv_kv_decode_q8, larch.h's q8_0 read, so bit for bit the f16
    // pages that read gives), and vv_attn_paged_nax runs on it unchanged. attn_flash_q8 staged each block per tile
    // instead: 290 vs 69 ms a call on f16 pages at 1,600 rows over 20k positions (M5, the 35B MoE, 29 Nov).
    // The engine's fit charges the f16 layer under LARCH_METAL_ATTN_NAX_Q8=0 (fit.rs kv_block_charge).
    // With LARCH_METAL_ATTN_NAX_Q8 (the default) the q8_0 kernel reads the pages in place instead, and no call decodes
    // a layer (the fit then charges none): without that kernel a q8_0 prefill keeps attn_flash_q8.
    constexpr int64_t Q8_NAX_ROWS = 32;
    const bool in_place = q8 && stream->dev->fed.attn_nax_q8;
    if (const id<MTLComputePipelineState> nax = in_place ? k.attn_paged_nax_q8[wide] : k.attn_paged_nax[wide];
        nax && (!q8 || a.q.rows >= Q8_NAX_ROWS) && pool->head_dim == (64u << wide) && !(a.q.rs % 2) &&
        !(a.out.rs % 2)) {
      std::initializer_list<arg> nax_bufs = bufs;
      arg k16{nil, 0}, v16{nil, 0};
      if (q8 && !in_place) {
        const uint64_t half_bytes =
            uint64_t(pool->n_blocks) * pool->block_tokens * pool->n_kv_heads * pool->head_dim * 2;
        if (stream->kv16_scratch.length < 2 * half_bytes) {  // work queued with the old one keeps it alive
          stream->kv16_scratch = [stream->dev->dev newBufferWithLength:2 * half_bytes
                                                               options:MTLResourceStorageModePrivate];
          if (!stream->kv16_scratch) throw std::bad_alloc();
        }
        k16 = {stream->kv16_scratch, 0, half_bytes};
        v16 = {stream->kv16_scratch, half_bytes, half_bytes};
        groups(stream, k.kv_decode_q8,
               {input(a.k), input(a.v), input(a.table), input(a.lens), input_or(a.start, at(a.lens)), k16, v16}, args,
               a.table.cols, 256, a.table.rows);
      }
      const std::initializer_list<arg> q8_bufs = {input(a.q),     input(k16),    input(v16),
                                                  input(a.table), input(a.lens), input_or(a.start, at(a.lens)),
                                                  at(a.out)};
      if (q8 && !in_place) nax_bufs = q8_bufs;
      const int64_t tile = wide == 2 ? 32 : 64;
      const int64_t tiles = (a.q.rows + tile - 1) / tile + a.table.rows;
      const bool hm = stream->dev->fed.attn_nax_hm;
      groups(stream, nax, nax_bufs, args, hm ? a.q.shape[1] : tiles, wide == 2 ? 256 : 128, hm ? tiles : a.q.shape[1]);
      return;
    }
    const bool tensor_api = flash == k.attn_flash[wide] || flash == k.attn_flash_q8[wide];
    const int64_t tile = wide == 2 && tensor_api ? ATTN_FLASH_ROWS256 : ATTN_FLASH_ROWS;
    groups(stream, flash, bufs, args, (a.q.rows + tile - 1) / tile + a.table.rows, ATTN_FLASH_SG * 32,
           a.q.shape[1]);
    return;
  }
  groups(stream, q8 ? ks(vs).attn_q8 : ks(vs).attn, bufs, args, head_groups(a, pool), 32, a.q.rows);
}

uint32_t automatic_attn_splits(const mtl_stream* stream, const attn_view& a, const larch_kv_pool* pool) {
  const id<MTLComputePipelineState> pipeline = stream->dev->k.attn_split;
  const NSUInteger width = pipeline.threadExecutionWidth;
  const NSUInteger limit = std::min(pipeline.maxTotalThreadsPerThreadgroup, stream->dev->dev.maxThreadsPerThreadgroup.width);
  const uint32_t cores = core_count(stream, pipeline);
  // Each (row, head group, split) simdgroup walks its positions serially, so the split count aims at 4
  // simdgroups per core thread slot. The 4 is measured (M5, 9 Oct, 32 q / 8 kv heads, rows 1/4/16, 128-8192
  // tokens): one simdgroup per slot left 1-row 8k decode at 1/7 of its speed. Past 16, vv_attn_split uses only
  // the splits a sequence has ATTN_SPLIT_POS positions each for (64 for all lost 2x at 128-512 tokens).
  const int64_t groups = cpu::mul(a.q.rows, head_groups(a, pool));
  const int64_t desired = (cpu::mul(int64_t(cores), int64_t(limit / width) * 4) + groups - 1) / groups;
  return u32(std::clamp(desired, int64_t(1), std::min<int64_t>(ATTN_MAX_SPLITS, a.table.cols)));
}

// Grows the stream's split-K scratch to every (row, q head, split)'s partial_stride floats (attention's: max, sum and
// head_dim accumulators), and returns it.
id<MTLBuffer> split_scratch(mtl_stream* stream, const attn_view& a, uint32_t split_count, uint32_t partial_stride) {
  const int64_t partials = cpu::mul(cpu::mul(a.q.rows, a.q.shape[1]), int64_t(split_count));
  const uint64_t bytes = uint64_t(cpu::mul(cpu::mul(partials, int64_t(partial_stride)), int64_t(sizeof(float))));
  if (bytes > stream->dev->dev.maxBufferLength) throw std::bad_alloc();
  if (stream->attn_scratch.length < bytes) {
    stream->attn_scratch = [stream->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (!stream->attn_scratch) throw std::bad_alloc();
  }
  return stream->attn_scratch;
}

// Split-K decode, or with span 1 larch_attn's causal spans on decode's kernels (vv_attn_split's prefill rows). With a
// mask (span 1), vv_attn_split_tree at every split count: at one split its share and the reduce's weight of exactly 1
// give vv_attn's bytes, so a tree row is still decode's.
void attend_split_k(larch_stream* vs, const attn_view& a, const larch_kv_pool* pool, uint32_t splits, float scale,
                    uint32_t span = 0) {
  const auto* stream = static_cast<const mtl_stream*>(vs);
  const bool tree = a.mask.b != nullptr;
  if (tree && !a.q.rows) return;
  const uint32_t split_count = !a.q.rows ? 1 : splits ? splits : automatic_attn_splits(stream, a, pool);
  if (split_count == 1 && !tree) {
    attend(vs, a, pool, span, scale, false);
    return;
  }
  writable(a.out);
  if (pool->head_dim > ATTN_MAX_HEAD_DIM) throw unsupported("head_dim > 256");

  const arg query = input(a.q), key = input(a.k), value = input(a.v), table = input(a.table),
            lengths = input(a.lens), starts = input_or(a.start, at(a.lens)), output = at(a.out);
  const uint32_t partial_stride = pool->head_dim + 2;
  auto* mutable_stream = static_cast<mtl_stream*>(vs);
  split_scratch(mutable_stream, a, split_count, partial_stride);
  const attn_args args{a.q.rs, a.out.rs, a.table.rs, a.lens.rs, a.start.rs, u32(a.q.shape[1]), pool->n_kv_heads,
                       pool->head_dim, pool->block_tokens, u32(a.table.rows), span, split_count, partial_stride, scale,
                       u32(a.q.rows), tree ? a.mask.rs : 0, 0, 0, 0};
  const bool q8 = pool->dtype == LARCH_Q8_0;
  const id<MTLComputePipelineState> split = tree ? (q8 ? ks(vs).attn_split_tree_q8 : ks(vs).attn_split_tree)
                                                 : (q8 ? ks(vs).attn_split_q8 : ks(vs).attn_split);
  groups(mutable_stream, split,
         {query, key, value, table, lengths, starts, {mutable_stream->attn_scratch, 0}, tree ? input(a.mask) : lengths},
         args, cpu::mul(head_groups(a, pool), int64_t(split_count)), 32, a.q.rows);
  groups(mutable_stream, ks(vs).attn_split_reduce, {input(arg{mutable_stream->attn_scratch, 0}), output}, args, a.q.shape[1], 32,
         a.q.rows);
}

// larch_attn at splits 0 or with a window on vv_attn_span: a span's rows and a kv head's q heads in one tile, so each
// pool block's K and V are read once for all of them (larch.h lets rows differ from decode by rounding there), then
// vv_attn_split_reduce. q8_0 pages take vv_attn_span*_q8, which stages each block as f16 (LARCH_METAL_SPAN_Q8). False
// where it cannot run, and the caller keeps vv_attn_split(_q8): no tensor API, LARCH_METAL_SPAN_ATTN=0 (or for q8_0
// pages LARCH_METAL_SPAN_Q8=0), head_dim not a multiple of 8, blocks other than ATTN_FLASH_BLOCK slots, f16 pool
// offsets not 16-byte aligned (MPP reads f16 K and V in place, as flash prefill; the q8_0 kernel stages them), or
// past ATTN_SPAN_MAX_ROWS rows without a window.
bool attend_span(larch_stream* vs, const attn_view& a, const larch_kv_pool* pool, uint32_t window, float scale) {
  const bool q8 = pool->dtype == LARCH_Q8_0;  // the dispatch's kv_dtypes admit f16 and q8_0 only
  if (pool->head_dim > ATTN_MAX_HEAD_DIM || pool->head_dim % 8 || pool->block_tokens != ATTN_FLASH_BLOCK ||
      (!q8 && (a.k.off % 16 || a.v.off % 16)) || (!window && a.q.rows > ATTN_SPAN_MAX_ROWS))
    return false;
  const int wide = pool->head_dim <= 64 ? 0 : pool->head_dim <= 128 ? 1 : 2;
  const id<MTLComputePipelineState> span = q8 ? ks(vs).attn_span_q8[wide] : ks(vs).attn_span[wide];
  if (!span) return false;
  writable(a.out);
  if (!a.q.rows) return true;
  auto* stream = static_cast<mtl_stream*>(vs);
  const int64_t rt = (wide == 2 ? ATTN_FLASH_ROWS256 : ATTN_FLASH_ROWS) / ATTN_GROUP;  // span rows a tile
  const int64_t units = head_groups(a, pool), tiles = (a.q.rows + rt - 1) / rt;
  uint32_t splits = stream->dev->fed.span_splits;
  if (!splits) {
    // From shapes only: lengths and starts are device data.
    const int64_t want = int64_t(core_count(stream, span)) * ATTN_SPAN_TGS;
    const int64_t most = std::clamp<int64_t>(a.table.cols / ATTN_SPAN_BLOCKS, 1, ATTN_MAX_SPLITS);
    splits = u32(std::clamp<int64_t>((want + units * tiles - 1) / (units * tiles), 1, most));
  }
  const id<MTLBuffer> partials = split_scratch(stream, a, splits, pool->head_dim + 2);
  const bool masked = a.mask.b != nullptr;
  const attn_args args{a.q.rs, a.out.rs, a.table.rs, a.lens.rs, a.start.rs, u32(a.q.shape[1]), pool->n_kv_heads,
                       pool->head_dim, pool->block_tokens, u32(a.table.rows), 1, splits, pool->head_dim + 2, scale,
                       u32(a.q.rows), masked ? a.mask.rs : 0, window, masked ? 1u : 0u,
                       stream->dev->fed.span_split_blocks};
  const arg lengths = input(a.lens);
  // Tiles of each sequence's rows in order: at most one partial tile per sequence.
  groups(stream, span,
         {input(a.q), input(a.k), input(a.v), input(a.table), lengths, input(a.start), {partials, 0},
          masked ? input(a.mask) : lengths},
         args, cpu::mul(units, int64_t(splits)), ATTN_FLASH_SG * 32, tiles + a.table.rows);
  groups(stream, ks(vs).attn_split_reduce, {input(arg{partials, 0}), at(a.out)}, args, a.q.shape[1], 32, a.q.rows);
  return true;
}

larch_status attn_decode(larch_stream* vs, const larch_tensor* q, const larch_kv_pool* pool,
                          const larch_tensor* block_table_i32, const larch_tensor* seq_lens_i32, uint32_t splits,
                          float scale, const larch_tensor* out) {
  return run("attn_decode", [&] {
    const attn_view a = cpu::check_attn_decode(sizer(vs), q, pool, block_table_i32, seq_lens_i32, out);
    static_assert(16 <= ATTN_MAX_SPLITS, "the split-K reduce weighs one split per lane");
    attend_split_k(vs, a, pool, std::min(splits, 16u), scale);  // a speed hint (larch.h): 16 is the most kept
  });
}

larch_status attn_prefill(larch_stream* vs, const larch_tensor* q, const larch_kv_pool* pool,
                           const larch_tensor* block_table_i32, const larch_tensor* q_start_pos_i32,
                           const larch_tensor* q_lens_i32, float scale, const larch_tensor* out) {
  return run("attn_prefill", [&] {
    const attn_view a = cpu::check_attn_prefill(sizer(vs), q, pool, block_table_i32, q_start_pos_i32, q_lens_i32, out);
    // A few rows (a hybrid's chunk cut before its snapshot, a prompt's last tokens) take decode's split-K causal
    // spans, as larch_attn does: flash gives one tile a q head, so 5 rows over 20k positions walked every block on
    // 16 threadgroups, 0.15-0.25 s a step on the 35B MoE (M5, 29 Nov).
    if (a.q.rows <= ATTN_FEW_ROWS) {
      attend_split_k(vs, a, pool, 0, scale, 1);
      return;
    }
    attend(vs, a, pool, 1, scale);
  });
}

// larch.h's general entry for a check step's spans. At nonzero splits without a window, each row runs as attn_decode's
// row over the positions it keeps (start + j + 1 of them for a chain, the context and its mask bits for a tree) at the
// same split count, kernels and split bounds, so it is bit-identical to attn_decode (the verify contract). At splits 0
// (fast checks, the drafter) or with a window, a span's rows share K and V reads on vv_attn_span where it runs; a
// window without it, or sinks, answer UNSUPPORTED, after every check.
// ponytail: no attention sinks (no Metal model has them).
larch_status attn(larch_stream* vs, const larch_tensor* q, const larch_kv_pool* pool,
                   const larch_tensor* block_table_i32, const larch_tensor* q_start_pos_i32,
                   const larch_tensor* q_lens_i32, const larch_tensor* mask_or_null,
                   const larch_tensor* sinks_or_null, uint32_t window, uint32_t splits, float scale,
                   const larch_tensor* out) {
  return run("attn", [&] {
    const attn_view a = cpu::check_attn(sizer(vs), q, pool, block_table_i32, q_start_pos_i32, q_lens_i32,
                                        mask_or_null, sinks_or_null, out);
    if (sinks_or_null) throw unsupported("attention sinks");
    if ((!splits || window) && attend_span(vs, a, pool, window, scale)) return;
    if (window) throw unsupported("a sliding window without vv_attn_span");
    attend_split_k(vs, a, pool, std::min(splits, 16u), scale, 1);  // attn_decode's split count
  });
}

// Qwen 4 (ABI 6), qwen4.metal's kernels: each a port of cuda/qwen4.cu's, after the shared checks.

larch_status hc_norm(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, float eps, const larch_tensor* out) {
  return run("hc_norm", [&] {
    const cpu::norm_checked c = cpu::check_hc_norm(sizer(vs), x, w, out);
    const view xv = c.x, wv = c.w, o = c.out;
    writable(o);
    // hc_args' y_rs is w's row stride here
    groups(static_cast<mtl_stream*>(vs), ks(vs).hc_norm, {input(xv), input(wv), at(o)},
           hc_args{xv.rs, wv.rs, 0, o.rs, u32(wv.cols), u32(wv.rows), 0, eps}, xv.rows, norm_threads(wv.cols),
           wv.rows);
  });
}

larch_status silu(larch_stream* vs, const larch_tensor* x, const larch_tensor* out) {
  return run("silu", [&] {
    const cpu::elementwise_checked c = cpu::check_silu(sizer(vs), x, out);
    const view xv = c.a, o = c.out;
    writable(o);
    // out may be x: one arg then, so the hazard scan sees a write, never a read beside it
    const bool same = xv.b == o.b && xv.off == o.off;
    each(static_cast<mtl_stream*>(vs), ks(vs).silu, {same ? at(o) : input(xv), at(o)}, ew_args{xv.rs, 0, o.rs, 0},
         xv.cols, xv.rows);
  });
}

larch_status hc_mix(larch_stream* vs, const larch_tensor* xn, const larch_tensor* gate, const larch_tensor* out) {
  return run("hc_mix", [&] {
    const cpu::elementwise_checked c = cpu::check_hc_mix(sizer(vs), xn, gate, out);
    const view xv = c.a, g = c.b, o = c.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).hc_mix, {input(xv), input(g), at(o)},
         hc_args{xv.rs, g.rs, 0, o.rs, u32(o.cols), u32(xv.cols / o.cols), 0, 0}, o.cols, xv.rows);
  });
}

larch_status hc_post(larch_stream* vs, const larch_tensor* x, const larch_tensor* y, const larch_tensor* inject) {
  return run("hc_post", [&] {
    const cpu::elementwise_checked c = cpu::check_hc_post(sizer(vs), x, y, inject);
    const view xv = c.a, yv = c.b, inj = c.out;
    writable(xv);
    each(static_cast<mtl_stream*>(vs), ks(vs).hc_post, {at(xv), input(yv), input(inj)},
         hc_args{xv.rs, yv.rs, inj.rs, 0, u32(yv.cols), u32(inj.cols), inj.dtype == LARCH_F32 ? 1u : 0u, 0}, xv.cols,
         xv.rows);
  });
}

// hc_post then hc_norm in one dispatch on hc_norm's grid and threadgroups (qwen4.metal's vv_hc_post_norm).
larch_status hc_post_norm(larch_stream* vs, const larch_tensor* x, const larch_tensor* y,
                           const larch_tensor* y2_or_null, const larch_tensor* inject, const larch_tensor* w, float eps,
                           const larch_tensor* out) {
  return run("hc_post_norm", [&] {
    const cpu::hc_post_norm_checked c = cpu::check_hc_post_norm(sizer(vs), x, y, y2_or_null, inject, w, out);
    const view xv = c.norm.x, yv = c.post.b, inj = c.post.out, wv = c.norm.w, o = c.norm.out;
    const bool two = y2_or_null != nullptr;
    const view y2v = two ? view(c.post2.b) : yv;  // bound, unread, without y2
    writable(xv);
    writable(o);
    groups(static_cast<mtl_stream*>(vs), ks(vs).hc_post_norm,
           {at(xv), input(yv), input(y2v), input(inj), input(wv), at(o)},
           hc_post_norm_args{xv.rs, yv.rs, y2v.rs, inj.rs, wv.rs, o.rs, u32(wv.cols), two ? 1u : 0u,
                             inj.dtype == LARCH_F32 ? 1u : 0u, eps},
           xv.rows, norm_threads(wv.cols), wv.rows);
  });
}

larch_status ple_gate(larch_stream* vs, const larch_tensor* x, const larch_tensor* key, const larch_tensor* value,
                       const larch_tensor* wk, const larch_tensor* wq, const larch_tensor* wc, float eps,
                       const larch_tensor* conv_in) {
  return run("ple_gate", [&] {
    const cpu::ple_gate_checked c = cpu::check_ple_gate(sizer(vs), x, key, value, wk, wq, wc, conv_in);
    const view xv = c.x, kv = c.key, vv = c.value, wkv = c.wk, wqv = c.wq, wcv = c.wc, o = c.out;
    writable(xv);
    writable(o);
    groups(static_cast<mtl_stream*>(vs), ks(vs).ple_gate,
           {at(xv), input(kv), input(vv), input(wkv), input(wqv), input(wcv), at(o)},
           ple_args{xv.rs, kv.rs, vv.rs, wkv.rs, wqv.rs, wcv.rs, o.rs, u32(wkv.cols), eps}, xv.rows,
           norm_threads(wkv.cols), wkv.rows);
  });
}

larch_status qsa_write(larch_stream* vs, const larch_kv_pool* index, uint32_t head, uint32_t block,
                        const larch_tensor* raw, const larch_tensor* pooled, const larch_tensor* slots) {
  return run("qsa_write", [&] {
    const cpu::qsa_checked c = cpu::check_qsa_write(sizer(vs), index, head, block, raw, pooled, slots);
    const view k = c.k, v = c.v, sl = c.slots, rv = c.raw, pv = c.pooled;
    need(!k.b->readonly && !v.b->readonly, "the index pool is a read-only wrapped buffer");
    if (!sl.rows || (!rv.b && !pv.b)) return;
    const arg slots_arg = input(sl);
    each(static_cast<mtl_stream*>(vs), ks(vs).qsa_write,
         {input_or(rv, slots_arg), input_or(pv, slots_arg), slots_arg, at(k), at(v)},
         qsa_kv_args{k.rs, rv.rs, pv.rs, sl.rs, 0, 0, u32(k.cols), block, u32(k.rows), rv.b ? 1u : 0u,
                     pv.b ? 1u : 0u, 0},
         k.cols, sl.rows);
  });
}

larch_status qsa_pool(larch_stream* vs, const larch_kv_pool* index, uint32_t head, uint32_t block,
                       const larch_tensor* slots, const larch_tensor* w, float eps, const larch_tensor* out) {
  return run("qsa_pool", [&] {
    const cpu::qsa_checked c = cpu::check_qsa_pool(sizer(vs), index, head, block, slots, w, out);
    const view k = c.k, sl = c.slots, wv = c.w, o = c.out;
    writable(o);
    if (k.cols > QSA_MAX_HD) throw unsupported("an index head_dim over " + std::to_string(QSA_MAX_HD));
    groups(static_cast<mtl_stream*>(vs), ks(vs).qsa_pool, {input(k), input(sl), input(wv), at(o)},
           qsa_kv_args{k.rs, 0, 0, sl.rs, wv.rs, o.rs, u32(k.cols), block, u32(k.rows), 0, 0, eps}, sl.rows,
           norm_threads(k.cols));
  });
}

// Scores blocks (vv_qsa_score) and picks a sparse row's top ones (vv_qsa_select, a threadgroup a row) in passes of rows
// whose scores fit 32 MiB of scratch, then attends: a prefill past a check's rows on NAX's masked flash tiles, other
// rows on attention's split-K walk over the picks (vv_qsa_split, then with splits vv_attn_split_reduce).
larch_status qsa_attn(larch_stream* vs, const larch_tensor* q, const larch_tensor* iq, const larch_kv_pool* pool,
                       const larch_kv_pool* index, uint32_t head, const larch_tensor* block_table,
                       const larch_tensor* q_start_pos, const larch_tensor* lens, uint32_t block, uint32_t top_blocks,
                       float scale, const larch_tensor* out) {
  return run("qsa_attn", [&] {
    const cpu::qsa_attn_checked c = cpu::check_qsa_attn(sizer(vs), q, iq, pool, index, head, block_table, q_start_pos,
                                                         lens, block, top_blocks, out);
    const view qv = c.attn.q, ov = c.attn.out, kv = c.attn.k, vv = c.attn.v, tv = c.attn.table, sv = c.attn.start,
               lv = c.attn.lens, iqv = c.iq, pv = c.pooled;
    writable(ov);
    if (pool->dtype != LARCH_F16 || index->dtype != LARCH_F16) throw unsupported("QSA on pages other than f16");
    if (pool->head_dim > ATTN_MAX_HEAD_DIM) throw unsupported("a head_dim over 256");
    if (iqv.shape[1] * iqv.shape[2] > QSA_MAX_IQ) throw unsupported("an index query over " + std::to_string(QSA_MAX_IQ));
    if (top_blocks > (1u << 20) || block > (1u << 20)) throw unsupported("QSA blocks too large");
    if (!qv.rows) return;
    auto* s = static_cast<mtl_stream*>(vs);
    // Blocks a row may score: every block its block table can hold.
    const int64_t max_nb = std::max<int64_t>(1, cpu::mul(tv.cols, int64_t(pool->block_tokens)) / block);
    // A check's rows (up to 64 a step) and decode's split alike at any row count: the shares vv_qsa_split keeps for
    // a row's most positions (max_pos - 1), at most a split a table block as automatic_attn_splits caps its count, so
    // the qwen4 test's dense rows (6 blocks) are larch_attn's at its 6 splits, bit for bit. Below 32 blocks the
    // count follows the step's table width, which only exact checks would need fixed (Metal's aren't, exact_checks).
    // A larger prefill has rows enough to fill the GPU in one split each (cuda/qwen4.cu's rule).
    const int64_t max_pos = int64_t(top_blocks + 1) * block;
    const int64_t most = std::max<int64_t>(16, (max_pos - 1) / QSA_SPLIT_POS);
    const uint32_t splits =
        qv.rows > 64 ? 1 : u32(std::max<int64_t>(1, std::min({most, int64_t(ATTN_MAX_SPLITS), tv.cols})));
    // A prefill past a check's rows, where attend's flash prefill would take it (head_dim 256 on NAX, 16-slot blocks,
    // aligned K, V, q and out): every row on vv_qsa_paged_nax256, MLX's flash tiles masked to the blocks
    // vv_qsa_select picks, as llama.cpp masks its flash attention (qwen4exp.cpp build_qsa_sel). A walk of one row's
    // positions a simdgroup took 43 % of a 3,500-token prefill's kernel time on m18 (M5, 6 Dec).
    const id<MTLComputePipelineState> nax = ks(vs).qsa_paged_nax;
    const bool flash = nax && sv.b && qv.rows > 64 && pool->head_dim == 256 &&
                       pool->block_tokens == ATTN_FLASH_BLOCK && !(kv.off % 16) && !(vv.off % 16) && !(qv.rs % 2) &&
                       !(ov.rs % 2);
    const uint32_t sel_words = flash ? u32((max_nb + 31) / 32) : 0;
    const int64_t chunk = std::clamp<int64_t>((int64_t(32) << 20) / (max_nb * 4), 1, qv.rows);
    const uint32_t partial_stride = pool->head_dim + 2;  // every row's shares: the reduce runs once, after the passes
    const uint64_t score_bytes = uint64_t(chunk * max_nb) * 4, pick_bytes = uint64_t(chunk) * top_blocks * 4,
                   shares = !flash && splits > 1 ? uint64_t(cpu::mul(qv.rows * qv.shape[1], int64_t(splits))) : 1,
                   part_bytes = shares * partial_stride * 4,
                   sel_bytes = flash ? uint64_t(qv.rows) * sel_words * 4 : 4;
    const uint64_t bytes = score_bytes + pick_bytes + part_bytes + sel_bytes;
    if (bytes > s->dev->dev.maxBufferLength) throw std::bad_alloc();
    if (s->qsa_scratch.length < bytes) {  // work queued with the old one keeps it alive
      s->qsa_scratch = [s->dev->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
      if (!s->qsa_scratch) throw std::bad_alloc();
    }
    const arg scores{s->qsa_scratch, 0, score_bytes}, picked{s->qsa_scratch, score_bytes, pick_bytes},
        partial{s->qsa_scratch, score_bytes + pick_bytes, part_bytes},
        sel{s->qsa_scratch, score_bytes + pick_bytes + part_bytes, sel_bytes};
    const arg lens_arg = input(lv), start_arg = input_or(sv, lens_arg);
    const attn_args walk{qv.rs, ov.rs, tv.rs, lv.rs, sv.rs, u32(qv.shape[1]), pool->n_kv_heads, pool->head_dim,
                         pool->block_tokens, u32(tv.rows), sv.b ? 1u : 0u, splits, partial_stride, scale, u32(qv.rows),
                         0, 0, 0, 0};
    for (int64_t r0 = 0; r0 < qv.rows; r0 += chunk) {
      const int64_t n = std::min(chunk, qv.rows - r0);
      const qsa_args args{iqv.rs, pv.rs, tv.rs, sv.rs, lv.rs, u32(tv.rows), u32(iqv.shape[1]), u32(iqv.shape[2]),
                          block, top_blocks, pool->block_tokens, u32(max_nb), u32(r0), sv.b ? 1u : 0u, sel_words,
                          flash ? 1u : 0u, 1.0f / std::sqrt(float(iqv.shape[2])), block, block - 1, 0, top_blocks,
                          0};
      groups(s, ks(vs).qsa_score, {input(iqv), input(pv), input(tv), start_arg, lens_arg, scores}, args, n, QSA_THREADS,
             (max_nb + QSA_THREADS - 1) / QSA_THREADS);
      groups(s, ks(vs).qsa_select, {start_arg, lens_arg, input(scores), picked, sel}, args, n, QSA_THREADS);
      if (flash) continue;
      groups(s, ks(vs).qsa_split,
             {input(qv), input(kv), input(vv), input(tv), lens_arg, start_arg, input(picked), partial, at(ov)},
             qsa_split_args{walk, block, top_blocks, u32(r0)}, cpu::mul(head_groups(c.attn, pool), int64_t(splits)), 32,
             n);
    }
    if (!flash && splits > 1)
      groups(s, ks(vs).attn_split_reduce, {input(partial), at(ov)}, walk, qv.shape[1], 32, qv.rows);
    if (flash) {  // as attend's NAX prefill at head_dim 256: 32-row tiles, a q head a threadgroup row
      const attn_args a{qv.rs, ov.rs, tv.rs, lv.rs, sv.rs, u32(qv.shape[1]), pool->n_kv_heads, pool->head_dim,
                        pool->block_tokens, u32(tv.rows), 1, 1, 0, scale, u32(qv.rows), 0, 0, 0, 0};
      const int64_t tiles = (qv.rows + 31) / 32 + tv.rows;
      groups(s, nax, {input(qv), input(kv), input(vv), input(tv), lens_arg, start_arg, at(ov), input(sel)},
             qsa_nax_args{a, uint64_t(sel_words) * 4, block, top_blocks}, tiles, 256, qv.shape[1]);
    }
  });
}

// larch_qsa_select: vv_qsa_score over the plane head's keys (block b at plane position b) and vv_qsa_select with fill
// straight into picks, in passes of rows whose scores fit 32 MiB of scratch: qsa_attn's picks, over the same keys.
larch_status qsa_select(larch_stream* vs, const larch_tensor* iq, const larch_kv_pool* plane, uint32_t head,
                         const larch_tensor* plane_table, const larch_tensor* q_start_pos, const larch_tensor* lens,
                         uint32_t block, uint32_t top_blocks, const larch_tensor* picks) {
  return run("qsa_select", [&] {
    const cpu::qsa_select_checked c = cpu::check_qsa_select(sizer(vs), iq, plane, head, plane_table, q_start_pos,
                                                             lens, block, top_blocks, picks);
    const view iqv = c.iq, kv = c.keys, tv = c.table, sv = c.start, lv = c.lens, pv = c.picks;
    writable(pv);
    if (plane->dtype != LARCH_F16) throw unsupported("a QSA plane other than f16");
    if (iqv.shape[1] * iqv.shape[2] > QSA_MAX_IQ) throw unsupported("an index query over " + std::to_string(QSA_MAX_IQ));
    if (top_blocks > (1u << 20) || block > (1u << 20)) throw unsupported("QSA blocks too large");
    if (pv.rs % 4) throw unsupported("a picks row stride that is not whole ints");
    if (!iqv.rows) return;
    auto* s = static_cast<mtl_stream*>(vs);
    // Blocks a row may score: every plane position its plane table can hold.
    const int64_t max_nb = std::max<int64_t>(1, cpu::mul(tv.cols, int64_t(plane->block_tokens)));
    if (max_nb > int64_t(UINT32_MAX)) throw unsupported("a plane table over 2^32 positions");
    const int64_t chunk = std::clamp<int64_t>((int64_t(32) << 20) / (max_nb * 4), 1, iqv.rows);
    const uint64_t score_bytes = uint64_t(chunk * max_nb) * 4;
    if (score_bytes > s->dev->dev.maxBufferLength) throw std::bad_alloc();
    if (s->qsa_scratch.length < score_bytes) {  // work queued with the old one keeps it alive
      s->qsa_scratch = [s->dev->dev newBufferWithLength:score_bytes options:MTLResourceStorageModePrivate];
      if (!s->qsa_scratch) throw std::bad_alloc();
    }
    const arg scores{s->qsa_scratch, 0, score_bytes};
    const arg lens_arg = input(lv), start_arg = input_or(sv, lens_arg);
    for (int64_t r0 = 0; r0 < iqv.rows; r0 += chunk) {
      const int64_t n = std::min(chunk, iqv.rows - r0);
      const qsa_args args{iqv.rs, kv.rs, tv.rs, sv.rs, lv.rs, u32(tv.rows), u32(iqv.shape[1]), u32(iqv.shape[2]),
                          block, top_blocks, plane->block_tokens, u32(max_nb), u32(r0), sv.b ? 1u : 0u, 0, 0,
                          1.0f / std::sqrt(float(iqv.shape[2])), 1, 0, u32(r0), u32(pv.rs / 4), 1};
      groups(s, ks(vs).qsa_score, {input(iqv), input(kv), input(tv), start_arg, lens_arg, scores}, args, n, QSA_THREADS,
             (max_nb + QSA_THREADS - 1) / QSA_THREADS);
      // sel is unused without has_sel: the scores stand in, read-only.
      groups(s, ks(vs).qsa_select, {start_arg, lens_arg, input(scores), at(pv), input(scores)}, args, n,
             QSA_THREADS);
    }
  });
}

// larch_qsa_attn_located: qsa_attn's split-K walk (vv_qsa_located, then with splits vv_attn_split_reduce) over each
// row's located slots, then its tail through the block table. The split count is qsa_attn's at the same rows, so a
// decode or check row sums as qsa_attn's does where the located slots hold the picked blocks.
larch_status qsa_attn_located(larch_stream* vs, const larch_tensor* q, const larch_kv_pool* pool,
                               const larch_tensor* located, const larch_tensor* block_table,
                               const larch_tensor* q_start_pos, const larch_tensor* lens, uint32_t block,
                               uint32_t top_blocks, float scale, const larch_tensor* out) {
  return run("qsa_attn_located", [&] {
    const cpu::qsa_located_checked c = cpu::check_qsa_attn_located(sizer(vs), q, pool, located, block_table,
                                                                   q_start_pos, lens, block, top_blocks, out);
    const view qv = c.attn.q, ov = c.attn.out, kv = c.attn.k, vv = c.attn.v, tv = c.attn.table, sv = c.attn.start,
               lv = c.attn.lens, locv = c.located;
    writable(ov);
    if (pool->head_dim > ATTN_MAX_HEAD_DIM) throw unsupported("a head_dim over 256");
    if (top_blocks > (1u << 20) || block > (1u << 20)) throw unsupported("QSA blocks too large");
    if (locv.rs % 4) throw unsupported("a located row stride that is not whole ints");
    // located_positions marks a located slot with bit 31.
    if (cpu::mul(int64_t(pool->n_blocks), int64_t(pool->block_tokens)) > (int64_t(1) << 31))
      throw unsupported("a pool of more than 2^31 slots");
    if (!qv.rows) return;
    auto* s = static_cast<mtl_stream*>(vs);
    // qsa_attn's split count (see there).
    const int64_t max_pos = int64_t(top_blocks + 1) * block;
    const int64_t most = std::max<int64_t>(16, (max_pos - 1) / QSA_SPLIT_POS);
    const uint32_t splits =
        qv.rows > 64 ? 1 : u32(std::max<int64_t>(1, std::min({most, int64_t(ATTN_MAX_SPLITS), tv.cols})));
    const uint32_t partial_stride = pool->head_dim + 2;
    const uint64_t shares = splits > 1 ? uint64_t(cpu::mul(qv.rows * qv.shape[1], int64_t(splits))) : 1,
                   part_bytes = shares * partial_stride * 4;
    if (part_bytes > s->dev->dev.maxBufferLength) throw std::bad_alloc();
    if (s->qsa_scratch.length < part_bytes) {  // work queued with the old one keeps it alive
      s->qsa_scratch = [s->dev->dev newBufferWithLength:part_bytes options:MTLResourceStorageModePrivate];
      if (!s->qsa_scratch) throw std::bad_alloc();
    }
    const arg partial{s->qsa_scratch, 0, part_bytes};
    const arg lens_arg = input(lv), start_arg = input_or(sv, lens_arg);
    const attn_args walk{qv.rs, ov.rs, tv.rs, lv.rs, sv.rs, u32(qv.shape[1]), pool->n_kv_heads, pool->head_dim,
                         pool->block_tokens, u32(tv.rows), sv.b ? 1u : 0u, splits, partial_stride, scale, u32(qv.rows),
                         0, 0, 0, 0};
    const int64_t pass = 32768;  // rows a dispatch: under Metal's 65,535 threadgroups along y
    for (int64_t r0 = 0; r0 < qv.rows; r0 += pass)
      groups(s, ks(vs).qsa_located,
             {input(qv), input(kv), input(vv), input(tv), lens_arg, start_arg, input(locv), partial, at(ov)},
             qsa_located_args{qsa_split_args{walk, block, top_blocks, u32(r0)}, u32(locv.rs / 4)},
             cpu::mul(head_groups(c.attn, pool), int64_t(splits)), 32, std::min(pass, qv.rows - r0));
    if (splits > 1) groups(s, ks(vs).attn_split_reduce, {input(partial), at(ov)}, walk, qv.shape[1], 32, qv.rows);
  });
}

larch_status qk_norm(larch_stream* vs, const larch_tensor* qk, const larch_tensor* w, float eps) {
  return run("qk_norm", [&] {
    const auto checked = cpu::check_qk_norm(sizer(vs), qk, w);
    const view q = checked.x, wv = checked.w;
    writable(q);
    // Simdgroups a threadgroup, a head each: 8 took prefill from 1.7 to 0.85 ms a call against a threadgroup a head,
    // but decode from 6.9 to 9.0 us (M5 profile, 27 Oct), so under 16 rows one (8.7 us), and a row's heads use every
    // core.
    const int64_t heads = q.shape[1], per = q.rows < 16 ? 1 : std::min<int64_t>(heads, 8);
    groups(static_cast<mtl_stream*>(vs), ks(vs).qk_norm, {at(q), input(wv)},
           rms_args{q.rs, wv.rs, q.rs, u32(q.shape[2]), u32(heads), eps}, q.rows * ((heads + per - 1) / per),
           NSUInteger(per * 32));
  });
}

static_assert(sizeof(sample_row) == sizeof(larch_sample_params) &&
              offsetof(sample_row, top_k) == offsetof(larch_sample_params, top_k) &&
              offsetof(sample_row, repeat_penalty) == offsetof(larch_sample_params, repeat_penalty) &&
              offsetof(sample_row, penalty_window) == offsetof(larch_sample_params, penalty_window));

// vv_sp_top16's shards of each of `rows` rows on `cores` GPU cores (Splash's DraftSelector::shards): the power of two
// from 2 to SP16_MOST_SHARDS nearest in ratio to the rows' share of the threadgroups resident at once,
// SP16_RESIDENT_PER_FOUR_CORES every four cores (Splash's Apple10 calibration; other GPUs reuse it unmeasured). The
// share x = resident / rows; p / sqrt(2) <= x < p sqrt(2) doubles p while x^2 >= 2 p^2. The 10-core M5 takes 2
// from 6 rows (the drafter's 7 rows a chat), 16 at 1 row. Unknown cores (0) count as one.
static int64_t sp16_shards(int64_t rows, uint32_t cores) {
  const uint64_t resident = uint64_t(SP16_RESIDENT_PER_FOUR_CORES) * std::max(cores, 1u), r4 = 4 * uint64_t(rows);
  int64_t shards = 2;
  while (shards < SP16_MOST_SHARDS && resident * resident >= 2 * uint64_t(shards * shards) * r4 * r4) shards *= 2;
  return shards;
}

larch_status sample_prep(larch_stream* vs, const larch_tensor* logits, const larch_sample_params* per_row,
                          const larch_tensor* penalty_ids_i32, const larch_tensor* out_topk_vals_f32,
                          const larch_tensor* out_topk_ids_i32, const larch_tensor* out_lse_f32) {
  return run("sample_prep", [&] {
    auto* s = static_cast<mtl_stream*>(vs);
    const auto checked = cpu::check_sample_prep(sizer(vs), logits, per_row, penalty_ids_i32, out_topk_vals_f32,
                                                 out_topk_ids_i32, out_lse_f32);
    const view lg = checked.logits, vals = checked.vals, ids = checked.ids, lse = checked.lse, pen = checked.penalty_ids;
    const int64_t n = lg.rows, vocab = lg.cols;
    writable(vals);
    writable(ids);
    writable(lse);
    if (!n) return;
    // LARCH_METAL_SP_TOP16: vv_sp_top16 where every row's k is at most SP16_K, else vv_sp_part.
    const id<MTLComputePipelineState> top16 = ks(vs).sp_top16;
    const bool sharded = top16 && std::all_of(per_row, per_row + n, [](const larch_sample_params& p) {
                           return p.top_k > 0 && p.top_k <= SP16_K;
                         });
    const int64_t parts = sharded ? sp16_shards(n, s->dev->props.compute_units) : (vocab + SP_CHUNK - 1) / SP_CHUNK;
    const NSUInteger most_merge_threads =
        std::min<NSUInteger>(SP_MERGE_THREADS, ks(vs).sp_merge.maxTotalThreadsPerThreadgroup) / 32 * 32;
    // ponytail: vv_sp_merge takes one part per lane, at most SP_MERGE_THREADS parts (524288 ids); a larger
    // vocabulary needs a second merge level.
    if (parts > int64_t(most_merge_threads))
      throw unsupported("sample_prep: vocab above " + std::to_string(most_merge_threads * SP_CHUNK));
    // vv_sp_top16's few shards a row merge on one simdgroup; vv_sp_part's chunks keep the merge's usual width.
    const NSUInteger merge_threads =
        sharded ? std::min<NSUInteger>(most_merge_threads, NSUInteger(parts + 31) / 32 * 32) : most_merge_threads;

    arg src = input(lg);  // the rows vv_sp_part reads, a.lg_rs apart
    const arg vals_at = at(vals), ids_at = at(ids), lse_at = at(lse);
    id<MTLDevice> dev = s->dev->dev;
    // ponytail: a small MTLBuffer per call for per_row; stage it in the stream's staging buffer if the
    // allocation shows in the decode step profile.
    id<MTLBuffer> rows = [dev newBufferWithBytes:per_row length:NSUInteger(n) * sizeof *per_row
                                         options:MTLResourceStorageModeShared];
    if (!rows) throw std::bad_alloc();
    sample_args a{lg.rs, pen.rs, vals.rs, ids.rs, lse.rs, u32(vocab), u32(parts)};  // each dispatch copies it
    // The engine's default (repeat_penalty 1 or window 0 on every row) reads the logits in place.
    if (pen.b && std::any_of(per_row, per_row + n, [](const larch_sample_params& p) {
          return p.repeat_penalty != 1.0f && p.penalty_window > 0;
        })) {
      const arg pen_at = input(pen);  // reject unsupported addressing before encoding either dispatch
      const uint64_t bytes = uint64_t(cpu::mul(cpu::mul(n, vocab), 4));
      if (bytes > dev.maxBufferLength) throw std::bad_alloc();  // the validation layer aborts past it
      if (s->scratch.length < bytes) {  // work queued with the old one keeps it alive
        s->scratch = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!s->scratch) throw std::bad_alloc();
      }
      each(s, ks(vs).sp_copy, {src, {s->scratch, 0}}, a, vocab, n);
      each(s, ks(vs).sp_penalty, {src, pen_at, input(arg{rows, 0}), {s->scratch, 0}}, a, pen.cols, n);
      src = input(arg{s->scratch, 0});  // the parts read the penalised copy
      a.lg_rs = uint64_t(vocab) * 4;
    }
    const uint64_t part_bytes = uint64_t(cpu::mul(cpu::mul(n, parts), int64_t(SP_PART * sizeof(float))));
    if (part_bytes > dev.maxBufferLength) throw std::bad_alloc();
    if (s->sp_parts.length < part_bytes) {  // work queued with the old one keeps it alive
      s->sp_parts = [dev newBufferWithLength:part_bytes options:MTLResourceStorageModePrivate];
      if (!s->sp_parts) throw std::bad_alloc();
    }
    if (sharded)
      groups(s, top16, {src, input(arg{rows, 0}), {s->sp_parts, 0}}, a, parts, SP16_THREADS, n);
    else
      groups(s, ks(vs).sp_part, {src, input(arg{rows, 0}), {s->sp_parts, 0}}, a, parts, SP_THREADS, n);
    groups(s, ks(vs).sp_merge, {input(arg{s->sp_parts, 0}), input(arg{rows, 0}), vals_at, ids_at, lse_at}, a, n, merge_threads);
  });
}

// Inkling 2's entries (larch.h ABI 7): the CPU reference's checks, then inkling.metal's kernels.

larch_status short_conv(larch_stream* vs, const larch_tensor* x, const larch_tensor* w, const larch_tensor* dyn,
                         const larch_tensor* residual, const larch_conv_state* state, uint32_t offset,
                         const larch_tensor* slots_i32, const larch_tensor* q_lens_i32,
                         const larch_tensor* snap_slots_or_null, const larch_tensor* out) {
  return run("short_conv", [&] {
    const cpu::short_conv_checked c = cpu::check_short_conv(sizer(vs), x, w, dyn, residual, state, offset, slots_i32,
                                                            q_lens_i32, snap_slots_or_null, out);
    const view xv = c.in, wv = c.w, dv = c.dyn, rv = c.residual, o = c.out, st = c.state, slots = c.slots,
               lens = c.lens, snaps = c.snaps;
    writable(o);
    writable(st);
    if (state->kernel > GDN_MAX_TAPS)
      throw unsupported("a conv kernel wider than " + std::to_string(GDN_MAX_TAPS));
    const float scale = 1.0f / sqrtf(float((dv.b ? 2 : 1) * state->kernel + 1));
    const short_conv_args args{xv.rs, wv.rs, dv.rs, rv.rs, o.rs, slots.rs, lens.rs, snaps.rs, st.rs, u32(slots.rows),
                               u32(xv.cols), state->kernel, state->channels, offset, dv.b ? u32(dv.shape[1]) : 1u,
                               dv.b ? 1u : 0u, dv.dtype == LARCH_F32 ? 1u : 0u, rv.b ? 1u : 0u,
                               o.dtype == LARCH_F32 ? 1u : 0u, snaps.b ? 1u : 0u, scale};
    auto* s = static_cast<mtl_stream*>(vs);
    const std::initializer_list<arg> bind = {input(xv),    input(wv),  input_or(dv, at(xv)), input_or(rv, at(xv)),
                                             at(st),       input(slots), input(lens), input_or(snaps, at(lens)), at(o)};
    if (xv.rows <= slots.rows * SHORT_CONV_WALK_ROWS) {  // decode: one dispatch, a thread a sequence
      each(s, ks(vs).short_conv, bind, args, xv.cols, slots.rows);
      return;
    }
    each(s, ks(vs).short_conv_rows, bind, args, xv.cols, xv.rows);
    each(s, ks(vs).short_conv_state, {input(xv), at(st), input(slots), input(lens)}, args, xv.cols, slots.rows);
  });
}

larch_status clip_norm(larch_stream* vs, const larch_tensor* x, const larch_tensor* scale, float t,
                        const larch_tensor* pos_i32, uint32_t floor, float alpha, const larch_tensor* out) {
  return run("clip_norm", [&] {
    const cpu::clip_norm_checked c = cpu::check_clip_norm(sizer(vs), x, scale, t, pos_i32, floor, alpha, out);
    const view xv = c.x, sv = c.scale, pv = c.pos, o = c.out;
    writable(o);
    if (xv.shape[2] > CLIP_MAX_DIM) throw unsupported("a head wider than " + std::to_string(CLIP_MAX_DIM));
    const clip_args args{xv.rs,
                         sv.rs,
                         pv.rs,
                         o.rs,
                         u32(xv.shape[1]),
                         u32(xv.shape[2]),
                         xv.dtype == LARCH_F32 ? 1u : 0u,
                         o.dtype == LARCH_F32 ? 1u : 0u,
                         sv.b ? 1u : 0u,
                         pv.b ? 1u : 0u,
                         pv.b ? floor : 1u,
                         t,
                         alpha};
    groups(static_cast<mtl_stream*>(vs), ks(vs).clip_norm,
           {input(xv), input_or(sv, at(xv)), input_or(pv, at(xv)), at(o)}, args, xv.shape[1], 32, xv.rows);
  });
}

larch_status depth_mix(larch_stream* vs, const larch_tensor* states, const larch_tensor* query,
                        const larch_tensor* out) {
  return run("depth_mix", [&] {
    const auto c = cpu::check_depth_mix(sizer(vs), states, query, out);
    const view sv = c.a, qv = c.b, o = c.out;
    writable(o);
    if (sv.shape[0] > DEPTH_MAX_STATES || qv.rows > DEPTH_MAX_Q)
      throw unsupported("more than " + std::to_string(DEPTH_MAX_STATES) + " states or " +
                        std::to_string(DEPTH_MAX_Q) + " queries");
    const int64_t d = sv.shape[2];
    // Every state in registers (inkling2's d 2,304: 576 threads) where a thread per 4 columns fits the pipeline and
    // there is a thread for each of the sums they reduce (a state's square and its dot with each query).
    const NSUInteger threads = NSUInteger((d / 4 + 31) / 32 * 32);
    const bool reg = d % 4 == 0 && d / 4 <= DEPTH_REG_THREADS &&
                     threads >= NSUInteger(sv.shape[0] * (qv.rows + 1)) &&
                     threads <= ks(vs).depth_mix_reg.maxTotalThreadsPerThreadgroup;
    groups(static_cast<mtl_stream*>(vs), reg ? ks(vs).depth_mix_reg : ks(vs).depth_mix, {input(sv), input(qv), at(o)},
           depth_args{sv.rs, qv.rs, o.rs, u32(sv.shape[0]), u32(d), u32(qv.rows)}, sv.shape[1],
           reg ? threads : DEPTH_THREADS);
  });
}

larch_status loop_gate(larch_stream* vs, const larch_tensor* x, const larch_tensor* msg, const larch_tensor* gain,
                        const larch_tensor* forget, const larch_tensor* out) {
  return run("loop_gate", [&] {
    const cpu::loop_gate_checked c = cpu::check_loop_gate(sizer(vs), x, msg, gain, forget, out);
    const view xv = c.x, mv = c.msg, gv = c.gain, fv = c.forget, o = c.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).loop_gate, {input(xv), input(mv), input(gv), input(fv), at(o)},
         loop_gate_args{xv.rs, mv.rs, gv.rs, fv.rs, o.rs, gv.dtype == LARCH_F32 ? 1u : 0u,
                        fv.dtype == LARCH_F32 ? 1u : 0u},
         xv.cols, xv.rows);
  });
}

larch_status situ_mul(larch_stream* vs, const larch_tensor* gate_up, const larch_tensor* ids,
                       const larch_tensor* scale, float beta, float lin_beta, const larch_tensor* out) {
  return run("situ_mul", [&] {
    const cpu::situ_checked c = cpu::check_situ_mul(sizer(vs), gate_up, ids, scale, beta, lin_beta, out);
    const view gv = c.gate_up, iv = c.ids, sv = c.scale, o = c.out;
    writable(o);
    const situ_args args{gv.rs, iv.rs, sv.rs, o.rs, u32(o.shape[2]), gv.dtype == LARCH_F32 ? 1u : 0u,
                         sv.b ? 1u : 0u, sv.b ? u32(sv.rows) : 0u, beta, lin_beta};
    each(static_cast<mtl_stream*>(vs), ks(vs).situ_mul, {input(gv), input(iv), input_or(sv, at(iv)), at(o)}, args,
         o.shape[2], o.shape[1], o.shape[0]);
  });
}

larch_status moe_route_sigmoid(larch_stream* vs, const larch_tensor* logits, const larch_tensor* bias, float eps,
                                float scale, const larch_tensor* down_scale, const larch_tensor* out_ids,
                                const larch_tensor* out_weights) {
  return run("moe_route_sigmoid", [&] {
    const cpu::route_sigmoid_checked c =
        cpu::check_moe_route_sigmoid(sizer(vs), logits, bias, eps, scale, down_scale, out_ids, out_weights);
    const view lv = c.logits, bv = c.bias, dv = c.down_scale, iv = c.ids, wv = c.weights;
    writable(iv);
    writable(wv);
    if (lv.cols > MOE_ROUTE_MAX) throw unsupported("more than " + std::to_string(MOE_ROUTE_MAX) + " experts");
    const route_sigmoid_args args{lv.rs, iv.rs, wv.rs, bv.rs, dv.rs, u32(lv.cols), u32(iv.cols), bv.b ? 1u : 0u,
                                  dv.b ? 1u : 0u, eps, scale};
    groups(static_cast<mtl_stream*>(vs), ks(vs).moe_route_sigmoid,
           {input(lv), input_or(bv, at(lv)), input_or(dv, at(lv)), at(iv), at(wv)}, args, lv.rows, 32);
  });
}

// Split-K always, through the stream's attention scratch: splits 0 means 16, and a row takes at most one split per
// ATTN_SPLIT_POS of its positions (vv_attn_rel), so rows of a span, rows alone and decode rows (q_lens_i32 NULL, the
// seq_lens in q_start_pos_i32) run the same bounds.
// ponytail: one lane a position, its head's q . k a serial walk of head_dim; the fused one-pass kernel Splash
// shows is the speed step, after parity.
larch_status attn_rel(larch_stream* vs, const larch_tensor* q, const larch_kv_pool* pool,
                       const larch_tensor* block_table_i32, const larch_tensor* q_start_pos_i32,
                       const larch_tensor* q_lens_i32, const larch_tensor* mask_or_null, const larch_tensor* rel_q,
                       const larch_tensor* rel_w, const larch_tensor* sink, uint32_t window, uint32_t splits,
                       float scale, const larch_tensor* out) {
  return run("attn_rel", [&] {
    const cpu::attn_checked c = cpu::check_attn_rel(sizer(vs), q, pool, block_table_i32, q_start_pos_i32, q_lens_i32,
                                                    mask_or_null, rel_q, rel_w, sink, out);
    const attn_view a = c;
    const view mv = c.mask, rq = c.rel_q, rw = c.rel_w, sk = c.sinks;
    writable(a.out);
    if (pool->head_dim > ATTN_MAX_HEAD_DIM) throw unsupported("head_dim > 256");
    // vv_attn_rel and vv_attn_rel3 read K and V as f16; the CPU reads every pool dtype.
    if (pool->dtype != LARCH_F16) throw unsupported("pages other than f16");
    if (rw.cols > ATTN_REL_MAX_NREL)
      throw unsupported("more than " + std::to_string(ATTN_REL_MAX_NREL) + " relative dims");
    if (!a.q.rows) return;
    const uint32_t split_count = splits ? std::min<uint32_t>(splits, ATTN_MAX_SPLITS) : 16, stride = pool->head_dim + 2;
    auto* stream = static_cast<mtl_stream*>(vs);
    split_scratch(stream, a, split_count, stride);
    const attn_args at_args{a.q.rs, a.out.rs, a.table.rs, a.lens.rs, a.start.rs, u32(a.q.shape[1]), pool->n_kv_heads,
                            pool->head_dim, pool->block_tokens, u32(a.table.rows), 1, split_count, stride, scale,
                            u32(a.q.rows), 0, 0, 0, 0};
    const attn_rel_args args{at_args,
                             mv.rs,
                             rq.rs,
                             rw.rs,
                             sk.rs,
                             u32(rw.cols),
                             u32(rw.rows),
                             window,
                             mv.b ? 1u : 0u,
                             rq.dtype == LARCH_F32 ? 1u : 0u,
                             sk.dtype == LARCH_F32 ? 1u : 0u,
                             q_lens_i32 ? 0u : 1u};
    // Three q heads a kv head (inkling2's): vv_attn_rel3 reads each K and V row once for the three.
    const bool three = a.q.shape[1] == 3 * int64_t(pool->n_kv_heads);
    groups(stream, three ? ks(vs).attn_rel3 : ks(vs).attn_rel,
           {input(a.q), input(a.k), input(a.v), input(a.table), input(a.lens), input_or(a.start, at(a.lens)),
            input_or(mv, at(a.lens)), input(rq), input(rw), input(sk), {stream->attn_scratch, 0}},
           args, cpu::mul(three ? int64_t(pool->n_kv_heads) : a.q.shape[1], int64_t(split_count)), 32, a.q.rows);
    groups(stream, ks(vs).attn_rel_reduce, {input(arg{stream->attn_scratch, 0}), at(a.out)}, at_args, a.q.shape[1],
           32, a.q.rows);
  });
}

larch_status softcap(larch_stream* vs, const larch_tensor* x, float cap, const larch_tensor* out) {
  return run("softcap", [&] {
    const auto c = cpu::check_softcap(sizer(vs), x, cap, out);
    const view xv = c.a, o = c.out;
    writable(o);
    each(static_cast<mtl_stream*>(vs), ks(vs).softcap, {input(xv), at(o)}, softcap_args{xv.rs, o.rs, cap}, xv.cols,
         xv.rows);
  });
}

}  // namespace

static const vv_ops table = {
    .backend_info = backend_info,
    .device_count = device_count,
    .device_open = device_open,
    .device_props_get = device_props_get,
    .device_close = device_close,
    .buffer_alloc = buffer_alloc,
    .buffer_wrap_host = buffer_wrap_host,
    .buffer_free = buffer_free,
    .upload = upload,
    .download = download,
    .stream_create = stream_create,
    .stream_sync = stream_sync,
    .stream_destroy = stream_destroy,
    .event_record = event_record,
    .event_elapsed_ns = event_elapsed_ns,
    .event_destroy = event_destroy,
    .graph_begin = no_graphs,
    .graph_end = no_graphs,
    .graph_launch = no_graphs,
    .graph_destroy = graph_destroy,
    .embed = embed,
    .rmsnorm = rmsnorm,
    .rope = rope,
    .mmvq = mmvq,
    .dequant = dequant,
    .gemm = gemm,
    .silu_mul = silu_mul,
    .add = add,
    .kv_write = kv_write,
    .attn_decode = attn_decode,
    .attn_prefill = attn_prefill,
    .qk_norm = qk_norm,
    .sample_prep = sample_prep,
    .quant_gemm = quant_gemm,
    // ponytail: no fp8_e4m3 pages. q8_0 is 6 % larger, with an f16 scale per 32 values where fp8 keeps 3 mantissa
    // bits; add fp8's kv_pages if a workload wants its byte.
    .kv_dtypes = 1u << LARCH_F16 | 1u << LARCH_Q8_0,
    // ponytail: no Q2_K or IQ kernels; add them to the per-dtype kernels when a mixed-expert or Unsloth UD file must
    // run on Metal.
    // Planes dtypes reach every op: mmvq_id, fused_moe_gate_up and fused_moe_down run them on the expert passes
    // (moe_planes; UNSUPPORTED without LARCH_METAL_EXPERT_PLANES's), mmvq, quant_gemm, dequant and its gemm and the
    // fused entries' projections on the dense ones (LARCH_METAL_DENSE_PLANES), and the others refuse them
    // (native_weights).
    .no_weights = 1u << LARCH_Q2_K | 1u << LARCH_IQ4_NL | 1u << LARCH_IQ4_XS | 1u << LARCH_IQ3_S,
    .expert_weights = VV_PLANES,
    .buffer_alloc_link = buffer_alloc_link,
    .mmvq_verify = mmvq_verify,
    .mmvq_id = mmvq_id,
    .mmvq_id_mixed = mmvq_id_mixed,
    .moe_store_route = moe_store_route,
    .sigmoid_mul = sigmoid_mul,
    .attn = attn,
    .moe_route = moe_route,
    .gdn_conv = gdn_conv,
    .gdn = gdn,
    .gemm_ex = gemm_ex,
    .rmsnorm_f32 = rmsnorm_f32,
    .layernorm = layernorm,
    .gelu = gelu,
    .gelu_erf = gelu_erf,
    .to_f16 = to_f16,
    .attn_full = attn_full,
    .rope_multi = rope_multi,
    .fused_moe_gate_up = fused_moe_gate_up,
    .fused_moe_gate_up_shared = fused_moe_gate_up_shared,
    .fused_moe_down = fused_moe_down,
    .fused_moe_in = fused_moe_in,
    .fused_gdn_in = fused_gdn_in,
    .fused_proj_add = fused_proj_add,
    .fused_gdn = fused_gdn,
    .fused_attn_in = fused_attn_in,
    .draft_conv = draft_conv,
    .short_conv = short_conv,
    .clip_norm = clip_norm,
    .depth_mix = depth_mix,
    .loop_gate = loop_gate,
    .situ_mul = situ_mul,
    .moe_route_sigmoid = moe_route_sigmoid,
    .attn_rel = attn_rel,
    .softcap = softcap,
    .hc_norm = hc_norm,
    .silu = silu,
    .hc_mix = hc_mix,
    .hc_post = hc_post,
    .hc_post_norm = hc_post_norm,
    .mmvq_silu = mmvq_silu,
    .ple_gate = ple_gate,
    .qsa_write = qsa_write,
    .qsa_pool = qsa_pool,
    .qsa_attn = qsa_attn,
    .qsa_select = qsa_select,
    .qsa_attn_located = qsa_attn_located,
    .gdn_conv_tree = gdn_conv_tree,
    .gdn_tree = gdn_tree,
    .kv_copy = kv_copy,
    .gdn_conv_tree_fold = gdn_conv_tree_fold,
    .gdn_tree_fold = gdn_tree_fold,
    .buffer_copy = buffer_copy,
};

const vv_ops* vv_metal_ops() { return &table; }
