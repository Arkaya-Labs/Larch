// larch_attn_full on M5 (Apple GPU family 10): MLX's steel_attention_nax (Metal 4 tensor matmul), vendored
// verbatim under mlx/ (MIT), with the same fixed function constants as attn_full_sg.metal.
// ponytail: head_dim 64 only; 72 (the 35B's encoder) takes the simdgroup kernel. MLX pads 72 to 96 for NAX:
// do that if the 35B's encode profile shows attn_full over half its time.
//
// Also prefill attention over the paged KV pool (vv_attn_paged_nax*, below): MLX's head-dim split NAX kernel
// (attention_nax_dsplit), reading K and V through the block table. It lives here because it needs the same
// macOS 26.2 cooperative-tensor layout as MLX's kernels (metal.cmake builds this file alone for 26.2).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

#include "args.h"
#include "quants.h"

instantiate_kernel("vv_attn_full_nax64", attention_nax, half, 64, 32, 64, 64, 4, 1, float, float)

// Prefill attention, larch_attn_prefill's contract (backend.mm attend), on NAX fragments: MLX's
// attention_nax_dsplit (fc344c9) with Larch's addressing. Threadgroup (tile, q head) takes BQ = 16 WM consecutive q
// rows of one sequence; simdgroup (row group, d group) owns 16 of those rows and BD / WN of head_dim, keeps its Q
// slice in registers and walks the positions the tile sees BK = 32 at a time. Each 16-position half of a step is one
// 16-slot pool block (block_tokens 16, the NAX fragment's height), so K and V load straight from the pool through
// the block table, with no staging. With WN > 1 the d groups add their partial Q K^T in a fixed order through
// threadgroup memory, so every d group runs the same softmax. S, the online softmax and O stay f32; P meets V as f32
// against f16 (MLX's mixed mma). Masked scores take finite_min, so a dead row (past the tile's rows, whose Q loads
// as zeros) stays finite and is never stored. Tile x counts the sequences' BQ-row tiles in order; the host launches
// an upper bound, and the tiles past the last return at once. head_dim is exactly BD.
//
// With QSA (vv_qsa_paged_nax256, larch_qsa_attn's prefill form): the same tiles over the same positions, and a row
// past the dense rows (nb = (p + 1) / block complete blocks, more than top) also masks every position before its
// tail nb block .. p whose block is not set in its row of `sel` (vv_qsa_select's picks, a bit a block), as llama.cpp
// masks flash attention to the picked blocks (qwen4exp.cpp build_qsa_sel). A step whose 32 positions a row keeps
// none of leaves that row's softmax where it was: masked scores give exp2(0) = 1 against a finite_min max only
// until the row's first kept position, whose factor exp2(finite_min - max) then clears them, and every row keeps
// its own position.
#define NAX_XCHG 512  // the score exchange's floats a simdgroup: its 16 x 32 scores, 8 a lane

// q8_0 pages read in place (Q8, vv_attn_paged_nax*_q8): a 16 x 16 fragment of K or V whose row r (a slot, r < lim)
// starts at value off0 + r * ld of one pool block's pages (blk: the block's first q8_0 block), each of this thread's
// values decoded as vv_kv_decode_q8 decodes it (q * d rounded to f16), so the tiles meet the same f16 values the
// decoded layer would give them, with no f16 copy of the pool. A thread's 4 values (BaseNAXFrag's 2 rows x 4
// columns) sit in one 32-value q8_0 block, since off0, ld and the column are multiples of 4: one f16 scale and one
// packed_char4 a row. Offsets within a block are 32-bit (a block's values: 16 slots x kv_heads x head_dim), so the
// loop does no 64-bit multiply.
template <typename Frag>
METAL_FUNC void q8_frag(thread Frag& dst, const device uchar* blk, uint off0, uint ld, short lim) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemRows; i++) {
    const short r = sc.y + i * BaseNAXFrag::kElemRowsJump;
    if (r < lim) {
      const uint v = off0 + uint(r) * ld + uint(sc.x);
      const device uchar* b = blk + (v >> 5) * 34;
      const half d = *(const device half*)b;
      const packed_char4 c = *(const device packed_char4*)(b + 2 + (v & 31));
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < BaseNAXFrag::kElemCols; j++)
        dst[i * BaseNAXFrag::kElemCols + j] = half(float(c[j]) * float(d));
    } else {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < BaseNAXFrag::kElemCols; j++) dst[i * BaseNAXFrag::kElemCols + j] = half(0);
    }
  }
}

template <int BD, int WM, int WN, bool HM, bool QSA, bool Q8 = false>
METAL_FUNC void paged_nax(const device uchar* q, const device uchar* kp, const device uchar* vp, const device uchar* bt,
                          const device uchar* lens, const device uchar* start, device uchar* out,
                          constant attn_args& a, const device uint* sel, u64 sel_rs, uint block, uint top,
                          threadgroup float* xchg, uint simd_lane_id, uint simd_group_id, uint3 tg) {
  constexpr short kU = 16, BQ = WM * kU, BK = 2 * kU, TK = BK / kU, TD = BD / kU, TDh = TD / WN, BDh = BD / WN;
  static_assert(TD % WN == 0 && TDh % 2 == 0, "each d group holds pairs of 16-wide head_dim fragments");
  using stile_t = NAXTile<float, 1, TK>;
  using otile_t = NAXTile<float, 1, TDh>;
  using frag_t = stile_t::NAXFrag_t;
  constexpr short kEPF = frag_t::kElemsPerFrag, kRowsPT = otile_t::kRowsPerThread;
  constexpr short kXchg = TK * kEPF * 32;  // one simdgroup's scores in the exchange
  static_assert(kXchg == NAX_XCHG, "the kernels size the exchange with NAX_XCHG");

  uint t = HM ? tg.y : tg.x, s = 0, first = 0, len = 0;
  for (; s < a.seqs; ++s, first += len, t -= (len + BQ - 1) / BQ) {
    len = uint(max(*(const device int*)(lens + s * a.lens_rs), 0));
    if (t < (len + BQ - 1) / BQ) break;
  }
  // Past the last tile, or past q's rows: lens that sum past them are a caller bug the host cannot see.
  if (s == a.seqs || first + t * BQ >= a.q_rows) return;  // the whole threadgroup
  const uint j0 = t * BQ, rows = min(min(uint(BQ), len - j0), a.q_rows - first - j0);
  const uint h = HM ? tg.x : tg.y, kvh = h / (a.heads / a.kv_heads);
  const int pos0 = *(const device int*)(start + s * a.start_rs) + int(j0), kend = pos0 + int(rows);  // keys [0, kend)
  const device int* table = (const device int*)(bt + s * a.bt_rs);

  const short row_group = short(simd_group_id) / WN, d_group = short(simd_group_id) % WN, tm = kU * row_group;
  const short lim_q = short(rows) - tm;  // this simdgroup's live rows; 0 or less loads zeros and stores nothing
  const int q_ld = int(a.q_rs / 2), o_ld = int(a.out_rs / 2), kv_ld = int(a.kv_heads * a.hd);
  const device half* Q = (const device half*)(q + u64(first + j0 + tm) * a.q_rs) + h * a.hd + d_group * BDh;
  device half* O = (device half*)(out + u64(first + j0 + tm) * a.out_rs) + h * a.hd + d_group * BDh;

  NAXTile<half, 1, 1> Qtiles[TDh];
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TDh; id++) Qtiles[id].load_rows(Q + id * kU, q_ld, lim_q);

  otile_t Otile;
  Otile.clear();
  metal::vec<float, kRowsPT> max_score, sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) max_score[i] = Limits<float>::finite_min;
  const float scale2 = a.scale * 1.44269504089f;  // exp2 softmax
  const short2 coord = otile_t::NAXFrag_t::get_coord();
  const short sm = coord.y, sn = coord.x;
  // QSA: per row this thread masks, from nb block on its tail; before it, a sparse row's picks.
  uint tail[stile_t::kFragThrRows];
  const device uint* picks[stile_t::kFragThrRows];
  if constexpr (QSA) {
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
      const short lr = tm + ii * stile_t::kFragRowsJump + sm;  // the row in the tile; past `rows` a dead row
      const uint nb = uint(pos0 + lr + 1) / block;
      const bool sparse = uint(lr) < rows && nb > top;
      tail[ii] = sparse ? nb * block : 0;
      picks[ii] = sparse ? (const device uint*)((const device uchar*)sel + u64(first + j0 + lr) * sel_rs) : sel;
    }
  }

  const int kb_lim = (kend + BK - 1) / BK, kb_min_causal = pos0 / BK;
  for (int kb = 0; kb < kb_lim; kb++) {
    // The step's two pool blocks and their live slots; a block wholly past kend is never read (0 rows).
    // Q8: qb is the pool block's offset in the layer's q8_0 pages (bytes), qoff this d group's first value in it.
    const device half* kblk[TK];
    const device half* vblk[TK];
    u64 qb[TK];
    short nk[TK];
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      const int c0 = kb * BK + ik * kU;
      nk[ik] = short(clamp(kend - c0, 0, int(kU)));
      const uint blk = nk[ik] > 0 ? uint(table[c0 / kU]) : 0;
      if constexpr (Q8) {
        qb[ik] = u64(blk) * (kU * a.kv_heads * a.hd / 32) * 34;
      } else {
        const u64 base = (u64(blk) * kU * a.kv_heads + kvh) * a.hd;
        kblk[ik] = (const device half*)kp + base + d_group * BDh;
        vblk[ik] = (const device half*)vp + base + d_group * BDh;
      }
    }
    const uint qoff = kvh * a.hd + uint(d_group * BDh);

    stile_t Stile;
    Stile.clear();
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        NAXTile<half, 2, 1> Ktile;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
          if constexpr (Q8)
            q8_frag(Ktile.frag_at(i, 0), kp + qb[ik + i], qoff + uint(id * kU), uint(kv_ld), nk[ik + i]);
          else if (nk[ik + i] == kU)
            frag_t::load(Ktile.frag_at(i, 0), kblk[ik + i] + id * kU, kv_ld, Int<1>{});
          else
            frag_t::load_rows(Ktile.frag_at(i, 0), kblk[ik + i] + id * kU, kv_ld, Int<1>{}, nk[ik + i]);
        }
        frag_t::mma(Stile.frag_at(0, ik), Stile.frag_at(0, ik + 1), Qtiles[id].frag_at(0, 0), metal::false_type{},
                    Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
      }
    }

    if constexpr (WN > 1) {  // every d group's partial scores, added in d group order
      threadgroup float* slot = xchg + (row_group * WN + d_group) * kXchg;
      const short base = short(simd_lane_id) * (TK * kEPF);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& sf = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) slot[base + ik * kEPF + i] = sf[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& sf = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) sf[i] = xchg[row_group * WN * kXchg + base + ik * kEPF + i];
        STEEL_PRAGMA_UNROLL
        for (short peer = 1; peer < WN; peer++)
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kEPF; i++) sf[i] += xchg[(row_group * WN + peer) * kXchg + base + ik * kEPF + i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) Stile.elems()[ii] *= scale2;

    if (QSA || kb >= kb_min_causal) {  // causal: row position r sees keys c <= r (and so none at or past kend)
      const int base_row = pos0 + tm, base_col = kb * BK;
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const int r = base_row + ii * stile_t::kFragRowsJump + sm, c = base_col + ik * kU + jj + sn;
            const short loc = ii * stile_t::kFragThrCols + jj;
            bool off = r < c;
            if constexpr (QSA) {
              const uint b = uint(c) / block;
              off = off || (uint(c) < tail[ii] && !((picks[ii][b >> 5] >> (b & 31)) & 1u));
            }
            fg[loc] = off ? Limits<float>::finite_min : fg[loc];
          }
        }
      }
    }

    metal::vec<float, kRowsPT> new_max, factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
      sum_score[i] = sum_score[i] * factor[i];
    }
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);
    simdgroup_barrier(mem_flags::mem_none);

    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        NAXTile<half, 1, 2> Vtile;
        if constexpr (Q8) {
          q8_frag(Vtile.frag_at(0, 0), vp + qb[ik], qoff + uint(id * kU), uint(kv_ld), nk[ik]);
          q8_frag(Vtile.frag_at(0, 1), vp + qb[ik], qoff + uint((id + 1) * kU), uint(kv_ld), nk[ik]);
        } else if (nk[ik] == kU)
          Vtile.load(vblk[ik] + id * kU, kv_ld);
        else
          Vtile.load_rows(vblk[ik] + id * kU, kv_ld, nk[ik]);
        frag_t::mma(Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Stile.frag_at(0, ik), metal::false_type{},
                    Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
      }
    }
  }

  metal::vec<float, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) rcp[i] = 1.f / sum_score[i];
  Otile.template row_bin_op<MulOp>(rcp);
  if (lim_q <= 0) return;
  if (lim_q < kU)
    Otile.store_rows(O, o_ld, lim_q);
  else
    Otile.store(O, o_ld);
}
template <int BD, int WM, int WN, bool HM, bool Q8>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attn_paged_nax(
    const device uchar* q [[buffer(0)]], const device uchar* kp [[buffer(1)]], const device uchar* vp [[buffer(2)]],
    const device uchar* bt [[buffer(3)]], const device uchar* lens [[buffer(4)]],
    const device uchar* start [[buffer(5)]], device uchar* out [[buffer(6)]], constant attn_args& a [[buffer(7)]],
    uint simd_lane_id [[thread_index_in_simdgroup]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float xchg[WN > 1 ? WM * WN * NAX_XCHG : 1];
  paged_nax<BD, WM, WN, HM, false, Q8>(q, kp, vp, bt, lens, start, out, a, nullptr, 0, 1, 0, xchg, simd_lane_id,
                                       simd_group_id, tg);
}

// larch_qsa_attn's prefill rows (backend.mm qsa_attn): attn_paged_nax's tiles with QSA's mask, sel after out and the
// mask's own args after attn_paged_nax's.
template <int BD, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void qsa_paged_nax(
    const device uchar* q [[buffer(0)]], const device half* kp [[buffer(1)]], const device half* vp [[buffer(2)]],
    const device uchar* bt [[buffer(3)]], const device uchar* lens [[buffer(4)]],
    const device uchar* start [[buffer(5)]], device uchar* out [[buffer(6)]], const device uint* sel [[buffer(7)]],
    constant qsa_nax_args& m [[buffer(8)]], uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float xchg[WN > 1 ? WM * WN * NAX_XCHG : 1];
  paged_nax<BD, WM, WN, false, true>(q, (const device uchar*)kp, (const device uchar*)vp, bt, lens, start, out, m.a,
                                     sel, m.sel_rs, m.block, m.top, xchg, simd_lane_id, simd_group_id, tg);
}

// head_dim 64 and 128 without a split, 256 split in 4 (MLX's wide-head shape): 64 q rows, 4 simdgroups at 64 and
// 128, 32 rows in 2 x 4 at 256 (16 KB of score exchange). HM (the _hm kernels, LARCH_METAL_ATTN_NAX_HM) swaps the
// grid so x is the q head: the threadgroups that run together then read every kv head's half of the same pool slots,
// for A/B timing at long contexts (1.5x MLX at 32K positions with x the tile, M5, 27 Nov). QSA at head_dim 256 only
// (Qwen 4's), x the tile.
#define PAGED_NAX(name, bd, wm, wn, hm, q8)                                                     \
  template [[host_name(name)]] kernel decltype(attn_paged_nax<bd, wm, wn, hm, q8>) attn_paged_nax<bd, wm, wn, hm, q8>;
PAGED_NAX("vv_attn_paged_nax64", 64, 4, 1, false, false)
PAGED_NAX("vv_attn_paged_nax128", 128, 4, 1, false, false)
PAGED_NAX("vv_attn_paged_nax256", 256, 2, 4, false, false)
PAGED_NAX("vv_attn_paged_nax64_hm", 64, 4, 1, true, false)
PAGED_NAX("vv_attn_paged_nax128_hm", 128, 4, 1, true, false)
PAGED_NAX("vv_attn_paged_nax256_hm", 256, 2, 4, true, false)
// q8_0 pages in place (LARCH_METAL_ATTN_NAX_Q8, on by default): the same tiles, each K and V fragment decoded as
// it loads.
PAGED_NAX("vv_attn_paged_nax64_q8", 64, 4, 1, false, true)
PAGED_NAX("vv_attn_paged_nax128_q8", 128, 4, 1, false, true)
PAGED_NAX("vv_attn_paged_nax256_q8", 256, 2, 4, false, true)
PAGED_NAX("vv_attn_paged_nax64_hm_q8", 64, 4, 1, true, true)
PAGED_NAX("vv_attn_paged_nax128_hm_q8", 128, 4, 1, true, true)
PAGED_NAX("vv_attn_paged_nax256_hm_q8", 256, 2, 4, true, true)
// head_dim 256 as MLX 0.33 runs it (sdpa_full_self_attention_nax: bq 64, wm 4, wn 2; LARCH_METAL_ATTN_NAX_BQ64, off
// by default): 64 q rows in 4 x 2 simdgroups, each d group 128 of head_dim, so a tile reads K and V once for twice the
// rows and the score exchange adds 2 partials, not 4. The same 32 positions a step; the d groups' partial scores add
// in another grouping, so bits may move by f32 rounding.
PAGED_NAX("vv_attn_paged_nax256_bq64", 256, 4, 2, false, false)
PAGED_NAX("vv_attn_paged_nax256_bq64_hm", 256, 4, 2, true, false)
PAGED_NAX("vv_attn_paged_nax256_bq64_q8", 256, 4, 2, false, true)
PAGED_NAX("vv_attn_paged_nax256_bq64_hm_q8", 256, 4, 2, true, true)
template [[host_name("vv_qsa_paged_nax256")]] kernel decltype(qsa_paged_nax<256, 2, 4>) qsa_paged_nax<256, 2, 4>;
// QSA on the 64-row tiles in 4 x 2 (LARCH_METAL_ATTN_NAX_BQ64, as attn_paged_nax256_bq64).
template [[host_name("vv_qsa_paged_nax256_bq64")]] kernel decltype(qsa_paged_nax<256, 4, 2>) qsa_paged_nax<256, 4, 2>;
#pragma clang diagnostic pop

// Grouped mmvq_id for a prefill on NAX fragments: MLX's affine_gather_qmm_rhs_nax (quantized_nax.h, transpose,
// WM = WN = 2) with GGUF blocks. x is vv_moe_gather's xs, the pairs' rows in expert order (vv_moe_group's lists g:
// expert e's pairs are g[e] .. g[e + 1], their pair ids after the experts + 1 offsets), so it is MLX's sorted x.
// Threadgroup (tile x, row tile y) takes BN = 64 columns and BM rows of one expert (BM 32 instantiated: backend.mm), scheduled over the experts' row
// tiles in order as MLX's schedule_row_tile does; tiles past the last return at once. Per BK = 64 inputs the four
// simdgroups stage the expert's w tile as f16 with the decode the tensor-path tiles stage (stage_expert_w, the
// same rounding), and each simdgroup (SM = BM / 2 rows, SN = 32 columns) loads its x straight from xs and runs
// one 16 x 32 x 16 NAX matmul per 16 inputs, f32 accumulation. Each product goes where store_pair puts the tensor
// path's: to its (row, slot), or weighted to the f32 partials vv_moe_reduce sums. k is padded to BK in xs (zeros)
// and in the w tile (stage_expert_w stages zeros past k).
template <int QK, int BYTES, lq::deq_fn F, int BM>
[[kernel, max_total_threads_per_threadgroup(128)]] void mmvq_id_nax(
    const device uchar* w [[buffer(0)]], const device half* xs [[buffer(1)]], const device uint* g [[buffer(2)]],
    const device uchar* bias [[buffer(3)]], device uchar* out [[buffer(4)]], constant id_args& a [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint t [[thread_index_in_threadgroup]]) {
  constexpr short BN = 64, BK = MOE_MM_K, L = BK + 8, WM = 2, WN = 2, SM = BM / WM, SN = BN / WN, SK = 32;
  constexpr short TM = SM / 16, TN = SN / 16, TK = SK / 16;
  static_assert(BK == 64 && MOE_MM_SG == WM * WN, "stage_expert_w's tile: 64 inputs, 4 simdgroups");
  const int pairs = int(g[a.experts]), kp = int((a.k + BK - 1) / BK * BK);
  int row, e;
  short rows;
  if (!schedule_row_tile<BM>((const device int*)g, int(a.experts), pairs, int(tid.y), lane, row, e, rows)) return;
  const uint n0 = tid.x * BN;
  const short tm = SM * short(sg / WN), tn = SN * short(sg % WN);
  const short sgp_sm = short(clamp(int(rows) - tm, 0, int(SM)));
  threadgroup half4 ws4[BN * L / 4];
  const threadgroup half* Ws = (const threadgroup half*)ws4;
  NAXTile<float, TM, TN> Dtile;
  Dtile.clear();
  const device half* xn = xs + ulong(row + tm) * kp;
  for (int k0 = 0; k0 < kp; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the last step's loads from ws done
    lq::stage_expert_w<QK, BYTES, F, BN, L>(w, a, uint(e), n0, uint(k0), t, ws4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_NO_UNROLL
    for (short kk = 0; kk < BK; kk += SK) {
      if (sgp_sm > 0) {
        NAXTile<half, TM, TK> Atile;
        NAXTile<half, TN, TK> Btile;
        volatile int compiler_barrier;
        if (sgp_sm == SM)
          Atile.load(xn + k0 + kk, kp);
        else
          Atile.load_rows(xn + k0 + kk, kp, sgp_sm);  // the next expert's rows, or past the pairs: zeros
        Btile.template load<half, L, 1>(Ws + tn * L + kk);
        tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
        (void)compiler_barrier;
      }
    }
  }
  if (sgp_sm == 0) return;
  device const uint* order = g + a.experts + 1;
  using Frag = typename NAXTile<float, TM, TN>::NAXFrag_t;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < TM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TN; j++) {
      STEEL_PRAGMA_UNROLL
      for (short v = 0; v < Frag::kElemsPerFrag; v++) {
        const short2 c = Frag::get_coord(v);  // (column, row) in the 16 x 16 fragment
        const short r = 16 * i + c.y;
        const uint n = n0 + uint(tn + 16 * j + c.x);
        if (r < sgp_sm && n < a.n)
          lq::store_pair(out, bias, a, order, uint(row + tm + r), uint(e), n, Dtile.frag_at(i, j)[v]);
      }
    }
  }
}
#define MMVQ_ID_NAX(name, qk, bytes)                                                                         \
  template [[host_name("vv_mmvq_id_nax32_" #name)]] kernel decltype(mmvq_id_nax<qk, bytes, lq::deq_##name, 32>) \
      mmvq_id_nax<qk, bytes, lq::deq_##name, 32>;
MMVQ_ID_NAX(q3_k, 256, 110)
MMVQ_ID_NAX(q4_k, 256, 144)
