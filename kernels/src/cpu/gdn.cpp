// CPU reference of larch.h's Gated DeltaNet ops (Qwen 3.5's linear attention), in llama.cpp's math:
// ggml_ssm_conv + silu for gdn_conv; build_gdn_l2_norm, softplus, sigmoid and the autoregressive delta
// rule (ggml_compute_forward_gated_delta_net) for gdn. Per-token math in f32 where llama.cpp's order
// decides the value, sums in double, and the state rounded to its own dtype after every token.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "cpu/cpu.h"

namespace cpu {

// The layer's part of state buffer b as [n_slots, per_slot] of dtype t.
static meta state_layer(const sizer& bytes, const larch_gdn_state* st, const larch_buffer* b, larch_dtype t,
                        int64_t per_slot, const char* what) {
  return layer_view(b, bytes(b, what), t, st->n_slots, per_slot, st->layer, st->n_layers, "state buffer too small");
}

// The geometry and the channel count (2 k_heads + v_heads) head_dim.
static int64_t check_geometry(const larch_gdn_state* st) {
  need(st != nullptr && st->conv && st->ssm, "state or one of its buffers is null");
  need(st->n_slots && st->n_layers && st->layer < st->n_layers && st->kernel >= 2 && st->k_heads && st->v_heads &&
           st->head_dim && st->v_heads % st->k_heads == 0,
       "bad state geometry");
  return mul(2 * int64_t(st->k_heads) + st->v_heads, st->head_dim);
}

void check_sequences(const sizer& bytes, int64_t rows, const larch_tensor* slots, const larch_tensor* q_lens,
                     const larch_tensor* snaps, meta& slots_m, meta& lens_m, meta& snaps_m) {
  slots_m = check_tensor(bytes, slots, "slots");
  lens_m = check_tensor(bytes, q_lens, "q_lens");
  need(is(slots_m, LARCH_I32, 1) && is(lens_m, LARCH_I32, 1) && lens_m.rows == slots_m.rows,
       "slots and q_lens must be i32 [seqs]");
  // The sum itself is in device memory; no sequences sum to 0 whatever it holds.
  need(slots_m.rows || !rows, "rows must equal the sum of q_lens");
  if (snaps) {
    snaps_m = check_tensor(bytes, snaps, "snap_slots");
    need(is(snaps_m, LARCH_I32, 1) && snaps_m.rows == rows, "snap_slots must be i32 [rows]");
  }
}

// The sequence tensors both ops share, for their input's rows.
static void check_sequences(const sizer& bytes, gdn_checked& a, const larch_tensor* slots, const larch_tensor* q_lens,
                            const larch_tensor* snaps) {
  check_sequences(bytes, a.in.rows, slots, q_lens, snaps, a.slots, a.lens, a.snaps);
}

gdn_checked check_gdn_conv(const sizer& bytes, const larch_tensor* x, const larch_tensor* w,
                           const larch_gdn_state* state, const larch_tensor* slots, const larch_tensor* q_lens,
                           const larch_tensor* snaps, const larch_tensor* out) {
  const int64_t ch = check_geometry(state);
  gdn_checked a;
  a.state = state_layer(bytes, state, state->conv, LARCH_F16, mul(state->kernel - 1, ch), "conv state");
  a.in = check_tensor(bytes, x, "x");
  a.w = check_tensor(bytes, w, "w");
  a.out = check_tensor(bytes, out, "out");
  need(is(a.in, LARCH_F16, 2) && a.in.cols == ch, "x must be f16 [rows, channels]");
  need(is(a.w, LARCH_F32, 2) && a.w.rows == ch && a.w.cols == state->kernel, "w must be f32 [channels, kernel]");
  need(is(a.out, LARCH_F16, 2) && a.out.rows == a.in.rows && a.out.cols == ch, "out must be f16 [rows, channels]");
  check_sequences(bytes, a, slots, q_lens, snaps);
  return a;
}

gdn_checked check_gdn(const sizer& bytes, const larch_tensor* qkv, const larch_tensor* alpha,
                      const larch_tensor* beta, const larch_tensor* dt_bias, const larch_tensor* a_log, float eps,
                      const larch_gdn_state* state, const larch_tensor* slots, const larch_tensor* q_lens,
                      const larch_tensor* snaps, const larch_tensor* out) {
  const int64_t ch = check_geometry(state), vh = state->v_heads, hd = state->head_dim;
  gdn_checked a;
  a.state = state_layer(bytes, state, state->ssm, LARCH_F32, mul(vh, mul(hd, hd)), "ssm state");
  a.in = check_tensor(bytes, qkv, "qkv");
  a.alpha = check_tensor(bytes, alpha, "alpha");
  a.beta = check_tensor(bytes, beta, "beta");
  a.dt_bias = check_tensor(bytes, dt_bias, "dt_bias");
  a.a = check_tensor(bytes, a_log, "a");
  a.out = check_tensor(bytes, out, "out");
  need(eps >= 0.0f, "eps must be >= 0");
  need(is(a.in, LARCH_F16, 2) && a.in.cols == ch, "qkv must be f16 [rows, channels]");
  for (const meta* m : {&a.alpha, &a.beta})
    need(is(*m, LARCH_F32, 2) && m->rows == a.in.rows && m->cols == vh, "alpha and beta must be f32 [rows, v_heads]");
  for (const meta* m : {&a.dt_bias, &a.a})
    need(is(*m, LARCH_F32, 1) && m->rows == vh, "dt_bias and a must be f32 [v_heads]");
  need(is(a.out, LARCH_F16, 2) && a.out.rows == a.in.rows && a.out.cols == vh * hd,
       "out must be f16 [rows, v_heads * head_dim]");
  check_sequences(bytes, a, slots, q_lens, snaps);
  return a;
}

std::vector<int64_t> sequences(const meta& slots_m, const meta& lens_m, const meta& snaps_m, int64_t rows,
                               int64_t n_slots) {
  const view slots = slots_m, lens = lens_m, snaps = snaps_m;
  std::vector<bool> named(static_cast<size_t>(n_slots));
  const auto name = [&](int32_t s) {
    need(s >= 0 && s < n_slots, "slot out of range");
    need(!named[size_t(s)], "a slot named twice in one call");
    named[size_t(s)] = true;
  };
  std::vector<int64_t> first{0};
  for (int64_t s = 0; s < slots.rows; ++s) {
    need(lens.i32(s) >= 0, "negative q_len");
    name(slots.i32(s));
    first.push_back(first.back() + lens.i32(s));
  }
  need(first.back() == rows, "rows must equal the sum of q_lens");
  for (int64_t r = 0; snaps.buf && r < snaps.rows; ++r)
    if (snaps.i32(r) >= 0) name(snaps.i32(r));
  return first;
}

// The tree entries' parents (i32 [rows]), checked like the other tensors; their values at the op.
gdn_tree_checked check_gdn_tree(const sizer& bytes, const gdn_checked& c, const larch_tensor* parents,
                                const larch_tensor* keeps) {
  gdn_tree_checked a;
  a.parents = check_tensor(bytes, parents, "parents");
  need(is(a.parents, LARCH_I32, 1) && a.parents.rows == c.in.rows, "parents must be i32 [rows]");
  if (keeps) {
    a.keeps = check_tensor(bytes, keeps, "keeps");
    need(is(a.keeps, LARCH_I32, 1) && a.keeps.rows == c.slots.rows, "keeps must be i32 [seqs]");
  }
  return a;
}

// The late fold's pending rows of the fold entries: lens i32 [seqs] and rows i32 [n]; their values at the op.
static void check_pending(const sizer& bytes, const gdn_checked& c, gdn_fold_checked& a, const larch_tensor* lens,
                          const larch_tensor* rows) {
  a.lens = check_tensor(bytes, lens, "pending_lens");
  a.rows = check_tensor(bytes, rows, "pending_rows");
  need(is(a.lens, LARCH_I32, 1) && a.lens.rows == c.slots.rows, "pending_lens must be i32 [seqs]");
  need(is(a.rows, LARCH_I32, 1), "pending_rows must be i32 [n]");
}

gdn_fold_checked check_gdn_conv_fold(const sizer& bytes, const gdn_checked& c, const larch_tensor* pending_x,
                                     const larch_tensor* pending_lens, const larch_tensor* pending_rows,
                                     const larch_tensor* pending_out) {
  gdn_fold_checked a;
  check_pending(bytes, c, a, pending_lens, pending_rows);
  a.x = check_tensor(bytes, pending_x, "pending_x");
  a.out = check_tensor(bytes, pending_out, "pending_out");
  need(is(a.x, LARCH_F16, 2) && a.x.cols == c.in.cols, "pending_x must be f16 [P, channels]");
  need(is(a.out, LARCH_F16, 2) && a.out.rows == a.x.rows && a.out.cols == c.in.cols,
       "pending_out must be f16 [P, channels]");
  return a;
}

gdn_fold_checked check_gdn_fold(const sizer& bytes, const gdn_checked& c, const larch_tensor* pending_qkv,
                                const larch_tensor* pending_alpha, const larch_tensor* pending_beta,
                                const larch_tensor* pending_lens, const larch_tensor* pending_rows) {
  gdn_fold_checked a;
  check_pending(bytes, c, a, pending_lens, pending_rows);
  a.x = check_tensor(bytes, pending_qkv, "pending_qkv");
  a.alpha = check_tensor(bytes, pending_alpha, "pending_alpha");
  a.beta = check_tensor(bytes, pending_beta, "pending_beta");
  need(is(a.x, LARCH_F16, 2) && a.x.cols == c.in.cols, "pending_qkv must be f16 [P, channels]");
  for (const meta* m : {&a.alpha, &a.beta})
    need(is(*m, LARCH_F32, 2) && m->rows == a.x.rows && m->cols == c.alpha.cols,
         "pending_alpha and pending_beta must be f32 [P, v_heads]");
  return a;
}

// Each sequence's pending rows (rows of the pending tensors, in order), after the checks on their values: none
// without a fold entry's pending tensors.
static std::vector<std::vector<int64_t>> pending_rows(const gdn_fold_checked* p, int64_t seqs) {
  std::vector<std::vector<int64_t>> out(static_cast<size_t>(seqs));
  if (!p) return out;
  const view lens = p->lens, rows = p->rows;
  std::vector<bool> named(static_cast<size_t>(p->x.rows));
  int64_t at = 0;
  for (int64_t s = 0; s < seqs; ++s)
    for (int32_t i = 0; i < lens.i32(s); ++i, ++at) {
      need(at < rows.rows, "pending_rows must hold the sum of pending_lens");
      const int32_t r = rows.i32(at);
      need(r >= 0 && r < p->x.rows, "pending row out of range");
      need(!named[size_t(r)], "a pending row named twice in one call");
      named[size_t(r)] = true;
      out[size_t(s)].push_back(r);
    }
  for (int64_t s = 0; s < seqs; ++s) need(lens.i32(s) >= 0, "negative pending_len");
  need(at == rows.rows, "pending_rows must hold the sum of pending_lens");
  return out;
}

// Sequence s's kept row (-1: none) of a tree entry, after the debug check on its value.
static int64_t kept_row(const view& keeps, int64_t s, int64_t len) {
  if (!keeps.buf) return -1;
  need(keeps.i32(s) >= -1 && keeps.i32(s) < len, "keeps out of its sequence's rows");
  return keeps.i32(s);
}

// Row t's branch within its sequence from row r0, root first: its ancestors by parents (null: a chain), then t.
static std::vector<int64_t> branch(const view& parents, int64_t r0, int64_t t) {
  std::vector<int64_t> path;
  for (int64_t at = t; at >= 0; at = parents.buf ? parents.i32(r0 + at) : at - 1) {
    if (parents.buf) need(parents.i32(r0 + at) >= -1 && parents.i32(r0 + at) < at, "parent not before its row");
    path.push_back(at);
  }
  std::reverse(path.begin(), path.end());
  return path;
}

// Step 1: per channel, the conv inputs are the slot's last kernel - 1 inputs then the branch's rows. The tree entry
// (parents given) writes a slot only at its kept row; the fold entry (pend) first runs a sequence's pending rows as a
// chain, their outputs into pending_out, and writes the slot the state they leave.
static void conv_rows(const gdn_checked& c, const view& parents, const view& keeps,
                      const gdn_fold_checked* pend = nullptr) {
  const view xv = c.in, wv = c.w, o = c.out, st = c.state, slots = c.slots, snaps = c.snaps;
  const int64_t ch = xv.cols, kern = wv.cols, hist = kern - 1;
  const std::vector<int64_t> first = sequences(c.slots, c.lens, c.snaps, c.in.rows, st.rows);
  const std::vector<std::vector<int64_t>> pending = pending_rows(pend, slots.rows);
  std::vector<float> state, in;  // [hist + branch][ch], oldest first
  // Output k of the row at input hist + t of `in`.
  const auto conv_out = [&](int64_t t, int64_t k) {
    double sum = 0;
    for (int64_t i = 0; i < kern; ++i) sum += double(wv.get(k, i)) * in[size_t((t + i) * ch + k)];
    const float v = float(sum);
    return v / (1.0f + expf(-v));
  };
  for (int64_t s = 0; s < slots.rows; ++s) {
    const int64_t r0 = first[size_t(s)], len = first[size_t(s) + 1] - r0;
    const int64_t kept = parents.buf ? kept_row(keeps, s, len) : len - 1;
    state.resize(size_t(hist * ch));
    st.row_f32(slots.i32(s), state.data());
    if (!pending[size_t(s)].empty()) {
      const view px = pend->x, po = pend->out;
      for (const int64_t pr : pending[size_t(s)]) {
        in.assign(state.begin(), state.end());
        in.resize(size_t((hist + 1) * ch));
        px.row_f32(pr, in.data() + hist * ch);
        for (int64_t k = 0; k < ch; ++k) po.set(pr, k, conv_out(0, k));
        state.assign(in.begin() + ch, in.end());
      }
      kv_from_f32(LARCH_F16, state.data(), hist * ch, st.row(slots.i32(s)));
    }
    const auto inputs = [&](int64_t t) {
      const std::vector<int64_t> path = branch(parents, r0, t);
      const int64_t n = int64_t(path.size());
      in.assign(state.begin(), state.end());
      in.resize(size_t((hist + n) * ch));
      for (int64_t i = 0; i < n; ++i) xv.row_f32(r0 + path[size_t(i)], in.data() + (hist + i) * ch);
      return n - 1;  // row t is input hist + that
    };
    // The state as of a row at input hist + t: inputs t + 1 .. t + hist.
    const auto keep = [&](int64_t t, int32_t slot) {
      kv_from_f32(LARCH_F16, in.data() + (t + 1) * ch, hist * ch, st.row(slot));
    };
    // A chain fills the inputs once; a tree per row, along its branch.
    if (!parents.buf) inputs(len - 1);
    for (int64_t r = 0; r < len; ++r) {
      const int64_t t = parents.buf ? inputs(r) : r;
      for (int64_t k = 0; k < ch; ++k) o.set(r0 + r, k, conv_out(t, k));
      if (snaps.buf && snaps.i32(r0 + r) >= 0) keep(t, snaps.i32(r0 + r));
      if (r == kept) keep(t, slots.i32(s));
    }
  }
}

larch_status gdn_conv(larch_stream*, const larch_tensor* x, const larch_tensor* w, const larch_gdn_state* state,
                       const larch_tensor* slots_i32, const larch_tensor* q_lens_i32,
                       const larch_tensor* snap_slots_or_null, const larch_tensor* out) {
  return run("gdn_conv", [&] {
    conv_rows(check_gdn_conv(buffer_bytes, x, w, state, slots_i32, q_lens_i32, snap_slots_or_null, out), meta{},
              meta{});
  });
}

larch_status gdn_conv_tree(larch_stream*, const larch_tensor* x, const larch_tensor* w,
                            const larch_gdn_state* state, const larch_tensor* slots_i32,
                            const larch_tensor* q_lens_i32, const larch_tensor* parents_i32,
                            const larch_tensor* keeps_i32_or_null, const larch_tensor* out) {
  return run("gdn_conv_tree", [&] {
    const gdn_checked c = check_gdn_conv(buffer_bytes, x, w, state, slots_i32, q_lens_i32, nullptr, out);
    const gdn_tree_checked t = check_gdn_tree(buffer_bytes, c, parents_i32, keeps_i32_or_null);
    conv_rows(c, t.parents, t.keeps);
  });
}

larch_status gdn_conv_tree_fold(larch_stream*, const larch_tensor* x, const larch_tensor* w,
                                 const larch_gdn_state* state, const larch_tensor* slots_i32,
                                 const larch_tensor* q_lens_i32, const larch_tensor* parents_i32,
                                 const larch_tensor* keeps_i32_or_null, const larch_tensor* pending_x,
                                 const larch_tensor* pending_lens_i32, const larch_tensor* pending_rows_i32,
                                 const larch_tensor* pending_out, const larch_tensor* out) {
  return run("gdn_conv_tree_fold", [&] {
    const gdn_checked c = check_gdn_conv(buffer_bytes, x, w, state, slots_i32, q_lens_i32, nullptr, out);
    const gdn_tree_checked t = check_gdn_tree(buffer_bytes, c, parents_i32, keeps_i32_or_null);
    const gdn_fold_checked p =
        check_gdn_conv_fold(buffer_bytes, c, pending_x, pending_lens_i32, pending_rows_i32, pending_out);
    conv_rows(c, t.parents, t.keeps, &p);
  });
}

// Step 2: the delta rule per v head, over M as larch_gdn_state stores it (row j gives output j), along
// each row's branch. The tree entry (parents given) writes a slot only at its kept row; the fold entry (pend) first
// runs a sequence's pending rows as a chain, without outputs, and writes the slot the state they leave.
static void delta_rows(const gdn_checked& c, const larch_gdn_state* state, float eps, const view& parents,
                       const view& keeps, const gdn_fold_checked* pend = nullptr) {
  const view in = c.in, al = c.alpha, be = c.beta, dt = c.dt_bias, av = c.a, o = c.out, st = c.state,
             slots = c.slots, snaps = c.snaps;
  const int64_t kh = state->k_heads, vh = state->v_heads, hd = state->head_dim, mm = hd * hd;
  const std::vector<int64_t> first = sequences(c.slots, c.lens, c.snaps, c.in.rows, st.rows);
  const float scale = 1.0f / sqrtf(float(hd));
  std::vector<float> m0(static_cast<size_t>(vh * mm)), m(m0.size()), row(static_cast<size_t>(in.cols)),
      q(static_cast<size_t>(hd)), k(static_cast<size_t>(hd));
  std::vector<double> d(static_cast<size_t>(hd));
  // q or k head h of row, times 1 / sqrt(its sum of squares + eps) (build_gdn_l2_norm).
  const auto l2 = [&](int64_t at, std::vector<float>& dst) {
    double ss = 0;
    for (int64_t i = 0; i < hd; ++i) ss += double(row[size_t(at + i)]) * row[size_t(at + i)];
    const float inv = float(1.0 / std::sqrt(ss + eps));
    for (int64_t i = 0; i < hd; ++i) dst[size_t(i)] = row[size_t(at + i)] * inv;
  };
  // Row r of inputs (iv, alv, bev) onto m; its output written when `emit`.
  const auto step_of = [&](const view& iv, const view& alv, const view& bev, int64_t r, bool emit) {
    iv.row_f32(r, row.data());
    for (int64_t h = 0; h < vh; ++h) {
      l2(h % kh * hd, q);
      l2((kh + h % kh) * hd, k);
      const float* v = row.data() + (2 * kh + h) * hd;
      const float x = alv.get(r, h) + dt.get(h, 0);
      const float g = expf((x > 20.0f ? x : logf(1.0f + expf(x))) * av.get(h, 0));
      const float b = 1.0f / (1.0f + expf(-bev.get(r, h)));
      float* mh = m.data() + h * mm;
      for (int64_t i = 0; i < mm; ++i) mh[i] *= g;
      for (int64_t j = 0; j < hd; ++j) {
        double mk = 0;
        for (int64_t i = 0; i < hd; ++i) mk += double(mh[j * hd + i]) * k[size_t(i)];
        d[size_t(j)] = (v[j] - mk) * b;
      }
      for (int64_t j = 0; j < hd; ++j) {
        double mq = 0;
        for (int64_t i = 0; i < hd; ++i) {
          mh[j * hd + i] = float(mh[j * hd + i] + d[size_t(j)] * k[size_t(i)]);
          mq += double(mh[j * hd + i]) * q[size_t(i)];
        }
        if (emit) o.set(r, h * hd + j, float(mq) * scale);
      }
    }
  };
  const auto step = [&](int64_t r, bool emit) { step_of(in, al, be, r, emit); };
  const std::vector<std::vector<int64_t>> pending = pending_rows(pend, slots.rows);
  for (int64_t s = 0; s < slots.rows; ++s) {
    const int64_t r0 = first[size_t(s)], len = first[size_t(s) + 1] - r0;
    const int64_t kept = parents.buf ? kept_row(keeps, s, len) : len - 1;
    std::memcpy(m0.data(), st.row(slots.i32(s)), m0.size() * 4);
    m = m0;
    if (!pending[size_t(s)].empty()) {
      for (const int64_t pr : pending[size_t(s)]) step_of(pend->x, pend->alpha, pend->beta, pr, false);
      std::memcpy(st.row(slots.i32(s)), m.data(), m.size() * 4);
      m0 = m;
    }
    for (int64_t t = 0; t < len; ++t) {
      // A chain carries m on; a tree starts each row from the slot's state along its branch.
      if (parents.buf) {
        const std::vector<int64_t> path = branch(parents, r0, t);
        m = m0;
        for (size_t i = 0; i + 1 < path.size(); ++i) step(r0 + path[i], false);
      }
      step(r0 + t, true);
      if (snaps.buf && snaps.i32(r0 + t) >= 0) std::memcpy(st.row(snaps.i32(r0 + t)), m.data(), m.size() * 4);
      if (t == kept) std::memcpy(st.row(slots.i32(s)), m.data(), m.size() * 4);
    }
  }
}

larch_status gdn(larch_stream*, const larch_tensor* qkv, const larch_tensor* alpha, const larch_tensor* beta,
                  const larch_tensor* dt_bias, const larch_tensor* a_log, float eps, const larch_gdn_state* state,
                  const larch_tensor* slots_i32, const larch_tensor* q_lens_i32,
                  const larch_tensor* snap_slots_or_null, const larch_tensor* out) {
  return run("gdn", [&] {
    delta_rows(check_gdn(buffer_bytes, qkv, alpha, beta, dt_bias, a_log, eps, state, slots_i32, q_lens_i32,
                         snap_slots_or_null, out),
               state, eps, meta{}, meta{});
  });
}

larch_status gdn_tree(larch_stream*, const larch_tensor* qkv, const larch_tensor* alpha, const larch_tensor* beta,
                       const larch_tensor* dt_bias, const larch_tensor* a_log, float eps,
                       const larch_gdn_state* state, const larch_tensor* slots_i32, const larch_tensor* q_lens_i32,
                       const larch_tensor* parents_i32, const larch_tensor* keeps_i32_or_null,
                       const larch_tensor* out) {
  return run("gdn_tree", [&] {
    const gdn_checked c =
        check_gdn(buffer_bytes, qkv, alpha, beta, dt_bias, a_log, eps, state, slots_i32, q_lens_i32, nullptr, out);
    const gdn_tree_checked t = check_gdn_tree(buffer_bytes, c, parents_i32, keeps_i32_or_null);
    delta_rows(c, state, eps, t.parents, t.keeps);
  });
}

larch_status gdn_tree_fold(larch_stream*, const larch_tensor* qkv, const larch_tensor* alpha,
                            const larch_tensor* beta, const larch_tensor* dt_bias, const larch_tensor* a_log, float eps,
                            const larch_gdn_state* state, const larch_tensor* slots_i32,
                            const larch_tensor* q_lens_i32, const larch_tensor* parents_i32,
                            const larch_tensor* keeps_i32_or_null, const larch_tensor* pending_qkv,
                            const larch_tensor* pending_alpha, const larch_tensor* pending_beta,
                            const larch_tensor* pending_lens_i32, const larch_tensor* pending_rows_i32,
                            const larch_tensor* out) {
  return run("gdn_tree_fold", [&] {
    const gdn_checked c =
        check_gdn(buffer_bytes, qkv, alpha, beta, dt_bias, a_log, eps, state, slots_i32, q_lens_i32, nullptr, out);
    const gdn_tree_checked t = check_gdn_tree(buffer_bytes, c, parents_i32, keeps_i32_or_null);
    const gdn_fold_checked p = check_gdn_fold(buffer_bytes, c, pending_qkv, pending_alpha, pending_beta,
                                              pending_lens_i32, pending_rows_i32);
    delta_rows(c, state, eps, t.parents, t.keeps, &p);
  });
}

}  // namespace cpu
