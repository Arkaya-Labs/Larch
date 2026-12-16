// CPU reference of larch.h's Qwen 4 ops (llama.cpp's qwen4exp graph): the hyper-connection mixer and update, the
// n-gram embedding gate and the sparse attention (QSA). f32 math in llama.cpp's order, norm statistics and dots in
// double, as the rest of the reference.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "cpu/cpu.h"

namespace cpu {

static bool same_shape(const meta& a, const meta& b) {
  return a.ndim == b.ndim && std::equal(a.shape, a.shape + a.ndim, b.shape);
}

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// 1 / sqrt(mean(v[0 .. n)^2) + eps), the rmsnorm scale.
static float rms_scale(const float* v, int64_t n, float eps) {
  double ss = 0;
  for (int64_t i = 0; i < n; ++i) ss += double(v[i]) * v[i];
  return float(1.0 / std::sqrt(ss / double(n) + eps));
}

// w f32 [hc, d] for streams of d over x's hc d columns.
static void check_stream_weight(const meta& x, const meta& w, const char* what) {
  need(is(w, LARCH_F32, 2) && w.rows > 0 && w.cols > 0 && mul(w.rows, w.cols) == x.cols, what);
}

norm_checked check_hc_norm(const sizer& bytes, const larch_tensor* x, const larch_tensor* w, const larch_tensor* out) {
  const norm_checked a{check_tensor(bytes, x, "x"), check_tensor(bytes, w, "w"), check_tensor(bytes, out, "out")};
  need(is(a.x, LARCH_F32, 2), "x must be f32 [rows, hc d]");
  check_stream_weight(a.x, a.w, "w must be f32 [hc, d] with hc d x's width");
  need(is(a.out, LARCH_F16, 2) && same_shape(a.x, a.out), "out must be f16 [rows, hc d]");
  return a;
}

larch_status hc_norm(larch_stream*, const larch_tensor* x, const larch_tensor* w, float eps, const larch_tensor* out) {
  return run("hc_norm", [&] {
    const norm_checked a = check_hc_norm(buffer_bytes, x, w, out);
    const view xv = a.x, wv = a.w, o = a.out;
    const int64_t d = wv.cols;
    std::vector<float> row(static_cast<size_t>(xv.cols));
    for (int64_t r = 0; r < xv.rows; ++r) {
      xv.row_f32(r, row.data());
      for (int64_t s = 0; s < wv.rows; ++s) {
        const float* v = row.data() + s * d;
        const float scale = rms_scale(v, d, eps);
        for (int64_t i = 0; i < d; ++i) o.set(r, s * d + i, v[i] * scale * wv.get(s, i));
      }
    }
  });
}

elementwise_checked check_silu(const sizer& bytes, const larch_tensor* x, const larch_tensor* out) {
  const elementwise_checked a{check_tensor(bytes, x, "x"), {}, check_tensor(bytes, out, "out")};
  need(is(a.a, LARCH_F16, 2) && is(a.out, LARCH_F16, 2) && same_shape(a.a, a.out), "x and out must be f16 [rows, n]");
  return a;
}

larch_status silu(larch_stream*, const larch_tensor* x, const larch_tensor* out) {
  return run("silu", [&] {
    const elementwise_checked a = check_silu(buffer_bytes, x, out);
    const view xv = a.a, o = a.out;
    for (int64_t r = 0; r < xv.rows; ++r)
      for (int64_t c = 0; c < xv.cols; ++c) {
        const float v = xv.get(r, c);
        o.set(r, c, v / (1.0f + expf(-v)));
      }
  });
}

elementwise_checked check_hc_mix(const sizer& bytes, const larch_tensor* xn, const larch_tensor* gate,
                                 const larch_tensor* out) {
  const elementwise_checked a{check_tensor(bytes, xn, "xn"), check_tensor(bytes, gate, "gate"),
                              check_tensor(bytes, out, "out")};
  need(is(a.a, LARCH_F16, 2) && is(a.b, LARCH_F16, 2) && same_shape(a.a, a.b), "xn and gate must be f16 [rows, hc d]");
  need(is(a.out, LARCH_F16, 2) && a.out.rows == a.a.rows && a.out.cols > 0 && a.a.cols % a.out.cols == 0,
       "out must be f16 [rows, d] with d dividing xn's width");
  return a;
}

larch_status hc_mix(larch_stream*, const larch_tensor* xn, const larch_tensor* gate, const larch_tensor* out) {
  return run("hc_mix", [&] {
    const elementwise_checked a = check_hc_mix(buffer_bytes, xn, gate, out);
    const view xv = a.a, g = a.b, o = a.out;
    const int64_t d = o.cols, hc = xv.cols / d;
    for (int64_t r = 0; r < xv.rows; ++r)
      for (int64_t i = 0; i < d; ++i) {
        float acc = 0;
        for (int64_t s = 0; s < hc; ++s) acc += xv.get(r, s * d + i) * sigmoid(g.get(r, s * d + i));
        o.set(r, i, acc);
      }
  });
}

elementwise_checked check_hc_post(const sizer& bytes, const larch_tensor* x, const larch_tensor* y,
                                  const larch_tensor* inject) {
  const elementwise_checked a{check_tensor(bytes, x, "x"), check_tensor(bytes, y, "y"),
                              check_tensor(bytes, inject, "inject")};
  need(is(a.a, LARCH_F32, 2), "x must be f32 [rows, hc d]");
  need(is(a.b, LARCH_F16, 2) && a.b.rows == a.a.rows && a.b.cols > 0 && a.a.cols % a.b.cols == 0,
       "y must be f16 [rows, d] with d dividing x's width");
  need((is(a.out, LARCH_F16, 2) || is(a.out, LARCH_F32, 2)) && a.out.rows == a.a.rows &&
           a.out.cols == a.a.cols / a.b.cols,
       "inject must be f16 or f32 [rows, hc]");
  return a;
}

larch_status hc_post(larch_stream*, const larch_tensor* x, const larch_tensor* y, const larch_tensor* inject) {
  return run("hc_post", [&] {
    const elementwise_checked a = check_hc_post(buffer_bytes, x, y, inject);
    const view xv = a.a, yv = a.b, inj = a.out;
    const int64_t d = yv.cols;
    for (int64_t r = 0; r < xv.rows; ++r)
      for (int64_t s = 0; s < inj.cols; ++s) {
        const float w = 2.0f * sigmoid(inj.get(r, s));
        for (int64_t i = 0; i < d; ++i) xv.set(r, s * d + i, xv.get(r, s * d + i) + yv.get(r, i) * w);
      }
  });
}

hc_post_norm_checked check_hc_post_norm(const sizer& bytes, const larch_tensor* x, const larch_tensor* y,
                                        const larch_tensor* y2_or_null, const larch_tensor* inject,
                                        const larch_tensor* w, const larch_tensor* out) {
  hc_post_norm_checked a{check_hc_post(bytes, x, y, inject), {}, check_hc_norm(bytes, x, w, out)};
  if (y2_or_null) a.post2 = check_hc_post(bytes, x, y2_or_null, inject);
  need(a.post.b.cols == a.norm.w.cols, "y's width must be w's d");
  return a;
}

// The ops it stands for, through the stream's own table, after every check: bit for bit theirs.
larch_status hc_post_norm(larch_stream* s, const larch_tensor* x, const larch_tensor* y, const larch_tensor* y2_or_null,
                          const larch_tensor* inject, const larch_tensor* w, float eps, const larch_tensor* out) {
  larch_status r = run("hc_post_norm", [&] { check_hc_post_norm(buffer_bytes, x, y, y2_or_null, inject, w, out); });
  if (r == LARCH_OK) r = s->ops->hc_post(s, x, y, inject);
  if (r == LARCH_OK && y2_or_null) r = s->ops->hc_post(s, x, y2_or_null, inject);
  return r == LARCH_OK ? s->ops->hc_norm(s, x, w, eps, out) : r;
}

matmul_checked check_mmvq_silu(const sizer& bytes, const larch_tensor* w, const larch_tensor* x, uint32_t silu_cols,
                               const larch_tensor* out) {
  const matmul_checked m = check_mmvq(bytes, w, x, nullptr, out);
  need(m.c.dtype == LARCH_F16, "out must be f16");
  need(silu_cols > 0 && silu_cols <= m.c.cols, "silu_cols must be in 1 .. out's width");
  return m;
}

larch_status mmvq_silu(larch_stream* s, const larch_tensor* w, const larch_tensor* x, uint32_t silu_cols,
                       const larch_tensor* out) {
  larch_status r = run("mmvq_silu", [&] { check_mmvq_silu(buffer_bytes, w, x, silu_cols, out); });
  if (r == LARCH_OK) r = s->ops->mmvq(s, w, x, nullptr, out);
  if (r != LARCH_OK) return r;
  larch_tensor lo = *out;  // its first silu_cols columns: mmvq's 2-d out, with the same strides
  lo.shape[1] = silu_cols;
  return s->ops->silu(s, &lo, &lo);
}

ple_gate_checked check_ple_gate(const sizer& bytes, const larch_tensor* x, const larch_tensor* key,
                                const larch_tensor* value, const larch_tensor* wk, const larch_tensor* wq,
                                const larch_tensor* wc, const larch_tensor* out) {
  const ple_gate_checked a{check_tensor(bytes, x, "x"),   check_tensor(bytes, key, "key"),
                           check_tensor(bytes, value, "value"), check_tensor(bytes, wk, "wk"),
                           check_tensor(bytes, wq, "wq"), check_tensor(bytes, wc, "wc"),
                           check_tensor(bytes, out, "conv_in")};
  need(is(a.x, LARCH_F32, 2), "x must be f32 [rows, hc d]");
  for (const meta* w : {&a.wk, &a.wq, &a.wc}) check_stream_weight(a.x, *w, "wk, wq and wc must be f32 [hc, d]");
  need(same_shape(a.wk, a.wq) && same_shape(a.wk, a.wc), "wk, wq and wc must be f32 [hc, d]");
  need(is(a.key, LARCH_F16, 2) && same_shape(a.key, a.x), "key must be f16 [rows, hc d]");
  need(is(a.value, LARCH_F16, 2) && a.value.rows == a.x.rows && a.value.cols == a.wk.cols, "value must be f16 [rows, d]");
  need(is(a.out, LARCH_F16, 2) && same_shape(a.out, a.x), "conv_in must be f16 [rows, hc d]");
  return a;
}

larch_status ple_gate(larch_stream*, const larch_tensor* x, const larch_tensor* key, const larch_tensor* value,
                       const larch_tensor* wk, const larch_tensor* wq, const larch_tensor* wc, float eps,
                       const larch_tensor* conv_in) {
  return run("ple_gate", [&] {
    const ple_gate_checked a = check_ple_gate(buffer_bytes, x, key, value, wk, wq, wc, conv_in);
    const view xv = a.x, kv = a.key, vv = a.value, wkv = a.wk, wqv = a.wq, wcv = a.wc, o = a.out;
    const int64_t hc = wkv.rows, d = wkv.cols;
    const float inv_sqrt_d = 1.0f / sqrtf(float(d));
    std::vector<float> xr(static_cast<size_t>(xv.cols)), kr(static_cast<size_t>(xv.cols)), val(static_cast<size_t>(d)),
        v(static_cast<size_t>(d));
    for (int64_t r = 0; r < xv.rows; ++r) {
      xv.row_f32(r, xr.data());
      kv.row_f32(r, kr.data());
      vv.row_f32(r, val.data());
      for (int64_t s = 0; s < hc; ++s) {
        const float *xs = xr.data() + s * d, *ks = kr.data() + s * d;
        const float kscale = rms_scale(ks, d, eps), qscale = rms_scale(xs, d, eps);
        double dot = 0;
        for (int64_t i = 0; i < d; ++i) dot += double(ks[i] * kscale * wkv.get(s, i)) * (xs[i] * qscale * wqv.get(s, i));
        const float t = float(dot) * inv_sqrt_d;
        const float sgn = float((t > 0) - (t < 0)), g = sigmoid(sgn * sqrtf(std::max(std::fabs(t), 1e-6f)));
        for (int64_t i = 0; i < d; ++i) v[size_t(i)] = val[size_t(i)] * g;
        const float vscale = rms_scale(v.data(), d, eps);
        for (int64_t i = 0; i < d; ++i) {
          o.set(r, s * d + i, v[size_t(i)] * vscale * wcv.get(s, i));
          xv.set(r, s * d + i, xs[i] + v[size_t(i)]);
        }
      }
    }
  });
}

// Head `head` of the index pool's layer in buffer b: f16 [slots, head_dim], each row a slot's.
static meta index_head(const sizer& bytes, const larch_kv_pool* index, const larch_buffer* b, uint32_t head,
                       const char* what) {
  meta m = pool_layer(bytes, index, b, what);
  need(index->dtype == LARCH_F16, "the index pool must be f16");
  need(head < index->n_kv_heads, "head must be < the index pool's n_kv_heads");
  m.offset += uint64_t(head) * index->head_dim * 2;
  m.cols = m.shape[1] = index->head_dim;
  return m;
}

// The checks qsa_write and qsa_pool share: the head's k and v, the block and the slots.
static qsa_checked check_qsa(const sizer& bytes, const larch_kv_pool* index, uint32_t head, uint32_t block,
                             const larch_tensor* slots) {
  need(index != nullptr, "index pool is null");
  qsa_checked a;
  a.k = index_head(bytes, index, index->k, head, "index k");
  a.v = index_head(bytes, index, index->v, head, "index v");
  need(block > 0 && index->block_tokens % block == 0, "block must be > 0 and divide the pool's block_tokens");
  a.slots = check_tensor(bytes, slots, "slots");
  need(is(a.slots, LARCH_I32, 1), "slots must be i32 [rows]");
  return a;
}

// An f16 [rows, 1, head_dim] tensor, or a null buf when t is.
static meta index_rows(const sizer& bytes, const larch_tensor* t, const meta& slots, int64_t hd, const char* what) {
  if (!t) return meta{};
  const meta m = check_tensor(bytes, t, what);
  need(is(m, LARCH_F16, 3) && m.rows == slots.rows && m.shape[1] == 1 && m.shape[2] == hd,
       "raw, pooled and out must be f16 [rows, 1, head_dim]");
  return m;
}

qsa_checked check_qsa_write(const sizer& bytes, const larch_kv_pool* index, uint32_t head, uint32_t block,
                            const larch_tensor* raw, const larch_tensor* pooled, const larch_tensor* slots) {
  qsa_checked a = check_qsa(bytes, index, head, block, slots);
  a.raw = index_rows(bytes, raw, a.slots, index->head_dim, "raw");
  a.pooled = index_rows(bytes, pooled, a.slots, index->head_dim, "pooled");
  return a;
}

qsa_checked check_qsa_pool(const sizer& bytes, const larch_kv_pool* index, uint32_t head, uint32_t block,
                           const larch_tensor* slots, const larch_tensor* w, const larch_tensor* out) {
  qsa_checked a = check_qsa(bytes, index, head, block, slots);
  a.w = check_tensor(bytes, w, "w");
  need(is(a.w, LARCH_F32, 1) && a.w.rows == index->head_dim, "w must be f32 [head_dim]");
  need(out != nullptr, "out is null");
  a.out = index_rows(bytes, out, a.slots, index->head_dim, "out");
  return a;
}

larch_status qsa_write(larch_stream*, const larch_kv_pool* index, uint32_t head, uint32_t block,
                        const larch_tensor* raw, const larch_tensor* pooled, const larch_tensor* slots) {
  return run("qsa_write", [&] {
    const qsa_checked a = check_qsa_write(buffer_bytes, index, head, block, raw, pooled, slots);
    const view k = a.k, v = a.v, sl = a.slots, rv = a.raw, pv = a.pooled;
    std::vector<float> row(static_cast<size_t>(k.cols));
    for (int64_t r = 0; r < sl.rows; ++r) {
      const int32_t slot = sl.i32(r);
      if (slot < 0) continue;
      need(slot < k.rows, "slot out of range");
      const auto put = [&](const view& from, const view& to) {
        from.row_f32(r, row.data());
        for (int64_t c = 0; c < k.cols; ++c) to.set(slot, c, row[size_t(c)]);
      };
      if (rv.buf) put(rv, k);
      if (pv.buf && slot % int64_t(block) == int64_t(block) - 1) put(pv, v);
    }
  });
}

larch_status qsa_pool(larch_stream*, const larch_kv_pool* index, uint32_t head, uint32_t block,
                       const larch_tensor* slots, const larch_tensor* w, float eps, const larch_tensor* out) {
  return run("qsa_pool", [&] {
    const qsa_checked a = check_qsa_pool(buffer_bytes, index, head, block, slots, w, out);
    const view k = a.k, sl = a.slots, wv = a.w, o = a.out;
    const int64_t hd = k.cols, n = int64_t(block);
    std::vector<float> sum(static_cast<size_t>(hd)), row(static_cast<size_t>(hd));
    for (int64_t i = 0; i < sl.rows; ++i) {
      const int32_t last = sl.i32(i);
      if (last < 0 || last % n != n - 1) {
        for (int64_t c = 0; c < hd; ++c) o.set(i, c, 0.0f);
        continue;
      }
      need(last < k.rows, "slot out of range");
      std::fill(sum.begin(), sum.end(), 0.0f);
      for (int64_t j = 0; j < n; ++j) {
        k.row_f32(last - n + 1 + j, row.data());
        for (int64_t c = 0; c < hd; ++c) sum[size_t(c)] += row[size_t(c)];
      }
      for (float& x : sum) x *= 1.0f / float(n);
      const float scale = rms_scale(sum.data(), hd, eps);
      for (int64_t c = 0; c < hd; ++c) o.set(i, c, sum[size_t(c)] * scale * wv.get(c, 0));
    }
  });
}

// The blocks larch_qsa_attn picks for the index query row `row` among nb > top complete blocks, block b's pooled key
// read by key(b, out): ascending, into order. llama.cpp's lightning indexer with every head weight 1/sqrt(head_dim):
// each head's term is weighted before it is added, so near ties round as there. qsa_attn and qsa_select both pick
// here, so their picks are the same blocks.
template <class Key>
static void pick_blocks(const view& iqv, int64_t row, int64_t nb, uint32_t top, const Key& key,
                        std::vector<int64_t>& order) {
  const int64_t ih = iqv.shape[1], hd = iqv.shape[2];
  std::vector<float> qrow(static_cast<size_t>(iqv.cols)), krow(static_cast<size_t>(hd));
  std::vector<double> score(static_cast<size_t>(nb), 0.0);
  const float w = 1.0f / std::sqrt(float(hd));
  iqv.row_f32(row, qrow.data());
  for (int64_t b = 0; b < nb; ++b) {
    key(b, krow.data());
    float s = 0;
    for (int64_t h = 0; h < ih; ++h) {
      double dot = 0;
      for (int64_t i = 0; i < hd; ++i) dot += double(qrow[size_t(h * hd + i)]) * krow[size_t(i)];
      s += std::max(0.0f, float(dot)) * w;
    }
    score[size_t(b)] = s;
  }
  order.resize(size_t(nb));
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int64_t x, int64_t y) {
    return score[size_t(x)] != score[size_t(y)] ? score[size_t(x)] > score[size_t(y)] : x < y;
  });
  order.resize(top);
  std::sort(order.begin(), order.end());
}

qsa_attn_checked check_qsa_attn(const sizer& bytes, const larch_tensor* q, const larch_tensor* iq,
                                const larch_kv_pool* pool, const larch_kv_pool* index, uint32_t head,
                                const larch_tensor* block_table, const larch_tensor* q_start_pos,
                                const larch_tensor* lens, uint32_t block, uint32_t top_blocks,
                                const larch_tensor* out) {
  qsa_attn_checked a;
  a.attn = check_attn_layer(bytes, q, pool, block_table, out);
  need(index != nullptr, "index pool is null");
  index_head(bytes, index, index->k, head, "index k");  // never an absent pool buffer, as every op's pool
  a.pooled = index_head(bytes, index, index->v, head, "index v");
  need(index->n_blocks == pool->n_blocks && index->block_tokens == pool->block_tokens,
       "the index pool must share the pool's blocks");
  a.iq = check_tensor(bytes, iq, "iq");
  need(is(a.iq, LARCH_F16, 3) && a.iq.rows == a.attn.q.rows && a.iq.shape[2] == index->head_dim,
       "iq must be f16 [rows, index heads, index head_dim]");
  need(block > 0 && top_blocks > 0, "block and top_blocks must be > 0");
  a.attn.lens = check_tensor(bytes, lens, "lens");
  need(is(a.attn.lens, LARCH_I32, 1), "lens must be i32");
  if (q_start_pos) {
    a.attn.start = check_tensor(bytes, q_start_pos, "q_start_pos");
    need(is(a.attn.start, LARCH_I32, 1) && a.attn.start.rows == a.attn.table.rows &&
             a.attn.lens.rows == a.attn.table.rows,
         "q_start_pos and q_lens must be i32 [seqs]");
    need(a.attn.table.rows || !a.attn.q.rows, "q rows must equal the sum of q_lens");
  } else {
    need(a.attn.table.rows == a.attn.q.rows && a.attn.lens.rows == a.attn.q.rows,
         "one block table row and seq_len per q row");
  }
  return a;
}

larch_status qsa_attn(larch_stream*, const larch_tensor* q, const larch_tensor* iq, const larch_kv_pool* pool,
                       const larch_kv_pool* index, uint32_t head, const larch_tensor* block_table,
                       const larch_tensor* q_start_pos, const larch_tensor* lens, uint32_t block, uint32_t top_blocks,
                       float scale, const larch_tensor* out) {
  return run("qsa_attn", [&] {
    const qsa_attn_checked c = check_qsa_attn(buffer_bytes, q, iq, pool, index, head, block_table, q_start_pos,
                                              lens, block, top_blocks, out);
    const view iqv = c.iq, pooled = c.pooled, start = c.attn.start, ln = c.attn.lens;
    const int64_t bt = pool->block_tokens, nbk = pool->n_blocks;
    std::vector<int64_t> order, slots;
    // Row `row` of sequence `seq` at position p.
    const auto one = [&](int64_t row, int64_t seq, int64_t p) {
      slots.clear();
      const int64_t nb = (p + 1) / block;
      if (nb <= int64_t(top_blocks)) {
        for (int64_t t = 0; t <= p; ++t) slots.push_back(pool_slot(c.attn.table, bt, nbk, seq, t));
      } else {
        pick_blocks(iqv, row, nb, top_blocks, [&](int64_t b, float* key) {
          pooled.row_f32(pool_slot(c.attn.table, bt, nbk, seq, b * block + block - 1), key);
        }, order);
        for (const int64_t b : order)
          for (int64_t t = b * block; t < (b + 1) * block; ++t)
            slots.push_back(pool_slot(c.attn.table, bt, nbk, seq, t));
        for (int64_t t = nb * block; t <= p; ++t) slots.push_back(pool_slot(c.attn.table, bt, nbk, seq, t));
      }
      attend_slots(c.attn, pool, scale, row, slots);
    };
    if (!start.buf) {
      for (int64_t r = 0; r < c.attn.q.rows; ++r) {
        need(ln.i32(r) >= 0, "negative seq_len");
        if (ln.i32(r) == 0) {
          slots.clear();
          attend_slots(c.attn, pool, scale, r, slots);  // padding: zeros
        } else {
          one(r, r, ln.i32(r) - 1);
        }
      }
      return;
    }
    int64_t total = 0;
    for (int64_t s = 0; s < start.rows; ++s) {
      need(start.i32(s) >= 0 && ln.i32(s) >= 0, "negative q_start_pos or q_len");
      total += ln.i32(s);
    }
    need(total == c.attn.q.rows, "q rows must equal the sum of q_lens");
    for (int64_t s = 0, row = 0; s < start.rows; ++s)
      for (int64_t j = 0; j < ln.i32(s); ++j, ++row) one(row, s, start.i32(s) + j);
  });
}

// The rows of a select or located call: each row's sequence and position, or -1 for a decode padding row (len 0).
// The same checks of start and lens as qsa_attn's.
struct row_at {
  int64_t seq, p;
};
static std::vector<row_at> rows_at(const view& start, const view& lens, int64_t rows) {
  std::vector<row_at> at;
  at.reserve(size_t(rows));
  if (!start.buf) {
    for (int64_t r = 0; r < rows; ++r) {
      need(lens.i32(r) >= 0, "negative seq_len");
      at.push_back({r, int64_t(lens.i32(r)) - 1});
    }
    return at;
  }
  int64_t total = 0;
  for (int64_t s = 0; s < start.rows; ++s) {
    need(start.i32(s) >= 0 && lens.i32(s) >= 0, "negative q_start_pos or q_len");
    total += lens.i32(s);
  }
  need(total == rows, "q rows must equal the sum of q_lens");
  for (int64_t s = 0; s < start.rows; ++s)
    for (int64_t j = 0; j < lens.i32(s); ++j) at.push_back({s, int64_t(start.i32(s)) + j});
  return at;
}

qsa_select_checked check_qsa_select(const sizer& bytes, const larch_tensor* iq, const larch_kv_pool* plane,
                                    uint32_t head, const larch_tensor* plane_table, const larch_tensor* q_start_pos,
                                    const larch_tensor* lens, uint32_t block, uint32_t top_blocks,
                                    const larch_tensor* picks) {
  need(plane != nullptr, "plane is null");
  qsa_select_checked a;
  a.keys = index_head(bytes, plane, plane->k, head, "plane k");
  index_head(bytes, plane, plane->v, head, "plane v");  // never an absent pool buffer, as every op's pool
  a.iq = check_tensor(bytes, iq, "iq");
  need(is(a.iq, LARCH_F16, 3) && a.iq.shape[2] == plane->head_dim,
       "iq must be f16 [rows, index heads, the plane's head_dim]");
  a.table = check_tensor(bytes, plane_table, "plane_table");
  need(is(a.table, LARCH_I32, 2), "plane_table must be i32 [seqs, max plane blocks]");
  need(block > 0 && top_blocks > 0, "block and top_blocks must be > 0");
  a.lens = check_tensor(bytes, lens, "lens");
  need(is(a.lens, LARCH_I32, 1), "lens must be i32");
  a.picks = check_tensor(bytes, picks, "picks");
  need(is(a.picks, LARCH_I32, 2) && a.picks.rows == a.iq.rows && a.picks.shape[1] == int64_t(top_blocks),
       "picks must be i32 [rows, top_blocks]");
  if (q_start_pos) {
    a.start = check_tensor(bytes, q_start_pos, "q_start_pos");
    need(is(a.start, LARCH_I32, 1) && a.start.rows == a.table.rows && a.lens.rows == a.table.rows,
         "q_start_pos and q_lens must be i32 [seqs]");
    need(a.table.rows || !a.iq.rows, "q rows must equal the sum of q_lens");
  } else {
    need(a.table.rows == a.iq.rows && a.lens.rows == a.iq.rows, "one plane table row and seq_len per row");
  }
  return a;
}

larch_status qsa_select(larch_stream*, const larch_tensor* iq, const larch_kv_pool* plane, uint32_t head,
                         const larch_tensor* plane_table, const larch_tensor* q_start_pos, const larch_tensor* lens,
                         uint32_t block, uint32_t top_blocks, const larch_tensor* picks) {
  return run("qsa_select", [&] {
    const qsa_select_checked c =
        check_qsa_select(buffer_bytes, iq, plane, head, plane_table, q_start_pos, lens, block, top_blocks, picks);
    const view iqv = c.iq, keys = c.keys, out = c.picks;
    const int64_t pbt = plane->block_tokens, pnb = plane->n_blocks, top = int64_t(top_blocks);
    const std::vector<row_at> at = rows_at(c.start, c.lens, iqv.rows);
    // Every key slot first, so a malformed plane table leaves picks as they were.
    for (const row_at& a : at)
      for (int64_t b = 0; b < (a.p + 1) / int64_t(block); ++b) pool_slot(c.table, pbt, pnb, a.seq, b);
    std::vector<int64_t> order;
    for (int64_t r = 0; r < iqv.rows; ++r) {
      const int64_t nb = (at[size_t(r)].p + 1) / int64_t(block), seq = at[size_t(r)].seq;
      order.clear();
      if (nb <= top) {
        for (int64_t b = 0; b < nb; ++b) order.push_back(b);
      } else {
        pick_blocks(iqv, r, nb, top_blocks, [&](int64_t b, float* key) {
          keys.row_f32(pool_slot(c.table, pbt, pnb, seq, b), key);
        }, order);
      }
      for (int64_t i = 0; i < top; ++i)
        out.set_i32(r, i, i < int64_t(order.size()) ? int32_t(order[size_t(i)]) : -1);
    }
  });
}

qsa_located_checked check_qsa_attn_located(const sizer& bytes, const larch_tensor* q, const larch_kv_pool* pool,
                                           const larch_tensor* located, const larch_tensor* block_table,
                                           const larch_tensor* q_start_pos, const larch_tensor* lens, uint32_t block,
                                           uint32_t top_blocks, const larch_tensor* out) {
  qsa_located_checked a;
  a.attn = check_attn_layer(bytes, q, pool, block_table, out);
  need(pool->dtype == LARCH_F16, "the pool must be f16");
  need(block > 0 && top_blocks > 0 && pool->block_tokens % block == 0,
       "block and top_blocks must be > 0 and block divide the pool's block_tokens");
  a.located = check_tensor(bytes, located, "located");
  need(is(a.located, LARCH_I32, 2) && a.located.rows == a.attn.q.rows &&
           a.located.shape[1] == int64_t(top_blocks),
       "located must be i32 [rows, top_blocks]");
  a.attn.lens = check_tensor(bytes, lens, "lens");
  need(is(a.attn.lens, LARCH_I32, 1), "lens must be i32");
  if (q_start_pos) {
    a.attn.start = check_tensor(bytes, q_start_pos, "q_start_pos");
    need(is(a.attn.start, LARCH_I32, 1) && a.attn.start.rows == a.attn.table.rows &&
             a.attn.lens.rows == a.attn.table.rows,
         "q_start_pos and q_lens must be i32 [seqs]");
    need(a.attn.table.rows || !a.attn.q.rows, "q rows must equal the sum of q_lens");
  } else {
    need(a.attn.table.rows == a.attn.q.rows && a.attn.lens.rows == a.attn.q.rows,
         "one block table row and seq_len per q row");
  }
  return a;
}

larch_status qsa_attn_located(larch_stream*, const larch_tensor* q, const larch_kv_pool* pool,
                               const larch_tensor* located, const larch_tensor* block_table,
                               const larch_tensor* q_start_pos, const larch_tensor* lens, uint32_t block,
                               uint32_t top_blocks, float scale, const larch_tensor* out) {
  return run("qsa_attn_located", [&] {
    const qsa_located_checked c = check_qsa_attn_located(buffer_bytes, q, pool, located, block_table, q_start_pos,
                                                         lens, block, top_blocks, out);
    const view loc = c.located;
    const int64_t bt = pool->block_tokens, nbk = pool->n_blocks, n = int64_t(block), top = int64_t(top_blocks);
    const int64_t rows = c.attn.q.rows;
    const std::vector<row_at> at = rows_at(c.attn.start, c.attn.lens, rows);
    // Every row's entries and tail slots first, so a malformed one leaves out as it was.
    for (int64_t r = 0; r < rows; ++r) {
      const int64_t p = at[size_t(r)].p, nb = (p + 1) / n, want = p < 0 ? 0 : std::min(nb, top);
      for (int64_t i = 0; i < top; ++i) {
        const int64_t s = loc.i32(r, i);
        if (i >= want) {
          need(s == -1, "located: an entry past the row's blocks must be -1");
          continue;
        }
        need(s >= 0 && s % n == 0 && s + n <= nbk * bt, "located: a slot out of range or not at a block's start");
      }
      for (int64_t t = nb * n; t <= p; ++t) pool_slot(c.attn.table, bt, nbk, at[size_t(r)].seq, t);
    }
    std::vector<int64_t> slots;
    for (int64_t r = 0; r < rows; ++r) {
      const int64_t p = at[size_t(r)].p, nb = (p + 1) / n, want = p < 0 ? 0 : std::min(nb, top);
      slots.clear();
      for (int64_t i = 0; i < want; ++i)
        for (int64_t j = 0; j < n; ++j) slots.push_back(int64_t(loc.i32(r, i)) + j);
      for (int64_t t = nb * n; t <= p; ++t) slots.push_back(pool_slot(c.attn.table, bt, nbk, at[size_t(r)].seq, t));
      attend_slots(c.attn, pool, scale, r, slots);  // no slots (a padding row): zeros
    }
  });
}

}  // namespace cpu
