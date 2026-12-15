// Inkling 2's entries (ABI 6) on GPU 0 against the CPU reference (ordinal -1) at Inkling 2 Mini's shapes: d 2,304,
// 24 q and 8 kv heads of 128, 128 experts of 1,152, a 1,024 window and extent, the 201,024-wide logits. Both sides get
// the same bytes; each output must be within its tolerance of the reference's, and the conv state bit for bit (it
// holds f16 inputs). tests/inkling.cpp checks the entries against larch.h's definitions at small shapes; this file
// checks the GPU kernels at the sizes, head counts and lengths the model runs. 77 without a GPU or where GPU 0 lacks
// an entry.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "testdata.h"

static int failures = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                            \
    }                                                                        \
  } while (0)
#define OK(call) CHECK((call) == LARCH_OK)

struct side {
  larch_device* dev = nullptr;
  larch_stream* st = nullptr;
  std::vector<larch_buffer*> owned;
};
static side sides[2];  // the CPU reference, then GPU 0
static rng g(29);
static bool lacking = false;

// One tensor on both sides, the same bytes (src) or zeros.
struct pair {
  larch_tensor t[2];
};
static pair tensor(larch_dtype dt, std::vector<int64_t> shape, const void* src, size_t n) {
  pair p;
  for (int i = 0; i < 2; ++i) {
    larch_buffer* b = nullptr;
    OK(larch_buffer_alloc(sides[i].dev, n, &b));
    const bytes zero(src ? 0 : n);
    OK(larch_upload(sides[i].st, b, 0, src ? src : zero.data(), n));
    sides[i].owned.push_back(b);
    larch_tensor& x = p.t[i];
    x = {b, 0, dt, uint32_t(shape.size()), {}, {}};
    for (int64_t d = int64_t(shape.size()) - 1, stride = 1; d >= 0; stride *= shape[size_t(d)], --d) {
      x.shape[d] = shape[size_t(d)];
      x.stride[d] = stride;
    }
  }
  return p;
}
static size_t elems(const larch_tensor& t) {
  size_t n = 1;
  for (uint32_t i = 0; i < t.ndim; ++i) n *= size_t(t.shape[i]);
  return n;
}
static size_t width(larch_dtype t) { return t == LARCH_F16 ? 2 : 4; }
static pair f32(std::vector<int64_t> shape, const std::vector<float>& v) {
  return tensor(LARCH_F32, shape, v.data(), v.size() * 4);
}
static pair f16(std::vector<int64_t> shape, const bytes& v) { return tensor(LARCH_F16, shape, v.data(), v.size()); }
static pair i32(std::vector<int64_t> shape, const std::vector<int32_t>& v) {
  return tensor(LARCH_I32, shape, v.data(), v.size() * 4);
}
static pair out(larch_dtype t, std::vector<int64_t> shape) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  return tensor(t, shape, nullptr, n * width(t));
}
static bytes fetch(int i, const larch_buffer* b, size_t n) {
  bytes v(n);
  OK(larch_download(sides[i].st, b, 0, v.data(), n));
  OK(larch_stream_sync(sides[i].st));
  return v;
}
static uint16_t to_half(float f) {  // round to nearest even, finite inputs in range (tests/qwen4.cpp's)
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t ax = x & 0x7fffffff, sign = (x >> 16) & 0x8000;
  if (ax < 0x38800000) {
    float a;
    std::memcpy(&a, &ax, 4);
    return uint16_t(sign | uint32_t(std::nearbyint(a * 0x1p24f)));
  }
  return uint16_t(sign | ((ax + 0xfff + ((ax >> 13) & 1) - 0x38000000) >> 13));
}
static float half_at(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  const int e = h >> 10 & 31, m = h & 1023;
  const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24);
  return h & 0x8000 ? -v : v;
}
static std::vector<float> values(int i, const larch_tensor& t) {
  const size_t n = elems(t), w = width(t.dtype);
  const bytes b = fetch(i, t.buf, n * w);
  std::vector<float> v(n);
  for (size_t k = 0; k < n; ++k)
    if (w == 2)
      v[k] = half_at(&b[2 * k]);
    else
      std::memcpy(&v[k], &b[4 * k], 4);
  return v;
}
static std::vector<float> uniform(size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = u(g);
  return v;
}
// GPU 0's call status: UNSUPPORTED marks the entry missing (NOT RUN), anything else must be OK.
static bool ran(larch_status s) {
  if (s == LARCH_ERR_UNSUPPORTED) {
    std::fprintf(stderr, "inkling_shapes: GPU 0: %s\n", larch_last_error(sides[1].dev));
    lacking = true;
    return false;
  }
  OK(s);
  return s == LARCH_OK;
}
// Runs `call` on both sides (side i's tensors), the reference first; false when GPU 0 lacks it.
template <class F>
static bool both(F&& call) {
  OK(call(0));
  return ran(call(1));
}
// GPU 0's output within tol of the reference's, relative to 1 + |reference|; prints the worst.
static void near_ref(const char* what, const pair& o, double tol) {
  const std::vector<float> want = values(0, o.t[0]), got = values(1, o.t[1]);
  double worst = 0;
  size_t at = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double err = std::fabs(double(got[i]) - want[i]) / (1 + std::fabs(double(want[i])));
    if (!(err <= worst)) {  // NaN counts as the worst
      worst = err;
      at = i;
    }
  }
  std::printf("%-28s worst %.3g at %zu (tolerance %.3g)\n", what, worst, at, tol);
  CHECK(worst <= tol);
}
// ops.cpp's rule: |GPU - reference| <= rtol |reference| + atol max|reference| per element; prints the worst share
// of that bound. For the tiles that round weights to f16 (larch.h), whose error scales with the output's size.
static void near_max(const char* what, const pair& o, double rtol, double atol) {
  const std::vector<float> want = values(0, o.t[0]), got = values(1, o.t[1]);
  double top = 0, worst = 0;
  size_t at = 0;
  for (const float w : want) top = std::max(top, std::fabs(double(w)));
  for (size_t i = 0; i < want.size(); ++i) {
    const double share = std::fabs(double(got[i]) - want[i]) / (rtol * std::fabs(double(want[i])) + atol * top);
    if (!(share <= worst)) {  // NaN counts as the worst
      worst = share;
      at = i;
    }
  }
  std::printf("%-28s worst %.3g of the bound at %zu (rtol %.3g, atol %.3g x max %.3g)\n", what, worst, at, rtol, atol,
              top);
  CHECK(std::isfinite(top) && worst <= 1);
}
static void same_bytes(const char* what, const larch_buffer* const b[2], size_t n) {
  const bool eq = fetch(0, b[0], n) == fetch(1, b[1], n);
  std::printf("%-28s %s\n", what, eq ? "bit for bit" : "DIFFERS");
  CHECK(eq);
}

// The K and V convolutions of one layer: C 1,024 of a 2,048-channel state (V at offset 1,024), kernel 4, 8 dynamic
// heads, a 37-row prefill in slot 1 snapshotting after row 20 into slot 5, a decode row in slot 3.
static void short_conv(bool dyn, larch_dtype out_t) {
  constexpr int64_t C = 1024, ALL = 2048, OFF = 1024, K = 4, SLOTS = 6, HEADS = 8, ROWS = 38;
  const bytes state = halves(size_t(SLOTS * (K - 1) * ALL), g), x = halves(ROWS * C, g);
  std::vector<int32_t> snaps(ROWS, -1);
  snaps[20] = 5;
  const pair xt = f16({ROWS, C}, x), wt = f32({C, K}, uniform(C * K, -1, 1)),
             dt = f32({ROWS, HEADS, K}, uniform(ROWS * HEADS * K, -1, 1)), rt = f32({ROWS, C}, uniform(ROWS * C, -4, 4)),
             sl = i32({2}, {1, 3}), ln = i32({2}, {37, 1}), sn = i32({ROWS}, snaps), ot = out(out_t, {ROWS, C});
  larch_conv_state cs[2];
  for (int i = 0; i < 2; ++i) {
    larch_buffer* b = nullptr;
    OK(larch_buffer_alloc(sides[i].dev, state.size(), &b));
    OK(larch_upload(sides[i].st, b, 0, state.data(), state.size()));
    sides[i].owned.push_back(b);
    cs[i] = {b, uint32_t(SLOTS), 1, 0, uint32_t(K), uint32_t(ALL)};
  }
  if (!both([&](int i) {
        return larch_short_conv(sides[i].st, &xt.t[i], &wt.t[i], dyn ? &dt.t[i] : nullptr, &rt.t[i], &cs[i],
                                uint32_t(OFF), &sl.t[i], &ln.t[i], &sn.t[i], &ot.t[i]);
      }))
    return;
  near_ref(dyn ? "short_conv dyn" : "short_conv", ot, out_t == LARCH_F16 ? 2e-3 : 2e-5);
  const larch_buffer* const bufs[2] = {cs[0].conv, cs[1].conv};
  same_bytes("short_conv state", bufs, state.size());
}

// A conv state of `slots` slots over all `channels` on each side, from the same bytes.
static void conv_states(const bytes& b, uint32_t slots, uint32_t channels, larch_conv_state cs[2]) {
  for (int i = 0; i < 2; ++i) {
    larch_buffer* buf = nullptr;
    OK(larch_buffer_alloc(sides[i].dev, b.size(), &buf));
    OK(larch_upload(sides[i].st, buf, 0, b.data(), b.size()));
    sides[i].owned.push_back(buf);
    cs[i] = {buf, slots, 1, 0, 4, channels};
  }
}

// The FFN's convolution (C 2,304, f32 out into the residual) past the walk's rows: a 16-row draft with a snapshot
// after every row, against the reference and, on GPU 0, against the same rows decoded a call each (the walk), which
// must give the same bits; then sequences of 1, 2 and 509 rows, whose first rows read the old state.
static void short_conv_rows() {
  constexpr int64_t C = 2304, K = 4, SLOTS = 20, DRAFT = 16;
  const bytes state = halves(size_t(SLOTS * (K - 1) * C), g);
  const pair wt = f32({C, K}, uniform(C * K, -1, 1));
  {
    std::vector<int32_t> snaps(DRAFT);
    std::iota(snaps.begin(), snaps.end(), 4);
    const pair xt = f16({DRAFT, C}, halves(DRAFT * C, g)), rt = f32({DRAFT, C}, uniform(DRAFT * C, -4, 4)),
               sl = i32({1}, {1}), ln = i32({1}, {int32_t(DRAFT)}), sn = i32({DRAFT}, snaps), ot = out(LARCH_F32, {DRAFT, C});
    larch_conv_state cs[2], walk[2];
    conv_states(state, SLOTS, C, cs);
    conv_states(state, SLOTS, C, walk);
    if (!both([&](int i) {
          return larch_short_conv(sides[i].st, &xt.t[i], &wt.t[i], nullptr, &rt.t[i], &cs[i], 0, &sl.t[i], &ln.t[i],
                                  &sn.t[i], &ot.t[i]);
        }))
      return;
    near_ref("short_conv draft", ot, 2e-5);
    const larch_buffer* const bufs[2] = {cs[0].conv, cs[1].conv};
    same_bytes("short_conv draft state", bufs, state.size());
    // GPU 0's walk, a row a call: each row's x, residual and out as a one-row view of the draft's tensors.
    const pair wo = out(LARCH_F32, {DRAFT, C}), one = i32({1}, {1});
    for (int64_t r = 0; r < DRAFT; ++r) {
      larch_tensor x1 = xt.t[1], r1 = rt.t[1], o1 = wo.t[1], s1 = sn.t[1];
      x1.shape[0] = r1.shape[0] = o1.shape[0] = s1.shape[0] = 1;
      x1.offset += uint64_t(r * C * 2), r1.offset += uint64_t(r * C * 4), o1.offset += uint64_t(r * C * 4);
      s1.offset += uint64_t(r * 4);
      OK(larch_short_conv(sides[1].st, &x1, &wt.t[1], nullptr, &r1, &walk[1], 0, &sl.t[1], &one.t[1], &s1, &o1));
    }
    const bool eq = fetch(1, wo.t[1].buf, DRAFT * C * 4) == fetch(1, ot.t[1].buf, DRAFT * C * 4) &&
                    fetch(1, walk[1].conv, state.size()) == fetch(1, cs[1].conv, state.size());
    std::printf("%-28s %s\n", "short_conv draft = walk", eq ? "bit for bit" : "DIFFERS");
    CHECK(eq);
  }
  constexpr int64_t ROWS = 512;
  const pair xt = f16({ROWS, C}, halves(ROWS * C, g)), dt = f32({ROWS, 8, K}, uniform(ROWS * 8 * K, -1, 1)),
             sl = i32({3}, {2, 7, 11}), ln = i32({3}, {1, 2, 509}), ot = out(LARCH_F16, {ROWS, C});
  larch_conv_state cs[2];
  conv_states(state, SLOTS, C, cs);
  if (both([&](int i) {
        return larch_short_conv(sides[i].st, &xt.t[i], &wt.t[i], &dt.t[i], nullptr, &cs[i], 0, &sl.t[i], &ln.t[i],
                                nullptr, &ot.t[i]);
      })) {
    near_ref("short_conv 1, 2, 509 rows", ot, 2e-3);
    const larch_buffer* const bufs[2] = {cs[0].conv, cs[1].conv};
    same_bytes("short_conv 509 state", bufs, state.size());
  }
}

// Q (24 heads, scaled, log-scaled positions to 40,000) and K (8 heads) clips, threshold 1.
static void clip_norm() {
  constexpr int64_t ROWS = 9;
  const std::vector<int32_t> pos = {0, 1, 511, 1023, 1024, 4095, 8191, 20000, 40000};
  const pair q = f16({ROWS, 24, 128}, halves(ROWS * 24 * 128, g, 2)), sc = f32({24, 128}, uniform(24 * 128, 0.25f, 4)),
             pt = i32({ROWS}, pos), qo = out(LARCH_F16, {ROWS, 24, 128});
  if (both([&](int i) { return larch_clip_norm(sides[i].st, &q.t[i], &sc.t[i], 1.0f, &pt.t[i], 1024, 0.5f, &qo.t[i]); }))
    near_ref("clip_norm q", qo, 2e-3);
  const pair k = f32({ROWS, 8, 128}, uniform(ROWS * 8 * 128, -0.2f, 0.2f)), ko = out(LARCH_F32, {ROWS, 8, 128});
  if (both([&](int i) { return larch_clip_norm(sides[i].st, &k.t[i], nullptr, 1.0f, nullptr, 0, 0, &ko.t[i]); }))
    near_ref("clip_norm k", ko, 2e-5);
}

// Depth mixes of d 2,304: a full layer's 7 states and 3 queries, and the most states (16, a looped pass's bank)
// with 4 queries (the messages') at a decode row and a prefill chunk.
static void depth_mix(int64_t N, int64_t ROWS, int64_t Q) {
  constexpr int64_t D = 2304;
  std::vector<float> s = uniform(N * ROWS * D, -1, 1);
  for (int64_t i = 0; i < ROWS * D; ++i) s[size_t(i)] *= 30;  // the embedding's state, far larger than the others
  const pair st = f32({N, ROWS, D}, s), qt = f32({Q, D}, uniform(Q * D, -0.1f, 0.1f)), ot = out(LARCH_F32, {ROWS, Q, D});
  const std::string what = "depth_mix " + std::to_string(N) + "x" + std::to_string(Q) + " x" + std::to_string(ROWS);
  if (both([&](int i) { return larch_depth_mix(sides[i].st, &st.t[i], &qt.t[i], &ot.t[i]); }))
    near_ref(what.c_str(), ot, 1e-5);
}

// The gain and forget projections' outputs in f16 and in f32 (larch.h takes either).
static void loop_gate(larch_dtype gf) {
  constexpr int64_t ROWS = 5, D = 2304;
  const auto proj = [&] {
    return gf == LARCH_F16 ? f16({ROWS, D}, halves(ROWS * D, g, 2)) : f32({ROWS, D}, uniform(ROWS * D, -4, 4));
  };
  const pair x = f32({ROWS, D}, uniform(ROWS * D, -8, 8)), m = f32({ROWS, D}, uniform(ROWS * D, -8, 8)), gn = proj(),
             fg = proj(), ot = out(LARCH_F32, {ROWS, D});
  if (both([&](int i) { return larch_loop_gate(sides[i].st, &x.t[i], &m.t[i], &gn.t[i], &fg.t[i], &ot.t[i]); }))
    near_ref(gf == LARCH_F16 ? "loop_gate f16" : "loop_gate f32", ot, 1e-6);
}

// 5 rows of 8 experts of 1,152, f16 gate-up as the grouped expert matmul writes it, with the experts' scales.
static void situ_mul() {
  constexpr int64_t ROWS = 5, SLOTS = 8, FF = 1152, E = 128;
  std::vector<int32_t> ids(ROWS * SLOTS);
  for (int64_t r = 0; r < ROWS; ++r) {
    std::vector<int32_t> all(E);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), g);
    std::copy(all.begin(), all.begin() + SLOTS, ids.begin() + r * SLOTS);
  }
  const pair gu = f16({ROWS, SLOTS, 2 * FF}, halves(ROWS * SLOTS * 2 * FF, g, 5)), it = i32({ROWS, SLOTS}, ids),
             sc = f32({E}, uniform(E, 0.5f, 2)), ot = out(LARCH_F16, {ROWS, SLOTS, FF});
  if (both([&](int i) { return larch_situ_mul(sides[i].st, &gu.t[i], &it.t[i], &sc.t[i], 4.0f, 32.0f, &ot.t[i]); }))
    near_ref("situ_mul", ot, 2e-3);
}

// 128 experts, top 8, eps 1e-20, scale 8, with the selection bias and the down scales; ids must match exactly.
static void route() {
  constexpr int64_t ROWS = 33, E = 128, K = 8;
  std::normal_distribution<float> n(0, 3);
  std::vector<float> logits(ROWS * E);
  for (float& v : logits) v = n(g);
  const pair lt = f32({ROWS, E}, logits), bt = f32({E}, uniform(E, -0.2f, 0.2f)), dt = f32({E}, uniform(E, 0.5f, 2)),
             ids = out(LARCH_I32, {ROWS, K}), w = out(LARCH_F32, {ROWS, K});
  if (!both([&](int i) {
        return larch_moe_route_sigmoid(sides[i].st, &lt.t[i], &bt.t[i], 1e-20f, 8.0f, &dt.t[i], &ids.t[i], &w.t[i]);
      }))
    return;
  const larch_buffer* const bufs[2] = {ids.t[0].buf, ids.t[1].buf};
  same_bytes("moe_route_sigmoid ids", bufs, ROWS * K * 4);
  near_ref("moe_route_sigmoid weights", w, 1e-6);
}

// q8_0 pages (larch.h larch_kv_pool) as the f16 pages of their values: each int8 times its block's f16 scale,
// rounded to f16.
static bytes decoded(const bytes& q8) {
  bytes f(q8.size() / 34 * 64);
  for (size_t b = 0; b < q8.size() / 34; ++b) {
    const float d = half_at(&q8[b * 34]);
    for (size_t i = 0; i < 32; ++i) {
      const uint16_t h = to_half(float(int8_t(q8[b * 34 + 2 + i])) * d);
      std::memcpy(&f[(b * 32 + i) * 2], &h, 2);
    }
  }
  return f;
}

// attn_rel over a pool of 16-token blocks, 8 kv heads of 128: a decode row at position 1,500, a 20-row prefill
// span at 30 to 49, and a 4-row draft tree at 900 (rows 1 and 2 children of row 0, row 3 of row 2), on a window
// layer (window and extent 1,024) and a full layer (no window, extent 1,024), at automatic and 64 splits; pages
// of kv (f16 or q8_0). Over q8_0 pages GPU 0's output must also be its output over f16 pages holding the decoded
// values, bit for bit.
static void attention(uint32_t window, uint32_t splits, bool tree, larch_dtype kv) {
  constexpr int64_t BT = 16, KVH = 8, H = 24, HD = 128, NREL = 32, EXT = 1024, MAXB = 96, SEQS = 3, NB = SEQS * MAXB;
  const int64_t row_bytes = kv == LARCH_Q8_0 ? KVH * HD / 32 * 34 : KVH * HD * 2;
  const std::vector<int32_t> start = {1500, 30, 900}, lens = {1, 20, 4};
  const int64_t rows = 25;
  std::vector<int32_t> table(SEQS * MAXB);
  std::iota(table.begin(), table.end(), 0);
  std::shuffle(table.begin(), table.end(), g);
  // Every position each sequence's rows can see.
  std::vector<int32_t> slots;
  for (int64_t s = 0; s < SEQS; ++s)
    for (int64_t p = 0; p < start[size_t(s)] + lens[size_t(s)]; ++p)
      slots.push_back(table[size_t(s * MAXB + p / BT)] * int32_t(BT) + int32_t(p % BT));
  const int64_t n = int64_t(slots.size());
  const pair kt = f16({n, KVH, HD}, halves(size_t(n * KVH * HD), g)), vt = f16({n, KVH, HD}, halves(size_t(n * KVH * HD), g)),
             st = i32({n}, slots);
  larch_kv_pool pool[2];
  for (int i = 0; i < 2; ++i) {
    larch_buffer *k = nullptr, *v = nullptr;
    OK(larch_buffer_alloc(sides[i].dev, size_t(NB * BT * row_bytes), &k));
    OK(larch_buffer_alloc(sides[i].dev, size_t(NB * BT * row_bytes), &v));
    sides[i].owned.push_back(k);
    sides[i].owned.push_back(v);
    pool[i] = {k, v, uint32_t(NB), uint32_t(BT), 1, uint32_t(KVH), uint32_t(HD), kv, 0};
    OK(larch_kv_write(sides[i].st, &kt.t[i], &vt.t[i], &st.t[i], &pool[i]));
  }
  std::vector<int32_t> mask(rows, 0);
  // The decode row and the prefill span causal, as bits; then the tree (0 -> {1, 2}, 2 -> 3), each row its
  // ancestors and itself.
  mask[0] = 1;
  for (int64_t r = 1; r < 21; ++r) mask[size_t(r)] = int32_t((1u << r) - 1);
  mask[21] = 0b0001;
  mask[22] = 0b0011;
  mask[23] = 0b0101;
  mask[24] = 0b1101;
  const bytes qb = halves(size_t(rows * H * HD), g);
  const std::vector<float> rqv = uniform(rows * H * NREL, -1, 1), skv = uniform(rows * H, -2, 2);
  const pair q = f16({rows, H, HD}, qb), bt = i32({SEQS, MAXB}, table), sp = i32({SEQS}, start),
             lp = i32({SEQS}, lens), mp = i32({rows}, mask), rq = f32({rows, H, NREL}, rqv),
             rw = f32({EXT, NREL}, uniform(EXT * NREL, -1, 1)), sk = f32({rows, H}, skv),
             ot = out(LARCH_F16, {rows, H, HD});
  if (!both([&](int i) {
        return larch_attn_rel(sides[i].st, &q.t[i], &pool[i], &bt.t[i], &sp.t[i], &lp.t[i], tree ? &mp.t[i] : nullptr,
                              &rq.t[i], &rw.t[i], &sk.t[i], window, splits, 1 / std::sqrt(128.0f), &ot.t[i]);
      }))
    return;
  const std::string what = std::string("attn_rel") + (kv == LARCH_Q8_0 ? " q8_0" : "") +
                           (window ? " window" : " full") + (tree ? " mask" : "") + (splits ? " 64 splits" : "");
  near_ref(what.c_str(), ot, 2e-3);
  if (kv == LARCH_Q8_0) {
    const size_t n_pages = size_t(NB * BT * row_bytes);
    const bytes k16 = decoded(fetch(1, pool[1].k, n_pages)), v16 = decoded(fetch(1, pool[1].v, n_pages));
    larch_buffer *k = nullptr, *v = nullptr;
    OK(larch_buffer_alloc(sides[1].dev, k16.size(), &k));
    OK(larch_buffer_alloc(sides[1].dev, v16.size(), &v));
    sides[1].owned.push_back(k);
    sides[1].owned.push_back(v);
    OK(larch_upload(sides[1].st, k, 0, k16.data(), k16.size()));
    OK(larch_upload(sides[1].st, v, 0, v16.data(), v16.size()));
    const larch_kv_pool p16 = {k, v, uint32_t(NB), uint32_t(BT), 1, uint32_t(KVH), uint32_t(HD), LARCH_F16, 0};
    const pair o16 = out(LARCH_F16, {rows, H, HD});
    OK(larch_attn_rel(sides[1].st, &q.t[1], &p16, &bt.t[1], &sp.t[1], &lp.t[1], tree ? &mp.t[1] : nullptr, &rq.t[1],
                      &rw.t[1], &sk.t[1], window, splits, 1 / std::sqrt(128.0f), &o16.t[1]));
    const size_t n_out = size_t(rows * H * HD * 2);
    const bool eq = fetch(1, ot.t[1].buf, n_out) == fetch(1, o16.t[1].buf, n_out);
    std::printf("%-28s %s\n", (what + " = f16 of decoded").c_str(), eq ? "bit for bit" : "DIFFERS");
    CHECK(eq);
  }
  if (tree) return;
  // larch.h's decode form (q_lens NULL): each sequence's last row as a decode row of seq_len start + len, then a
  // padding row (seq_len 0). Each must be its span row's bytes on GPU 0, and the padding row zeros.
  const int64_t last[SEQS] = {0, 20, 24}, drows = SEQS + 1, row_q = H * HD * 2;
  bytes dq(size_t(drows * row_q), 0);
  std::vector<float> drq(size_t(drows * H * NREL), 0.5f), dsk(size_t(drows * H), 0.5f);
  std::vector<int32_t> dtable(size_t(drows * MAXB)), dlens(size_t(drows), 0);
  for (int64_t s = 0; s < SEQS; ++s) {
    const int64_t r = last[s];
    std::copy_n(qb.begin() + r * row_q, row_q, dq.begin() + s * row_q);
    std::copy_n(rqv.begin() + r * H * NREL, H * NREL, drq.begin() + s * H * NREL);
    std::copy_n(skv.begin() + r * H, H, dsk.begin() + s * H);
    std::copy_n(table.begin() + s * MAXB, MAXB, dtable.begin() + s * MAXB);
    dlens[size_t(s)] = start[size_t(s)] + lens[size_t(s)];
  }
  std::copy_n(table.begin(), MAXB, dtable.begin() + SEQS * MAXB);
  const pair dqt = f16({drows, H, HD}, dq), dbt = i32({drows, MAXB}, dtable), dl = i32({drows}, dlens),
             drqt = f32({drows, H, NREL}, drq), dskt = f32({drows, H}, dsk), dot = out(LARCH_F16, {drows, H, HD});
  if (!both([&](int i) {
        return larch_attn_rel(sides[i].st, &dqt.t[i], &pool[i], &dbt.t[i], &dl.t[i], nullptr, nullptr, &drqt.t[i],
                              &rw.t[i], &dskt.t[i], window, splits, 1 / std::sqrt(128.0f), &dot.t[i]);
      }))
    return;
  near_ref((what + " decode rows").c_str(), dot, 2e-3);
  const bytes span = fetch(1, ot.t[1].buf, size_t(rows * row_q)), dec = fetch(1, dot.t[1].buf, size_t(drows * row_q));
  bool eq = std::all_of(dec.begin() + SEQS * row_q, dec.end(), [](uint8_t b) { return b == 0; });
  for (int64_t s = 0; s < SEQS; ++s)
    eq = eq && std::equal(dec.begin() + s * row_q, dec.begin() + (s + 1) * row_q, span.begin() + last[s] * row_q);
  std::printf("%-28s %s\n", (what + " decode = span").c_str(), eq ? "bit for bit" : "DIFFERS");
  CHECK(eq);
}

// The model's f32 entries (llama.cpp keeps the router and controllers in f32): the router [rows, 2,304] x
// [128, 2,304]^T, a controller's down [rows, 4,608] x [64, 4,608]^T and up [rows, 64] x [2,304, 64]^T, at decode,
// draft-check and prefill rows; and rmsnorm_f32 at the embedding's and a controller's widths. The tolerances are
// ops.cpp's for the same entries: f32 sums in another order than the reference's double ones.
static void f32_ops() {
  struct mm {
    int64_t k, n;
    const char* what;
  };
  for (const mm& w : {mm{2304, 128, "router"}, mm{4608, 64, "ctrl down"}, mm{64, 2304, "ctrl up"}})
    for (const int64_t rows : {1, 8, 16, 512}) {
      const pair a = f32({rows, w.k}, uniform(size_t(rows * w.k), -2, 2)),
                 b = f32({w.n, w.k}, uniform(size_t(w.n * w.k), -0.1f, 0.1f)), c = out(LARCH_F32, {rows, w.n});
      if (both([&](int i) { return larch_gemm_ex(sides[i].st, &a.t[i], &b.t[i], &c.t[i], 0, 1, 1.0f, 0.0f); }))
        near_ref((std::string("gemm_ex ") + w.what + " x" + std::to_string(rows)).c_str(), c, 1e-4);
    }
  for (const int64_t d : {2304, 4608})
    for (const int64_t rows : {1, 512}) {
      const pair x = f32({rows, d}, uniform(size_t(rows * d), -4, 4)), w = f32({d}, uniform(size_t(d), -2, 2)),
                 o = out(LARCH_F32, {rows, d});
      if (both([&](int i) { return larch_rmsnorm_f32(sides[i].st, &x.t[i], &w.t[i], 1e-6f, &o.t[i]); }))
        near_ref(("rmsnorm_f32 " + std::to_string(d) + " x" + std::to_string(rows)).c_str(), o, 1e-5);
    }
}

// NVFP4 at UD-Q4_K_XL's shapes (the experts of layers 0-19): gate-up 128 x [2,304, 2,304] from one x row, out f32 per
// slot; down 128 x [2,304, 1,152] from x per slot, the weighted sum in f16; at a decode row, a draft check and (down)
// a 64-row slice whose 512 pairs Metal groups by expert. Then mmvq at its row tiles and dequant. The tolerances are
// ops.cpp's for the same entries and outputs.
static pair quant_matrix(larch_dtype dt, int64_t rows, int64_t k) {  // random blocks; a quant row's stride counts
  const bytes b = quant(dt, rows, k, g);                                // blocks (larch.h)
  pair p = tensor(dt, {rows, k}, b.data(), b.size());
  for (larch_tensor& t : p.t) t.stride[0] = k / block_of(dt);
  return p;
}
static void nvfp4() {
  constexpr int64_t E = 128, K = 8, D = 2304, F = 1152;
  const pair gw = quant_matrix(LARCH_NVFP4, E * 2 * F, D), dw = quant_matrix(LARCH_NVFP4, E * D, F);
  std::uniform_int_distribution<int32_t> pick(0, int32_t(E - 1));
  for (const int64_t rows : {1, 16, 64}) {
    std::vector<int32_t> ids(size_t(rows * K));
    for (int32_t& e : ids) e = pick(g);
    const pair it = i32({rows, K}, ids), x = f16({rows, D}, halves(size_t(rows * D), g)),
               go = out(LARCH_F32, {rows, K, 2 * F});
    const std::string n = " x" + std::to_string(rows);
    if (rows <= 16 &&
        both([&](int i) { return larch_mmvq_id(sides[i].st, &gw.t[i], &x.t[i], &it.t[i], nullptr, nullptr, &go.t[i]); }))
      near_ref(("mmvq_id nvfp4 gate-up" + n).c_str(), go, 1e-3);
    const pair xs = f16({rows, K, F}, halves(size_t(rows * K * F), g)), wt = f32({rows, K}, uniform(size_t(rows * K), 0, 1)),
               dout = out(LARCH_F16, {rows, D});
    if (both([&](int i) { return larch_mmvq_id(sides[i].st, &dw.t[i], &xs.t[i], &it.t[i], nullptr, &wt.t[i], &dout.t[i]); }))
      near_ref(("mmvq_id nvfp4 down" + n).c_str(), dout, 2e-3);
  }
  constexpr int64_t N = 67;
  const pair w = quant_matrix(LARCH_NVFP4, N, D), dq = out(LARCH_F16, {N, D});
  for (const int64_t rows : {1, 3, 8, 16}) {
    const pair x = f16({rows, D}, halves(size_t(rows * D), g)), o = out(LARCH_F32, {rows, N});
    if (both([&](int i) { return larch_mmvq(sides[i].st, &w.t[i], &x.t[i], nullptr, &o.t[i]); }))
      near_ref(("mmvq nvfp4 x" + std::to_string(rows)).c_str(), o, 1e-3);
  }
  if (both([&](int i) { return larch_dequant(sides[i].st, &w.t[i], &dq.t[i]); })) near_ref("dequant nvfp4", dq, 1e-3);
}

// The grouped prefill route at the gate-up width (k 2,304, past mmvq_id_grouped's 2,048): 128 experts x [2,304,
// 2,304], 512 rows of 8 slots, so Metal groups them by expert (the tensor or simdgroup tile, which walk k in steps;
// per pair without either), in the formats Inkling files carry, unweighted and weighted, out f32.
// The tolerances and their rule are ops.cpp's for mmvq_id: the tiles round weights to f16, which random Q8_0 and
// K-quant blocks (weights up to thousands) turn into errors that scale with the output, not with 1 + |reference|.
static void grouped_prefill() {
  constexpr int64_t E = 128, K = 8, D = 2304, ROWS = 512;
  std::uniform_int_distribution<int32_t> pick(0, int32_t(E - 1));
  std::vector<int32_t> ids(size_t(ROWS * K));
  for (int32_t& e : ids) e = pick(g);
  const pair it = i32({ROWS, K}, ids), x = f16({ROWS, D}, halves(size_t(ROWS * D), g)),
             wt = f32({ROWS, K}, uniform(size_t(ROWS * K), 0, 1)), go = out(LARCH_F32, {ROWS, K, D}),
             so = out(LARCH_F32, {ROWS, D});  // f16 sums of these random K-quant weights overflow
  for (const larch_dtype t : {LARCH_NVFP4, LARCH_Q8_0, LARCH_Q5_K, LARCH_Q6_K}) {
    const pair w = quant_matrix(t, E * D, D);
    const std::string n = std::string(" ") + DTYPE[t] + " x512";
    if (both([&](int i) { return larch_mmvq_id(sides[i].st, &w.t[i], &x.t[i], &it.t[i], nullptr, nullptr, &go.t[i]); }))
      near_max(("mmvq_id gate-up" + n).c_str(), go, 1e-3, 1e-3);
    if (both([&](int i) { return larch_mmvq_id(sides[i].st, &w.t[i], &x.t[i], &it.t[i], nullptr, &wt.t[i], &so.t[i]); }))
      near_max(("mmvq_id weighted" + n).c_str(), so, 1e-3, 1e-3);
    for (int i = 0; i < 2; ++i) {  // about 700 MB a side each: free before the next format
      OK(larch_stream_sync(sides[i].st));
      auto& owned = sides[i].owned;
      owned.erase(std::find(owned.begin(), owned.end(), w.t[i].buf));
      larch_buffer_free(w.t[i].buf);
    }
  }
}

static void softcap() {
  constexpr int64_t ROWS = 3, V = 201024;
  const pair x = f32({ROWS, V}, uniform(ROWS * V, -200, 200)), o = out(LARCH_F32, {ROWS, V});
  if (both([&](int i) { return larch_softcap(sides[i].st, &x.t[i], 30.0f, &o.t[i]); })) near_ref("softcap", o, 1e-6);
}

int main() {
  int32_t gpus = 0;
  if (larch_device_count(&gpus) != LARCH_OK || gpus < 1) {
    std::printf("inkling_shapes: no GPU: NOT RUN\n");
    return 77;
  }
  for (int i = 0; i < 2; ++i) {
    OK(larch_device_open(i ? 0 : -1, &sides[i].dev));
    OK(larch_stream_create(sides[i].dev, &sides[i].st));
  }
  if (failures) return 1;
  for (bool dyn : {false, true})
    for (larch_dtype t : {LARCH_F16, LARCH_F32}) short_conv(dyn, t);
  short_conv_rows();
  clip_norm();
  depth_mix(7, 5, 3);
  depth_mix(16, 1, 4);
  depth_mix(16, 512, 4);
  loop_gate(LARCH_F16);
  loop_gate(LARCH_F32);
  situ_mul();
  route();
  for (uint32_t window : {1024u, 0u})
    for (uint32_t splits : {0u, 64u}) attention(window, splits, false, LARCH_F16);
  attention(1024, 0, true, LARCH_F16);
  for (uint32_t window : {1024u, 0u}) attention(window, 0, false, LARCH_Q8_0);
  attention(1024, 0, true, LARCH_Q8_0);
  softcap();
  f32_ops();
  nvfp4();
  grouped_prefill();
  for (side& s : sides) {
    for (larch_buffer* b : s.owned) larch_buffer_free(b);
    larch_stream_destroy(s.st);
    larch_device_close(s.dev);
  }
  if (failures) std::fprintf(stderr, "inkling_shapes: %d failures\n", failures);
  return failures ? 1 : lacking ? 77 : 0;
}
