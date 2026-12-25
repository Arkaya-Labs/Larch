// Qwen 4's ops (ABI 6) on the CPU reference against larch.h's definitions in double, then on GPU 0 (where it has
// them) against the reference: the hyper-connection norm, mix and update, silu, the n-gram gate, and sparse
// attention, whose dense rows must be larch_attn's on the same device (bit for bit on the reference; on a GPU within the
// GPU pass's tolerance, since its larch_attn takes kernels of its own) and whose sparse rows must attend to exactly the
// blocks the scores pick, and its prefill form at head_dim 256 past 64 rows. On each device, the fused mix steps
// (larch_hc_post_norm, larch_mmvq_silu) must give the ops they stand for bit for bit.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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

static larch_device* dev;
// The GPU pass: dense rows are compared with larch_attn within GPU_TOL there, not bit for bit.
static bool gpu_pass = false;
constexpr double GPU_TOL = 4e-3;
static larch_stream* st;
static std::vector<larch_buffer*> owned;

static larch_buffer* buffer(const void* src, size_t n) {
  larch_buffer* b = nullptr;
  OK(larch_buffer_alloc(dev, n, &b));
  if (src) OK(larch_upload(st, b, 0, src, n));
  owned.push_back(b);
  return b;
}
static larch_tensor tensor(larch_dtype t, std::vector<int64_t> shape, const void* src, size_t n) {
  larch_tensor x = {buffer(src, n), 0, t, uint32_t(shape.size()), {}, {}};
  for (int64_t i = int64_t(shape.size()) - 1, stride = 1; i >= 0; stride *= shape[size_t(i)], --i) {
    x.shape[i] = shape[size_t(i)];
    x.stride[i] = stride;
  }
  return x;
}
static uint16_t to_half(float f) {  // round to nearest even, finite inputs in range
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
static float from_half(uint16_t h) {
  const int e = h >> 10 & 31, m = h & 1023;
  const float v = e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24);
  return h & 0x8000 ? -v : v;
}
// Values rounded to f16 (so the expectation reads what the op reads) and their tensor.
struct hvals {
  std::vector<float> v;
  larch_tensor t;
};
static hvals f16(std::vector<int64_t> shape, rng& g, float lo, float hi) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<uint16_t> h(static_cast<size_t>(n));
  hvals out;
  for (auto& x : h) {
    x = to_half(u(g));
    out.v.push_back(from_half(x));
  }
  out.t = tensor(LARCH_F16, shape, h.data(), h.size() * 2);
  return out;
}
static std::vector<float> floats(size_t n, rng& g, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = u(g);
  return v;
}
static larch_tensor f32(std::vector<int64_t> shape, const std::vector<float>& v) {
  return tensor(LARCH_F32, shape, v.data(), v.size() * 4);
}
static larch_tensor i32(std::vector<int64_t> shape, const std::vector<int32_t>& v) {
  return tensor(LARCH_I32, shape, v.data(), v.size() * 4);
}
static std::vector<float> get(const larch_tensor& t, size_t n) {
  std::vector<float> v(n);
  if (t.dtype == LARCH_F32) {
    OK(larch_download(st, t.buf, t.offset, v.data(), n * 4));
    OK(larch_stream_sync(st));
  } else {
    std::vector<uint16_t> h(n);
    OK(larch_download(st, t.buf, t.offset, h.data(), n * 2));
    OK(larch_stream_sync(st));
    for (size_t i = 0; i < n; ++i) v[i] = from_half(h[i]);
  }
  return v;
}
static double sig(double x) { return 1 / (1 + std::exp(-x)); }
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol * (1 + std::fabs(b)); }
static int count_off(const std::vector<float>& got, const std::vector<double>& want, double tol) {
  int bad = 0;
  for (size_t i = 0; i < got.size(); ++i) bad += !near(got[i], want[i], tol);
  return bad;
}
static double rms_scale(const double* v, int64_t n, double eps) {
  double ss = 0;
  for (int64_t i = 0; i < n; ++i) ss += v[i] * v[i];
  return 1 / std::sqrt(ss / double(n) + eps);
}

constexpr int64_t ROWS = 3, HC = 4, D = 64, W = HC * D;
constexpr float EPS = 1e-6f;

// Every output of one run on dev, in a fixed order, for the GPU pass to compare with the reference's.
static std::vector<std::vector<float>> outputs;

static void hyper_connections() {
  rng g(5);
  const std::vector<float> x = floats(size_t(ROWS * W), g, -2, 2), w = floats(size_t(W), g, 0.5f, 1.5f);
  const larch_tensor xt = f32({ROWS, W}, x), wt = f32({HC, D}, w);
  const larch_tensor norm = tensor(LARCH_F16, {ROWS, W}, nullptr, size_t(ROWS * W * 2));
  OK(larch_hc_norm(st, &xt, &wt, EPS, &norm));
  std::vector<double> want(size_t(ROWS * W));
  for (int64_t r = 0; r < ROWS; ++r)
    for (int64_t s = 0; s < HC; ++s) {
      std::vector<double> v(x.begin() + r * W + s * D, x.begin() + r * W + s * D + D);
      const double sc = rms_scale(v.data(), D, EPS);
      for (int64_t i = 0; i < D; ++i) want[size_t(r * W + s * D + i)] = v[size_t(i)] * sc * w[size_t(s * D + i)];
    }
  outputs.push_back(get(norm, want.size()));
  CHECK(count_off(outputs.back(), want, 2e-3) == 0);

  hvals y = f16({ROWS, W}, g, -6, 6);
  const larch_tensor yo = tensor(LARCH_F16, {ROWS, W}, nullptr, size_t(ROWS * W * 2));
  OK(larch_silu(st, &y.t, &yo));
  for (size_t i = 0; i < want.size(); ++i) want[i] = y.v[i] * sig(y.v[i]);
  outputs.push_back(get(yo, want.size()));
  CHECK(count_off(outputs.back(), want, 2e-3) == 0);
  OK(larch_silu(st, &y.t, &y.t));  // in place
  CHECK(get(y.t, want.size()) == outputs.back());

  hvals xn = f16({ROWS, W}, g, -2, 2), gate = f16({ROWS, W}, g, -4, 4);
  const larch_tensor mixed = tensor(LARCH_F16, {ROWS, D}, nullptr, size_t(ROWS * D * 2));
  OK(larch_hc_mix(st, &xn.t, &gate.t, &mixed));
  std::vector<double> mw(size_t(ROWS * D), 0.0);
  for (int64_t r = 0; r < ROWS; ++r)
    for (int64_t s = 0; s < HC; ++s)
      for (int64_t i = 0; i < D; ++i) {
        const size_t k = size_t(r * W + s * D + i);
        mw[size_t(r * D + i)] += xn.v[k] * sig(gate.v[k]);
      }
  outputs.push_back(get(mixed, mw.size()));
  CHECK(count_off(outputs.back(), mw, 2e-3) == 0);

  // inject as a column view of a wider f16 product (the down projection's last hc columns), then f32.
  hvals out = f16({ROWS, D}, g, -1, 1), wide = f16({ROWS, 8 + HC}, g, -3, 3);
  larch_tensor inj = wide.t;
  inj.offset = 8 * 2;
  inj.shape[1] = HC;
  for (int pass = 0; pass < 2; ++pass) {
    const larch_tensor res = f32({ROWS, W}, x);
    std::vector<float> inj32;
    for (int64_t r = 0; r < ROWS; ++r)
      for (int64_t s = 0; s < HC; ++s) inj32.push_back(wide.v[size_t(r * (8 + HC) + 8 + s)]);
    const larch_tensor inj_f32 = f32({ROWS, HC}, inj32);
    OK(larch_hc_post(st, &res, &out.t, pass ? &inj_f32 : &inj));
    for (int64_t r = 0; r < ROWS; ++r)
      for (int64_t s = 0; s < HC; ++s)
        for (int64_t i = 0; i < D; ++i)
          want[size_t(r * W + s * D + i)] =
              x[size_t(r * W + s * D + i)] + 2 * sig(inj32[size_t(r * HC + s)]) * out.v[size_t(r * D + i)];
    outputs.push_back(get(res, want.size()));
    CHECK(count_off(outputs.back(), want, 1e-5) == 0);
  }
}

static void ngram_gate() {
  rng g(9);
  const std::vector<float> x = floats(size_t(ROWS * W), g, -2, 2);
  hvals key = f16({ROWS, W}, g, -1, 1), value = f16({ROWS, D}, g, -1, 1);
  const std::vector<float> wk = floats(size_t(W), g, 0.5f, 1.5f), wq = floats(size_t(W), g, 0.5f, 1.5f),
                           wc = floats(size_t(W), g, 0.5f, 1.5f);
  const larch_tensor xt = f32({ROWS, W}, x), wkt = f32({HC, D}, wk), wqt = f32({HC, D}, wq), wct = f32({HC, D}, wc);
  const larch_tensor conv = tensor(LARCH_F16, {ROWS, W}, nullptr, size_t(ROWS * W * 2));
  OK(larch_ple_gate(st, &xt, &key.t, &value.t, &wkt, &wqt, &wct, EPS, &conv));
  std::vector<double> want_x(size_t(ROWS * W)), want_c(size_t(ROWS * W));
  for (int64_t r = 0; r < ROWS; ++r)
    for (int64_t s = 0; s < HC; ++s) {
      const size_t o = size_t(r * W + s * D);
      std::vector<double> k(key.v.begin() + int64_t(o), key.v.begin() + int64_t(o) + D),
          q(x.begin() + int64_t(o), x.begin() + int64_t(o) + D), v(static_cast<size_t>(D));
      const double ks = rms_scale(k.data(), D, EPS), qs = rms_scale(q.data(), D, EPS);
      double t = 0;
      for (int64_t i = 0; i < D; ++i) t += k[size_t(i)] * ks * wk[o % W + size_t(i)] * q[size_t(i)] * qs * wq[o % W + size_t(i)];
      t /= std::sqrt(double(D));
      const double gate = sig((t > 0 ? 1 : t < 0 ? -1 : 0) * std::sqrt(std::max(std::fabs(t), 1e-6)));
      for (int64_t i = 0; i < D; ++i) v[size_t(i)] = value.v[size_t(r * D + i)] * gate;
      const double vs = rms_scale(v.data(), D, EPS);
      for (int64_t i = 0; i < D; ++i) {
        want_c[o + size_t(i)] = v[size_t(i)] * vs * wc[o % W + size_t(i)];
        want_x[o + size_t(i)] = q[size_t(i)] + v[size_t(i)];
      }
    }
  outputs.push_back(get(conv, want_c.size()));
  CHECK(count_off(outputs.back(), want_c, 3e-3) == 0);
  outputs.push_back(get(xt, want_x.size()));
  CHECK(count_off(outputs.back(), want_x, 1e-5) == 0);
}

// Sparse attention over one sequence of LEN positions in blocks of 4 (8 slots a page, pages in reverse order), 2 kv
// heads of 32 for 4 q heads, an index of 2 heads of 16 whose row holds 2 layers' (this one's in head 1); top 3
// blocks, so positions up to 15 are dense.
constexpr int64_t LEN = 41, PAGE = 8, PAGES = 6, KVH = 2, HD = 32, QH = 4, IH = 2, IHD = 16, BLOCK = 4, TOP = 3;
constexpr uint32_t HEAD = 1;

static void sparse_attention() {
  rng g(13);
  const int64_t slots_n = PAGE * PAGES;
  std::vector<int32_t> table(static_cast<size_t>(PAGES));
  for (int64_t i = 0; i < PAGES; ++i) table[size_t(i)] = int32_t(PAGES - 1 - i);
  const auto slot = [&](int64_t p) { return table[size_t(p / PAGE)] * PAGE + p % PAGE; };
  larch_kv_pool pool = {buffer(nullptr, size_t(slots_n * KVH * HD * 2)), buffer(nullptr, size_t(slots_n * KVH * HD * 2)),
                        uint32_t(PAGES), uint32_t(PAGE), 1, uint32_t(KVH), uint32_t(HD), LARCH_F16, 0};
  larch_kv_pool index = {buffer(nullptr, size_t(slots_n * 2 * IHD * 2)), buffer(nullptr, size_t(slots_n * 2 * IHD * 2)),
                         uint32_t(PAGES), uint32_t(PAGE), 1, 2, uint32_t(IHD), LARCH_F16, 0};
  std::vector<int32_t> slots(static_cast<size_t>(LEN));
  for (int64_t p = 0; p < LEN; ++p) slots[size_t(p)] = int32_t(slot(p));
  const larch_tensor slot_t = i32({LEN}, slots);
  hvals k = f16({LEN, KVH, HD}, g, -1, 1), v = f16({LEN, KVH, HD}, g, -1, 1), raw = f16({LEN, 1, IHD}, g, -1, 1),
        other = f16({LEN, 1, IHD}, g, 3, 5);
  OK(larch_kv_write(st, &k.t, &v.t, &slot_t, &pool));
  // The other layer's head first, raw and pooled at every block end: this layer must read past it.
  OK(larch_qsa_write(st, &index, 1 - HEAD, BLOCK, &other.t, &other.t, &slot_t));
  OK(larch_qsa_write(st, &index, HEAD, BLOCK, &raw.t, nullptr, &slot_t));

  // Each row ending a block (position 4b + 3, as its slot is) pools block b; every other row gives zeros.
  const std::vector<float> kn = floats(size_t(IHD), g, 0.5f, 1.5f);
  const larch_tensor kn_t = f32({IHD}, kn);
  const larch_tensor pooled = tensor(LARCH_F16, {LEN, 1, IHD}, nullptr, size_t(LEN * IHD * 2));
  OK(larch_qsa_pool(st, &index, HEAD, BLOCK, &slot_t, &kn_t, EPS, &pooled));
  std::vector<double> want(size_t(LEN * IHD), 0.0);
  for (int64_t b = 0; b < LEN / BLOCK; ++b) {
    std::vector<double> m(size_t(IHD), 0.0);
    for (int64_t j = 0; j < BLOCK; ++j)
      for (int64_t c = 0; c < IHD; ++c) m[size_t(c)] += raw.v[size_t((b * BLOCK + j) * IHD + c)] / BLOCK;
    const double sc = rms_scale(m.data(), IHD, EPS);
    for (int64_t c = 0; c < IHD; ++c) want[size_t((b * BLOCK + BLOCK - 1) * IHD + c)] = m[size_t(c)] * sc * kn[size_t(c)];
  }
  const std::vector<float> pooled_v = get(pooled, want.size());
  outputs.push_back(pooled_v);
  CHECK(count_off(pooled_v, want, 3e-3) == 0);
  OK(larch_qsa_write(st, &index, HEAD, BLOCK, nullptr, &pooled, &slot_t));
  // A padding row (slot -1) and a write of nothing are no-ops.
  const std::vector<int32_t> none = {-1};
  const larch_tensor none_t = i32({1}, none);
  const larch_tensor one = tensor(LARCH_F16, {1, 1, IHD}, nullptr, size_t(IHD * 2));
  OK(larch_qsa_pool(st, &index, HEAD, BLOCK, &none_t, &kn_t, EPS, &one));
  CHECK(get(one, size_t(IHD)) == std::vector<float>(size_t(IHD), 0.0f));
  OK(larch_qsa_write(st, &index, HEAD, BLOCK, nullptr, nullptr, &slot_t));

  // Every position as one span from 0, then each of the last 5 as a decode row.
  hvals q = f16({LEN, QH, HD}, g, -1, 1), iq = f16({LEN, IH, IHD}, g, -1, 1);
  const std::vector<int32_t> zero = {0}, len = {int32_t(LEN)};
  const larch_tensor bt = i32({1, PAGES}, table), start = i32({1}, zero), lens = i32({1}, len);
  const larch_tensor out = tensor(LARCH_F16, {LEN, QH, HD}, nullptr, size_t(LEN * QH * HD * 2));
  const larch_tensor dense = tensor(LARCH_F16, {LEN, QH, HD}, nullptr, size_t(LEN * QH * HD * 2));
  const float scale = 1.0f / std::sqrt(float(HD));
  OK(larch_qsa_attn(st, &q.t, &iq.t, &pool, &index, HEAD, &bt, &start, &lens, BLOCK, TOP, scale, &out));
  OK(larch_attn(st, &q.t, &pool, &bt, &start, &lens, nullptr, nullptr, 0, 0, scale, &dense));
  const std::vector<float> got = get(out, size_t(LEN * QH * HD)), dense_v = get(dense, got.size());
  outputs.push_back(got);
  const int64_t row = QH * HD;
  for (int64_t p = 0; p < LEN; ++p) {
    const bool is_dense = (p + 1) / BLOCK <= TOP;
    // Dense rows are larch_attn's: bit for bit on the reference, whose larch_attn runs the same attention; on a GPU
    // within GPU_TOL, as its larch_attn takes its own kernels (tensor cores, decode splits by occupancy) while
    // qsa_attn sums a row by its own positions alone. The sparse rows below.
    if (is_dense && !gpu_pass)
      CHECK(std::equal(got.begin() + p * row, got.begin() + (p + 1) * row, dense_v.begin() + p * row));
    if (is_dense && gpu_pass) {
      const std::vector<float> mine(got.begin() + p * row, got.begin() + (p + 1) * row);
      CHECK(count_off(mine, std::vector<double>(dense_v.begin() + p * row, dense_v.begin() + (p + 1) * row), GPU_TOL) == 0);
    }
    if (is_dense) continue;
    const int64_t nbp = (p + 1) / BLOCK;
    std::vector<double> score(static_cast<size_t>(nbp), 0.0);
    for (int64_t b = 0; b < nbp; ++b)
      for (int64_t h = 0; h < IH; ++h) {
        double dot = 0;
        for (int64_t c = 0; c < IHD; ++c)
          dot += double(iq.v[size_t((p * IH + h) * IHD + c)]) * pooled_v[size_t((b * BLOCK + BLOCK - 1) * IHD + c)];
        score[size_t(b)] += std::max(0.0, dot);
      }
    std::vector<int64_t> order(static_cast<size_t>(nbp));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return score[size_t(a)] > score[size_t(b)]; });
    std::vector<int64_t> keep;
    for (int64_t i = 0; i < TOP; ++i)
      for (int64_t j = 0; j < BLOCK; ++j) keep.push_back(order[size_t(i)] * BLOCK + j);
    for (int64_t t = nbp * BLOCK; t <= p; ++t) keep.push_back(t);
    
    for (int64_t h = 0; h < QH; ++h) {
      const int64_t kh = h / (QH / KVH);
      double mx = -1e300, sum = 0;
      std::vector<double> s;
      for (int64_t t : keep) {
        double dot = 0;
        for (int64_t c = 0; c < HD; ++c) dot += double(q.v[size_t((p * QH + h) * HD + c)]) * k.v[size_t((t * KVH + kh) * HD + c)];
        s.push_back(dot * scale);
        mx = std::max(mx, s.back());
      }
      std::vector<double> acc(size_t(HD), 0.0);
      for (size_t i = 0; i < keep.size(); ++i) {
        const double e = std::exp(s[i] - mx);
        sum += e;
        for (int64_t c = 0; c < HD; ++c) acc[size_t(c)] += e * v.v[size_t((keep[i] * KVH + kh) * HD + c)];
      }
      for (int64_t c = 0; c < HD; ++c) CHECK(near(got[size_t(p * row + h * HD + c)], acc[size_t(c)] / sum, 2e-3));
    }
    // A sparse row differs from the dense one somewhere (the test would prove nothing otherwise).
    if (p == LEN - 1) CHECK(!std::equal(got.begin() + p * row, got.begin() + (p + 1) * row, dense_v.begin() + p * row));
  }

  // The decode form: rows for the last 5 positions (and a padding row) are the span's rows.
  const int64_t n = 6;
  std::vector<int32_t> bts, sl;
  for (int64_t i = 0; i < n; ++i) {
    bts.insert(bts.end(), table.begin(), table.end());
    sl.push_back(i == n - 1 ? 0 : int32_t(LEN - (n - 1) + i + 1));
  }
  std::vector<uint16_t> qd, iqd;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = i == n - 1 ? 0 : LEN - (n - 1) + i;
    for (int64_t c = 0; c < row; ++c) qd.push_back(to_half(q.v[size_t(p * row + c)]));
    for (int64_t c = 0; c < IH * IHD; ++c) iqd.push_back(to_half(iq.v[size_t(p * IH * IHD + c)]));
  }
  const larch_tensor qdt = tensor(LARCH_F16, {n, QH, HD}, qd.data(), qd.size() * 2),
                     iqdt = tensor(LARCH_F16, {n, IH, IHD}, iqd.data(), iqd.size() * 2), btd = i32({n, PAGES}, bts),
                     sld = i32({n}, sl), od = tensor(LARCH_F16, {n, QH, HD}, nullptr, size_t(n * row * 2));
  OK(larch_qsa_attn(st, &qdt, &iqdt, &pool, &index, HEAD, &btd, nullptr, &sld, BLOCK, TOP, scale, &od));
  const std::vector<float> dv = get(od, size_t(n * row));
  for (int64_t i = 0; i + 1 < n; ++i) {
    const int64_t p = LEN - (n - 1) + i;
    for (int64_t c = 0; c < row; ++c) CHECK(near(dv[size_t(i * row + c)], got[size_t(p * row + c)], 2e-3));
  }
  for (int64_t c = 0; c < row; ++c) CHECK(dv[size_t((n - 1) * row + c)] == 0.0f);
  outputs.push_back(dv);
}

// A prefill past a check's 64 rows at Qwen 4's head_dim 256 on 16-slot blocks, two spans (one from 0, one from
// position 60) over the same positions: the shape Metal runs on its masked flash kernel (vv_qsa_paged_nax256) where
// the device has NAX. Every row against the definition in double: dense rows attend to every position <= p, sparse
// rows to the top blocks by score (ties to the lower block) and the tail.
static void sparse_attention_prefill() {
  constexpr int64_t N = 150, PG = 16, PGS = 10, KV = 2, D = 256, Q = 4, I = 2, ID = 16, B = 4, T = 8;
  rng g(29);
  std::vector<int32_t> table(static_cast<size_t>(PGS));
  for (int64_t i = 0; i < PGS; ++i) table[size_t(i)] = int32_t((i * 3 + 1) % PGS);
  const auto slot = [&](int64_t p) { return table[size_t(p / PG)] * PG + p % PG; };
  larch_kv_pool pool = {buffer(nullptr, size_t(PG * PGS * KV * D * 2)), buffer(nullptr, size_t(PG * PGS * KV * D * 2)),
                        uint32_t(PGS), uint32_t(PG), 1, uint32_t(KV), uint32_t(D), LARCH_F16, 0};
  larch_kv_pool index = {buffer(nullptr, size_t(PG * PGS * ID * 2)), buffer(nullptr, size_t(PG * PGS * ID * 2)),
                         uint32_t(PGS), uint32_t(PG), 1, 1, uint32_t(ID), LARCH_F16, 0};
  std::vector<int32_t> slots(static_cast<size_t>(N));
  for (int64_t p = 0; p < N; ++p) slots[size_t(p)] = int32_t(slot(p));
  const larch_tensor slot_t = i32({N}, slots);
  hvals k = f16({N, KV, D}, g, -1, 1), v = f16({N, KV, D}, g, -1, 1), raw = f16({N, 1, ID}, g, -1, 1);
  OK(larch_kv_write(st, &k.t, &v.t, &slot_t, &pool));
  OK(larch_qsa_write(st, &index, 0, B, &raw.t, nullptr, &slot_t));
  const std::vector<float> kn = floats(size_t(ID), g, 0.5f, 1.5f);
  const larch_tensor kn_t = f32({ID}, kn);
  const larch_tensor pooled = tensor(LARCH_F16, {N, 1, ID}, nullptr, size_t(N * ID * 2));
  OK(larch_qsa_pool(st, &index, 0, B, &slot_t, &kn_t, EPS, &pooled));
  const std::vector<float> pooled_v = get(pooled, size_t(N * ID));
  OK(larch_qsa_write(st, &index, 0, B, nullptr, &pooled, &slot_t));

  // Rows: positions 0 .. 99, then 60 .. 149, each with its position's q and index query.
  hvals qp = f16({N, Q, D}, g, -1, 1), iqp = f16({N, I, ID}, g, -1, 1);
  std::vector<int64_t> at;
  for (int64_t p = 0; p < 100; ++p) at.push_back(p);
  for (int64_t p = 60; p < N; ++p) at.push_back(p);
  const int64_t rows = int64_t(at.size()), row = Q * D;
  std::vector<uint16_t> qh, iqh;
  for (int64_t p : at) {
    for (int64_t c = 0; c < row; ++c) qh.push_back(to_half(qp.v[size_t(p * row + c)]));
    for (int64_t c = 0; c < I * ID; ++c) iqh.push_back(to_half(iqp.v[size_t(p * I * ID + c)]));
  }
  std::vector<int32_t> bts(table);
  bts.insert(bts.end(), table.begin(), table.end());
  const std::vector<int32_t> starts = {0, 60}, lens = {100, int32_t(N - 60)};
  const larch_tensor qt = tensor(LARCH_F16, {rows, Q, D}, qh.data(), qh.size() * 2),
                     iqt = tensor(LARCH_F16, {rows, I, ID}, iqh.data(), iqh.size() * 2), bt = i32({2, PGS}, bts),
                     st_t = i32({2}, starts), ln_t = i32({2}, lens),
                     out = tensor(LARCH_F16, {rows, Q, D}, nullptr, size_t(rows * row * 2));
  const float scale = 1.0f / std::sqrt(float(D));
  OK(larch_qsa_attn(st, &qt, &iqt, &pool, &index, 0, &bt, &st_t, &ln_t, B, T, scale, &out));
  const std::vector<float> got = get(out, size_t(rows * row));
  outputs.push_back(got);
  // The positions position p attends to when it keeps `top` blocks, the picked blocks' first.
  const auto kept = [&](int64_t p, int64_t top) {
    const int64_t nbp = (p + 1) / B;
    std::vector<int64_t> keep;
    if (nbp <= top) {
      for (int64_t t = 0; t <= p; ++t) keep.push_back(t);
      return keep;
    }
    std::vector<double> score(static_cast<size_t>(nbp), 0.0);
    for (int64_t b = 0; b < nbp; ++b)
      for (int64_t h = 0; h < I; ++h) {
        double dot = 0;
        for (int64_t c = 0; c < ID; ++c)
          dot += double(iqp.v[size_t((p * I + h) * ID + c)]) * pooled_v[size_t((b * B + B - 1) * ID + c)];
        score[size_t(b)] += std::max(0.0, dot);
      }
    std::vector<int64_t> order(static_cast<size_t>(nbp));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int64_t a, int64_t b) { return score[size_t(a)] > score[size_t(b)]; });
    std::sort(order.begin(), order.begin() + top);
    for (int64_t i = 0; i < top; ++i)
      for (int64_t j = 0; j < B; ++j) keep.push_back(order[size_t(i)] * B + j);
    for (int64_t t = nbp * B; t <= p; ++t) keep.push_back(t);
    return keep;
  };
  // Head h of position p over those positions.
  const auto attend = [&](int64_t p, int64_t h, const std::vector<int64_t>& keep) {
    const int64_t kh = h / (Q / KV);
    double mx = -1e300, sum = 0;
    std::vector<double> sc;
    for (int64_t t : keep) {
      double dot = 0;
      for (int64_t c = 0; c < D; ++c)
        dot += double(qp.v[size_t((p * Q + h) * D + c)]) * k.v[size_t((t * KV + kh) * D + c)];
      sc.push_back(dot * scale);
      mx = std::max(mx, sc.back());
    }
    std::vector<double> acc(size_t(D), 0.0);
    for (size_t i = 0; i < keep.size(); ++i) {
      const double e = std::exp(sc[i] - mx);
      sum += e;
      for (int64_t c = 0; c < D; ++c) acc[size_t(c)] += e * v.v[size_t((keep[i] * KV + kh) * D + c)];
    }
    for (double& a : acc) a /= sum;
    return acc;
  };
  int sparse_rows = 0;
  std::vector<double> want(size_t(rows * row));
  std::vector<std::vector<int64_t>> top_of(static_cast<size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t p = at[size_t(r)];
    const std::vector<int64_t> keep = kept(p, T);
    if ((p + 1) / B > T) {
      ++sparse_rows;
      for (int64_t i = 0; i < T; ++i) top_of[size_t(r)].push_back(keep[size_t(i * B)] / B);
    }
    for (int64_t h = 0; h < Q; ++h) {
      const std::vector<double> y = attend(p, h, keep);
      std::copy(y.begin(), y.end(), want.begin() + r * row + h * D);
      int bad = 0;
      for (int64_t c = 0; c < D; ++c) bad += !near(got[size_t(r * row + h * D + c)], y[size_t(c)], 2e-3);
      if (bad) std::fprintf(stderr, "qsa prefill: row %lld (position %lld) head %lld: %d off\n", (long long)r,
                            (long long)p, (long long)h, bad);
      CHECK(bad == 0);
    }
  }
  CHECK(sparse_rows > 64);  // the masked rows, not only dense ones

  // The span from position 60 as a history on the SSD attends (qsa_pages.rs): in groups of 32 rows,
  // each row to its picks located at their pool slots and to its tail through the block table. Within
  // the bound above of the definition on every device: the positions the one call over its 90 rows
  // attends (Metal's flash kernel where it has NAX, one split a row elsewhere), summed in another
  // order; bit for bit that call's rows on the reference.
  {
    const int64_t first = 100, n_rows = rows - first, group = 32;
    std::vector<float> paged(size_t(n_rows * row));
    bool ran = true;
    for (int64_t g0 = 0; g0 < n_rows && ran; g0 += group) {
      const int64_t n = std::min(group, n_rows - g0);
      std::vector<int32_t> loc(size_t(n * T));
      for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < T; ++j) loc[size_t(i * T + j)] = int32_t(slot(top_of[size_t(first + g0 + i)][size_t(j)] * B));
      const std::vector<uint16_t> qg(qh.begin() + (first + g0) * row, qh.begin() + (first + g0 + n) * row);
      const std::vector<int32_t> gs = {int32_t(60 + g0)}, gl = {int32_t(n)};
      const larch_tensor qgt = tensor(LARCH_F16, {n, Q, D}, qg.data(), qg.size() * 2), loc_t = i32({n, T}, loc),
                         tail = i32({1, PGS}, table), gs_t = i32({1}, gs), gl_t = i32({1}, gl),
                         go = tensor(LARCH_F16, {n, Q, D}, nullptr, size_t(n * row * 2));
      const larch_status at = larch_qsa_attn_located(st, &qgt, &pool, &loc_t, &tail, &gs_t, &gl_t, B, T, scale, &go);
      if (gpu_pass && at == LARCH_ERR_UNSUPPORTED) {
        std::printf("qwen4: GPU 0 lacks qsa_attn_located: the paged prefill NOT RUN there\n");
        ran = false;
        break;
      }
      OK(at);
      const std::vector<float> part = get(go, size_t(n * row));
      std::copy(part.begin(), part.end(), paged.begin() + g0 * row);
    }
    if (ran) {
      int bad = 0;
      for (int64_t i = 0; i < n_rows * row; ++i) bad += !near(paged[size_t(i)], want[size_t(first * row + i)], 2e-3);
      if (bad) std::fprintf(stderr, "qsa paged prefill: %d values off\n", bad);
      CHECK(bad == 0);
      if (!gpu_pass) CHECK(std::vector<float>(got.begin() + first * row, got.end()) == paged);
    }
  }

  // The decode form at head_dim 256: a row for each of these positions (dense, sparse past 32 positions, and a
  // padding row), each attending up to its own position, is the span's row for it.
  const std::vector<int64_t> dec = {30, 38, 99, 149, -1};
  const int64_t n = int64_t(dec.size());
  std::vector<int32_t> dbt, dl;
  std::vector<uint16_t> dq, diq;
  for (int64_t p : dec) {
    dbt.insert(dbt.end(), table.begin(), table.end());
    dl.push_back(int32_t(p + 1));
    const int64_t src = std::max<int64_t>(p, 0);
    for (int64_t c = 0; c < row; ++c) dq.push_back(to_half(qp.v[size_t(src * row + c)]));
    for (int64_t c = 0; c < I * ID; ++c) diq.push_back(to_half(iqp.v[size_t(src * I * ID + c)]));
  }
  const larch_tensor dqt = tensor(LARCH_F16, {n, Q, D}, dq.data(), dq.size() * 2),
                     diqt = tensor(LARCH_F16, {n, I, ID}, diq.data(), diq.size() * 2), dbtt = i32({n, PGS}, dbt),
                     dlt = i32({n}, dl), dout = tensor(LARCH_F16, {n, Q, D}, nullptr, size_t(n * row * 2));
  OK(larch_qsa_attn(st, &dqt, &diqt, &pool, &index, 0, &dbtt, nullptr, &dlt, B, T, scale, &dout));
  const std::vector<float> dv = get(dout, size_t(n * row));
  outputs.push_back(dv);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = dec[size_t(i)], r = p < 100 ? p : 100 + p - 60;
    int bad = 0;
    for (int64_t c = 0; c < row; ++c)
      bad += p < 0 ? dv[size_t(i * row + c)] != 0.0f : !near(dv[size_t(i * row + c)], want[size_t(r * row + c)], 2e-3);
    if (bad) std::fprintf(stderr, "qsa decode: position %lld: %d off\n", (long long)p, bad);
    CHECK(bad == 0);
  }

  // The same rows keeping 32 blocks, the last one sparse still: more than the 128 positions CUDA's qsa_attend_k takes
  // in one split, so the splits' partial sums are combined (qsa_combine_k).
  constexpr int64_t WIDE = 32;
  OK(larch_qsa_attn(st, &dqt, &diqt, &pool, &index, 0, &dbtt, nullptr, &dlt, B, WIDE, scale, &dout));
  const std::vector<float> wv = get(dout, size_t(n * row));
  outputs.push_back(wv);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t h = 0; h < Q; ++h) {
      const int64_t p = dec[size_t(i)];
      const std::vector<double> y = p < 0 ? std::vector<double>(size_t(D), 0.0) : attend(p, h, kept(p, WIDE));
      int bad = 0;
      for (int64_t c = 0; c < D; ++c) bad += !near(wv[size_t(i * row + h * D + c)], y[size_t(c)], 2e-3);
      if (bad) std::fprintf(stderr, "qsa decode, %lld blocks: position %lld head %lld: %d off\n", (long long)WIDE,
                            (long long)p, (long long)h, bad);
      CHECK(bad == 0);
    }
}

// larch_qsa_attn in two steps (select, then attention over located blocks), on sparse_attention's shapes: the picks
// from an index plane of the pooled keys alone (pages of 4 blocks in reverse order, this layer's head beside another
// layer's) located at their table slots give larch_qsa_attn's rows bit for bit, every row of the span; and decode rows
// whose blocks sit only in other slots (their table slots hold other values) give larch_qsa_attn's decode rows bit for
// bit. A device without the two entries skips this (they may be lacking on a GPU).
static void sparse_attention_located() {
  rng g(29);
  const int64_t slots_n = PAGE * PAGES, NB = LEN / BLOCK;
  std::vector<int32_t> table(static_cast<size_t>(PAGES));
  for (int64_t i = 0; i < PAGES; ++i) table[size_t(i)] = int32_t(PAGES - 1 - i);
  const auto slot = [&](int64_t p) { return table[size_t(p / PAGE)] * PAGE + p % PAGE; };
  const size_t kv_bytes = size_t(slots_n * KVH * HD * 2);
  larch_kv_pool pool = {buffer(nullptr, kv_bytes), buffer(nullptr, kv_bytes), uint32_t(PAGES), uint32_t(PAGE), 1,
                        uint32_t(KVH), uint32_t(HD), LARCH_F16, 0};
  larch_kv_pool index = {buffer(nullptr, size_t(slots_n * 2 * IHD * 2)), buffer(nullptr, size_t(slots_n * 2 * IHD * 2)),
                         uint32_t(PAGES), uint32_t(PAGE), 1, 2, uint32_t(IHD), LARCH_F16, 0};
  std::vector<int32_t> slots(static_cast<size_t>(LEN));
  for (int64_t p = 0; p < LEN; ++p) slots[size_t(p)] = int32_t(slot(p));
  const larch_tensor slot_t = i32({LEN}, slots);
  hvals k = f16({LEN, KVH, HD}, g, -1, 1), v = f16({LEN, KVH, HD}, g, -1, 1), raw = f16({LEN, 1, IHD}, g, -1, 1),
        other = f16({LEN, 1, IHD}, g, 3, 5);
  OK(larch_kv_write(st, &k.t, &v.t, &slot_t, &pool));
  OK(larch_qsa_write(st, &index, HEAD, BLOCK, &raw.t, nullptr, &slot_t));
  const std::vector<float> kn = floats(size_t(IHD), g, 0.5f, 1.5f);
  const larch_tensor kn_t = f32({IHD}, kn);
  const larch_tensor pooled = tensor(LARCH_F16, {LEN, 1, IHD}, nullptr, size_t(LEN * IHD * 2));
  OK(larch_qsa_pool(st, &index, HEAD, BLOCK, &slot_t, &kn_t, EPS, &pooled));
  OK(larch_qsa_write(st, &index, HEAD, BLOCK, nullptr, &pooled, &slot_t));

  // The plane: block b at plane position b, pages of 4 in reverse order; the other head holds another layer's keys.
  constexpr int64_t PP = 4, PPAGES = (LEN / BLOCK + PP - 1) / PP;
  std::vector<int32_t> ptable(static_cast<size_t>(PPAGES));
  for (int64_t i = 0; i < PPAGES; ++i) ptable[size_t(i)] = int32_t(PPAGES - 1 - i);
  const larch_kv_pool plane = {buffer(nullptr, size_t(PP * PPAGES * 2 * IHD * 2)),
                               buffer(nullptr, size_t(PP * PPAGES * 2 * IHD * 2)),
                               uint32_t(PPAGES), uint32_t(PP), 1, 2, uint32_t(IHD), LARCH_F16, 0};
  std::vector<int32_t> pslots(static_cast<size_t>(LEN), -1);
  for (int64_t p = BLOCK - 1; p < LEN; p += BLOCK) {
    const int64_t b = p / BLOCK;
    pslots[size_t(p)] = ptable[size_t(b / PP)] * int32_t(PP) + int32_t(b % PP);
  }
  const larch_tensor pslot_t = i32({LEN}, pslots), ptable_t = i32({1, PPAGES}, ptable);
  OK(larch_qsa_write(st, &plane, 1 - HEAD, 1, &other.t, nullptr, &pslot_t));
  OK(larch_qsa_write(st, &plane, HEAD, 1, &pooled, nullptr, &pslot_t));

  // The span: select, located at the table slots, against larch_qsa_attn.
  hvals q = f16({LEN, QH, HD}, g, -1, 1), iq = f16({LEN, IH, IHD}, g, -1, 1);
  const std::vector<int32_t> zero = {0}, len = {int32_t(LEN)};
  const larch_tensor bt = i32({1, PAGES}, table), start = i32({1}, zero), lens = i32({1}, len);
  const larch_tensor picks = tensor(LARCH_I32, {LEN, TOP}, nullptr, size_t(LEN * TOP * 4));
  const larch_status sel = larch_qsa_select(st, &iq.t, &plane, HEAD, &ptable_t, &start, &lens, BLOCK, TOP, &picks);
  if (gpu_pass && sel == LARCH_ERR_UNSUPPORTED) {
    std::printf("qwen4: GPU 0 lacks qsa_select: located attention NOT RUN there\n");
    return;
  }
  OK(sel);
  std::vector<int32_t> pk(static_cast<size_t>(LEN * TOP));
  OK(larch_download(st, picks.buf, picks.offset, pk.data(), pk.size() * 4));
  OK(larch_stream_sync(st));
  std::vector<int32_t> located(pk.size());
  for (int64_t p = 0; p < LEN; ++p) {
    const int64_t nb = (p + 1) / BLOCK, want = std::min<int64_t>(nb, TOP);
    for (int64_t i = 0; i < TOP; ++i) {
      const int32_t b = pk[size_t(p * TOP + i)];
      if (i >= want) {
        CHECK(b == -1);
        located[size_t(p * TOP + i)] = -1;
        continue;
      }
      // Dense rows pick every block; sparse rows top_blocks distinct blocks, ascending.
      CHECK(b >= 0 && b < nb && (i == 0 || b > pk[size_t(p * TOP + i - 1)]));
      if (nb <= TOP) CHECK(b == i);
      located[size_t(p * TOP + i)] = int32_t(slot(int64_t(b) * BLOCK));
    }
  }
  const larch_tensor located_t = i32({LEN, TOP}, located);
  const larch_tensor out = tensor(LARCH_F16, {LEN, QH, HD}, nullptr, size_t(LEN * QH * HD * 2));
  const larch_tensor want = tensor(LARCH_F16, {LEN, QH, HD}, nullptr, size_t(LEN * QH * HD * 2));
  const float scale = 1.0f / std::sqrt(float(HD));
  const larch_status at =
      larch_qsa_attn_located(st, &q.t, &pool, &located_t, &bt, &start, &lens, BLOCK, TOP, scale, &out);
  if (gpu_pass && at == LARCH_ERR_UNSUPPORTED) {
    std::printf("qwen4: GPU 0 lacks qsa_attn_located: NOT RUN there\n");
    return;
  }
  OK(at);
  OK(larch_qsa_attn(st, &q.t, &iq.t, &pool, &index, HEAD, &bt, &start, &lens, BLOCK, TOP, scale, &want));
  CHECK(get(out, size_t(LEN * QH * HD)) == get(want, size_t(LEN * QH * HD)));

  // Decode rows for the last 5 positions and a padding row, from a pool whose table slots hold other values except
  // those rows' own tails (positions 36 to 40), with each block's real positions moved to a slot of its own.
  const int64_t n = 6, row = QH * HD, moved0 = slots_n;  // the moved blocks: pages PAGES .. 2 PAGES - 1, in reverse
  larch_kv_pool far = {buffer(nullptr, 2 * kv_bytes), buffer(nullptr, 2 * kv_bytes), uint32_t(2 * PAGES),
                       uint32_t(PAGE), 1, uint32_t(KVH), uint32_t(HD), LARCH_F16, 0};
  const auto moved = [&](int64_t b) { return moved0 + (NB - 1 - b) * BLOCK; };
  hvals junk_k = f16({LEN, KVH, HD}, g, -1, 1), junk_v = f16({LEN, KVH, HD}, g, -1, 1);
  OK(larch_kv_write(st, &junk_k.t, &junk_v.t, &slot_t, &far));
  std::vector<int32_t> tail_slots(static_cast<size_t>(LEN), -1), move_slots(static_cast<size_t>(LEN), -1);
  for (int64_t p = 0; p < LEN; ++p) {
    if (p >= LEN - (n - 1)) tail_slots[size_t(p)] = int32_t(slot(p));
    if (p < NB * BLOCK) move_slots[size_t(p)] = int32_t(moved(p / BLOCK) + p % BLOCK);
  }
  const larch_tensor tail_t = i32({LEN}, tail_slots), move_t = i32({LEN}, move_slots);
  OK(larch_kv_write(st, &k.t, &v.t, &tail_t, &far));
  OK(larch_kv_write(st, &k.t, &v.t, &move_t, &far));
  std::vector<int32_t> bts, sl, dloc;
  std::vector<uint16_t> qd, iqd;
  for (int64_t i = 0; i < n; ++i) {
    const bool pad = i == n - 1;
    const int64_t p = pad ? 0 : LEN - (n - 1) + i;
    bts.insert(bts.end(), table.begin(), table.end());
    sl.push_back(pad ? 0 : int32_t(p + 1));
    for (int64_t c = 0; c < row; ++c) qd.push_back(to_half(q.v[size_t(p * row + c)]));
    for (int64_t c = 0; c < IH * IHD; ++c) iqd.push_back(to_half(iq.v[size_t(p * IH * IHD + c)]));
  }
  const larch_tensor qdt = tensor(LARCH_F16, {n, QH, HD}, qd.data(), qd.size() * 2),
                     iqdt = tensor(LARCH_F16, {n, IH, IHD}, iqd.data(), iqd.size() * 2), btd = i32({n, PAGES}, bts),
                     sld = i32({n}, sl);
  std::vector<int32_t> ptables;
  for (int64_t i = 0; i < n; ++i) ptables.insert(ptables.end(), ptable.begin(), ptable.end());
  const larch_tensor ptables_t = i32({n, PPAGES}, ptables);
  const larch_tensor dpicks = tensor(LARCH_I32, {n, TOP}, nullptr, size_t(n * TOP * 4));
  OK(larch_qsa_select(st, &iqdt, &plane, HEAD, &ptables_t, nullptr, &sld, BLOCK, TOP, &dpicks));
  std::vector<int32_t> dpk(static_cast<size_t>(n * TOP));
  OK(larch_download(st, dpicks.buf, dpicks.offset, dpk.data(), dpk.size() * 4));
  OK(larch_stream_sync(st));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j < TOP; ++j) {
      const int32_t b = dpk[size_t(i * TOP + j)];
      // The decode rows pick what the span's rows at their positions picked; the padding row picks nothing.
      CHECK(i == n - 1 ? b == -1 : b == pk[size_t((LEN - (n - 1) + i) * TOP + j)]);
      dloc.push_back(b < 0 ? -1 : int32_t(moved(b)));
    }
  const larch_tensor dloc_t = i32({n, TOP}, dloc);
  const larch_tensor od = tensor(LARCH_F16, {n, QH, HD}, nullptr, size_t(n * row * 2)),
                     wd = tensor(LARCH_F16, {n, QH, HD}, nullptr, size_t(n * row * 2));
  OK(larch_qsa_attn_located(st, &qdt, &far, &dloc_t, &btd, nullptr, &sld, BLOCK, TOP, scale, &od));
  OK(larch_qsa_attn(st, &qdt, &iqdt, &pool, &index, HEAD, &btd, nullptr, &sld, BLOCK, TOP, scale, &wd));
  const std::vector<float> got_d = get(od, size_t(n * row)), want_d = get(wd, size_t(n * row));
  CHECK(got_d == want_d);
  // The far pool's table slots hold other values: the same rows located there instead differ.
  std::vector<int32_t> wrong = dloc;
  for (int64_t j = 0; j < TOP; ++j) wrong[size_t(j)] = int32_t(slot(int64_t(dpk[size_t(j)]) * BLOCK));
  const larch_tensor wrong_t = i32({n, TOP}, wrong);
  OK(larch_qsa_attn_located(st, &qdt, &far, &wrong_t, &btd, nullptr, &sld, BLOCK, TOP, scale, &od));
  const std::vector<float> off = get(od, size_t(n * row));
  CHECK(!std::equal(off.begin(), off.begin() + row, want_d.begin()));

  // Malformed located rows are refused on the reference: a slot not at a block's start, one past the pool, a row with
  // one entry too few, and an entry where the padding row has none. Located slots are values in device memory, so on
  // a GPU they are undefined behaviour (larch.h), which no backend checks.
  if (gpu_pass) return;
  const auto refused = [&](size_t at, int32_t value) {
    std::vector<int32_t> bad = dloc;
    bad[at] = value;
    const larch_tensor bad_t = i32({n, TOP}, bad);
    CHECK(larch_qsa_attn_located(st, &qdt, &far, &bad_t, &btd, nullptr, &sld, BLOCK, TOP, scale, &od) ==
          LARCH_ERR_INVALID_ARG);
  };
  refused(0, dloc[0] + 1);
  refused(0, int32_t(2 * slots_n));
  refused(TOP - 1, -1);
  refused(size_t((n - 1) * TOP), 0);
}

// Raw bytes of buffer b's first n bytes, for bitwise comparisons.
static std::vector<uint8_t> raw(larch_buffer* b, size_t n) {
  std::vector<uint8_t> v(n);
  OK(larch_download(st, b, 0, v.data(), n));
  OK(larch_stream_sync(st));
  return v;
}

// The fused mix steps give the ops they stand for bit for bit on this device (a GPU may answer UNSUPPORTED: not run
// there), and an mmvq of silu's columns read in place, the fused path's up projection, is the mmvq of their
// contiguous copy.
static void fused_mix_steps() {
  rng g(13);
  bool lacking = false;
  int refused = 0;
  // hc_post_norm at d 64 (a value a thread) and 1000 (several a thread, a ragged last pass), with y alone and y then
  // y2, inject an f16 column view and f32.
  for (const int64_t d : {int64_t(64), int64_t(1000)}) {
    const int64_t w = HC * d;
    const std::vector<float> x = floats(size_t(ROWS * w), g, -2, 2);
    const larch_tensor wt = f32({HC, d}, floats(size_t(w), g, 0.5f, 1.5f));
    hvals y = f16({ROWS, d}, g, -1, 1), y2 = f16({ROWS, d}, g, -1, 1), wide = f16({ROWS, 8 + HC}, g, -3, 3);
    larch_tensor inj16 = wide.t;
    inj16.offset = 8 * 2;
    inj16.shape[1] = HC;
    const larch_tensor inj32 = f32({ROWS, HC}, floats(size_t(ROWS * HC), g, -3, 3));
    const larch_tensor* const injs[] = {&inj16, &inj32};
    for (int two = 0; two < 2; ++two)
      for (const larch_tensor* inj : injs) {
        const size_t on = size_t(ROWS * w * 2);
        const larch_tensor xa = f32({ROWS, w}, x), xb = f32({ROWS, w}, x);
        const larch_tensor oa = tensor(LARCH_F16, {ROWS, w}, nullptr, on);
        const larch_tensor ob = tensor(LARCH_F16, {ROWS, w}, nullptr, on);
        OK(larch_hc_post(st, &xa, &y.t, inj));
        if (two) OK(larch_hc_post(st, &xa, &y2.t, inj));
        OK(larch_hc_norm(st, &xa, &wt, EPS, &oa));
        const larch_status r = larch_hc_post_norm(st, &xb, &y.t, two ? &y2.t : nullptr, inj, &wt, EPS, &ob);
        if (gpu_pass && r == LARCH_ERR_UNSUPPORTED) {
          lacking = true;
          continue;
        }
        OK(r);
        CHECK(raw(xa.buf, 2 * on) == raw(xb.buf, 2 * on));
        CHECK(raw(oa.buf, on) == raw(ob.buf, on));
      }
  }
  // mmvq_silu as Qwen 4's down projection (rank 256 + 4 inject columns) at the row counts mmvq's kernels split at,
  // then a 64-wide up projection of its 256 silu columns.
  constexpr int64_t RANK = 256, N = RANK + 4, K = 512, UP = 64;
  for (const larch_dtype q : QUANTS) {
    if (lacks_kernels(dev, st, q)) continue;
    const bytes wd = quant(q, N, K, g), ud = quant(q, UP, RANK, g);
    larch_tensor wq = tensor(q, {N, K}, wd.data(), wd.size()), uq = tensor(q, {UP, RANK}, ud.data(), ud.size());
    wq.stride[0] = K / block_of(q);  // in blocks
    uq.stride[0] = RANK / block_of(q);
    for (const int64_t m : {1, 2, 3, 5, 8, 9, 16}) {
      const bytes xd = halves(size_t(m * K), g, -4);
      const size_t on = size_t(m * N * 2), un = size_t(m * UP * 2);
      const larch_tensor x = tensor(LARCH_F16, {m, K}, xd.data(), xd.size()),
                         oa = tensor(LARCH_F16, {m, N}, nullptr, on), ob = tensor(LARCH_F16, {m, N}, nullptr, on);
      OK(larch_mmvq(st, &wq, &x, nullptr, &oa));
      larch_tensor lo = oa;
      lo.shape[1] = RANK;
      OK(larch_silu(st, &lo, &lo));
      const larch_status r = larch_mmvq_silu(st, &wq, &x, uint32_t(RANK), &ob);
      if (gpu_pass && r == LARCH_ERR_UNSUPPORTED) {  // Metal's from 3 rows, where mmvq's matrix tile may store
        ++refused;
        continue;
      }
      OK(r);
      const std::vector<uint8_t> want = raw(oa.buf, on), got = raw(ob.buf, on);
      if (got != want) std::fprintf(stderr, "mmvq_silu: %s, %lld rows: not mmvq then silu\n", DTYPE[q], (long long)m);
      CHECK(got == want);
      std::vector<uint8_t> packed;
      for (int64_t r0 = 0; r0 < m; ++r0)
        packed.insert(packed.end(), got.begin() + r0 * N * 2, got.begin() + (r0 * N + RANK) * 2);
      larch_tensor in_place = ob;
      in_place.shape[1] = RANK;
      const larch_tensor copy = tensor(LARCH_F16, {m, RANK}, packed.data(), packed.size()),
                         ua = tensor(LARCH_F16, {m, UP}, nullptr, un), ub = tensor(LARCH_F16, {m, UP}, nullptr, un);
      OK(larch_mmvq(st, &uq, &copy, nullptr, &ua));
      OK(larch_mmvq(st, &uq, &in_place, nullptr, &ub));
      CHECK(raw(ua.buf, un) == raw(ub.buf, un));
    }
  }
  if (lacking) std::printf("qwen4: hc_post_norm answers UNSUPPORTED on this GPU: NOT RUN there\n");
  if (refused) std::printf("qwen4: mmvq_silu answered UNSUPPORTED at %d shapes on this GPU: NOT RUN there\n", refused);
}

static void run_all() {
  outputs.clear();
  fused_mix_steps();
  hyper_connections();
  ngram_gate();
  sparse_attention();
  sparse_attention_prefill();
  sparse_attention_located();
}

int main() {
  OK(larch_device_open(-1, &dev));
  OK(larch_stream_create(dev, &st));
  run_all();
  const std::vector<std::vector<float>> ref = outputs;
  int32_t gpus = 0;
  larch_device* gpu = nullptr;
  OK(larch_device_count(&gpus));
  if (gpus > 0) OK(larch_device_open(0, &gpu));
  if (gpu) {
    larch_device_props props{};
    OK(larch_device_props_get(gpu, &props));
    larch_device* ref_dev = dev;
    larch_stream* ref_st = st;
    dev = gpu;
    OK(larch_stream_create(dev, &st));
    // HIP lacks the ops and answers UNSUPPORTED: probe with silu. From CUDA or Metal, which have them, it is a failure.
    const larch_tensor x = tensor(LARCH_F16, {1, 8}, nullptr, 16);
    if (props.backend == LARCH_BACKEND_HIP && larch_silu(st, &x, &x) == LARCH_ERR_UNSUPPORTED) {
      std::printf("qwen4: GPU 0 (%s) lacks the Qwen 4 ops: NOT RUN there\n", props.name);
    } else {
      gpu_pass = true;
      run_all();
      gpu_pass = false;
      CHECK(outputs.size() == ref.size());
      for (size_t i = 0; i < outputs.size() && i < ref.size(); ++i) {
        std::vector<double> want(ref[i].begin(), ref[i].end());
        const int bad = count_off(outputs[i], want, GPU_TOL);
        if (bad) std::fprintf(stderr, "qwen4: GPU output %zu: %d values off the reference\n", i, bad);
        CHECK(bad == 0);
      }
      std::printf("qwen4: GPU 0 (%s)\n", props.name);
    }
    larch_stream_destroy(st);
    st = ref_st;
    dev = ref_dev;
  }
  for (larch_buffer* b : owned) larch_buffer_free(b);
  larch_stream_destroy(st);
  if (gpu) larch_device_close(gpu);
  larch_device_close(dev);
  std::printf("qwen4: %d failures\n", failures);
  return failures ? 1 : 0;
}
