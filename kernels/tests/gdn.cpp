// Gated DeltaNet on the CPU reference, then (gdn_gpu) on GPU 0 where it is CUDA: both ops against larch.h's
// definitions in double, then what draft rollback and chunked prefill rely on, bit for bit: a sequence split over
// calls gives the outputs and state of one call, and a snapshot is the live state after its row. Then the checks the
// ops add (the ones on device values on the reference only: a GPU never reads them). On CUDA, the same rules at the
// 35B's layer shape. On Metal, the tree entries alone (each tree row is its branch run alone, bit for bit) and the
// fold entries (a late fold is the fold, then the rows).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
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
#define BAD(call) CHECK((call) == LARCH_ERR_INVALID_ARG)

// One layer group of 4 slots in layer 1 of 2: kernel 4, 2 k heads and 4 v heads of 4, so 32 channels; v head
// h reads q and k head h % 2 (tiled), not h / 2.
constexpr int64_t KH = 2, VH = 4, HD = 4, CH = (2 * KH + VH) * HD, KERN = 4, SLOTS = 4;
constexpr int64_t CONV = (KERN - 1) * CH, SSM = VH * HD * HD;  // elements per slot

static larch_device* dev;
static larch_stream* st;
static bool reference = true;  // dev is the CPU reference, which also checks the device values
static std::vector<larch_buffer*> owned;
static rng g(11);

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
static larch_tensor f32(std::vector<int64_t> shape, const std::vector<float>& v) {
  return tensor(LARCH_F32, shape, v.data(), v.size() * 4);
}
static larch_tensor i32(std::vector<int64_t> shape, const std::vector<int32_t>& v) {
  return tensor(LARCH_I32, shape, v.data(), v.size() * 4);
}
static bytes fetch(larch_buffer* b, size_t n) {
  bytes v(n);
  OK(larch_download(st, b, 0, v.data(), n));
  OK(larch_stream_sync(st));
  return v;
}
static float half(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  const int e = h >> 10 & 31, m = h & 1023;
  const float v = e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24);  // finite halves only
  return h & 0x8000 ? -v : v;
}
static std::vector<float> uniform(size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = u(g);
  return v;
}
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol * (1 + std::fabs(b)); }

// A state over new buffers holding conv and ssm, both layers.
static larch_gdn_state state(const bytes& conv, const std::vector<float>& ssm) {
  return {buffer(conv.data(), conv.size()), buffer(ssm.data(), ssm.size() * 4), SLOTS, 2, 1, KERN, KH, VH, HD};
}

// Two sequences: A, 3 rows in slot 2, snapshotting after its row 1 into slot 3; B, 2 rows in slot 0.
static const std::vector<int32_t> SLOT = {2, 0}, LEN = {3, 2}, SNAP = {-1, 3, -1, -1, -1};

static void conv() {
  const bytes c0 = halves(size_t(2 * SLOTS * CONV), g), x = halves(5 * CH, g);
  const std::vector<float> w = uniform(CH * KERN, -1, 1);
  larch_gdn_state s = state(c0, std::vector<float>(2 * SLOTS * SSM, 0));
  const larch_tensor xt = tensor(LARCH_F16, {5, CH}, x.data(), x.size()), wt = f32({CH, KERN}, w);
  const larch_tensor sl = i32({2}, SLOT), ln = i32({2}, LEN), sn = i32({5}, SNAP);
  const larch_tensor out = tensor(LARCH_F16, {5, CH}, nullptr, 5 * CH * 2);
  OK(larch_gdn_conv(st, &xt, &wt, &s, &sl, &ln, &sn, &out));
  const bytes o = fetch(out.buf, 5 * CH * 2), c1 = fetch(s.conv, c0.size());
  // inputs[t] of a sequence: its slot's 3 conv rows, then its rows of x (as bytes of halves).
  const auto layer1 = [&](const bytes& c, int32_t slot) { return &c[size_t(((SLOTS + slot) * CONV) * 2)]; };
  for (int seq = 0, r0 = 0; seq < 2; r0 += LEN[size_t(seq)], ++seq) {
    std::vector<const uint8_t*> in;
    for (int64_t t = 0; t < KERN - 1; ++t) in.push_back(layer1(c0, SLOT[size_t(seq)]) + t * CH * 2);
    for (int t = 0; t < LEN[size_t(seq)]; ++t) in.push_back(&x[size_t((r0 + t) * CH * 2)]);
    for (int t = 0; t < LEN[size_t(seq)]; ++t)
      for (int64_t c = 0; c < CH; ++c) {
        double sum = 0;
        for (int64_t i = 0; i < KERN; ++i) sum += double(w[size_t(c * KERN + i)]) * half(in[size_t(t + i)] + c * 2);
        CHECK(near(half(&o[size_t(((r0 + t) * CH + c) * 2)]), sum / (1 + std::exp(-sum)), 2e-3));
      }
    // The live slot holds the last 3 inputs; A's snapshot the 3 before its row 2.
    for (int64_t t = 0; t < KERN - 1; ++t) {
      CHECK(std::memcmp(layer1(c1, SLOT[size_t(seq)]) + t * CH * 2, in[size_t(LEN[size_t(seq)] + t)], CH * 2) == 0);
      if (seq == 0) CHECK(std::memcmp(layer1(c1, 3) + t * CH * 2, in[size_t(2 + t)], CH * 2) == 0);
    }
  }
  CHECK(std::memcmp(layer1(c1, 1), layer1(c0, 1), CONV * 2) == 0);  // a slot nobody named
  CHECK(std::memcmp(c1.data(), c0.data(), SLOTS * CONV * 2) == 0);   // layer 0

  // A in one call, and in two (row 0, then rows 1 and 2), from the same state.
  larch_gdn_state one = state(c0, std::vector<float>(2 * SLOTS * SSM, 0)),
                   two = state(c0, std::vector<float>(2 * SLOTS * SSM, 0));
  const larch_tensor a = tensor(LARCH_F16, {3, CH}, x.data(), 3 * CH * 2), s2 = i32({1}, {2});
  larch_tensor a0 = a, a12 = a;
  a0.shape[0] = 1;
  a12.shape[0] = 2;
  a12.offset = CH * 2;
  const larch_tensor l3 = i32({1}, {3}), l1 = i32({1}, {1}), l2 = i32({1}, {2});
  const larch_tensor o3 = tensor(LARCH_F16, {3, CH}, nullptr, 3 * CH * 2),
                      q3 = tensor(LARCH_F16, {3, CH}, nullptr, 3 * CH * 2);
  larch_tensor p0 = q3, p12 = q3;
  p0.shape[0] = 1;
  p12.shape[0] = 2;
  p12.offset = CH * 2;
  OK(larch_gdn_conv(st, &a, &wt, &one, &s2, &l3, nullptr, &o3));
  OK(larch_gdn_conv(st, &a0, &wt, &two, &s2, &l1, nullptr, &p0));
  OK(larch_gdn_conv(st, &a12, &wt, &two, &s2, &l2, nullptr, &p12));
  CHECK(fetch(o3.buf, 3 * CH * 2) == fetch(q3.buf, 3 * CH * 2));
  CHECK(fetch(one.conv, c0.size()) == fetch(two.conv, c0.size()));
}

// out and the final M of each sequence by larch.h's definition, in double; M is [slot][head][j][i].
static void delta_rule_by_definition(const bytes& qkv, const std::vector<float>& alpha, const std::vector<float>& beta,
                                     const std::vector<float>& dt, const std::vector<float>& a, double eps,
                                     std::vector<double>& m, std::vector<double>& out, std::vector<double>& snap) {
  for (int seq = 0, r = 0; seq < 2; ++seq)
    for (int t = 0; t < LEN[size_t(seq)]; ++t, ++r) {
      for (int64_t h = 0; h < VH; ++h) {
        const auto unit = [&](int64_t head) {  // q or k head, times 1 / sqrt(its sum of squares + eps)
          std::vector<double> v(HD);
          double ss = 0;
          for (int64_t i = 0; i < HD; ++i)
            ss += (v[size_t(i)] = half(&qkv[size_t((r * CH + head * HD + i) * 2)])) * v[size_t(i)];
          for (double& e : v) e /= std::sqrt(ss + eps);
          return v;
        };
        const std::vector<double> q = unit(h % KH), k = unit(KH + h % KH);
        const double x = double(alpha[size_t(r * VH + h)]) + dt[size_t(h)];
        const double gate = std::exp((x > 20 ? x : std::log1p(std::exp(x))) * a[size_t(h)]);
        const double b = 1 / (1 + std::exp(-double(beta[size_t(r * VH + h)])));
        double* mh = &m[size_t(((SLOT[size_t(seq)] * VH) + h) * HD * HD)];
        for (int64_t i = 0; i < HD * HD; ++i) mh[i] *= gate;
        for (int64_t j = 0; j < HD; ++j) {
          double mk = 0;
          for (int64_t i = 0; i < HD; ++i) mk += mh[j * HD + i] * k[size_t(i)];
          const double d = b * (half(&qkv[size_t((r * CH + (2 * KH + h) * HD + j) * 2)]) - mk);
          for (int64_t i = 0; i < HD; ++i) mh[j * HD + i] += d * k[size_t(i)];
        }
        for (int64_t j = 0; j < HD; ++j) {
          double mq = 0;
          for (int64_t i = 0; i < HD; ++i) mq += mh[j * HD + i] * q[size_t(i)];
          out[size_t(r * VH * HD + h * HD + j)] = mq / std::sqrt(double(HD));
        }
      }
      if (SNAP[size_t(r)] >= 0) std::copy_n(&m[size_t(SLOT[size_t(seq)] * SSM)], SSM, snap.begin());
    }
}

static void delta_rule() {
  const bytes qkv = halves(5 * CH, g);
  const std::vector<float> m0 = uniform(size_t(2 * SLOTS * SSM), -0.5f, 0.5f), alpha = uniform(5 * VH, -4, 8);
  const std::vector<float> beta = uniform(5 * VH, -2, 2), dt = uniform(VH, -1, 1);
  std::vector<float> a = uniform(VH, -1, 1);
  for (float& e : a) e = -std::exp(e);
  const larch_tensor qt = tensor(LARCH_F16, {5, CH}, qkv.data(), qkv.size()), at = f32({5, VH}, alpha);
  const larch_tensor bt = f32({5, VH}, beta), dtt = f32({VH}, dt), aa = f32({VH}, a);
  const larch_tensor sl = i32({2}, SLOT), ln = i32({2}, LEN), sn = i32({5}, SNAP);
  const larch_tensor out = tensor(LARCH_F16, {5, VH * HD}, nullptr, 5 * VH * HD * 2);
  larch_gdn_state s = state(bytes(size_t(2 * SLOTS * CONV * 2), 0), m0);
  OK(larch_gdn(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &sn, &out));
  const bytes o = fetch(out.buf, 5 * VH * HD * 2), m1b = fetch(s.ssm, m0.size() * 4);
  std::vector<float> m1(m0.size());
  std::memcpy(m1.data(), m1b.data(), m1b.size());

  std::vector<double> m(&m0[SLOTS * SSM], &m0[SLOTS * SSM] + SLOTS * SSM), want(5 * VH * HD), snap(SSM);
  delta_rule_by_definition(qkv, alpha, beta, dt, a, 1e-6, m, want, snap);
  for (int64_t i = 0; i < 5 * VH * HD; ++i) CHECK(near(half(&o[size_t(i * 2)]), want[size_t(i)], 2e-3));
  for (const int32_t slot : SLOT)
    for (int64_t i = 0; i < SSM; ++i)
      CHECK(near(m1[size_t((SLOTS + slot) * SSM + i)], m[size_t(slot * SSM + i)], 1e-5));
  for (int64_t i = 0; i < SSM; ++i) CHECK(near(m1[size_t((SLOTS + 3) * SSM + i)], snap[size_t(i)], 1e-5));
  for (int64_t i = 0; i < SSM; ++i) CHECK(m1[size_t((SLOTS + 1) * SSM + i)] == m0[size_t((SLOTS + 1) * SSM + i)]);
  CHECK(std::memcmp(m1.data(), m0.data(), SLOTS * SSM * 4) == 0);  // layer 0

  // A in one call with its snapshot after row 0, and row by row from the same state: the snapshot is the
  // state after row 0 alone, and both runs end alike.
  larch_gdn_state one = state(bytes(size_t(2 * SLOTS * CONV * 2), 0), m0),
                   two = state(bytes(size_t(2 * SLOTS * CONV * 2), 0), m0);
  const larch_tensor s2 = i32({1}, {2}), l3 = i32({1}, {3}), l1 = i32({1}, {1}), snap0 = i32({3}, {3, -1, -1});
  const larch_tensor o3 = tensor(LARCH_F16, {3, VH * HD}, nullptr, 3 * VH * HD * 2);
  const larch_tensor o1 = tensor(LARCH_F16, {3, VH * HD}, nullptr, 3 * VH * HD * 2);
  larch_tensor q03 = qt, a03 = at, b03 = bt;  // A's rows
  for (larch_tensor* x : {&q03, &a03, &b03}) x->shape[0] = 3;
  OK(larch_gdn(st, &q03, &a03, &b03, &dtt, &aa, 1e-6f, &one, &s2, &l3, &snap0, &o3));
  for (int64_t r = 0; r < 3; ++r) {
    larch_tensor qr = qt, ar = at, br = bt, orow = o1;
    for (larch_tensor* x : {&qr, &ar, &br, &orow}) x->shape[0] = 1;
    qr.offset = uint64_t(r * CH * 2);
    ar.offset = br.offset = uint64_t(r * VH * 4);
    orow.offset = uint64_t(r * VH * HD * 2);
    OK(larch_gdn(st, &qr, &ar, &br, &dtt, &aa, 1e-6f, &two, &s2, &l1, nullptr, &orow));
    if (r == 0) {
      const bytes live = fetch(two.ssm, m0.size() * 4), whole = fetch(one.ssm, m0.size() * 4);
      CHECK(std::memcmp(&live[size_t((SLOTS + 2) * SSM * 4)], &whole[size_t((SLOTS + 3) * SSM * 4)], SSM * 4) == 0);
    }
  }
  CHECK(fetch(o3.buf, 3 * VH * HD * 2) == fetch(o1.buf, 3 * VH * HD * 2));
  const bytes e1 = fetch(one.ssm, m0.size() * 4), e2 = fetch(two.ssm, m0.size() * 4);
  CHECK(std::memcmp(&e1[size_t((SLOTS + 2) * SSM * 4)], &e2[size_t((SLOTS + 2) * SSM * 4)], SSM * 4) == 0);

  // One thing wrong per call: a slot named twice (live and live, live and snapshot), a slot out of range, q_lens
  // not summing to the rows, a negative q_len, a negative eps, and x of the wrong width.
  if (reference)  // the first five are wrong only in device values
    for (const auto& [slots, lens, snaps] :
         {std::tuple<std::vector<int32_t>, std::vector<int32_t>, std::vector<int32_t>>{{2, 2}, LEN, SNAP},
          {SLOT, LEN, {-1, 2, -1, -1, -1}},
          {{2, 4}, LEN, SNAP},
          {SLOT, {3, 1}, SNAP},
          {SLOT, {-1, 6}, SNAP}}) {
      const larch_tensor bs = i32({2}, slots), bl = i32({2}, lens), bn = i32({5}, snaps);
      BAD(larch_gdn(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &bs, &bl, &bn, &out));
      const larch_tensor xw = f32({CH, KERN}, uniform(CH * KERN, -1, 1)),
                          co = tensor(LARCH_F16, {5, CH}, nullptr, 5 * CH * 2);
      BAD(larch_gdn_conv(st, &qt, &xw, &s, &bs, &bl, &bn, &co));
    }
  BAD(larch_gdn(st, &qt, &at, &bt, &dtt, &aa, -1e-6f, &s, &sl, &ln, &sn, &out));
  const larch_tensor narrow = tensor(LARCH_F16, {5, CH - 4}, qkv.data(), size_t(5 * (CH - 4) * 2));
  BAD(larch_gdn(st, &narrow, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &sn, &out));
}

// A layer of KH k heads and VH v heads of HD (4 taps) on one sequence of R rows in slot 0, snapshotting after rows
// 0, 15, 16 and 32 (the staging edges of CUDA's gdn) into slots 1-4. The 35B's is 16, 32, 128; head_dim 64 and 256
// are the other two instantiations of gdn_k (E = 2 and 8), HD 4 above the first. ops.cpp checks these shapes
// against the reference; here, the bits draft rollback relies on.
namespace big {
constexpr int64_t KERN = 4, SLOTS = 5, R = 33;
static const int32_t SNAP_AT[] = {0, 15, 16, 32};

// The layer on dev: the same inputs and starting state for every instance, the outputs of every row.
struct layer {
  larch_tensor x, w, qkv, alpha, beta, dt, a, conv_out, out;
  larch_gdn_state s;
  int64_t kh, vh, hd, ch, conv, ssm;
  layer(int64_t kh_, int64_t vh_, int64_t hd_)
      : kh(kh_), vh(vh_), hd(hd_), ch((2 * kh_ + vh_) * hd_), conv((KERN - 1) * ch), ssm(vh_ * hd_ * hd_) {
    g.seed(35);  // the same inputs for every instance
    const size_t CH = size_t(ch), VH = size_t(vh);
    const bytes xs = halves(R * CH, g), qs = halves(R * CH, g), cs = halves(size_t(2 * SLOTS * conv), g);
    x = tensor(LARCH_F16, {R, ch}, xs.data(), xs.size());
    w = f32({ch, KERN}, uniform(CH * KERN, -1, 1));
    qkv = tensor(LARCH_F16, {R, ch}, qs.data(), qs.size());
    alpha = f32({R, vh}, uniform(R * VH, -3, 3));
    beta = f32({R, vh}, uniform(R * VH, -3, 3));
    dt = f32({vh}, uniform(VH, -1, 1));
    a = f32({vh}, uniform(VH, -2, -0.05f));  // as ops.cpp
    const std::vector<float> ms = uniform(size_t(2 * SLOTS * ssm), -0.5f, 0.5f);
    conv_out = tensor(LARCH_F16, {R, ch}, nullptr, size_t(R * ch * 2));
    out = tensor(LARCH_F16, {R, vh * hd}, nullptr, size_t(R * vh * hd * 2));
    s = {buffer(cs.data(), cs.size()), buffer(ms.data(), ms.size() * 4), SLOTS, 2, 1, KERN, uint32_t(kh),
         uint32_t(vh), uint32_t(hd)};
  }
  // Rows [r0, r0 + n) as one call of each op, with the snapshots that fall in them.
  void call(int64_t r0, int64_t n) {
    std::vector<int32_t> snaps(size_t(n), -1);
    for (int i = 0; i < 4; ++i)
      if (SNAP_AT[i] >= r0 && SNAP_AT[i] < r0 + n) snaps[size_t(SNAP_AT[i] - r0)] = 1 + i;
    const auto rows = [&](larch_tensor t) {
      t.offset += uint64_t(r0 * t.stride[0]) * (t.dtype == LARCH_F16 ? 2 : 4);
      t.shape[0] = n;
      return t;
    };
    const larch_tensor xr = rows(x), cr = rows(conv_out), qr = rows(qkv), ar = rows(alpha), br = rows(beta),
                        orow = rows(out), sl = i32({1}, {0}), ln = i32({1}, {int32_t(n)}), sn = i32({n}, snaps);
    OK(larch_gdn_conv(st, &xr, &w, &s, &sl, &ln, &sn, &cr));
    OK(larch_gdn(st, &qr, &ar, &br, &dt, &a, 1e-6f, &s, &sl, &ln, &sn, &orow));
  }
  // Slot `slot` of layer 1: its conv rows, then its delta-rule matrices, as bytes.
  bytes slot(int32_t slot) {
    const bytes c = fetch(s.conv, size_t(2 * SLOTS * conv * 2)), m = fetch(s.ssm, size_t(2 * SLOTS * ssm * 4));
    const uint8_t *cp = c.data() + (SLOTS + slot) * conv * 2, *mp = m.data() + (SLOTS + slot) * ssm * 4;
    bytes v(cp, cp + conv * 2);
    v.insert(v.end(), mp, mp + ssm * 4);
    return v;
  }
  bytes outputs() {
    bytes v = fetch(conv_out.buf, size_t(R * ch * 2)), o = fetch(out.buf, size_t(R * vh * hd * 2));
    v.insert(v.end(), o.begin(), o.end());
    return v;
  }
};

// One call, row by row (each snapshot equal to the live state after its row), and a 5-row check span then the
// rest: the same outputs and state, bit for bit.
static void rollback_bits(int64_t kh, int64_t vh, int64_t hd) {
  layer one(kh, vh, hd), steps(kh, vh, hd), span(kh, vh, hd);
  one.call(0, R);
  span.call(0, 5);
  span.call(5, R - 5);
  for (int64_t r = 0; r < R; ++r) {
    steps.call(r, 1);
    for (int i = 0; i < 4; ++i)
      if (SNAP_AT[i] == r) CHECK(steps.slot(0) == one.slot(1 + i));
  }
  const bytes outs = one.outputs(), live = one.slot(0);
  CHECK(steps.outputs() == outs);
  CHECK(steps.slot(0) == live);
  CHECK(span.outputs() == outs);
  CHECK(span.slot(0) == live);
  for (int i = 1; i <= 4; ++i) CHECK(span.slot(i) == one.slot(i));
}
}  // namespace big

// Snapshot slots of all -1 and no snapshot tensor at all: the same computation, bit for bit, for both ops (a guessing
// hybrid's captured step always passes the tensor, and a step that takes no snapshot writes it all -1).
static void minus_one_snaps_are_no_snaps() {
  const bytes c0 = halves(size_t(2 * SLOTS * CONV), g), x = halves(5 * CH, g), qkv = halves(5 * CH, g);
  const std::vector<float> w = uniform(CH * KERN, -1, 1), m0 = uniform(2 * SLOTS * SSM, -1, 1);
  const std::vector<float> alpha = uniform(5 * VH, -2, 2), beta = uniform(5 * VH, -2, 2), dt = uniform(VH, -1, 1),
                           a = uniform(VH, -1, 1);
  const larch_tensor xt = tensor(LARCH_F16, {5, CH}, x.data(), x.size()), wt = f32({CH, KERN}, w);
  const larch_tensor qt = tensor(LARCH_F16, {5, CH}, qkv.data(), qkv.size()), at = f32({5, VH}, alpha),
                      bt = f32({5, VH}, beta), dtt = f32({VH}, dt), aa = f32({VH}, a);
  const larch_tensor sl = i32({2}, SLOT), ln = i32({2}, LEN), none = i32({5}, {-1, -1, -1, -1, -1});
  const auto run = [&](const larch_tensor* snaps) {
    larch_gdn_state s = state(c0, m0);
    const larch_tensor co = tensor(LARCH_F16, {5, CH}, nullptr, 5 * CH * 2),
                        out = tensor(LARCH_F16, {5, VH * HD}, nullptr, 5 * VH * HD * 2);
    OK(larch_gdn_conv(st, &xt, &wt, &s, &sl, &ln, snaps, &co));
    OK(larch_gdn(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, snaps, &out));
    bytes r = fetch(co.buf, 5 * CH * 2), o = fetch(out.buf, 5 * VH * HD * 2), c = fetch(s.conv, c0.size()),
          m = fetch(s.ssm, m0.size() * 4);
    r.insert(r.end(), o.begin(), o.end());
    r.insert(r.end(), c.begin(), c.end());
    r.insert(r.end(), m.begin(), m.end());
    return r;
  };
  CHECK(run(nullptr) == run(&none));
}

// The tree entries: a sequence A of 6 rows in slot 2 as a tree (rows 1 and 3 children of the root, 2 and 5 of
// row 1, 4 of row 3) beside a chain B of 2 rows in slot 0. Every row's outputs equal both ops on that row's branch
// alone, from the same state, bit for bit. Without keeps every slot keeps its state; a kept row leaves its slot the
// state its branch alone leaves. Parents of a chain give the ops' outputs, and with each last row kept their state.
// Then the checks the tree entries add. On a GPU (Metal), at the given layer shape.
static void tree_is_its_branches(int64_t KH, int64_t VH, int64_t HD) {
  constexpr int64_t R = 8;
  const int64_t CH = (2 * KH + VH) * HD, CONV = (KERN - 1) * CH, SSM = VH * HD * HD;
  // A state over new buffers holding conv and ssm, both layers, of this shape.
  const auto state = [&](const bytes& conv, const std::vector<float>& ssm) {
    return larch_gdn_state{buffer(conv.data(), conv.size()), buffer(ssm.data(), ssm.size() * 4), SLOTS, 2, 1, KERN,
                           uint32_t(KH), uint32_t(VH), uint32_t(HD)};
  };
  const std::vector<int32_t> slot = {2, 0}, len = {6, 2};
  const std::vector<int32_t> parent = {-1, 0, 1, 0, 3, 1, -1, 0}, chain = {-1, 0, 1, 2, 3, 4, -1, 0};
  const bytes c0 = halves(size_t(2 * SLOTS * CONV), g), x = halves(size_t(R * CH), g), qkv = halves(size_t(R * CH), g);
  const std::vector<float> w = uniform(size_t(CH * KERN), -1, 1), m0 = uniform(size_t(2 * SLOTS * SSM), -0.5f, 0.5f);
  const std::vector<float> alpha = uniform(size_t(R * VH), -3, 3), beta = uniform(size_t(R * VH), -2, 2),
                           dt = uniform(size_t(VH), -1, 1);
  std::vector<float> a = uniform(size_t(VH), -1, 1);
  for (float& e : a) e = -std::exp(e);
  const larch_tensor wt = f32({CH, KERN}, w), dtt = f32({VH}, dt), aa = f32({VH}, a);
  struct result {
    bytes conv_out, out, conv, ssm;
  };
  // Rows `rows` (indices into the inputs above) as sequences of `lens` in `slots`, through one call of each op:
  // the tree entries with `parents`, else the ops themselves.
  const auto run = [&](const std::vector<int64_t>& rows, const std::vector<int32_t>& slots,
                       const std::vector<int32_t>& lens, const std::vector<int32_t>* parents,
                       const std::vector<int32_t>* keeps = nullptr) {
    const int64_t n = int64_t(rows.size());
    bytes xs, qs;
    std::vector<float> as, bs;
    for (const int64_t r : rows) {
      xs.insert(xs.end(), &x[size_t(r * CH * 2)], &x[size_t((r + 1) * CH * 2)]);
      qs.insert(qs.end(), &qkv[size_t(r * CH * 2)], &qkv[size_t((r + 1) * CH * 2)]);
      as.insert(as.end(), &alpha[size_t(r * VH)], &alpha[size_t((r + 1) * VH)]);
      bs.insert(bs.end(), &beta[size_t(r * VH)], &beta[size_t((r + 1) * VH)]);
    }
    larch_gdn_state s = state(c0, m0);
    const larch_tensor xt = tensor(LARCH_F16, {n, CH}, xs.data(), xs.size()),
                       qt = tensor(LARCH_F16, {n, CH}, qs.data(), qs.size()), at = f32({n, VH}, as),
                       bt = f32({n, VH}, bs), sl = i32({int64_t(slots.size())}, slots),
                       ln = i32({int64_t(lens.size())}, lens);
    const larch_tensor co = tensor(LARCH_F16, {n, CH}, nullptr, size_t(n * CH * 2)),
                       out = tensor(LARCH_F16, {n, VH * HD}, nullptr, size_t(n * VH * HD * 2));
    if (parents) {
      const larch_tensor pa = i32({n}, *parents);
      larch_tensor kp{};
      if (keeps) kp = i32({int64_t(keeps->size())}, *keeps);
      OK(larch_gdn_conv_tree(st, &xt, &wt, &s, &sl, &ln, &pa, keeps ? &kp : nullptr, &co));
      OK(larch_gdn_tree(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pa, keeps ? &kp : nullptr, &out));
    } else {
      OK(larch_gdn_conv(st, &xt, &wt, &s, &sl, &ln, nullptr, &co));
      OK(larch_gdn(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, nullptr, &out));
    }
    return result{fetch(co.buf, size_t(n * CH * 2)), fetch(out.buf, size_t(n * VH * HD * 2)),
                  fetch(s.conv, c0.size()), fetch(s.ssm, m0.size() * 4)};
  };
  const auto row = [](const bytes& b, int64_t r, int64_t width) {
    return bytes(&b[size_t(r * width * 2)], &b[size_t((r + 1) * width * 2)]);
  };
  // Slot `slot`'s layer-1 state of a result, as bytes: conv rows, then the matrices.
  const auto of = [&](const result& r, int32_t slot) {
    bytes v(&r.conv[size_t((SLOTS + slot) * CONV * 2)], &r.conv[size_t((SLOTS + slot + 1) * CONV * 2)]);
    v.insert(v.end(), &r.ssm[size_t((SLOTS + slot) * SSM * 4)], &r.ssm[size_t((SLOTS + slot + 1) * SSM * 4)]);
    return v;
  };
  const std::vector<int64_t> all = {0, 1, 2, 3, 4, 5, 6, 7};
  const result tree = run(all, slot, len, &parent);
  const bytes m0b(reinterpret_cast<const uint8_t*>(m0.data()), reinterpret_cast<const uint8_t*>(m0.data() + m0.size()));
  CHECK(tree.conv == c0 && tree.ssm == m0b);
  // B, a chain beside A, as the ops alone.
  const result b = run({6, 7}, {0}, {2}, nullptr);
  CHECK(row(b.conv_out, 1, CH) == row(tree.conv_out, 7, CH) && row(b.out, 1, VH * HD) == row(tree.out, 7, VH * HD));
  // Each row of A along its branch, alone: its last row's outputs, and its state where that row is kept (beside B's
  // last row kept, and B's first).
  const std::vector<std::vector<int64_t>> branches = {{0}, {0, 1}, {0, 1, 2}, {0, 3}, {0, 3, 4}, {0, 1, 5}};
  const result b1 = run({6}, {0}, {1}, nullptr);
  for (size_t t = 0; t < branches.size(); ++t) {
    const std::vector<int64_t>& br = branches[t];
    const result alone = run(br, {2}, {int32_t(br.size())}, nullptr);
    const int64_t last = int64_t(br.size()) - 1;
    CHECK(row(alone.conv_out, last, CH) == row(tree.conv_out, int64_t(t), CH));
    CHECK(row(alone.out, last, VH * HD) == row(tree.out, int64_t(t), VH * HD));
    const std::vector<int32_t> keeps = {int32_t(t), int32_t(t % 2)};
    const result kept = run(all, slot, len, &parent, &keeps);
    CHECK(kept.conv_out == tree.conv_out && kept.out == tree.out);
    CHECK(of(kept, 2) == of(alone, 2) && of(kept, 0) == of(t % 2 ? b : b1, 0));
  }
  // Keeps of -1 leave the state; a chain's parents with its last rows kept are the ops, every byte.
  const std::vector<int32_t> none = {-1, -1}, lasts = {5, 1};
  const result unkept = run(all, slot, len, &parent, &none);
  CHECK(unkept.out == tree.out && unkept.conv == c0 && unkept.ssm == m0b);
  const result line = run(all, slot, len, &chain), ops = run(all, slot, len, nullptr);
  CHECK(line.conv_out == ops.conv_out && line.out == ops.out && line.conv == c0 && line.ssm == m0b);
  const result whole = run(all, slot, len, &chain, &lasts);
  CHECK(whole.conv_out == ops.conv_out && whole.out == ops.out && whole.conv == ops.conv && whole.ssm == ops.ssm);

  // Parents: of the wrong dtype, length or rank, or null (every device), and in device values (the reference): a
  // row's parent at or past itself, or below -1.
  larch_gdn_state s = state(c0, m0);
  const larch_tensor xt = tensor(LARCH_F16, {R, CH}, x.data(), x.size()), at = f32({R, VH}, alpha),
                     bt = f32({R, VH}, beta), sl = i32({2}, slot), ln = i32({2}, len),
                     co = tensor(LARCH_F16, {R, CH}, nullptr, size_t(R * CH * 2)),
                     out = tensor(LARCH_F16, {R, VH * HD}, nullptr, size_t(R * VH * HD * 2));
  std::vector<larch_tensor> bad = {f32({R}, std::vector<float>(R, 0)), i32({R - 1}, {-1, 0, 1, 0, 3, 1, -1}),
                                   i32({R, 1}, parent)};
  if (reference)
    for (const std::vector<int32_t>& p : {std::vector<int32_t>{-1, 1, 1, 0, 3, 1, -1, 0},
                                          std::vector<int32_t>{-1, 0, 1, 0, 3, 1, -2, 0},
                                          std::vector<int32_t>{-1, 0, 1, 0, 3, 6, -1, 0}})
      bad.push_back(i32({R}, p));
  const larch_tensor pa = i32({R}, parent);
  for (const larch_tensor& p : bad) {
    BAD(larch_gdn_conv_tree(st, &xt, &wt, &s, &sl, &ln, &p, nullptr, &co));
    BAD(larch_gdn_tree(st, &xt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &p, nullptr, &out));
  }
  BAD(larch_gdn_conv_tree(st, &xt, &wt, &s, &sl, &ln, nullptr, nullptr, &co));
  BAD(larch_gdn_tree(st, &xt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, nullptr, nullptr, &out));
  // Keeps: of the wrong dtype or length (every device), and past or below its sequence's rows (the reference).
  std::vector<larch_tensor> bad_keeps = {f32({2}, {0, 0}), i32({3}, {0, 0, 0})};
  if (reference)
    for (const std::vector<int32_t>& k : {std::vector<int32_t>{6, 0}, std::vector<int32_t>{0, 2},
                                          std::vector<int32_t>{-2, 0}})
      bad_keeps.push_back(i32({2}, k));
  for (const larch_tensor& k : bad_keeps) {
    BAD(larch_gdn_conv_tree(st, &xt, &wt, &s, &sl, &ln, &pa, &k, &co));
    BAD(larch_gdn_tree(st, &xt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pa, &k, &out));
  }
}

// The fold entries (ABI 15): each sequence's pending rows (rows of an earlier step's inputs, in any order) fold into
// its slot, then its rows run as the tree entries run them: bit for bit the tree entries over the pending rows alone
// (a chain a sequence, keeping its last) and then over the rows, the pending rows' conv outputs at their rows of
// pending_out and its other rows untouched. Calls that take each Metal path: chains of up to a chunk beside a fold
// alone (no rows) and a sequence of no pending rows; more pending rows than a chunk beside a draft tree; one row a
// sequence. And larch_fused_gdn_tree_fold (ABI 18) gives the fold entry's call followed by qk_norm and silu_mul by z,
// bit for bit, with the same states. Then the checks the fold entries add.
static void fold_is_its_tree_calls(int64_t KH, int64_t VH, int64_t HD) {
  constexpr int64_t P = 12, R = 8;  // the earlier step's rows, and the most rows of a call
  const int64_t CH = (2 * KH + VH) * HD, CONV = (KERN - 1) * CH, SSM = VH * HD * HD;
  const auto state = [&](const bytes& conv, const std::vector<float>& ssm) {
    return larch_gdn_state{buffer(conv.data(), conv.size()), buffer(ssm.data(), ssm.size() * 4), SLOTS, 2, 1, KERN,
                           uint32_t(KH), uint32_t(VH), uint32_t(HD)};
  };
  const bytes c0 = halves(size_t(2 * SLOTS * CONV), g), px = halves(size_t(P * CH), g),
              po0 = halves(size_t(P * CH), g), x = halves(size_t(R * CH), g), qkv = halves(size_t(R * CH), g);
  const std::vector<float> w = uniform(size_t(CH * KERN), -1, 1), m0 = uniform(size_t(2 * SLOTS * SSM), -0.5f, 0.5f);
  const std::vector<float> pa = uniform(size_t(P * VH), -3, 3), pb = uniform(size_t(P * VH), -2, 2),
                           alpha = uniform(size_t(R * VH), -3, 3), beta = uniform(size_t(R * VH), -2, 2),
                           dt = uniform(size_t(VH), -1, 1);
  std::vector<float> a = uniform(size_t(VH), -1, 1);
  for (float& e : a) e = -std::exp(e);
  const larch_tensor wt = f32({CH, KERN}, w), dtt = f32({VH}, dt), aa = f32({VH}, a);
  const larch_tensor pxt = tensor(LARCH_F16, {P, CH}, px.data(), px.size()), pat = f32({P, VH}, pa),
                     pbt = f32({P, VH}, pb);
  const bytes zh = halves(size_t(R * VH * HD), g);
  const larch_tensor nwt = f32({HD}, uniform(size_t(HD), 0.5f, 1.5f));
  struct seq {
    int32_t slot;
    std::vector<int32_t> pending, parents;
    int32_t keep;
  };
  struct result {
    bytes pending_out, conv_out, out, conv, ssm;
  };
  const auto first = [](const std::vector<float>& v, int64_t n) {
    return std::vector<float>(v.begin(), v.begin() + n);
  };
  // The sequences' rows (rows 0.. of the inputs above, in order) through one call of each tree entry from state s.
  // fused: the fold call through larch_fused_gdn_tree_fold (out gated by z, normed by nwt).
  const auto rows = [&](larch_gdn_state& s, const std::vector<seq>& seqs, const larch_tensor* pending,
                        bool fused = false) {
    std::vector<int32_t> slots, lens, parents, keeps, plens, prows;
    for (const seq& q : seqs) {
      slots.push_back(q.slot);
      lens.push_back(int32_t(q.parents.size()));
      parents.insert(parents.end(), q.parents.begin(), q.parents.end());
      keeps.push_back(q.keep);
      plens.push_back(int32_t(q.pending.size()));
      prows.insert(prows.end(), q.pending.begin(), q.pending.end());
    }
    const int64_t n = int64_t(parents.size()), seqs_n = int64_t(seqs.size());
    const larch_tensor xt = tensor(LARCH_F16, {n, CH}, x.data(), size_t(n * CH * 2)),
                       qt = tensor(LARCH_F16, {n, CH}, qkv.data(), size_t(n * CH * 2)),
                       at = f32({n, VH}, first(alpha, n * VH)), bt = f32({n, VH}, first(beta, n * VH)),
                       sl = i32({seqs_n}, slots), ln = i32({seqs_n}, lens), pt = i32({n}, parents),
                       kt = i32({seqs_n}, keeps), plt = i32({seqs_n}, plens),
                       prt = i32({int64_t(prows.size())}, prows);
    const larch_tensor co = tensor(LARCH_F16, {n, CH}, nullptr, size_t(n * CH * 2)),
                       out = tensor(LARCH_F16, {n, VH * HD}, nullptr, size_t(n * VH * HD * 2));
    if (pending && fused) {
      const larch_tensor zt = tensor(LARCH_F16, {n, VH * HD}, zh.data(), size_t(n * VH * HD * 2));
      OK(larch_gdn_conv_tree_fold(st, &xt, &wt, &s, &sl, &ln, &pt, &kt, &pxt, &plt, &prt, pending, &co));
      OK(larch_fused_gdn_tree_fold(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, &kt, pending, &pat, &pbt,
                                   &plt, &prt, &nwt, &zt, &out));
    } else if (pending) {
      OK(larch_gdn_conv_tree_fold(st, &xt, &wt, &s, &sl, &ln, &pt, &kt, &pxt, &plt, &prt, pending, &co));
      OK(larch_gdn_tree_fold(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, &kt, pending, &pat, &pbt, &plt,
                             &prt, &out));
    } else {
      OK(larch_gdn_conv_tree(st, &xt, &wt, &s, &sl, &ln, &pt, &kt, &co));
      OK(larch_gdn_tree(st, &qt, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, &kt, &out));
    }
    return std::pair{fetch(co.buf, size_t(n * CH * 2)), fetch(out.buf, size_t(n * VH * HD * 2))};
  };
  // The fold entries' call.
  const auto late = [&](const std::vector<seq>& seqs, bool fused = false) {
    larch_gdn_state s = state(c0, m0);
    const larch_tensor po = tensor(LARCH_F16, {P, CH}, po0.data(), po0.size());
    const auto [conv_out, out] = rows(s, seqs, &po, fused);
    return result{fetch(po.buf, po0.size()), conv_out, out, fetch(s.conv, c0.size()), fetch(s.ssm, m0.size() * 4)};
  };
  // The tree entries over each sequence's pending rows alone, then over the rows.
  const auto twice = [&](const std::vector<seq>& seqs) {
    larch_gdn_state s = state(c0, m0);
    std::vector<int32_t> slots, lens, parents, keeps;
    bytes fx;
    std::vector<float> fa, fb;
    for (const seq& q : seqs)
      if (!q.pending.empty()) {
        slots.push_back(q.slot);
        lens.push_back(int32_t(q.pending.size()));
        keeps.push_back(int32_t(q.pending.size()) - 1);
        for (size_t i = 0; i < q.pending.size(); ++i) {
          const int64_t r = q.pending[i];
          parents.push_back(int32_t(i) - 1);
          fx.insert(fx.end(), &px[size_t(r * CH * 2)], &px[size_t((r + 1) * CH * 2)]);
          fa.insert(fa.end(), &pa[size_t(r * VH)], &pa[size_t((r + 1) * VH)]);
          fb.insert(fb.end(), &pb[size_t(r * VH)], &pb[size_t((r + 1) * VH)]);
        }
      }
    bytes pending_out = po0;
    if (!slots.empty()) {
      const int64_t n = int64_t(parents.size()), seqs_n = int64_t(slots.size());
      const larch_tensor xt = tensor(LARCH_F16, {n, CH}, fx.data(), fx.size()), at = f32({n, VH}, fa),
                         bt = f32({n, VH}, fb), sl = i32({seqs_n}, slots), ln = i32({seqs_n}, lens),
                         pt = i32({n}, parents), kt = i32({seqs_n}, keeps);
      const larch_tensor co = tensor(LARCH_F16, {n, CH}, nullptr, size_t(n * CH * 2)),
                         out = tensor(LARCH_F16, {n, VH * HD}, nullptr, size_t(n * VH * HD * 2));
      OK(larch_gdn_conv_tree(st, &xt, &wt, &s, &sl, &ln, &pt, &kt, &co));
      OK(larch_gdn_tree(st, &co, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, &kt, &out));
      const bytes conv = fetch(co.buf, size_t(n * CH * 2));
      size_t i = 0;
      for (const seq& q : seqs)
        for (const int32_t r : q.pending)
          std::memcpy(&pending_out[size_t(r * CH * 2)], &conv[i++ * size_t(CH * 2)], size_t(CH * 2));
    }
    const auto [conv_out, out] = rows(s, seqs, nullptr);
    return result{pending_out, conv_out, out, fetch(s.conv, c0.size()), fetch(s.ssm, m0.size() * 4)};
  };
  const std::vector<std::vector<seq>> calls = {
      {{2, {3, 4, 7}, {-1, 0, 1}, -1}, {0, {0, 1}, {-1, 0}, 1}, {3, {}, {-1, 0}, -1}, {1, {5}, {}, -1}},
      {{2, {0, 1, 2, 3, 4, 5, 6, 8, 9}, {-1, 0, 0, 2}, 3}, {0, {10, 11}, {-1, 0}, -1}},
      {{2, {7, 3, 11}, {-1}, 0}, {1, {}, {-1}, -1}},
  };
  for (const std::vector<seq>& c : calls) {
    const result l = late(c), t = twice(c);
    CHECK(l.pending_out == t.pending_out);
    CHECK(l.conv_out == t.conv_out && l.out == t.out);
    CHECK(l.conv == t.conv && l.ssm == t.ssm);
    // The fused entry: the same states and conv rows, and out as qk_norm then silu_mul make of the fold's out.
    const result f = late(c, true);
    const int64_t n = int64_t(l.out.size()) / (VH * HD * 2);
    const larch_tensor o2 = tensor(LARCH_F16, {n, VH * HD}, l.out.data(), l.out.size()),
                       zt = tensor(LARCH_F16, {n, VH * HD}, zh.data(), size_t(n * VH * HD * 2)),
                       want = tensor(LARCH_F16, {n, VH * HD}, nullptr, l.out.size());
    const larch_tensor o3 = {o2.buf, 0, LARCH_F16, 3, {n, VH, HD}, {VH * HD, HD, 1}};
    OK(larch_qk_norm(st, &o3, &nwt, 1e-6f));
    OK(larch_silu_mul(st, &zt, &o2, &want));
    CHECK(f.out == fetch(want.buf, l.out.size()));
    CHECK(f.pending_out == l.pending_out && f.conv_out == l.conv_out);
    CHECK(f.conv == l.conv && f.ssm == l.ssm);
  }

  // Pending tensors of the wrong dtype, rank or length (every device), and in device values (the reference): a
  // pending row out of range or named twice, a negative pending_len, and pending_rows not their sum.
  larch_gdn_state s = state(c0, m0);
  const larch_tensor xt = tensor(LARCH_F16, {2, CH}, x.data(), size_t(2 * CH * 2)),
                     at = f32({2, VH}, first(alpha, 2 * VH)), bt = f32({2, VH}, first(beta, 2 * VH)),
                     sl = i32({2}, {2, 0}), ln = i32({2}, {1, 1}), pt = i32({2}, {-1, -1}),
                     plt = i32({2}, {2, 1}), prt = i32({3}, {4, 5, 6}),
                     po = tensor(LARCH_F16, {P, CH}, nullptr, size_t(P * CH * 2)),
                     co = tensor(LARCH_F16, {2, CH}, nullptr, size_t(2 * CH * 2)),
                     out = tensor(LARCH_F16, {2, VH * HD}, nullptr, size_t(2 * VH * HD * 2));
  OK(larch_gdn_conv_tree_fold(st, &xt, &wt, &s, &sl, &ln, &pt, nullptr, &pxt, &plt, &prt, &po, &co));
  OK(larch_gdn_tree_fold(st, &co, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, nullptr, &po, &pat, &pbt, &plt, &prt,
                         &out));
  // The fused entry's own arguments: norm_w not f32 [head_dim], z not f16 out's shape, either NULL.
  {
    const larch_tensor z2 = tensor(LARCH_F16, {2, VH * HD}, zh.data(), size_t(2 * VH * HD * 2)),
                       z1 = tensor(LARCH_F16, {1, VH * HD}, zh.data(), size_t(VH * HD * 2)),
                       zf = f32({2, VH * HD}, std::vector<float>(size_t(2 * VH * HD))),
                       nw1 = f32({HD + 1}, std::vector<float>(size_t(HD + 1), 1.0f));
    for (const larch_tensor* w : {&nw1, &z2, static_cast<const larch_tensor*>(nullptr)})
      BAD(larch_fused_gdn_tree_fold(st, &co, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, nullptr, &po, &pat, &pbt,
                                    &plt, &prt, w, &z2, &out));
    for (const larch_tensor* z : {&z1, &zf, static_cast<const larch_tensor*>(nullptr)})
      BAD(larch_fused_gdn_tree_fold(st, &co, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, nullptr, &po, &pat, &pbt,
                                    &plt, &prt, &nwt, z, &out));
  }
  const auto bad = [&](const larch_tensor& plens, const larch_tensor& prows, const larch_tensor& pin,
                       const larch_tensor& pout, const larch_tensor& palpha) {
    BAD(larch_gdn_conv_tree_fold(st, &xt, &wt, &s, &sl, &ln, &pt, nullptr, &pin, &plens, &prows, &pout, &co));
    BAD(larch_gdn_tree_fold(st, &co, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, nullptr, &pout, &palpha, &pbt,
                            &plens, &prows, &out));
  };
  const larch_tensor po11 = tensor(LARCH_F16, {P - 1, CH}, nullptr, size_t((P - 1) * CH * 2));
  bad(f32({2}, {2, 1}), prt, pxt, po, pat);
  bad(i32({3}, {2, 1, 0}), prt, pxt, po, pat);
  bad(plt, i32({3, 1}, {4, 5, 6}), pxt, po, pat);
  bad(plt, f32({3}, {4, 5, 6}), pxt, po, pat);
  bad(plt, prt, f32({P, CH}, std::vector<float>(size_t(P * CH))), po11, f32({P, 1}, std::vector<float>(P)));
  bad(plt, prt, tensor(LARCH_F16, {P, CH - 1}, nullptr, size_t(P * (CH - 1) * 2)), po11,
      f32({P - 1, VH}, std::vector<float>(size_t((P - 1) * VH))));
  BAD(larch_gdn_conv_tree_fold(st, &xt, &wt, &s, &sl, &ln, &pt, nullptr, &pxt, &plt, &prt, nullptr, &co));
  BAD(larch_gdn_tree_fold(st, &co, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, nullptr, &po, nullptr, &pbt, &plt,
                          &prt, &out));
  if (reference)
    for (const auto& [plens, prows] : {std::pair{std::vector<int32_t>{2, 1}, std::vector<int32_t>{4, 5, 12}},
                                       std::pair{std::vector<int32_t>{2, 1}, std::vector<int32_t>{4, 5, 4}},
                                       std::pair{std::vector<int32_t>{-1, 1}, std::vector<int32_t>{4}},
                                       std::pair{std::vector<int32_t>{2, 1}, std::vector<int32_t>{4, 5, 6, 7}},
                                       std::pair{std::vector<int32_t>{2, 1}, std::vector<int32_t>{4, 5}}}) {
      const larch_tensor l = i32({2}, plens), r = i32({int64_t(prows.size())}, prows);
      BAD(larch_gdn_conv_tree_fold(st, &xt, &wt, &s, &sl, &ln, &pt, nullptr, &pxt, &l, &r, &po, &co));
      BAD(larch_gdn_tree_fold(st, &co, &at, &bt, &dtt, &aa, 1e-6f, &s, &sl, &ln, &pt, nullptr, &po, &pat, &pbt, &l,
                              &r, &out));
    }
}

// The reference, then with LARCH_TEST_GDN_GPU=1 (ctest's gdn_gpu) the same on GPU 0 where it is CUDA, or the tree
// entries where it is Metal (whose gdn takes head_dim from 32 only); any other GPU 0, or none: 77.
int main() {
  OK(larch_device_open(-1, &dev));
  OK(larch_stream_create(dev, &st));
  conv();
  delta_rule();
  minus_one_snaps_are_no_snaps();
  tree_is_its_branches(KH, VH, HD);
  tree_is_its_branches(16, 32, 128);  // the 35B's layer
  fold_is_its_tree_calls(KH, VH, HD);
  fold_is_its_tree_calls(16, 32, 128);
  larch_device *ref = dev, *gpu = nullptr;
  larch_stream* ref_st = st;
  int rc = 0;
  if (const char* e = std::getenv("LARCH_TEST_GDN_GPU"); e && e[0] == '1') {
    // Only a machine without GPUs, or whose GPU 0 is not CUDA, skips: a call that fails on the way is a failure.
    int32_t gpus = 0;
    larch_device_props props{};
    larch_status err = larch_device_count(&gpus);
    if (!err && gpus > 0) err = larch_device_open(0, &gpu);
    if (!err && gpu) err = larch_device_props_get(gpu, &props);
    if (!err && gpu && props.backend == LARCH_BACKEND_METAL) {
      dev = gpu;
      err = larch_stream_create(dev, &st);  // st stays the CPU stream if this fails, so nothing below may run
      if (!err) {
        reference = false;
        tree_is_its_branches(16, 32, 128);
        tree_is_its_branches(2, 4, 64);
        fold_is_its_tree_calls(16, 32, 128);
        fold_is_its_tree_calls(2, 4, 64);
        std::printf("gdn: GPU 0 (%s), tree and fold entries\n", props.name);
      }
    } else if (!err && gpu && props.backend == LARCH_BACKEND_CUDA) {
      dev = gpu;
      err = larch_stream_create(dev, &st);  // st stays the CPU stream if this fails, so nothing below may run
      if (!err) {
        reference = false;
        conv();
        delta_rule();
        minus_one_snaps_are_no_snaps();
        big::rollback_bits(16, 32, 128);
        big::rollback_bits(2, 4, 64);
        big::rollback_bits(2, 4, 256);
        std::printf("gdn: GPU 0 (%s)\n", props.name);
      }
    } else if (!err) {
      std::printf("gdn: GPU 0 absent or neither CUDA nor Metal: NOT RUN\n");
      rc = 77;
    }
    if (err) {
      std::fprintf(stderr, "gdn: GPU 0 setup failed: %s\n", larch_last_error(gpu));
      ++failures;
    }
  }
  for (larch_buffer* b : owned) larch_buffer_free(b);
  if (st != ref_st) larch_stream_destroy(st);
  if (gpu) larch_device_close(gpu);
  larch_stream_destroy(ref_st);
  larch_device_close(ref);
  std::printf("%s (%d failures)\n", failures ? "FAIL" : "ok", failures);
  return failures ? 1 : rc;
}
