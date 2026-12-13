// Dense projections on planes dtypes (LARCH_PL_*, LARCH_METAL_DENSE_PLANES=1) on GPU 0 against the CPU reference on the
// GGUF rows they were repacked from (larch_planes_repack of random valid blocks): mmvq at 1, 2, 3, 8 and 16 rows (the
// column tile at 1 and 2, the matrix tile past them) with f16 out, and f32 out with a bias, the matrix tile's again
// on x in a buffer of 16 rows whose rows past the live ones hold NaN (its padded kernels); quant_gemm at 3, 17, 33 and
// 128 rows (the matrix tile), f16 and f32 out; dequant read back (vv_pl_dequant); and dequant + gemm (a deferred
// dequant's gemm, the prefill tile) at 17, 32, 33, 130, 160 and 300 rows with alpha, beta and a bias, f16 and f32 out
// (under LARCH_METAL_PF_WHOLE the whole-fragment tile from 32 rows, its last simdgroup re-reading the 32 rows that end
// at m at 33, 130 and 300; 17 rows run the dequant and the gemm on its copy), and again at alpha 1 without a bias, beta
// 0 into f16 and beta 1 onto f32 (LARCH_METAL_PF_EPILOGUE's stores, which ctest's planes_dense_pf_ep runs); with
// LARCH_METAL_PF_TAIL on (its default) the plain calls again at 32, 33, 63, 64, 130, 300, 519 and 1031 rows,
// byte-equal to a second GPU device opened with the switch at 0 (the tested store, which planes_dense_pf_tail0 runs
// against the CPU); a chain
// of two dequants into one scratch, each with its gemm, the second w smaller (scratch and both outputs); for Q3_K,
// Q4_K, Q5_K, Q6_K and Q8_0 weights of [128, 256] and [320, 1536]. Oracles and tolerances are ops.cpp's: mmvq against
// the CPU's mmvq, quant_gemm and the gemm against the CPU's dequant + gemm (quant_gemm.cpp's oracle, compare.cpp's
// deferred dequant tolerances). Calls the planes kernels do not take answer UNSUPPORTED: 32 of the rows (not a whole
// 64-row tile), w off 16-byte alignment, and mmvq_verify and embed (GGUF rows only). GPU 0 (LARCH_TEST_DEVICE) must be
// Metal; 77 (ctest's skip) elsewhere, and where planes mmvq answers UNSUPPORTED without the dense planes kernels
// (LARCH_METAL_DENSE_PLANES=0, a GPU older than Apple GPU family 10, or before macOS 26.4).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "testdata.h"

namespace {

int failed = 0;

#define OK(call)                                                                          \
  do {                                                                                    \
    const larch_status st_ = (call);                                                      \
    if (st_ != LARCH_OK) {                                                                \
      std::fprintf(stderr, "planes_dense: %s returned %d\n", #call, int(st_));            \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

larch_dtype planes_of(larch_dtype t) {
  switch (t) {
    case LARCH_Q3_K: return LARCH_PL_Q3_K;
    case LARCH_Q4_K: return LARCH_PL_Q4_K;
    case LARCH_Q5_K: return LARCH_PL_Q5_K;
    case LARCH_Q6_K: return LARCH_PL_Q6_K;
    default: return LARCH_PL_Q8_0;
  }
}

// Whether this Mac predates the planes passes (macOS 26.4); false off Apple.
bool before_26_4() {
#ifdef __APPLE__
  char v[32] = {};
  size_t n = sizeof v - 1;
  int major = 0, minor = 0;
  if (sysctlbyname("kern.osproductversion", v, &n, nullptr, 0) == 0 && std::sscanf(v, "%d.%d", &major, &minor) >= 1)
    return major < 26 || (major == 26 && minor < 4);
#endif
  return false;
}

struct side {
  larch_device* dev = nullptr;
  larch_stream* s = nullptr;
};
side gpu, cpu, base;  // base: GPU 0 again with LARCH_METAL_PF_TAIL at 0, where the switch is on

// n bytes of p at offset off of a new buffer of off + n bytes (one, for none).
larch_buffer* upload(const side& d, const void* p, size_t n, uint64_t off = 0) {
  larch_buffer* b = nullptr;
  OK(larch_buffer_alloc(d.dev, off + n ? off + n : 1, &b));
  if (n) OK(larch_upload(d.s, b, off, p, n));
  return b;
}
std::vector<float> download(const side& d, larch_buffer* b, larch_dtype t, size_t count) {
  std::vector<float> out(count);
  if (t == LARCH_F32) {
    OK(larch_download(d.s, b, 0, out.data(), count * 4));
    OK(larch_stream_sync(d.s));
    return out;
  }
  std::vector<uint16_t> h(count);
  OK(larch_download(d.s, b, 0, h.data(), count * 2));
  OK(larch_stream_sync(d.s));
  for (size_t i = 0; i < count; ++i) {
    const uint32_t s = uint32_t(h[i] >> 15) << 31, e = h[i] >> 10 & 0x1f, m = h[i] & 0x3ff;
    float f;
    if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp(float(e ? (m | 0x400) : m), (e ? int(e) : 1) - 25);
    out[i] = s ? -f : f;
  }
  return out;
}

// ops.cpp's rule: |dut - ref| <= rtol |ref| + atol max|ref| per element.
bool within(const std::vector<float>& dut, const std::vector<float>& ref, double rtol, double atol, double* worst) {
  double peak = 0;
  for (float r : ref) peak = std::fmax(peak, std::fabs(double(r)));
  bool ok = true;
  *worst = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = std::fabs(double(dut[i]) - double(ref[i]));
    const double allowed = rtol * std::fabs(double(ref[i])) + atol * peak;
    if (!(d <= allowed)) ok = false;
    if (allowed > 0) *worst = std::fmax(*worst, d / allowed);
  }
  return ok;
}

void report(const std::string& what, bool ok, double measure) {
  std::printf("planes_dense: %-52s %s (%.3g)\n", what.c_str(), ok ? "ok" : "FAIL", measure);
  if (!ok) ++failed;
}

// A row-major [rows, cols] tensor of t at off in b (quant strides count blocks).
larch_tensor mat(larch_buffer* b, larch_dtype t, int64_t rows, int64_t cols, uint64_t off = 0) {
  return larch_tensor{b, off, t, 2, {rows, cols}, {cols / block_of(t), 1}};
}
size_t elem(larch_dtype t) { return t == LARCH_F32 ? 4 : 2; }

// One matmul case's inputs, the same bytes on both sides.
struct inputs {
  bytes x, bias, c;
};

// out = x · wᵀ (+ bias) on both sides: `run` on the GPU's planes w, `ref` on the CPU's GGUF w; the outputs.
template <class Gpu, class Cpu>
void both(const std::string& what, const inputs& in, int64_t rows, int64_t n, int64_t k, larch_dtype ot,
          larch_buffer* wn, larch_buffer* wp, larch_dtype q, Gpu run, Cpu ref, double rtol, double atol) {
  std::vector<float> got[2];
  for (int i = 0; i < 2; ++i) {
    const side& d = i ? gpu : cpu;
    larch_buffer *xb = upload(d, in.x.data(), in.x.size()), *bb = upload(d, in.bias.data(), in.bias.size()),
                 *cb = upload(d, in.c.data(), in.c.size());
    const larch_tensor w = i ? mat(wp, planes_of(q), n, k) : mat(wn, q, n, k), x = mat(xb, LARCH_F16, rows, k),
                       c = mat(cb, ot, rows, n), b{bb, 0, LARCH_F32, 1, {n}, {1}};
    const larch_tensor* bias = in.bias.empty() ? nullptr : &b;
    OK(i ? run(d, w, x, bias, c) : ref(d, w, x, bias, c));
    got[i] = download(d, cb, ot, size_t(rows * n));
    for (larch_buffer* buf : {xb, bb, cb}) larch_buffer_free(buf);
  }
  double worst = 0;
  const bool ok = within(got[1], got[0], rtol, atol, &worst);
  report(what, ok, worst);
}

}  // namespace

int main() {
  int32_t ordinal = 0;
  if (const char* e = std::getenv("LARCH_TEST_DEVICE")) ordinal = int32_t(std::atoi(e));
  int32_t count = 0;
  if (larch_device_count(&count) != LARCH_OK || ordinal < 0 || ordinal >= count) {
    std::printf("planes_dense: skipped, no GPU %d\n", int(ordinal));
    return 77;
  }
  OK(larch_device_open(ordinal, &gpu.dev));
  larch_device_props props{};
  OK(larch_device_props_get(gpu.dev, &props));
  if (props.backend != LARCH_BACKEND_METAL) {
    std::printf("planes_dense: skipped, GPU %d is not Metal\n", int(ordinal));
    larch_device_close(gpu.dev);
    return 77;
  }
  OK(larch_stream_create(gpu.dev, &gpu.s));
  OK(larch_device_open(-1, &cpu.dev));
  OK(larch_stream_create(cpu.dev, &cpu.s));
#ifdef __APPLE__  // Metal alone reads the switch, and Windows has no setenv
  if (const char* t = std::getenv("LARCH_METAL_PF_TAIL"); !t || !std::strcmp(t, "1")) {
    const bool was_set = t != nullptr;  // setenv may free the string t points at
    setenv("LARCH_METAL_PF_TAIL", "0", 1);  // read at device open
    OK(larch_device_open(ordinal, &base.dev));
    OK(larch_stream_create(base.dev, &base.s));
    if (was_set)
      setenv("LARCH_METAL_PF_TAIL", "1", 1);
    else
      unsetenv("LARCH_METAL_PF_TAIL");
  }
#endif

  const larch_dtype formats[] = {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0};
  const int64_t shapes[][2] = {{128, 256}, {320, 1536}};
  rng g(73);
  const auto floats = [&](size_t count) {
    bytes b(count * 4);
    for (size_t i = 0; i < count; ++i) {
      const float f = std::uniform_real_distribution<float>(-1.0f, 1.0f)(g);
      std::memcpy(&b[4 * i], &f, 4);
    }
    return b;
  };
  const auto outputs = [&](larch_dtype ot, size_t count) {
    return ot == LARCH_F32 ? floats(count) : halves(count, g, 0);
  };
  for (const larch_dtype q : formats) {
    const larch_dtype pl = planes_of(q);
    for (const auto& [n, k] : shapes) {
      const std::string name = std::string(DTYPE[q]) + " " + std::to_string(n) + "x" + std::to_string(k);
      const bytes wn = quant(q, n, k, g);
      bytes wp(wn.size());
      OK(larch_planes_repack(q, wn.data(), wp.data(), uint64_t(n), uint64_t(k)));
      larch_buffer *wnb = upload(cpu, wn.data(), wn.size()), *wpb = upload(gpu, wp.data(), wp.size());

      // The first call tells a device without the dense planes kernels: skip there.
      if (q == formats[0] && n == shapes[0][0]) {
        const bytes x = halves(size_t(k), g, -5), out(size_t(n) * 2);
        larch_buffer *xb = upload(gpu, x.data(), x.size()), *ob = upload(gpu, out.data(), out.size());
        const larch_tensor w = mat(wpb, pl, n, k), xt = mat(xb, LARCH_F16, 1, k), ot = mat(ob, LARCH_F16, 1, n);
        const larch_status first = larch_mmvq(gpu.s, &w, &xt, nullptr, &ot);
        OK(larch_stream_sync(gpu.s));
        larch_buffer_free(xb);
        larch_buffer_free(ob);
        if (first == LARCH_ERR_UNSUPPORTED) {
          const char* on = std::getenv("LARCH_METAL_DENSE_PLANES");
          if ((on && !std::strcmp(on, "0")) || props.arch_code < 1010 || before_26_4()) {
            std::printf("planes_dense: skipped, no dense planes kernels (LARCH_METAL_DENSE_PLANES %s, arch %u)\n",
                        on ? on : "unset", props.arch_code);
            return 77;
          }
        }
        OK(first);
      }

      // mmvq: f16 out without a bias, f32 out with one.
      for (const int64_t rows : {1, 2, 3, 8, 16})
        for (const larch_dtype ot : {LARCH_F16, LARCH_F32}) {
          const bool f32 = ot == LARCH_F32;
          const inputs in{halves(size_t(rows * k), g, -5), f32 ? floats(size_t(n)) : bytes{},
                          bytes(size_t(rows * n) * elem(ot))};
          const auto mmvq = [](const side& d, const larch_tensor& w, const larch_tensor& x, const larch_tensor* b,
                               const larch_tensor& c) { return larch_mmvq(d.s, &w, &x, b, &c); };
          both("mmvq " + name + " " + std::to_string(rows) + (f32 ? " rows, f32 + bias" : " rows, f16"), in, rows,
               n, k, ot, wnb, wpb, q, mmvq, mmvq, f32 ? 1e-3 : 2e-3, 1e-3);
          // Again with x's rows in a buffer of 16 whose rows past them hold f16 NaN (0x7e00): the matrix tile's
          // padded kernels (LARCH_METAL_MX_PAD) read all 16, and no live row's sum may take any of them.
          if (rows < 3) continue;
          inputs padded = in;
          padded.x.resize(size_t(16 * k) * 2);
          for (size_t at = size_t(rows * k) * 2; at < padded.x.size(); at += 2) {
            padded.x[at] = 0x00;
            padded.x[at + 1] = 0x7e;
          }
          both("mmvq " + name + " " + std::to_string(rows) + (f32 ? " rows, f32 + bias" : " rows, f16") +
                   ", padded x",
               padded, rows, n, k, ot, wnb, wpb, q, mmvq, mmvq, f32 ? 1e-3 : 2e-3, 1e-3);
        }

      // quant_gemm against the CPU's dequant + gemm.
      const auto dequant_gemm = [n, k](float alpha, float beta) {
        return [n, k, alpha, beta](const side& d, const larch_tensor& w, const larch_tensor& x, const larch_tensor* b,
                                   const larch_tensor& c) {
          larch_buffer* db = nullptr;
          larch_status st = larch_buffer_alloc(d.dev, uint64_t(n * k) * 2, &db);
          if (st) return st;
          const larch_tensor dq = mat(db, LARCH_F16, n, k);
          st = larch_dequant(d.s, &w, &dq);
          if (!st) st = larch_gemm(d.s, &x, &dq, b, &c, alpha, beta);
          if (!st) st = larch_stream_sync(d.s);
          larch_buffer_free(db);
          return st;
        };
      };
      for (const int64_t rows : {3, 17, 33, 128})
        for (const larch_dtype ot : {LARCH_F16, LARCH_F32}) {
          const bool f32 = ot == LARCH_F32;
          const inputs in{halves(size_t(rows * k), g, -5), f32 ? floats(size_t(n)) : bytes{},
                          bytes(size_t(rows * n) * elem(ot))};
          const auto quant_gemm = [](const side& d, const larch_tensor& w, const larch_tensor& x,
                                     const larch_tensor* b, const larch_tensor& c) {
            return larch_quant_gemm(d.s, &w, &x, b, &c);
          };
          both("quant_gemm " + name + " " + std::to_string(rows) + (f32 ? " rows, f32 + bias" : " rows, f16"), in,
               rows, n, k, ot, wnb, wpb, q, quant_gemm, dequant_gemm(1, 0), f32 ? 1e-4 : 2e-3, 1e-4);
        }

      // dequant alone, read back.
      {
        std::vector<float> got[2];
        for (int i = 0; i < 2; ++i) {
          const side& d = i ? gpu : cpu;
          larch_buffer* db = nullptr;
          OK(larch_buffer_alloc(d.dev, uint64_t(n * k) * 2, &db));
          const larch_tensor w = i ? mat(wpb, pl, n, k) : mat(wnb, q, n, k), dq = mat(db, LARCH_F16, n, k);
          OK(larch_dequant(d.s, &w, &dq));
          got[i] = download(d, db, LARCH_F16, size_t(n * k));
          larch_buffer_free(db);
        }
        double worst = 0;
        const bool ok = within(got[1], got[0], 1e-3, 1e-6, &worst);
        report("dequant " + name, ok, worst);
      }

      // The model's chain of dequants into one scratch, each with its gemm (the prompt's projections): a smaller w
      // after a bigger one leaves the bigger one's rows past its end deferred, whole 64-row tiles of a planes w, and
      // reading the scratch back runs them. The second w: the first tile of the same w (ends on a tile), then a
      // [128, 1280] w (ends inside row 106 of the first: its tile of rows 64-127 runs at once, 128-319 stay).
      if (n == 320) {
        const int64_t rows = 300;
        const bytes wn2 = quant(q, 128, 1280, g), x1 = halves(size_t(rows * k), g, -5),
                    x2 = halves(size_t(rows * 1280), g, -5);
        bytes wp2(wn2.size());
        OK(larch_planes_repack(q, wn2.data(), wp2.data(), 128, 1280));
        larch_buffer *wn2b = upload(cpu, wn2.data(), wn2.size()), *wp2b = upload(gpu, wp2.data(), wp2.size());
        for (const bool slice : {true, false}) {
          const int64_t n2 = slice ? 64 : 128, k2 = slice ? k : 1280;
          std::vector<float> got[2][3];
          for (int i = 0; i < 2; ++i) {
            const side& d = i ? gpu : cpu;
            const bytes c1(size_t(rows * n) * 2), c2(size_t(rows * n2) * 2);
            larch_buffer *db = nullptr, *x1b = upload(d, x1.data(), x1.size()), *x2b = upload(d, x2.data(), x2.size()),
                         *c1b = upload(d, c1.data(), c1.size()), *c2b = upload(d, c2.data(), c2.size());
            OK(larch_buffer_alloc(d.dev, uint64_t(n * k) * 2, &db));
            const larch_tensor w1 = i ? mat(wpb, pl, n, k) : mat(wnb, q, n, k),
                               w2 = slice ? (i ? mat(wpb, pl, n2, k2) : mat(wnb, q, n2, k2))
                                          : (i ? mat(wp2b, pl, n2, k2) : mat(wn2b, q, n2, k2)),
                               dq1 = mat(db, LARCH_F16, n, k), dq2 = mat(db, LARCH_F16, n2, k2),
                               xa = mat(x1b, LARCH_F16, rows, k), xb = slice ? xa : mat(x2b, LARCH_F16, rows, k2),
                               c1t = mat(c1b, LARCH_F16, rows, n), c2t = mat(c2b, LARCH_F16, rows, n2);
            OK(larch_dequant(d.s, &w1, &dq1));
            OK(larch_gemm(d.s, &xa, &dq1, nullptr, &c1t, 1, 0));
            OK(larch_dequant(d.s, &w2, &dq2));
            OK(larch_gemm(d.s, &xb, &dq2, nullptr, &c2t, 1, 0));
            got[i][0] = download(d, db, LARCH_F16, size_t(n * k));
            got[i][1] = download(d, c1b, LARCH_F16, size_t(rows * n));
            got[i][2] = download(d, c2b, LARCH_F16, size_t(rows * n2));
            for (larch_buffer* b : {db, x1b, x2b, c1b, c2b}) larch_buffer_free(b);
          }
          const std::string what = "dequant chain " + name + (slice ? " then its first tile" : " then 128x1280");
          double worst = 0;
          bool ok = within(got[1][0], got[0][0], 1e-3, 1e-6, &worst);
          report(what + ", scratch", ok, worst);
          ok = within(got[1][1], got[0][1], 2e-3, 1e-4, &worst);
          report(what + ", first gemm", ok, worst);
          ok = within(got[1][2], got[0][2], 2e-3, 1e-4, &worst);
          report(what + ", second gemm", ok, worst);
        }
        larch_buffer_free(wn2b);
        larch_buffer_free(wp2b);
      }

      // A deferred dequant's gemm (the prefill tile) with alpha, beta and a bias, as compare.cpp's deferred dequant.
      for (const auto& [rows, ot] : {std::pair<int64_t, larch_dtype>{17, LARCH_F16}, {32, LARCH_F16}, {33, LARCH_F32},
                                     {130, LARCH_F32}, {160, LARCH_F16}, {300, LARCH_F16}, {300, LARCH_F32}}) {
        const inputs in{halves(size_t(rows * k), g, -5), floats(size_t(n)), outputs(ot, size_t(rows * n))};
        const bool f32 = ot == LARCH_F32;
        both("dequant + gemm " + name + " " + std::to_string(rows) + (f32 ? " rows, f32" : " rows, f16"), in, rows,
             n, k, ot, wnb, wpb, q, dequant_gemm(0.75f, -0.25f), dequant_gemm(0.75f, -0.25f), f32 ? 1e-4 : 2e-3,
             1e-4);
      }
      // The calls the whole tile's store specializations take (LARCH_METAL_PF_EPILOGUE): alpha 1 and no bias, beta 0
      // into f16 (a plain projection) and beta 1 onto f32 (a projection added onto the residual).
      for (const auto& [rows, ot] : {std::pair<int64_t, larch_dtype>{32, LARCH_F16}, {130, LARCH_F16},
                                     {300, LARCH_F16}, {33, LARCH_F32}, {160, LARCH_F32}, {300, LARCH_F32}}) {
        const bool f32 = ot == LARCH_F32;
        const float beta = f32 ? 1.0f : 0.0f;
        const inputs in{halves(size_t(rows * k), g, -5), {}, outputs(ot, size_t(rows * n))};
        both("dequant + gemm " + name + " " + std::to_string(rows) + (f32 ? " rows, added onto f32" : " rows, plain"),
             in, rows, n, k, ot, wnb, wpb, q, dequant_gemm(1.0f, beta), dequant_gemm(1.0f, beta), f32 ? 1e-4 : 2e-3,
             1e-4);
      }

      // LARCH_METAL_PF_TAIL's plain store against today's (base: the switch at 0), byte for byte, at row counts on and
      // off the simdgroups' 32 (the tail and its copy), from the same c bytes.
      if (base.dev)
        for (const int64_t rows : {32, 33, 63, 64, 130, 300, 519, 1031}) {
          const bytes x = halves(size_t(rows * k), g, -5), c0 = halves(size_t(rows * n), g, 0);
          std::vector<uint16_t> got[2];
          for (int i = 0; i < 2; ++i) {
            const side& d = i ? gpu : base;
            larch_buffer *w2 = upload(d, wp.data(), wp.size()), *dq = nullptr, *xb = upload(d, x.data(), x.size()),
                         *cb = upload(d, c0.data(), c0.size());
            OK(larch_buffer_alloc(d.dev, uint64_t(n * k) * 2, &dq));
            const larch_tensor w = mat(w2, pl, n, k), wd = mat(dq, LARCH_F16, n, k), xt = mat(xb, LARCH_F16, rows, k),
                               ct = mat(cb, LARCH_F16, rows, n);
            OK(larch_dequant(d.s, &w, &wd));
            OK(larch_gemm(d.s, &xt, &wd, nullptr, &ct, 1.0f, 0.0f));
            got[i].resize(size_t(rows * n));
            OK(larch_download(d.s, cb, 0, got[i].data(), got[i].size() * 2));
            OK(larch_stream_sync(d.s));
            for (larch_buffer* b : {w2, dq, xb, cb}) larch_buffer_free(b);
          }
          size_t differ = 0;
          for (size_t i = 0; i < got[0].size(); ++i) differ += got[0][i] != got[1][i];
          report("tail store " + name + " " + std::to_string(rows) + " rows, bytes of the switch at 0", differ == 0,
                 double(differ));
        }

      // What the planes kernels do not take answers UNSUPPORTED, before anything is written.
      {
        const bytes x = halves(size_t(k), g, -5), out(size_t(n + k) * 4);
        larch_buffer *xb = upload(gpu, x.data(), x.size()), *ob = upload(gpu, out.data(), out.size()),
                     *skew = upload(gpu, wp.data(), wp.size(), 8);
        const int32_t id = 0;
        larch_buffer* ib = upload(gpu, &id, 4);
        const larch_tensor xt = mat(xb, LARCH_F16, 1, k), ot = mat(ob, LARCH_F16, 1, n),
                           half_tile = mat(wpb, pl, 32, k), off8 = mat(skew, pl, n, k, 8), w = mat(wpb, pl, n, k),
                           out32 = mat(ob, LARCH_F16, 1, 32), ids{ib, 0, LARCH_I32, 1, {1}, {1}},
                           row = mat(ob, LARCH_F32, 1, k);
        const auto refused = [&](const std::string& what, larch_status st) {
          report(what + " " + name + " answers UNSUPPORTED", st == LARCH_ERR_UNSUPPORTED, double(st));
        };
        refused("mmvq on 32 rows", larch_mmvq(gpu.s, &half_tile, &xt, nullptr, &out32));
        refused("mmvq off 16-byte alignment", larch_mmvq(gpu.s, &off8, &xt, nullptr, &ot));
        refused("mmvq_verify", larch_mmvq_verify(gpu.s, &w, &xt, nullptr, &ot));
        refused("embed", larch_embed(gpu.s, &w, &ids, &row));
        OK(larch_stream_sync(gpu.s));
        for (larch_buffer* b : {xb, ob, skew, ib}) larch_buffer_free(b);
      }
      larch_buffer_free(wnb);
      larch_buffer_free(wpb);
    }
  }
  larch_stream_destroy(cpu.s);
  larch_device_close(cpu.dev);
  larch_stream_destroy(gpu.s);
  larch_device_close(gpu.dev);
  if (base.dev) {
    larch_stream_destroy(base.s);
    larch_device_close(base.dev);
  }
  std::printf("planes_dense: %s\n", failed ? "FAIL" : "ok");
  return failed ? 1 : 0;
}
