// Routed experts on planes dtypes (LARCH_PL_*, LARCH_METAL_EXPERT_PLANES=1) against the same ops on the GGUF rows they
// were repacked from (larch_planes_repack of random valid blocks), on one device: mmvq_id of gate (one x row a row, out
// per slot, f16) and the weighted down (x per slot, f32), fused_moe_gate_up and fused_moe_down (no shared expert, into
// a zero f32 residual), for Q3_K, Q4_K, Q5_K, Q6_K and Q8_0 at 1, 2, 8, 16, 200 and 600 rows of 8 slots over 16 experts
// (600 rows: by default one grouping call by Splash's route placement; ctest planes_moe_group_scan the in-order scan of
// its two blocks, planes_moe_group_v1 two calls of at most 4096 routes, the earlier grouping). Tolerances: mmvq_id's
// from ops.cpp (the ones ctest ops_moe_staged holds the staged passes to); the fused activation and down output within
// 1e-2 of the reference's peak, as metal_perf pl-id holds the staged passes (an f16 inf or nan on both sides counts as
// equal). A native fused_moe_gate_up that answers UNSUPPORTED (it runs per pair only) is replaced by its sequence,
// mmvq_id of gate and up and silu_mul, which larch.h defines it as. From 8 rows (600: two kept chunks under
// planes_moe_group_v1), fused_moe_down straight after fused_moe_gate_up (LARCH_METAL_MOE_KEEP's reuse of the grouped
// activation) against the same down gathering its own. At 8 and 16 rows, a Q8_0 shared expert inside the staged passes
// (LARCH_METAL_MOE_SHARED, ABI 16) against its ops. GPU 0 (LARCH_TEST_DEVICE) must be Metal; 77 (ctest's skip)
// elsewhere, and where the device answers UNSUPPORTED for planes on a GPU older than Apple GPU family 10 or before
// macOS 26.4.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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
      std::fprintf(stderr, "planes_moe: %s returned %d\n", #call, int(st_));              \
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

larch_device* dev = nullptr;
larch_stream* st = nullptr;

larch_buffer* upload(const void* p, size_t n) {
  larch_buffer* b = nullptr;
  OK(larch_buffer_alloc(dev, n ? n : 1, &b));
  if (n) OK(larch_upload(st, b, 0, p, n));
  return b;
}
larch_buffer* zeros(size_t n) { return upload(std::vector<uint8_t>(n).data(), n); }
std::vector<float> download(larch_buffer* b, larch_dtype t, size_t count) {
  std::vector<float> out(count);
  if (t == LARCH_F32) {
    OK(larch_download(st, b, 0, out.data(), count * 4));
    OK(larch_stream_sync(st));
    return out;
  }
  std::vector<uint16_t> h(count);
  OK(larch_download(st, b, 0, h.data(), count * 2));
  OK(larch_stream_sync(st));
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
    const double d = std::fabs(double(dut[i]) - double(ref[i])), allowed = rtol * std::fabs(double(ref[i])) + atol * peak;
    if (!(d <= allowed)) ok = false;
    if (allowed > 0) *worst = std::fmax(*worst, d / allowed);
  }
  return ok;
}
// metal_perf pl-id's rule: max |dut - ref| over the reference's finite peak, equal infs and nans adding nothing.
double max_rel(const std::vector<float>& dut, const std::vector<float>& ref) {
  double peak = 0, err = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (dut[i] == ref[i] || (std::isnan(dut[i]) && std::isnan(ref[i]))) continue;
    if (!std::isfinite(dut[i]) || !std::isfinite(ref[i])) return INFINITY;
    err = std::fmax(err, std::fabs(double(dut[i]) - double(ref[i])));
  }
  for (float r : ref)
    if (std::isfinite(r)) peak = std::fmax(peak, std::fabs(double(r)));
  return peak > 0 ? err / peak : err;
}

void report(const std::string& what, bool ok, double measure) {
  std::printf("planes_moe: %-48s %s (%.3g)\n", what.c_str(), ok ? "ok" : "FAIL", measure);
  if (!ok) ++failed;
}

}  // namespace

int main() {
  int32_t ordinal = 0;
  if (const char* e = std::getenv("LARCH_TEST_DEVICE")) ordinal = int32_t(std::atoi(e));
  int32_t count = 0;
  if (larch_device_count(&count) != LARCH_OK || ordinal < 0 || ordinal >= count) {
    std::printf("planes_moe: skipped, no GPU %d\n", int(ordinal));
    return 77;
  }
  OK(larch_device_open(ordinal, &dev));
  larch_device_props props{};
  OK(larch_device_props_get(dev, &props));
  if (props.backend != LARCH_BACKEND_METAL) {
    std::printf("planes_moe: skipped, GPU %d is not Metal\n", int(ordinal));
    larch_device_close(dev);
    return 77;
  }
  OK(larch_stream_create(dev, &st));

  const int64_t experts = 16, slots = 8, d = 512, ffn = 256;
  const larch_dtype formats[] = {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0};
  rng g(71);
  for (const larch_dtype q : formats) {
    const larch_dtype pl = planes_of(q);
    const std::string name = DTYPE[q];
    // gate and up [experts * ffn, d], down [experts * d, ffn], each GGUF and repacked.
    const bytes gn = quant(q, experts * ffn, d, g), un = quant(q, experts * ffn, d, g), dn = quant(q, experts * d, ffn, g);
    bytes gp(gn.size()), up(un.size()), dp(dn.size());
    OK(larch_planes_repack(q, gn.data(), gp.data(), uint64_t(experts * ffn), uint64_t(d)));
    OK(larch_planes_repack(q, un.data(), up.data(), uint64_t(experts * ffn), uint64_t(d)));
    OK(larch_planes_repack(q, dn.data(), dp.data(), uint64_t(experts * d), uint64_t(ffn)));
    larch_buffer *gnb = upload(gn.data(), gn.size()), *unb = upload(un.data(), un.size()),
                 *dnb = upload(dn.data(), dn.size()), *gpb = upload(gp.data(), gp.size()),
                 *upb = upload(up.data(), up.size()), *dpb = upload(dp.data(), dp.size());
    const auto weights = [&](larch_buffer* b, larch_dtype t, int64_t n, int64_t k) {
      return larch_tensor{b, 0, t, 2, {experts * n, k}, {k / block_of(q), 1}};
    };
    const larch_tensor gate[2] = {weights(gnb, q, ffn, d), weights(gpb, pl, ffn, d)},
                       upw[2] = {weights(unb, q, ffn, d), weights(upb, pl, ffn, d)},
                       down[2] = {weights(dnb, q, d, ffn), weights(dpb, pl, d, ffn)};
    for (const int64_t rows : {1, 2, 8, 16, 200, 600}) {
      const std::string at = name + " " + std::to_string(rows) + " rows";
      // Each row's 8 distinct experts of 16, so rows share experts as check rows do.
      std::vector<int32_t> ids(size_t(rows * slots));
      for (int64_t r = 0; r < rows; ++r) {
        std::vector<int32_t> all(static_cast<size_t>(experts));
        std::iota(all.begin(), all.end(), 0);
        for (int64_t j = 0; j < slots; ++j) {
          std::swap(all[size_t(j)], all[size_t(j + int64_t(g() % uint32_t(experts - j)))]);
          ids[size_t(r * slots + j)] = all[size_t(j)];
        }
      }
      std::vector<float> wts(size_t(rows * slots));
      for (float& w : wts) w = std::uniform_real_distribution<float>(0.05f, 1.0f)(g);
      // x and the down pass's activation in [2^-6, 2^-5): random experts keep f16 sums finite there.
      const bytes x = halves(size_t(rows * d), g, -5), act = halves(size_t(rows * slots * ffn), g, -5);
      larch_buffer *xb = upload(x.data(), x.size()), *ab = upload(act.data(), act.size()),
                   *ib = upload(ids.data(), ids.size() * 4), *wb = upload(wts.data(), wts.size() * 4);
      const larch_tensor xt{xb, 0, LARCH_F16, 2, {rows, d}, {d, 1}},
          at3{ab, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
          it{ib, 0, LARCH_I32, 2, {rows, slots}, {slots, 1}}, wt{wb, 0, LARCH_F32, 2, {rows, slots}, {slots, 1}};
      const size_t per_slot = size_t(rows * slots * ffn), per_row = size_t(rows * d);
      std::vector<float> got[4][2];  // [gate mmvq_id, weighted down, fused gate/up, fused down][native, planes]
      for (int p = 0; p < 2; ++p) {
        larch_buffer *o0 = zeros(per_slot * 2), *o1 = zeros(per_row * 4), *o2 = zeros(per_slot * 2),
                     *o3 = zeros(per_row * 4);
        const larch_tensor t0{o0, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
            t1{o1, 0, LARCH_F32, 2, {rows, d}, {d, 1}},
            t2{o2, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
            t3{o3, 0, LARCH_F32, 2, {rows, d}, {d, 1}};
        const larch_status first = larch_mmvq_id(st, &gate[p], &xt, &it, nullptr, nullptr, &t0);
        if (p == 1 && first == LARCH_ERR_UNSUPPORTED && (props.arch_code < 1010 || before_26_4())) {
          std::printf("planes_moe: skipped, no planes passes on this GPU or macOS (arch %u)\n", props.arch_code);
          return 77;
        }
        OK(first);
        OK(larch_mmvq_id(st, &down[p], &at3, &it, nullptr, &wt, &t1));
        larch_status fused = larch_fused_moe_gate_up(st, &gate[p], &upw[p], &xt, &it, &t2);
        if (fused == LARCH_ERR_UNSUPPORTED && p == 0) {  // its sequence
          larch_buffer *gb = zeros(per_slot * 2), *ub = zeros(per_slot * 2);
          const larch_tensor g3{gb, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
              u3{ub, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
              g2{gb, 0, LARCH_F16, 2, {rows * slots, ffn}, {ffn, 1}}, u2{ub, 0, LARCH_F16, 2, {rows * slots, ffn}, {ffn, 1}},
              a2{o2, 0, LARCH_F16, 2, {rows * slots, ffn}, {ffn, 1}};
          OK(larch_mmvq_id(st, &gate[0], &xt, &it, nullptr, nullptr, &g3));
          OK(larch_mmvq_id(st, &upw[0], &xt, &it, nullptr, nullptr, &u3));
          OK(larch_silu_mul(st, &g2, &u2, &a2));
          OK(larch_stream_sync(st));
          larch_buffer_free(gb);
          larch_buffer_free(ub);
          fused = LARCH_OK;
        }
        OK(fused);
        OK(larch_fused_moe_down(st, &down[p], &at3, &it, &wt, nullptr, nullptr, nullptr, &t3));
        got[0][p] = download(o0, LARCH_F16, per_slot);
        got[1][p] = download(o1, LARCH_F32, per_row);
        got[2][p] = download(o2, LARCH_F16, per_slot);
        got[3][p] = download(o3, LARCH_F32, per_row);
        for (larch_buffer* b : {o0, o1, o2, o3}) larch_buffer_free(b);
      }
      double worst = 0;
      bool ok = within(got[0][1], got[0][0], 2e-3, 1e-3, &worst);  // ops.cpp's mmvq_id f16
      report("mmvq_id gate " + at, ok, worst);
      ok = within(got[1][1], got[1][0], 1e-3, 1e-3, &worst);  // ops.cpp's mmvq_id f32
      report("mmvq_id weighted down " + at, ok, worst);
      double rel = max_rel(got[2][1], got[2][0]);
      report("fused_moe_gate_up " + at, rel <= 1e-2, rel);
      rel = max_rel(got[3][1], got[3][0]);
      report("fused_moe_down " + at, rel <= 1e-2, rel);
      // LARCH_METAL_MOE_KEEP: the down pass straight after fused_moe_gate_up of the same ids reads the grouped rows
      // that pass kept; a second down, with nothing kept, groups and gathers again: the same bits. A copy onto the
      // activation between them drops what was kept: the down then gives the copied activation's output (got[3]).
      if (rows >= 3) {
        larch_buffer *ka = zeros(per_slot * 2), *k1 = zeros(per_row * 4), *k2 = zeros(per_row * 4),
                     *k3 = zeros(per_row * 4);
        const larch_tensor a3{ka, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
            y1{k1, 0, LARCH_F32, 2, {rows, d}, {d, 1}}, y2{k2, 0, LARCH_F32, 2, {rows, d}, {d, 1}},
            y3{k3, 0, LARCH_F32, 2, {rows, d}, {d, 1}};
        OK(larch_fused_moe_gate_up(st, &gate[1], &upw[1], &xt, &it, &a3));
        OK(larch_fused_moe_down(st, &down[1], &a3, &it, &wt, nullptr, nullptr, nullptr, &y1));  // kept rows
        OK(larch_fused_moe_down(st, &down[1], &a3, &it, &wt, nullptr, nullptr, nullptr, &y2));  // gathered again
        OK(larch_fused_moe_gate_up(st, &gate[1], &upw[1], &xt, &it, &a3));
        OK(larch_upload(st, ka, 0, act.data(), act.size()));  // at3's activation over the kept one
        OK(larch_fused_moe_down(st, &down[1], &a3, &it, &wt, nullptr, nullptr, nullptr, &y3));
        const std::vector<float> kept = download(k1, LARCH_F32, per_row), again = download(k2, LARCH_F32, per_row),
                                 copied = download(k3, LARCH_F32, per_row);
        const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
          return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        report("moe keep: kept rows give the gathered bits " + at, same(kept, again), 0);
        report("moe keep: a copy onto the activation drops them " + at, same(copied, got[3][1]), 0);
        for (larch_buffer* b : {ka, k1, k2, k3}) larch_buffer_free(b);
      }
      // LARCH_METAL_MOE_SHARED (larch.h ABI 16): a Q8_0 shared expert (q36's) inside the staged passes at check rows.
      // The routed activation keeps fused_moe_gate_up's bytes; the shared activation and the down's output hold the
      // sequence's on GGUF weights within the fused bound. x and the shared activation have 64 rows of room past
      // their live ones (sh_room), as the model's scratch does; without it the backend runs the shared expert's ops.
      if (rows >= 3 && rows <= 16) {
        const bytes sgn = quant(LARCH_Q8_0, ffn, d, g), sun = quant(LARCH_Q8_0, ffn, d, g),
                    sdn = quant(LARCH_Q8_0, d, ffn, g);
        bytes sgp(sgn.size()), sup(sun.size()), sdp(sdn.size());
        OK(larch_planes_repack(LARCH_Q8_0, sgn.data(), sgp.data(), uint64_t(ffn), uint64_t(d)));
        OK(larch_planes_repack(LARCH_Q8_0, sun.data(), sup.data(), uint64_t(ffn), uint64_t(d)));
        OK(larch_planes_repack(LARCH_Q8_0, sdn.data(), sdp.data(), uint64_t(d), uint64_t(ffn)));
        larch_buffer* sb[6] = {upload(sgn.data(), sgn.size()), upload(sun.data(), sun.size()),
                               upload(sdn.data(), sdn.size()), upload(sgp.data(), sgp.size()),
                               upload(sup.data(), sup.size()), upload(sdp.data(), sdp.size())};
        const auto dense = [&](larch_buffer* b, larch_dtype t, int64_t n, int64_t k) {
          return larch_tensor{b, 0, t, 2, {n, k}, {k / 32, 1}};
        };
        const larch_tensor sg[2] = {dense(sb[0], LARCH_Q8_0, ffn, d), dense(sb[3], LARCH_PL_Q8_0, ffn, d)},
                           su[2] = {dense(sb[1], LARCH_Q8_0, ffn, d), dense(sb[4], LARCH_PL_Q8_0, ffn, d)},
                           sd[2] = {dense(sb[2], LARCH_Q8_0, d, ffn), dense(sb[5], LARCH_PL_Q8_0, d, ffn)};
        bytes xr(size_t((rows + 64) * d) * 2, 0);
        std::memcpy(xr.data(), x.data(), x.size());
        const bytes gate_in = halves(size_t(rows), g, -1);
        larch_buffer *xpb = upload(xr.data(), xr.size()), *gib = upload(gate_in.data(), gate_in.size());
        const larch_tensor xp{xpb, 0, LARCH_F16, 2, {rows, d}, {d, 1}}, gt{gib, 0, LARCH_F16, 2, {rows, 1}, {1, 1}};
        std::vector<float> res[3][2];  // [routed act, shared act, down output][sequence on GGUF, ABI 16 on planes]
        for (int p = 0; p < 2; ++p) {
          larch_buffer *ra = zeros(per_slot * 2), *sa = zeros(size_t((rows + 64) * ffn) * 2), *y = zeros(per_row * 4);
          const larch_tensor r3{ra, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
              s2{sa, 0, LARCH_F16, 2, {rows, ffn}, {ffn, 1}}, y2{y, 0, LARCH_F32, 2, {rows, d}, {d, 1}};
          if (p == 0) {  // the sequence: routed as above, the shared expert's ops
            larch_buffer *gb = zeros(size_t(rows * ffn) * 2), *ub = zeros(size_t(rows * ffn) * 2);
            const larch_tensor g2{gb, 0, LARCH_F16, 2, {rows, ffn}, {ffn, 1}},
                u2{ub, 0, LARCH_F16, 2, {rows, ffn}, {ffn, 1}};
            OK(larch_mmvq(st, &sg[0], &xp, nullptr, &g2));
            OK(larch_mmvq(st, &su[0], &xp, nullptr, &u2));
            OK(larch_silu_mul(st, &g2, &u2, &s2));
            OK(larch_stream_sync(st));
            larch_buffer_free(gb);
            larch_buffer_free(ub);
            res[0][0] = got[2][1];
            OK(larch_fused_moe_gate_up(st, &gate[1], &upw[1], &xp, &it, &r3));
            OK(larch_fused_moe_down(st, &down[0], &r3, &it, &wt, &sd[0], &s2, &gt, &y2));
          } else {
            const larch_status f =
                larch_fused_moe_gate_up_shared(st, &gate[1], &upw[1], &xp, &it, &r3, &sg[1], &su[1], &s2);
            if (f == LARCH_ERR_UNSUPPORTED) {
              report("moe shared: fused_moe_gate_up_shared runs (LARCH_METAL_MOE_SHARED) " + at,
                     std::getenv("LARCH_METAL_MOE_SHARED") != nullptr, 0);
              for (larch_buffer* b : {ra, sa, y}) larch_buffer_free(b);
              break;
            }
            OK(f);
            res[0][1] = download(ra, LARCH_F16, per_slot);
            OK(larch_fused_moe_down(st, &down[1], &r3, &it, &wt, &sd[1], &s2, &gt, &y2));
          }
          res[1][p] = download(sa, LARCH_F16, size_t(rows * ffn));
          res[2][p] = download(y, LARCH_F32, per_row);
          for (larch_buffer* b : {ra, sa, y}) larch_buffer_free(b);
        }
        if (!res[0][1].empty()) {
          report("moe shared: routed activation keeps its bytes " + at,
                 std::memcmp(res[0][0].data(), res[0][1].data(), res[0][0].size() * sizeof(float)) == 0, 0);
          double rel = max_rel(res[1][1], res[1][0]);
          report("moe shared: shared activation " + at, rel <= 1e-2, rel);
          rel = max_rel(res[2][1], res[2][0]);
          report("moe shared: down with the shared expert " + at, rel <= 1e-2, rel);
        }
        for (larch_buffer* b : sb) larch_buffer_free(b);
        larch_buffer_free(xpb);
        larch_buffer_free(gib);
      }
      // LARCH_STORE_PLANES (larch-model's expert store on planes): mmvq_id_mixed on planes, the hot experts in
      // slots and the cold ones in a temporary area further into the same buffer, gives mmvq_id's output on the
      // whole planes tensor, for the gate ([ffn, d]) and the weighted down ([d, ffn]) alike. Hot: the odd experts,
      // in reverse; cold: the even ones, from a temporary area past a gap, as the store places them.
      {
        std::vector<int32_t> table(static_cast<size_t>(experts));
        std::vector<int32_t> hot, cold;
        for (int32_t e = int32_t(experts) - 1; e >= 0; --e) (e % 2 ? hot : cold).push_back(e);
        for (size_t j = 0; j < hot.size(); ++j) table[size_t(hot[j])] = int32_t(j);
        for (size_t j = 0; j < cold.size(); ++j) table[size_t(cold[j])] = -1 - int32_t(j);
        larch_buffer* tb = upload(table.data(), table.size() * 4);
        const larch_tensor tt{tb, 0, LARCH_I32, 1, {experts}, {1}};
        const auto run = [&](const bytes& planes, int64_t n, int64_t k, const larch_tensor& in, bool down_pass,
                             const std::vector<float>& want, const std::string& what) {
          const size_t slice = planes.size() / size_t(experts), gap = 4096;
          const size_t cold_at = ((hot.size() * slice + gap) + 255) / 256 * 256;
          bytes store(cold_at + cold.size() * slice, 0);
          for (size_t j = 0; j < hot.size(); ++j)
            std::memcpy(store.data() + j * slice, planes.data() + size_t(hot[j]) * slice, slice);
          for (size_t j = 0; j < cold.size(); ++j)
            std::memcpy(store.data() + cold_at + j * slice, planes.data() + size_t(cold[j]) * slice, slice);
          larch_buffer* sb = upload(store.data(), store.size());
          const larch_tensor wh{sb, 0, pl, 2, {int64_t(hot.size()) * n, k}, {k / block_of(q), 1}},
              wc{sb, cold_at, pl, 2, {int64_t(cold.size()) * n, k}, {k / block_of(q), 1}};
          const size_t count = size_t(down_pass ? rows * n : rows * slots * n);
          larch_buffer* ob = zeros(count * 4);
          const larch_tensor o3{ob, 0, LARCH_F16, 3, {rows, slots, n}, {slots * n, n, 1}},
              o2{ob, 0, LARCH_F32, 2, {rows, n}, {n, 1}};
          const larch_status r =
              larch_mmvq_id_mixed(st, &wh, &wc, &tt, &in, &it, down_pass ? &wt : nullptr, down_pass ? &o2 : &o3);
          if (r != LARCH_OK) {
            report("store planes: mmvq_id_mixed runs on planes (" + what + ") " + at, false, double(r));
          } else {
            const std::vector<float> out = download(ob, down_pass ? LARCH_F32 : LARCH_F16, count);
            double worst = 0;
            const bool ok = within(out, want, down_pass ? 1e-3 : 2e-3, 1e-3, &worst);
            const bool same = out.size() == want.size() && std::memcmp(out.data(), want.data(), out.size() * 4) == 0;
            report("store planes: mmvq_id_mixed " + what + " = mmvq_id on planes " + at, ok, worst);
            std::printf("  store planes %s %s: %s\n", what.c_str(), at.c_str(),
                        same ? "same bits" : "within bounds, bits differ");
          }
          larch_buffer_free(ob);
          larch_buffer_free(sb);
        };
        run(gp, ffn, d, xt, false, got[0][1], "gate");
        run(dp, d, ffn, at3, true, got[1][1], "weighted down");
        larch_buffer_free(tb);
      }
      // LARCH_PREFILL_FUSED_GU (larch-model's planes_act): a prompt chunk's planes gate and up take
      // fused_moe_gate_up in place of its sequence, mmvq_id of gate and of up and silu_mul, so at prompt rows the
      // fused call must give the sequence's bytes.
      if (rows >= 33) {
        larch_buffer *gb = zeros(per_slot * 2), *ub = zeros(per_slot * 2), *sb = zeros(per_slot * 2);
        const larch_tensor g3{gb, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
            u3{ub, 0, LARCH_F16, 3, {rows, slots, ffn}, {slots * ffn, ffn, 1}},
            g2{gb, 0, LARCH_F16, 2, {rows * slots, ffn}, {ffn, 1}}, u2{ub, 0, LARCH_F16, 2, {rows * slots, ffn}, {ffn, 1}},
            s2{sb, 0, LARCH_F16, 2, {rows * slots, ffn}, {ffn, 1}};
        OK(larch_mmvq_id(st, &gate[1], &xt, &it, nullptr, nullptr, &g3));
        OK(larch_mmvq_id(st, &upw[1], &xt, &it, nullptr, nullptr, &u3));
        OK(larch_silu_mul(st, &g2, &u2, &s2));
        OK(larch_stream_sync(st));
        const std::vector<float> seq = download(sb, LARCH_F16, per_slot);
        const bool same = seq.size() == got[2][1].size() &&
                          std::memcmp(seq.data(), got[2][1].data(), seq.size() * sizeof(float)) == 0;
        report("fused_moe_gate_up gives its sequence's bytes on planes " + at, same, 0);
        for (larch_buffer* b : {gb, ub, sb}) larch_buffer_free(b);
      }
      for (larch_buffer* b : {xb, ab, ib, wb}) larch_buffer_free(b);
    }
    for (larch_buffer* b : {gnb, unb, dnb, gpb, upb, dpb}) larch_buffer_free(b);
  }
  larch_stream_destroy(st);
  larch_device_close(dev);
  std::printf("planes_moe: %s\n", failed ? "FAIL" : "ok");
  return failed ? 1 : 0;
}
