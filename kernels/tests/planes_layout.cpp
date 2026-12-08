// The plane layout's host repack (src/metal/planes_host.h, Splash's weight image for Q3_K, Q4_K, Q5_K, Q6_K and Q8_0):
// every element of random tensors, decoded from the planes as the column tile decodes it (planes::decode, each value
// rounded once to half), against the CPU reference's larch_dequant of the native rows. Equal bytes for the formats
// whose value is one product (Q3_K, Q6_K, Q8_0: the reference rounds the same f32 product to f16); within one f16 ulp
// for Q4_K and Q5_K, whose fused multiply-add rounds once where the reference rounds the product and the difference.
// Also: the repack writes every plane byte the layout has (no byte left of a 0xAA fill outside the padding) and keeps
// a tile's rows apart (row 64 of a 128-row tensor decodes from tile 1). Runs on the CPU device everywhere.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/metal/planes_host.h"
#include "testdata.h"

static int failed = 0;
#define OK(call)                                                                                     \
  do {                                                                                               \
    const larch_status st_ = (call);                                                                 \
    if (st_ != LARCH_OK) {                                                                           \
      std::fprintf(stderr, "planes_layout: %s returned %d\n", #call, int(st_));                      \
      std::exit(1);                                                                                  \
    }                                                                                                \
  } while (0)

static uint32_t ggml_of(larch_dtype t) {
  switch (t) {
    case LARCH_Q3_K: return 11;
    case LARCH_Q4_K: return 12;
    case LARCH_Q5_K: return 13;
    case LARCH_Q6_K: return 14;
    case LARCH_Q8_0: return 8;
    default: return 0;
  }
}

int main() {
  larch_device* cpu = nullptr;
  larch_stream* s = nullptr;
  OK(larch_device_open(-1, &cpu));
  OK(larch_stream_create(cpu, &s));
  rng g(53);
  const larch_dtype formats[] = {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0};
  const int64_t rows = 128, k = 768;
  for (const larch_dtype t : formats) {
    const uint32_t fmt = planes::format_of_ggml(ggml_of(t));
    if (fmt >= PL_FORMATS) {
      std::fprintf(stderr, "planes_layout: %s has no plane format\n", DTYPE[t]);
      ++failed;
      continue;
    }
    const bytes w = quant(t, rows, k, g);
    const uint64_t row_bytes = uint64_t(k / block_of(t) * block_bytes(t));
    // The reference: the CPU device's dequant of the native rows, f16.
    larch_buffer *wb = nullptr, *ob = nullptr;
    OK(larch_buffer_alloc(cpu, w.size(), &wb));
    OK(larch_buffer_alloc(cpu, uint64_t(rows * k * 2), &ob));
    OK(larch_upload(s, wb, 0, w.data(), w.size()));
    const larch_tensor wt = {wb, 0, t, 2, {rows, k}, {k / block_of(t), 1}};
    const larch_tensor ot = {ob, 0, LARCH_F16, 2, {rows, k}, {k, 1}};
    OK(larch_dequant(s, &wt, &ot));
    std::vector<uint16_t> ref(size_t(rows * k));
    OK(larch_download(s, ob, 0, ref.data(), ref.size() * 2));
    OK(larch_stream_sync(s));
    larch_buffer_free(wb);
    larch_buffer_free(ob);

    const std::vector<uint8_t> p = planes::repack(w.data(), fmt, uint64_t(rows), uint64_t(k), row_bytes);
    const pl_offsets o = pl_layout(fmt, uint64_t(rows), uint64_t(k));
    const bool exact = t == LARCH_Q3_K || t == LARCH_Q6_K || t == LARCH_Q8_0;
    int64_t bad = 0, off_by_ulp = 0;
    for (int64_t n = 0; n < rows; ++n)
      for (int64_t e = 0; e < k; ++e) {
        const float mine = planes::decode(p.data(), fmt, uint64_t(rows), uint64_t(k), uint32_t(n), uint32_t(e / 32),
                                          uint32_t(e % 32));
        const float want = planes::half_bits_to_float(ref[size_t(n * k + e)]);
        if (mine == want || (mine == 0.0f && want == 0.0f)) continue;
        // One f16 ulp of the larger magnitude: 2^(exponent - 10), subnormals 2^-24.
        const float a = std::fmax(std::fabs(mine), std::fabs(want));
        int ex;
        std::frexp(a, &ex);
        const float ulp = std::ldexp(1.0f, ex - 11 < -24 ? -24 : ex - 11);
        if (!exact && std::fabs(mine - want) <= ulp) {
          ++off_by_ulp;
          continue;
        }
        if (bad++ < 5)
          std::fprintf(stderr, "planes_layout: %s row %lld element %lld: planes %.9g, dequant %.9g\n", DTYPE[t],
                       (long long)n, (long long)e, double(mine), double(want));
      }
    // Every byte of the planes is the layout's: repack into a 0xAA-filled copy and compare.
    std::vector<uint8_t> filled(p.size(), 0xAA);
    const uint32_t G = uint32_t(k / 32);
    for (int64_t n = 0; n < rows; ++n)
      for (uint32_t gi = 0; gi < G; ++gi)
        planes::repack_group(w.data() + uint64_t(n) * row_bytes, fmt, G, uint32_t(n), gi, filled.data(),
                             filled.data() + o.plane1, filled.data() + o.meta);
    const pl_format& f = kPlFormats[fmt];
    const uint64_t used[3][2] = {{0, uint64_t(rows) * G * f.plane0_bytes},
                                 {o.plane1, o.plane1 + uint64_t(rows) * G * f.plane1_bytes},
                                 {o.meta, o.meta + uint64_t(rows) * (G / f.meta_groups) * f.meta_bytes}};
    int64_t stale = 0;
    for (const auto& r : used)
      for (uint64_t i = r[0]; i < r[1]; ++i)
        if (filled[i] != p[i]) ++stale;
    // Q3_K's and Q6_K's meta units hold two zero bytes the repack writes; the rest of a byte range is written
    // whole, so a stale byte is a slot the repack never stored.
    std::printf("planes_layout: %s %lldx%lld: %s (%lld differ, %lld one ulp apart, %lld bytes unwritten)\n", DTYPE[t],
                (long long)rows, (long long)k, bad || stale ? "FAIL" : "ok", (long long)bad, (long long)off_by_ulp,
                (long long)stale);
    if (bad || stale) ++failed;
  }
  larch_stream_destroy(s);
  larch_device_close(cpu);
  std::printf("planes_layout: %s\n", failed ? "FAIL" : "ok");
  return failed ? 1 : 0;
}
