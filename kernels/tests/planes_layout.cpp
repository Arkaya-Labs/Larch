// The tile-local plane layout (src/metal/planes_abi.h, Splash's weight image for Q3_K, Q4_K, Q5_K, Q6_K and Q8_0 in
// 64-row tiles of the tensor's GGUF size) through larch_planes_repack: every element of random tensors of 3 tiles and
// 1 to 8 blocks a row, decoded from the planes as the column tile decodes it (planes::decode, each value rounded once
// to half), against the CPU reference's larch_dequant of the native rows. Equal bytes for the formats whose value is
// one product (Q3_K, Q6_K, Q8_0: the reference rounds the same f32 product to f16); within one f16 ulp for Q4_K and
// Q5_K, whose fused multiply-add rounds once where the reference rounds the product and the difference.
// Also: the planes are the GGUF rows' size and the repack writes every byte of them (two fills give equal bytes), a
// repack in place (src == dst) gives the same bytes, and the malformed calls are INVALID_ARG. Runs on the CPU device
// everywhere.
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

static void expect(larch_status got, larch_status want, const char* what) {
  if (got == want) return;
  std::fprintf(stderr, "planes_layout: %s returned %d, want %d\n", what, int(got), int(want));
  ++failed;
}

// The CPU reference's f16 dequant of [rows, k] native rows w of dtype t.
static std::vector<uint16_t> dequant(larch_device* cpu, larch_stream* s, larch_dtype t, const bytes& w, int64_t rows,
                                     int64_t k) {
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
  return ref;
}

int main() {
  larch_device* cpu = nullptr;
  larch_stream* s = nullptr;
  OK(larch_device_open(-1, &cpu));
  OK(larch_stream_create(cpu, &s));
  rng g(53);
  const larch_dtype formats[] = {LARCH_Q3_K, LARCH_Q4_K, LARCH_Q5_K, LARCH_Q6_K, LARCH_Q8_0};
  const int64_t rows = 3 * PL_TILE_ROWS;
  for (const larch_dtype t : formats) {
    const uint32_t fmt = planes::format_of_ggml(ggml_of(t));
    if (fmt >= PL_FORMATS) {
      std::fprintf(stderr, "planes_layout: %s has no plane format\n", DTYPE[t]);
      ++failed;
      continue;
    }
    for (int64_t blocks = 1; blocks <= 8; ++blocks) {
      const int64_t k = blocks * block_of(t);
      const bytes w = quant(t, rows, k, g);
      const std::vector<uint16_t> ref = dequant(cpu, s, t, w, rows, k);

      // The planes, repacked into two fills: equal bytes, so the repack wrote every one.
      bytes p(w.size(), 0xAA), p2(w.size(), 0x55), in_place = w;
      OK(larch_planes_repack(t, w.data(), p.data(), uint64_t(rows), uint64_t(k)));
      OK(larch_planes_repack(t, w.data(), p2.data(), uint64_t(rows), uint64_t(k)));
      OK(larch_planes_repack(t, in_place.data(), in_place.data(), uint64_t(rows), uint64_t(k)));
      const pl_offsets o = pl_layout(fmt, uint64_t(rows), uint64_t(k));
      const uint64_t row_bytes = uint64_t(k / block_of(t) * block_bytes(t));
      const bool sized = o.bytes == w.size() && o.tile_bytes == PL_TILE_ROWS * row_bytes && o.plane1 % 16 == 0 &&
                         o.meta % 16 == 0 && o.meta <= o.tile_bytes;
      const bool unwritten = p != p2, moved = in_place != p;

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
          static_cast<void>(std::frexp(a, &ex));  // MSVC marks frexp [[nodiscard]]
          const float ulp = std::ldexp(1.0f, ex - 11 < -24 ? -24 : ex - 11);
          if (!exact && std::fabs(mine - want) <= ulp) {
            ++off_by_ulp;
            continue;
          }
          if (bad++ < 5)
            std::fprintf(stderr, "planes_layout: %s k %lld row %lld element %lld: planes %.9g, dequant %.9g\n",
                         DTYPE[t], (long long)k, (long long)n, (long long)e, double(mine), double(want));
        }
      const bool fail = bad || !sized || unwritten || moved;
      std::printf("planes_layout: %s %lldx%lld: %s (%lld differ, %lld one ulp apart%s%s%s)\n", DTYPE[t],
                  (long long)rows, (long long)k, fail ? "FAIL" : "ok", (long long)bad, (long long)off_by_ulp,
                  sized ? "" : ", not the GGUF size or misaligned", unwritten ? ", bytes left unwritten" : "",
                  moved ? ", in place differs" : "");
      if (fail) ++failed;
    }
  }

  // Malformed calls: INVALID_ARG, and dst untouched.
  const bytes w = quant(LARCH_Q4_K, 2 * PL_TILE_ROWS, 256, g);
  bytes d(w.size(), 0xAA);
  const bytes d0 = d;
  expect(larch_planes_repack(LARCH_F16, w.data(), d.data(), 128, 256), LARCH_ERR_INVALID_ARG, "f16");
  expect(larch_planes_repack(LARCH_Q2_K, w.data(), d.data(), 128, 256), LARCH_ERR_INVALID_ARG, "q2_k");
  expect(larch_planes_repack(LARCH_Q4_0, w.data(), d.data(), 128, 256), LARCH_ERR_INVALID_ARG, "q4_0");
  expect(larch_planes_repack(LARCH_PL_Q4_K, w.data(), d.data(), 128, 256), LARCH_ERR_INVALID_ARG, "pl_q4_k");
  expect(larch_planes_repack(larch_dtype(99), w.data(), d.data(), 128, 256), LARCH_ERR_INVALID_ARG, "dtype 99");
  expect(larch_planes_repack(LARCH_Q4_K, w.data(), d.data(), 96, 256), LARCH_ERR_INVALID_ARG, "96 rows");
  expect(larch_planes_repack(LARCH_Q4_K, w.data(), d.data(), 64, 128), LARCH_ERR_INVALID_ARG, "k 128");
  expect(larch_planes_repack(LARCH_Q4_K, w.data(), d.data(), 64, 0), LARCH_ERR_INVALID_ARG, "k 0");
  expect(larch_planes_repack(LARCH_Q4_K, nullptr, d.data(), 128, 256), LARCH_ERR_INVALID_ARG, "null src");
  expect(larch_planes_repack(LARCH_Q4_K, w.data(), nullptr, 128, 256), LARCH_ERR_INVALID_ARG, "null dst");
  expect(larch_planes_repack(LARCH_Q8_0, w.data(), d.data(), uint64_t(1) << 62, 1ull << 40), LARCH_ERR_INVALID_ARG,
         "past u64 bytes");
  if (d != d0) {
    std::fprintf(stderr, "planes_layout: a refused repack wrote dst\n");
    ++failed;
  }
  // No rows: nothing to do.
  expect(larch_planes_repack(LARCH_Q4_K, w.data(), d.data(), 0, 256), LARCH_OK, "0 rows");

  larch_stream_destroy(s);
  larch_device_close(cpu);
  std::printf("planes_layout: %s\n", failed ? "FAIL" : "ok");
  return failed ? 1 : 0;
}
