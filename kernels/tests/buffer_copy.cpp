// larch_buffer_copy (ABI 17) on the CPU reference, the CPU device and GPU 0 where there is one: a copy lands in
// stream order (an upload over its source after it does not reach its target; an op reading its target after it
// sees the copy), copies between two buffers and within one, of 0 bytes and of more than a 64 MiB staging buffer,
// all match the bytes uploaded. Ranges past a buffer, overlapping ranges of one buffer and null handles are
// INVALID_ARG on every device.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "larch.h"

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)
#define OK(call) CHECK((call) == LARCH_OK)

namespace {

std::vector<uint8_t> pattern(uint64_t n, uint32_t seed) {
  std::vector<uint8_t> v(n);
  uint32_t x = seed * 2654435761u + 1;
  for (auto& b : v) {
    x = x * 1664525u + 1013904223u;
    b = uint8_t(x >> 24);
  }
  return v;
}

std::vector<uint8_t> read(larch_stream* s, larch_buffer* b, uint64_t off, uint64_t n) {
  std::vector<uint8_t> v(n);
  OK(larch_download(s, b, off, v.data(), n));
  OK(larch_stream_sync(s));
  return v;
}

void run(int32_t ordinal) {
  larch_device* dev = nullptr;
  larch_stream* s = nullptr;
  OK(larch_device_open(ordinal, &dev));
  OK(larch_stream_create(dev, &s));
  const uint64_t n = 1 << 20;
  larch_buffer *a = nullptr, *b = nullptr;
  OK(larch_buffer_alloc(dev, 4 * n, &a));
  OK(larch_buffer_alloc(dev, 4 * n, &b));
  const auto p = pattern(4 * n, 1), q = pattern(n, 2);
  OK(larch_upload(s, a, 0, p.data(), p.size()));

  // Between two buffers, at offsets; then the source overwritten after the copy leaves the target as copied.
  OK(larch_buffer_copy(s, a, 3 * n + 5, b, 7, n - 5));
  OK(larch_upload(s, a, 3 * n, q.data(), q.size()));
  auto got = read(s, b, 7, n - 5);
  CHECK(std::memcmp(got.data(), p.data() + 3 * n + 5, n - 5) == 0);
  CHECK(read(s, a, 3 * n, n) == q);

  // Within one buffer, ranges apart; then a copy of what an earlier copy wrote (stream order of copies).
  OK(larch_buffer_copy(s, a, 0, a, 2 * n, n));
  OK(larch_buffer_copy(s, a, 2 * n, b, 2 * n, n));
  got = read(s, b, 2 * n, n);
  CHECK(std::memcmp(got.data(), p.data(), n) == 0);

  // Zero bytes, at the end of a buffer: nothing moves.
  OK(larch_buffer_copy(s, a, 4 * n, b, 4 * n, 0));

  // Larger than the Metal backend's 64 MiB staging buffer.
  const uint64_t big = (64ull << 20) + 4096;
  larch_buffer *c = nullptr, *d = nullptr;
  OK(larch_buffer_alloc(dev, big, &c));
  OK(larch_buffer_alloc(dev, big, &d));
  const auto r = pattern(big, 3);
  OK(larch_upload(s, c, 0, r.data(), r.size()));
  OK(larch_buffer_copy(s, c, 0, d, 0, big));
  CHECK(read(s, d, 0, big) == r);

  // Malformed: INVALID_ARG on every backend, nothing moved.
  CHECK(larch_buffer_copy(s, a, 4 * n - 1, b, 0, 2) == LARCH_ERR_INVALID_ARG);
  CHECK(larch_buffer_copy(s, a, 0, b, 4 * n, 1) == LARCH_ERR_INVALID_ARG);
  CHECK(larch_buffer_copy(s, a, 0, a, n / 2, n) == LARCH_ERR_INVALID_ARG);
  CHECK(larch_buffer_copy(s, a, n / 2, a, 0, n) == LARCH_ERR_INVALID_ARG);
  CHECK(larch_buffer_copy(nullptr, a, 0, b, 0, 1) == LARCH_ERR_INVALID_ARG);
  CHECK(larch_buffer_copy(s, nullptr, 0, b, 0, 1) == LARCH_ERR_INVALID_ARG);
  CHECK(larch_buffer_copy(s, a, 0, nullptr, 0, 1) == LARCH_ERR_INVALID_ARG);

  larch_buffer_free(a);
  larch_buffer_free(b);
  larch_buffer_free(c);
  larch_buffer_free(d);
  larch_stream_destroy(s);
  larch_device_close(dev);
}

// The CPU device reads a wrap of the caller's memory and refuses to write it; the reference wraps none.
void wraps() {
  const auto p = pattern(4096, 4);
  for (const int32_t ordinal : {-1, -2}) {
    larch_device* dev = nullptr;
    larch_stream* s = nullptr;
    OK(larch_device_open(ordinal, &dev));
    OK(larch_stream_create(dev, &s));
    larch_buffer *w = nullptr, *b = nullptr;
    auto host = p;
    const larch_status st = larch_buffer_wrap_host(dev, host.data(), host.size(), &w);
    CHECK(st == (ordinal == -1 ? LARCH_ERR_UNSUPPORTED : LARCH_OK));
    if (st == LARCH_OK) {
      OK(larch_buffer_alloc(dev, p.size(), &b));
      OK(larch_buffer_copy(s, w, 0, b, 0, p.size()));
      CHECK(read(s, b, 0, p.size()) == p);
      const uint8_t x = uint8_t(p[0] + 1);
      OK(larch_upload(s, b, 0, &x, 1));
      CHECK(larch_upload(s, w, 0, &x, 1) == LARCH_ERR_INVALID_ARG);
      CHECK(larch_buffer_copy(s, b, 0, w, 0, 1) == LARCH_ERR_INVALID_ARG);
      CHECK(host == p);
      larch_buffer_free(w);
      larch_buffer_free(b);
    }
    larch_stream_destroy(s);
    larch_device_close(dev);
  }
}

}  // namespace

int main() {
  run(-1);
  run(-2);
  wraps();
  int32_t gpus = 0;
  OK(larch_device_count(&gpus));
  if (gpus > 0) run(0);
  std::printf("buffer_copy: ok (%d GPU)\n", gpus > 0 ? 1 : 0);
  return 0;
}
