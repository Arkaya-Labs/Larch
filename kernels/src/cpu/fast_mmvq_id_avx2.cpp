// The fast CPU backend's mmvq_id on x86-64 with AVX2 and FMA (kernels/CMakeLists.txt gives this file its
// flags; fast_cpu.cpp checks the CPU before it calls in).
#include <immintrin.h>

#include "larch.h"
#define LARCH_FAST_IQ 1  // the i-quants below
#include "common/iq_tables.h"
#include "cpu/fast_mmvq_id.inc"

namespace {

float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// Bytes [8 i, 8 i + 8) of b as f32, unsigned (U) or signed.
template <bool U>
__m256 f8(__m128i b) {
  return _mm256_cvtepi32_ps(U ? _mm256_cvtepu8_epi32(b) : _mm256_cvtepi8_epi32(b));
}

// sum over 32 bytes q (values as f32, U unsigned) times x[0, 32), into 8 lanes.
template <bool U>
__m256 dot32(__m256i q, const float* x) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  __m256 p = _mm256_mul_ps(f8<U>(lo), _mm256_loadu_ps(x));
  p = _mm256_fmadd_ps(f8<U>(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(x + 8), p);
  p = _mm256_fmadd_ps(f8<U>(hi), _mm256_loadu_ps(x + 16), p);
  return _mm256_fmadd_ps(f8<U>(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(x + 24), p);
}

// acc + sum over 32 unsigned bytes q decoded as d q - m (the reference's weights, rounded as it rounds them)
// times x[0, 32).
__m256 dot32_dm(__m256i q, const float* x, float d, float m, __m256 acc) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  const __m256 dv = _mm256_set1_ps(d), mv = _mm256_set1_ps(m);
  const auto w = [&](__m128i b) { return _mm256_sub_ps(_mm256_mul_ps(dv, f8<true>(b)), mv); };
  acc = _mm256_fmadd_ps(w(lo), _mm256_loadu_ps(x), acc);
  acc = _mm256_fmadd_ps(w(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(x + 8), acc);
  acc = _mm256_fmadd_ps(w(hi), _mm256_loadu_ps(x + 16), acc);
  return _mm256_fmadd_ps(w(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(x + 24), acc);
}

// The same with two scales: bytes [0, 16) by s0 and [16, 32) by s1.
__m256 dot32x2(__m256i q, const float* x, float s0, float s1, __m256 acc) {
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  __m256 p = _mm256_mul_ps(f8<false>(lo), _mm256_loadu_ps(x));
  p = _mm256_fmadd_ps(f8<false>(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(x + 8), p);
  acc = _mm256_fmadd_ps(_mm256_set1_ps(s0), p, acc);
  p = _mm256_mul_ps(f8<false>(hi), _mm256_loadu_ps(x + 16));
  p = _mm256_fmadd_ps(f8<false>(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(x + 24), p);
  return _mm256_fmadd_ps(_mm256_set1_ps(s1), p, acc);
}

template <bool Q5>
float dot_k4(const uint8_t* w, const float* x, int64_t k) {
  constexpr int BYTES = Q5 ? 176 : 144;
  const __m256i m4 = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi8(1);
  // Two accumulators: one chain serializes on FMA latency (the NEON twin ran 2x slower that way).
  __m256 a0 = _mm256_setzero_ps(), a1 = a0;
  for (int64_t b = 0; b < k / 256; ++b, w += BYTES, x += 256) {
    const float d = h2f(w), min = h2f(w + 2);
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
    const uint8_t* q = w + (Q5 ? 48 : 16);
    for (int is = 0; is < 8; is += 2, q += 32) {
      uint8_t sc, m;
      scale_min_k4(is, w + 4, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      scale_min_k4(is + 1, w + 4, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
      __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
      if (Q5) {
        const __m128i s1 = _mm_cvtsi32_si128(is), s2 = _mm_cvtsi32_si128(is + 1);
        lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, s1), one), 4));
        hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, s2), one), 4));
      }
      a0 = dot32_dm(lo, x + 32 * is, d1, m1, a0);
      a1 = dot32_dm(hi, x + 32 * is + 32, d2, m2, a1);
    }
  }
  return hsum(_mm256_add_ps(a0, a1));
}

float dot_q4_k(const uint8_t* w, const float* x, int64_t k) { return dot_k4<false>(w, x, k); }
float dot_q5_k(const uint8_t* w, const float* x, int64_t k) { return dot_k4<true>(w, x, k); }

// 32 Q3_K weights of quarter u of half n, as signed bytes: bits 2u of qs, minus 4 unless bit 4n + u of hm is set.
__m256i q3(__m256i qs, __m256i hm, int n, int u) {
  const __m256i lo = _mm256_and_si256(_mm256_srl_epi16(qs, _mm_cvtsi32_si128(2 * u)), _mm256_set1_epi8(3));
  const __m256i hb = _mm256_and_si256(_mm256_srl_epi16(hm, _mm_cvtsi32_si128(4 * n + u)), _mm256_set1_epi8(1));
  return _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hb, 2)), _mm256_set1_epi8(4));
}

float dot_q3_k(const uint8_t* w, const float* x, int64_t k) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0;  // two chains, as dot_k4
  for (int64_t b = 0; b < k / 256; ++b, w += 110, x += 256) {
    const float d = h2f(w + 108);
    int sc[16];
    scales_q3_k(w + 96, sc);
    const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    for (int n = 0; n < 2; ++n) {
      const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32 + 32 * n));
      for (int u = 0; u < 4; ++u) {
        const int is = 8 * n + 2 * u;
        __m256& acc = u & 1 ? a1 : a0;
        acc = dot32x2(q3(qs, hm, n, u), x + 128 * n + 32 * u, d * float(sc[is]), d * float(sc[is + 1]), acc);
      }
    }
  }
  return hsum(_mm256_add_ps(a0, a1));
}

float dot_q6_k(const uint8_t* w, const float* x, int64_t k) {
  const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(3), off = _mm256_set1_epi8(32);
  __m256 acc = _mm256_setzero_ps();
  for (int64_t b = 0; b < k / 256; ++b, w += 210, x += 256) {
    const uint8_t* ql = w;
    const uint8_t* qh = w + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192);
    const float d = h2f(w + 208);
    for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8) {
      const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
      const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
      const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
      const auto high = [&](int shift) {  // bits shift, shift + 1 of h, moved to 4 and 5
        return _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, shift), m2), 4);
      };
      const auto q = [&](__m256i nib, int shift) { return _mm256_sub_epi8(_mm256_or_si256(nib, high(shift)), off); };
      const __m256i q1 = q(_mm256_and_si256(a, m4), 0), q2 = q(_mm256_and_si256(c, m4), 2);
      const __m256i q3 = q(_mm256_and_si256(_mm256_srli_epi16(a, 4), m4), 4);
      const __m256i q4 = q(_mm256_and_si256(_mm256_srli_epi16(c, 4), m4), 6);
      const float* xa = x + n;
      acc = dot32x2(q1, xa, d * float(sc[0]), d * float(sc[1]), acc);
      acc = dot32x2(q2, xa + 32, d * float(sc[2]), d * float(sc[3]), acc);
      acc = dot32x2(q3, xa + 64, d * float(sc[4]), d * float(sc[5]), acc);
      acc = dot32x2(q4, xa + 96, d * float(sc[6]), d * float(sc[7]), acc);
    }
  }
  return hsum(acc);
}

float dot_q8_0(const uint8_t* w, const float* x, int64_t k) {
  __m256 acc = _mm256_setzero_ps();
  for (int64_t b = 0; b < k / 32; ++b, w += 34, x += 32) {
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 2));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(w)), dot32<false>(q, x), acc);
  }
  return hsum(acc);
}

// 8 bytes of b as f32 times s, minus m: a product then a difference, as the reference rounds them.
template <bool U>
void put8(float* y, __m128i b, __m256 s, __m256 m) {
  _mm256_storeu_ps(y, _mm256_sub_ps(_mm256_mul_ps(s, f8<U>(b)), m));
}

// 32 bytes q decoded as s q - m into y[0, 32).
template <bool U>
void put32(float* y, __m256i q, float s, float m) {
  const __m256 sv = _mm256_set1_ps(s), mv = _mm256_set1_ps(m);
  const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
  put8<U>(y, lo, sv, mv);
  put8<U>(y + 8, _mm_srli_si128(lo, 8), sv, mv);
  put8<U>(y + 16, hi, sv, mv);
  put8<U>(y + 24, _mm_srli_si128(hi, 8), sv, mv);
}

template <bool Q5>
void decode_k4(const uint8_t* w, int64_t k, float* y) {
  constexpr int BYTES = Q5 ? 176 : 144;
  const __m256i m4 = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi8(1);
  for (int64_t b = 0; b < k / 256; ++b, w += BYTES) {
    const float d = h2f(w), min = h2f(w + 2);
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
    const uint8_t* q = w + (Q5 ? 48 : 16);
    for (int is = 0; is < 8; is += 2, q += 32, y += 64) {
      uint8_t sc, m;
      scale_min_k4(is, w + 4, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      scale_min_k4(is + 1, w + 4, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
      __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
      if (Q5) {
        const __m128i s1 = _mm_cvtsi32_si128(is), s2 = _mm_cvtsi32_si128(is + 1);
        lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, s1), one), 4));
        hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, s2), one), 4));
      }
      put32<true>(y, lo, d1, m1);
      put32<true>(y + 32, hi, d2, m2);
    }
  }
}

void decode_q4_k(const uint8_t* w, int64_t k, float* y) { decode_k4<false>(w, k, y); }
void decode_q5_k(const uint8_t* w, int64_t k, float* y) { decode_k4<true>(w, k, y); }

void decode_q3_k(const uint8_t* w, int64_t k, float* y) {
  const __m256 zero = _mm256_setzero_ps();
  for (int64_t b = 0; b < k / 256; ++b, w += 110) {
    const float d = h2f(w + 108);
    int sc[16];
    scales_q3_k(w + 96, sc);
    const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    for (int n = 0; n < 2; ++n) {
      const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32 + 32 * n));
      for (int u = 0; u < 4; ++u, y += 32) {  // y[128 n + 32 u + l] = (d sc[8 n + 2 u + l / 16]) q, as the reference
        const __m256i q = q3(qs, hm, n, u);
        const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
        const __m256 s0 = _mm256_set1_ps(d * float(sc[8 * n + 2 * u])), s1 = _mm256_set1_ps(d * float(sc[8 * n + 2 * u + 1]));
        put8<false>(y, lo, s0, zero);
        put8<false>(y + 8, _mm_srli_si128(lo, 8), s0, zero);
        put8<false>(y + 16, hi, s1, zero);
        put8<false>(y + 24, _mm_srli_si128(hi, 8), s1, zero);
      }
    }
  }
}

void decode_q6_k(const uint8_t* w, int64_t k, float* y) {
  const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(3), off = _mm256_set1_epi8(32);
  const __m256 zero = _mm256_setzero_ps();
  for (int64_t b = 0; b < k / 256; ++b, w += 210) {
    const uint8_t* ql = w;
    const uint8_t* qh = w + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192);
    const float d = h2f(w + 208);
    for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8, y += 128) {
      const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
      const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
      const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
      const auto high = [&](int shift) { return _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, shift), m2), 4); };
      const auto q = [&](__m256i nib, int shift) { return _mm256_sub_epi8(_mm256_or_si256(nib, high(shift)), off); };
      const __m256i qs[4] = {q(_mm256_and_si256(a, m4), 0), q(_mm256_and_si256(c, m4), 2),
                             q(_mm256_and_si256(_mm256_srli_epi16(a, 4), m4), 4),
                             q(_mm256_and_si256(_mm256_srli_epi16(c, 4), m4), 6)};
      for (int u = 0; u < 4; ++u) {  // y[32 u + l] = (d sc[2 u + l / 16]) q, as the reference's (d sc) q
        const __m128i lo = _mm256_castsi256_si128(qs[u]), hi = _mm256_extracti128_si256(qs[u], 1);
        const __m256 s0 = _mm256_set1_ps(d * float(sc[2 * u])), s1 = _mm256_set1_ps(d * float(sc[2 * u + 1]));
        put8<false>(y + 32 * u, lo, s0, zero);
        put8<false>(y + 32 * u + 8, _mm_srli_si128(lo, 8), s0, zero);
        put8<false>(y + 32 * u + 16, hi, s1, zero);
        put8<false>(y + 32 * u + 24, _mm_srli_si128(hi, 8), s1, zero);
      }
    }
  }
}

void decode_q8_0(const uint8_t* w, int64_t k, float* y) {
  const __m256 zero = _mm256_setzero_ps();
  for (int64_t b = 0; b < k / 32; ++b, w += 34, y += 32) {
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 2));
    const __m256 d = _mm256_set1_ps(h2f(w));
    const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
    put8<false>(y, lo, d, zero);
    put8<false>(y + 8, _mm_srli_si128(lo, 8), d, zero);
    put8<false>(y + 16, hi, d, zero);
    put8<false>(y + 24, _mm_srli_si128(hi, 8), d, zero);
  }
}


// GGML's i-quants. Each type's each() calls f(q, s0, s1) for every 32 weights of a block at w: q the signed bytes, s0
// the scale of the first 16 and s1 of the rest, rounded as the reference's.
constexpr uint32_t IQ3S_GRID[512] = {LARCH_IQ3S_GRID}, IQ3XXS_GRID[256] = {LARCH_IQ3XXS_GRID};
constexpr uint64_t IQ2S_GRID[1024] = {LARCH_IQ2S_GRID}, IQ2XXS_GRID[256] = {LARCH_IQ2XXS_GRID};
constexpr uint64_t IQ2XS_GRID[512] = {LARCH_IQ2XS_GRID}, IQ1S_GRID[2048] = {LARCH_IQ1S_GRID};

uint32_t le32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

// q with byte j negated where bit j of signs is set.
__m256i signed32(__m256i q, uint32_t signs) {
  const __m256i at = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                                      3, 3, 3, 3);
  const __m256i bit = _mm256_set1_epi64x(int64_t(0x8040201008040201u));
  const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(int(signs)), at), bit);
  const __m256i neg = _mm256_cmpeq_epi8(b, bit);
  return _mm256_sub_epi8(_mm256_xor_si256(q, neg), neg);
}

// The 32 signs of an XXS type's word: four 7-bit fields, each with an eighth bit that makes its count of ones even.
uint32_t signs_xxs(uint32_t s) {
  const uint32_t v = (s & 0x7F) | (s << 1 & 0x7F00) | (s << 2 & 0x7F0000) | (s << 3 & 0x7F000000);
  uint32_t p = v ^ v >> 4;  // bits 0 to 3 of each byte, then 0 and 1, then 0 alone hold its parity
  p ^= p >> 2;
  p ^= p >> 1;
  return v | (p & 0x01010101) << 7;
}

// 16 bytes of 4-bit indices into kvalues_iq4nl: the low nibbles, then the high ones.
__m256i nl32(const uint8_t* q) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_setr_epi8(LARCH_KVALUES_IQ4NL));
  const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
  const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), _mm256_set1_epi8(0x0F));
  return _mm256_shuffle_epi8(table, nib);
}

struct iq4_nl {
  static constexpr int BYTES = 18, WEIGHTS = 32;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    f(nl32(w + 2), d, d);
  }
};

struct iq4_xs {
  static constexpr int BYTES = 136, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    const int sh = w[2] | w[3] << 8;
    for (int i = 0; i < 8; ++i) {
      const float s = d * float(((w[4 + i / 2] >> 4 * (i % 2) & 0xF) | (sh >> 2 * i & 3) << 4) - 32);
      f(nl32(w + 8 + 16 * i), s, s);
    }
  }
};

struct iq3_s {
  static constexpr int BYTES = 110, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    for (int i = 0; i < 8; ++i) {
      const float s = d * float(1 + 2 * (w[106 + i / 2] >> 4 * (i % 2) & 0xF));
      const uint8_t* q = w + 2 + 8 * i;
      const uint32_t qh = w[66 + i];
      const auto g = [&](int l) { return int(IQ3S_GRID[q[l] | (qh >> l & 1) << 8]); };
      f(signed32(_mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7)), le32(w + 74 + 4 * i)), s, s);
    }
  }
};

struct iq3_xxs {
  static constexpr int BYTES = 98, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    for (int i = 0; i < 8; ++i) {
      const uint8_t* q = w + 2 + 8 * i;
      const uint32_t v = le32(w + 66 + 4 * i);
      const float s = d * (0.5f + float(v >> 28)) * 0.5f;
      const auto g = [&](int l) { return int(IQ3XXS_GRID[q[l]]); };
      f(signed32(_mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7)), signs_xxs(v)), s, s);
    }
  }
};

struct iq2_s {
  static constexpr int BYTES = 82, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    for (int i = 0; i < 8; ++i) {
      const uint8_t *q = w + 2 + 4 * i, qh = w[66 + i], sc = w[74 + i];
      const auto g = [&](int l) { return int64_t(IQ2S_GRID[q[l] | (qh >> 2 * l & 3) << 8]); };
      f(signed32(_mm256_setr_epi64x(g(0), g(1), g(2), g(3)), le32(w + 34 + 4 * i)),
        d * (0.5f + float(sc & 0xF)) * 0.25f, d * (0.5f + float(sc >> 4)) * 0.25f);
    }
  }
};

struct iq2_xxs {
  static constexpr int BYTES = 66, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    for (int i = 0; i < 8; ++i) {
      const uint8_t* q = w + 2 + 8 * i;
      const uint32_t v = le32(q + 4);
      const float s = d * (0.5f + float(v >> 28)) * 0.25f;
      const auto g = [&](int l) { return int64_t(IQ2XXS_GRID[q[l]]); };
      f(signed32(_mm256_setr_epi64x(g(0), g(1), g(2), g(3)), signs_xxs(v)), s, s);
    }
  }
};

struct iq2_xs {
  static constexpr int BYTES = 74, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    for (int i = 0; i < 8; ++i) {
      const uint32_t q[2] = {le32(w + 2 + 8 * i), le32(w + 6 + 8 * i)};
      const uint8_t sc = w[66 + i];
      const uint32_t v = (q[0] >> 9 & 0x7F) | (q[0] >> 25) << 7 | (q[1] >> 9 & 0x7F) << 14 | (q[1] >> 25) << 21;
      const auto g = [&](int l) { return int64_t(IQ2XS_GRID[q[l / 2] >> 16 * (l % 2) & 511]); };
      f(signed32(_mm256_setr_epi64x(g(0), g(1), g(2), g(3)), signs_xxs(v)), d * (0.5f + float(sc & 0xF)) * 0.25f,
        d * (0.5f + float(sc >> 4)) * 0.25f);
    }
  }
};

// The IQ1 types' 32 weights as 8 g + 1 or 8 g - 1 (bit l of neg: weights 8 l + [0, 8) shift down), so at an eighth of
// their scale: g the grid points' -1, 0 and 1. Exact, as the reference's.
__m256i ternary32(const int64_t (&g)[4], uint32_t neg) {
  const auto one = [&](int l) { return int64_t(neg >> l & 1 ? ~uint64_t(0) : 0x0101010101010101u); };
  __m256i v = _mm256_setr_epi64x(g[0], g[1], g[2], g[3]);
  for (int i = 0; i < 3; ++i) v = _mm256_add_epi8(v, v);
  return _mm256_add_epi8(v, _mm256_setr_epi64x(one(0), one(1), one(2), one(3)));
}

struct iq1_s {
  static constexpr int BYTES = 50, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const float d = h2f(w);
    for (int i = 0; i < 8; ++i) {
      const uint8_t* q = w + 2 + 4 * i;
      const uint32_t h = uint32_t(w[34 + 2 * i] | w[35 + 2 * i] << 8);
      const float s = d * float(2 * (h >> 12 & 7) + 1) * 0.125f;
      const auto g = [&](int l) { return int64_t(IQ1S_GRID[q[l] | (h >> 3 * l & 7) << 8]); };
      f(ternary32({g(0), g(1), g(2), g(3)}, h >> 15 ? 0xF : 0), s, s);
    }
  }
};

struct iq1_m {
  static constexpr int BYTES = 56, WEIGHTS = 256;
  template <class F>
  static void each(const uint8_t* w, F f) {
    const uint8_t db[2] = {uint8_t(w[49] >> 4 | (w[51] & 0xF0)), uint8_t(w[53] >> 4 | (w[55] & 0xF0))};
    const float d = h2f(db);
    for (int i = 0; i < 8; ++i) {
      const uint8_t* q = w + 4 * i;
      const uint32_t h = uint32_t(w[32 + 2 * i] | w[33 + 2 * i] << 8);
      const int sc = (w[48 + i / 2 * 2] | w[49 + i / 2 * 2] << 8) >> 6 * (i % 2);
      const auto g = [&](int l) { return int64_t(IQ1S_GRID[q[l] | (h >> 4 * l & 7) << 8]); };
      f(ternary32({g(0), g(1), g(2), g(3)}, (h >> 3 & 1) | (h >> 6 & 2) | (h >> 9 & 4) | (h >> 12 & 8)),
        d * float(2 * (sc & 7) + 1) * 0.125f, d * float(2 * (sc >> 3 & 7) + 1) * 0.125f);
    }
  }
};

template <class T>
float dot_iq(const uint8_t* w, const float* x, int64_t k) {
  __m256 a = _mm256_setzero_ps(), next = a;  // two chains, as dot_k4
  for (int64_t b = 0; b < k / T::WEIGHTS; ++b, w += T::BYTES)
    T::each(w, [&](__m256i q, float s0, float s1) {
      const __m256 sum = dot32x2(q, x, s0, s1, a);
      a = next, next = sum, x += 32;
    });
  return hsum(_mm256_add_ps(a, next));
}

template <class T>
void decode_iq(const uint8_t* w, int64_t k, float* y) {
  const __m256 zero = _mm256_setzero_ps();
  for (int64_t b = 0; b < k / T::WEIGHTS; ++b, w += T::BYTES)
    T::each(w, [&](__m256i q, float s0, float s1) {
      const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
      const __m256 v0 = _mm256_set1_ps(s0), v1 = _mm256_set1_ps(s1);
      put8<false>(y, lo, v0, zero);
      put8<false>(y + 8, _mm_srli_si128(lo, 8), v0, zero);
      put8<false>(y + 16, hi, v1, zero);
      put8<false>(y + 24, _mm_srli_si128(hi, 8), v1, zero);
      y += 32;
    });
}

float dot_iq4_nl(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq4_nl>(w, x, k); }
void decode_iq4_nl(const uint8_t* w, int64_t k, float* y) { decode_iq<iq4_nl>(w, k, y); }
float dot_iq4_xs(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq4_xs>(w, x, k); }
void decode_iq4_xs(const uint8_t* w, int64_t k, float* y) { decode_iq<iq4_xs>(w, k, y); }
float dot_iq3_s(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq3_s>(w, x, k); }
void decode_iq3_s(const uint8_t* w, int64_t k, float* y) { decode_iq<iq3_s>(w, k, y); }
float dot_iq3_xxs(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq3_xxs>(w, x, k); }
void decode_iq3_xxs(const uint8_t* w, int64_t k, float* y) { decode_iq<iq3_xxs>(w, k, y); }
float dot_iq2_s(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq2_s>(w, x, k); }
void decode_iq2_s(const uint8_t* w, int64_t k, float* y) { decode_iq<iq2_s>(w, k, y); }
float dot_iq2_xxs(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq2_xxs>(w, x, k); }
void decode_iq2_xxs(const uint8_t* w, int64_t k, float* y) { decode_iq<iq2_xxs>(w, k, y); }
float dot_iq2_xs(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq2_xs>(w, x, k); }
void decode_iq2_xs(const uint8_t* w, int64_t k, float* y) { decode_iq<iq2_xs>(w, k, y); }
float dot_iq1_s(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq1_s>(w, x, k); }
void decode_iq1_s(const uint8_t* w, int64_t k, float* y) { decode_iq<iq1_s>(w, k, y); }
float dot_iq1_m(const uint8_t* w, const float* x, int64_t k) { return dot_iq<iq1_m>(w, x, k); }
void decode_iq1_m(const uint8_t* w, int64_t k, float* y) { decode_iq<iq1_m>(w, k, y); }

}  // namespace

namespace cpu {

void fast_dot_tile(const float* const* w, const float* const* x, int64_t k, float* out) {
  // 4 w by 3 x: 12 accumulators, the 3 x of a step held, one w at a time (16 registers).
  __m256 a[12];
  for (__m256& v : a) v = _mm256_setzero_ps();
  for (int64_t i = 0; i < k; i += 8) {
    const __m256 x0 = _mm256_loadu_ps(x[0] + i), x1 = _mm256_loadu_ps(x[1] + i), x2 = _mm256_loadu_ps(x[2] + i);
    for (int c = 0; c < 4; ++c) {
      const __m256 u = _mm256_loadu_ps(w[c] + i);
      a[3 * c] = _mm256_fmadd_ps(u, x0, a[3 * c]);
      a[3 * c + 1] = _mm256_fmadd_ps(u, x1, a[3 * c + 1]);
      a[3 * c + 2] = _mm256_fmadd_ps(u, x2, a[3 * c + 2]);
    }
  }
  for (int t = 0; t < 12; ++t) out[t] = hsum(a[t]);
}

}  // namespace cpu
