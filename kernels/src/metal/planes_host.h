// Host side of the plane layout (planes_abi.h): the repack of native GGUF rows into planes and a decode of one
// element from them, for larch_planes_repack (src/common/planes.cpp), metal_perf and the layout test
// (tests/planes_layout.cpp). The repack is Splash's
// gguf_repack_group (https://github.com/incoai/splash at 26e237f, Apache-2.0, splash/LICENSE,
// runtime/metal/kernels/shared/gguf_repack.metal) for Q3_K, Q4_K, Q5_K, Q6_K and Q8_0, run on the CPU: bits moved,
// none changed. The decode is the value the column tile (planes.metal) multiplies: Splash's staged_linear and
// dequant_chunk (runtime/metal/kernels/common/gguf_staged.h, quant_formats.h), each value rounded once to half.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "planes_abi.h"

namespace planes {

// The plane format of a GGUF type, or PL_FORMATS for one the layout does not take.
inline uint32_t format_of_ggml(uint32_t ggml_type) {
  for (uint32_t f = 0; f < PL_FORMATS; ++f)
    if (kPlFormats[f].ggml_type && kPlFormats[f].ggml_type == ggml_type) return f;
  return PL_FORMATS;
}

// Word w of the little-endian string of 32 slot values of `bits` bits each (1, 2, 4 or 8).
inline uint32_t bit_word(const uint8_t* slots, uint32_t bits, uint32_t w) {
  const uint32_t per = 32 / bits;
  uint32_t word = 0;
  for (uint32_t i = 0; i < per; ++i) word |= uint32_t(slots[w * per + i]) << (bits * i);
  return word;
}
inline void store_word(uint8_t* dst, uint32_t word) { std::memcpy(dst, &word, 4); }
inline void store_bits(const uint8_t* slots, uint32_t bits, uint8_t* dst) {
  for (uint32_t w = 0; w < bits; ++w) store_word(dst + 4 * w, bit_word(slots, bits, w));
}
// 4-bit linear codes: word c holds slots 8c..8c+7, pair p at bits 4p (e0) and 16 + 4p (e1).
inline void store_pairs(const uint8_t* slots, uint8_t* dst) {
  for (uint32_t c = 0; c < 4; ++c) {
    uint32_t word = 0;
    for (uint32_t i = 0; i < 8; ++i) word |= uint32_t(slots[8 * c + i]) << ((i & 1) * 16 + 4 * (i >> 1));
    store_word(dst + 4 * c, word);
  }
}

// Group g of row r (0..63) of a tile of a tensor of G groups a row in format fmt (in-tile offsets o), from its native
// row `row`, into the tile at `tile`. Splash reads Q4_K's and Q5_K's codes as words (gguf_repack_k_words); this reads
// them as bytes, the same slots.
inline void repack_group(const uint8_t* row, uint32_t fmt, const pl_offsets& o, uint32_t r, uint32_t g,
                         uint8_t* tile) {
  const pl_format& f = kPlFormats[fmt];
  const uint32_t b = g / f.meta_groups, j = g % f.meta_groups;  // native block b holds meta unit b
  const uint8_t* blk = row + uint64_t(b) * f.block_bytes;
  uint8_t* out0 = tile + uint64_t(pl_in_tile(r, g)) * f.plane0_bytes;
  uint8_t* out1 = tile + o.plane1 + uint64_t(pl_in_tile(r, g)) * f.plane1_bytes;
  uint8_t* meta = tile + o.meta + uint64_t(pl_in_tile(r, b)) * f.meta_bytes;
  uint8_t lo[32], hi[32];
  switch (fmt) {
    case PL_Q4K:
    case PL_Q5K: {
      // block_q4_K {d, dmin, scales[12], qs[128]}, block_q5_K {d, dmin, scales[12], qh[32], qs[128]}: group j is
      // the low (j even) or high nibbles of qs[32 (j / 2)..]; Q5_K's fifth bit of element e is bit j of qh[e].
      const uint32_t qs_at = fmt == PL_Q4K ? 16 : 48;
      for (uint32_t e = 0; e < 32; ++e) {
        lo[pl_slot(e)] = (blk[qs_at + 32 * (j / 2) + e] >> (4 * (j % 2))) & 15;
        if (fmt == PL_Q5K) hi[pl_slot(e)] = (blk[16 + e] >> j) & 1;
      }
      store_pairs(lo, out0);
      if (fmt == PL_Q5K) store_bits(hi, 1, out1);
      if (j == 0) std::memcpy(meta, blk, 16);
      break;
    }
    case PL_Q6K: {
      const uint32_t hb = j / 4, quarter = j % 4;
      for (uint32_t e = 0; e < 32; ++e) {
        lo[pl_slot(e)] = (blk[64 * hb + 32 * (quarter & 1) + e] >> (4 * (quarter >> 1))) & 15;
        hi[pl_slot(e)] = (blk[128 + 32 * hb + e] >> (2 * quarter)) & 3;
      }
      store_pairs(lo, out0);
      store_bits(hi, 2, out1);
      if (j == 0) std::memcpy(meta, blk + 192, 18);  // scales[16], d
      break;
    }
    case PL_Q3K: {
      const uint32_t hb = j / 4, jj = j % 4;
      for (uint32_t e = 0; e < 32; ++e) {
        lo[pl_slot(e)] = (blk[32 + 32 * hb + e] >> (2 * jj)) & 3;
        hi[pl_slot(e)] = (blk[e] >> j) & 1;
      }
      store_bits(lo, 2, out0);
      store_bits(hi, 1, out1);
      if (j == 0) {
        meta[0] = blk[108], meta[1] = blk[109];  // d
        std::memcpy(meta + 2, blk + 96, 12);
      }
      break;
    }
    case PL_Q80: {
      for (uint32_t e = 0; e < 32; ++e) lo[pl_slot(e)] = blk[2 + e];
      store_bits(lo, 8, out0);
      meta[0] = blk[0], meta[1] = blk[1];
      break;
    }
    default:
      throw std::invalid_argument("planes: no plane layout for this format");
  }
}

// Whether fmt is a plane format and [rows, k] whole tiles of whole blocks of it.
inline bool takes(uint32_t fmt, uint64_t rows, uint64_t k) {
  return fmt < PL_FORMATS && kPlFormats[fmt].ggml_type && rows % PL_TILE_ROWS == 0 && k &&
         k % kPlFormats[fmt].block_elements == 0;
}

// [rows, k] native rows at src as planes at dst, the same bytes (pl_layout's), a tile at a time through a copy of
// its rows, so src == dst repacks in place. Requires takes(fmt, rows, k) and the byte count within uint64_t.
inline void repack_into(const uint8_t* src, uint8_t* dst, uint32_t fmt, uint64_t rows, uint64_t k) {
  const pl_offsets o = pl_layout(fmt, rows, k);
  const uint64_t row_bytes = o.tile_bytes / PL_TILE_ROWS;
  const uint32_t G = uint32_t(k / 32);
  std::vector<uint8_t> rows_copy(o.tile_bytes);
  for (uint64_t at = 0; at < o.bytes; at += o.tile_bytes) {
    std::memcpy(rows_copy.data(), src + at, o.tile_bytes);
    for (uint32_t r = 0; r < PL_TILE_ROWS; ++r)
      for (uint32_t g = 0; g < G; ++g) repack_group(rows_copy.data() + r * row_bytes, fmt, o, r, g, dst + at);
  }
}

// A [rows, k] tensor of native rows (row_bytes apart, which must be the GGUF row) as planes (pl_layout's bytes).
inline std::vector<uint8_t> repack(const uint8_t* src, uint32_t fmt, uint64_t rows, uint64_t k, uint64_t row_bytes) {
  if (!takes(fmt, rows, k)) throw std::invalid_argument("planes: not a plane format of whole tiles and blocks");
  const pl_offsets o = pl_layout(fmt, rows, k);
  if (row_bytes * PL_TILE_ROWS != o.tile_bytes) throw std::invalid_argument("planes: rows must be dense GGUF rows");
  std::vector<uint8_t> out(o.bytes);
  repack_into(src, out.data(), fmt, rows, k);
  return out;
}

inline float half_bits_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h >> 15) << 31, exp = (h >> 10) & 31, man = h & 1023;
  float v;
  if (exp == 0) v = std::ldexp(float(man), -24);
  else if (exp == 31) v = man ? NAN : INFINITY;
  else v = std::ldexp(float(man | 1024), int(exp) - 25);
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  bits |= sign;
  std::memcpy(&v, &bits, 4);
  return v;
}
// Round to nearest even to a half, returned as a float (finite inputs of half range; larger saturate to inf).
inline float round_half(float v) {
  if (!std::isfinite(v) || v == 0.0f) return v;
  const float a = std::fabs(v);
  int e;
  static_cast<void>(std::frexp(a, &e));  // a = m 2^e, m in [0.5, 1); MSVC marks frexp [[nodiscard]]
  const int ulp_exp = e - 11 < -24 ? -24 : e - 11;  // 11 significant bits, subnormals at 2^-24
  const float q = std::ldexp(std::nearbyint(std::ldexp(a, -ulp_exp)), ulp_exp);
  const float r = q > 65504.0f ? INFINITY : q;
  return v < 0 ? -r : r;
}

// Element e (0..31) of group g of row n, as the column tile multiplies it (a half, here as float).
inline float decode(const uint8_t* planes_bytes, uint32_t fmt, uint64_t rows, uint64_t k, uint32_t n, uint32_t g,
                    uint32_t e) {
  const pl_format& f = kPlFormats[fmt];
  const pl_offsets o = pl_layout(fmt, rows, k);
  const uint32_t j = g % f.meta_groups, s = pl_slot(e);
  const uint8_t* tile = planes_bytes + uint64_t(n / PL_TILE_ROWS) * o.tile_bytes;
  const uint8_t* p0 = tile + uint64_t(pl_in_tile(n, g)) * f.plane0_bytes;
  const uint8_t* p1 = tile + o.plane1 + uint64_t(pl_in_tile(n, g)) * f.plane1_bytes;
  const uint8_t* m = tile + o.meta + uint64_t(pl_in_tile(n, g / f.meta_groups)) * f.meta_bytes;
  const auto bits = [](const uint8_t* plane, uint32_t width, uint32_t slot) {
    return (plane[slot * width / 8] >> (slot * width % 8)) & ((1u << width) - 1);
  };
  const auto nibble = [&](uint32_t slot) {  // word c = slot / 8, pair p = slot % 8 / 2, element slot % 2
    const uint32_t c = slot / 8, p = slot % 8 / 2, i = slot % 2;
    uint32_t word;
    std::memcpy(&word, p0 + 4 * c, 4);
    return (word >> (16 * i + 4 * p)) & 15;
  };
  const auto h16 = [](const uint8_t* p) { return half_bits_to_float(uint16_t(p[0] | p[1] << 8)); };
  switch (fmt) {
    case PL_Q4K:
    case PL_Q5K: {
      // quant_k4_coef: s = d sc, m = -dmin mn with the 6-bit sc, mn of group j; value = fma(code, s, m) to half.
      uint32_t sc, mn;
      if (j < 4) sc = m[4 + j] & 63, mn = m[8 + j] & 63;
      else
        sc = (m[12 + j - 4] & 0xF) | (m[4 + j - 4] >> 6) << 4, mn = (m[12 + j - 4] >> 4) | (m[8 + j - 4] >> 6) << 4;
      const float scale = h16(m) * float(sc), offset = -h16(m + 2) * float(mn);
      const uint32_t code = nibble(s) | (fmt == PL_Q5K ? bits(p1, 1, s) << 4 : 0);
      return round_half(std::fma(float(code), scale, offset));
    }
    case PL_Q6K: {
      const int sc = int8_t(m[2 * j + (e >= 16 ? 1 : 0)]);
      const float scale = h16(m + 16) * float(sc);
      const int code = int(nibble(s) | bits(p1, 2, s) << 4) - 32;
      return round_half(float(code) * scale);
    }
    case PL_Q3K: {
      // 6-bit scale i = 2 j + (e >= 16) of the 12 packed bytes: low 4 bits from byte i % 8 (>> 4 past 8), high 2
      // from byte 8 + i % 4 (>> 2 (i / 4)).
      const uint32_t i = 2 * j + (e >= 16 ? 1 : 0);
      const uint32_t sc = ((m[2 + i % 8] >> (4 * (i / 8))) & 15) | ((m[2 + 8 + i % 4] >> (2 * (i / 4))) & 3) << 4;
      const float scale = h16(m) * float(int(sc) - 32);
      const int code = int(bits(p0, 2, s) | bits(p1, 1, s) << 2) - 4;
      return round_half(float(code) * scale);
    }
    case PL_Q80: {
      const int v = int8_t(p0[s]);
      return round_half(float(v) * h16(m));
    }
    default:
      throw std::invalid_argument("planes: unknown format");
  }
}

}  // namespace planes
