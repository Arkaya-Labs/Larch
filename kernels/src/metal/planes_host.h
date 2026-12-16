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

inline void store_word(uint8_t* dst, uint32_t word) { std::memcpy(dst, &word, 4); }

// The repack moves a native block's values a word at a time, not one at a time: the same bits, 3-14x faster on one
// core (clang -O2, m18's expert shapes: Q3_K 2.3 GB/s against 0.27), which matters where a planes store repacks each
// expert read before the GPU may go on (LARCH_STORE_PLANES). A group's 32 values come from 32 source bytes, one value
// field in each; slot_words puts those bytes in slot order (pl_slot: slot 8b + 4a + c holds element 16a + 4b + c, so
// slot word i holds element quads i / 2 and 4 + i / 2), then a bit transpose of each slot word gives every group that
// shares the bytes its packed slots at once.
inline void slot_words(const uint8_t* src, uint64_t s[4]) {
  uint64_t e[4];
  std::memcpy(e, src, 32);
  const uint64_t lo = 0xFFFFFFFFull, hi = ~lo;
  s[0] = (e[0] & lo) | e[2] << 32;  // slots 0-7: elements 0-3, 16-19
  s[1] = e[0] >> 32 | (e[2] & hi);  // slots 8-15: elements 4-7, 20-23
  s[2] = (e[1] & lo) | e[3] << 32;  // slots 16-23: elements 8-11, 24-27
  s[3] = e[1] >> 32 | (e[3] & hi);  // slots 24-31: elements 12-15, 28-31
}
// x with the bits of the cells whose index has bit i set and bit j (j < i) clear swapped with those of bit i clear and
// bit j set: `low` marks the latter cells' bits, `d` the distance between the two.
inline uint64_t delta_swap(uint64_t x, uint64_t low, uint32_t d) {
  const uint64_t t = ((x >> d) ^ x) & low;
  return x ^ t ^ (t << d);
}
// 1-bit fields: bit j of byte i to bit i of byte j (byte j: the 8 slots' bit j, slot i at bit i).
inline uint64_t transpose1(uint64_t x) {
  x = delta_swap(x, 0x00AA00AA00AA00AAull, 7);
  x = delta_swap(x, 0x0000CCCC0000CCCCull, 14);
  return delta_swap(x, 0x00000000F0F0F0F0ull, 28);
}
// 2-bit fields: field c (bits 2c) of byte i to field i of 16-bit lane c (lane c: the 8 slots' field c).
inline uint64_t transpose2(uint64_t x) {
  x = delta_swap(x, 0x00000000F0F0F0F0ull, 28);
  x = delta_swap(x, 0x0000CCCC0000CCCCull, 14);
  x = delta_swap(x, 0x00F000F000F000F0ull, 4);
  return delta_swap(x, 0x0C0C0C0C0C0C0C0Cull, 2);
}
// 4-bit fields (nibble c of each byte): the low (c = 0) or high (c = 1) 32 bits are store_pairs' word of the 8 slots'
// nibble c: slot 2p's at bits 4p, slot 2p + 1's at 16 + 4p.
inline uint64_t transpose4(uint64_t x) {
  x = delta_swap(x, 0x00000000F0F0F0F0ull, 28);
  x = delta_swap(x, 0x0000FF000000FF00ull, 8);
  return delta_swap(x, 0x00F000F000F000F0ull, 4);
}
// The bits of the 32 bytes at src in slot order, each slot word through `transpose`.
template <uint64_t (*T)(uint64_t)>
inline void slot_planes(const uint8_t* src, uint64_t s[4]) {
  slot_words(src, s);
  for (uint32_t i = 0; i < 4; ++i) s[i] = T(s[i]);
}
// A group's 1-bit plane word (field j of transpose1'd slot words h) and 2-bit plane words (field c of transpose2'd l).
inline void store_bits1(const uint64_t h[4], uint32_t j, uint8_t* dst) {
  uint32_t word = 0;
  for (uint32_t i = 0; i < 4; ++i) word |= uint32_t(h[i] >> (8 * j) & 0xFF) << (8 * i);
  store_word(dst, word);
}
inline void store_bits2(const uint64_t l[4], uint32_t c, uint8_t* dst) {
  for (uint32_t w = 0; w < 2; ++w)
    store_word(dst + 4 * w, uint32_t(l[2 * w] >> (16 * c) & 0xFFFF) | uint32_t(l[2 * w + 1] >> (16 * c) & 0xFFFF) << 16);
}
// A group's 4-bit codes (nibble c of transpose4'd slot words q): word w holds slots 8w..8w+7.
inline void store_pairs(const uint64_t q[4], uint32_t c, uint8_t* dst) {
  for (uint32_t w = 0; w < 4; ++w) store_word(dst + 4 * w, uint32_t(q[w] >> (32 * c)));
}

// Native block b of row r (0..63) of a tile of a tensor in format Fmt (in-tile offsets o), from its native row `row`,
// into the tile at `tile`: its meta unit and every group of it. Splash reads Q4_K's and Q5_K's codes as words
// (gguf_repack_k_words); this reads them as bytes, the same slots.
template <uint32_t Fmt>
inline void repack_block(const uint8_t* row, const pl_offsets& o, uint32_t r, uint32_t b, uint8_t* tile) {
  constexpr pl_format f = kPlFormats[Fmt];
  const uint8_t* blk = row + uint64_t(b) * f.block_bytes;
  uint8_t* meta = tile + o.meta + uint64_t(pl_in_tile(r, b)) * f.meta_bytes;
  // Group j of the block (group g = b * meta_groups + j of the row): its plane0 and plane1 entries. Q4_K and Q8_0
  // have no plane 1, so their instantiations never use out1 or hi: maybe_unused keeps MSVC's /W4 /WX quiet there.
  const auto out0 = [&](uint32_t j) { return tile + uint64_t(pl_in_tile(r, b * f.meta_groups + j)) * f.plane0_bytes; };
  [[maybe_unused]] const auto out1 = [&](uint32_t j) {
    return tile + o.plane1 + uint64_t(pl_in_tile(r, b * f.meta_groups + j)) * f.plane1_bytes;
  };
  uint64_t lo[4];
  [[maybe_unused]] uint64_t hi[4];
  if constexpr (Fmt == PL_Q4K || Fmt == PL_Q5K) {
    // block_q4_K {d, dmin, scales[12], qs[128]}, block_q5_K {d, dmin, scales[12], qh[32], qs[128]}: group j is the
    // low (j even) or high nibbles of qs[32 (j / 2)..]; Q5_K's fifth bit of element e is bit j of qh[e].
    constexpr uint32_t qs_at = Fmt == PL_Q4K ? 16 : 48;
    if constexpr (Fmt == PL_Q5K) slot_planes<transpose1>(blk + 16, hi);
    for (uint32_t q = 0; q < 4; ++q) {
      slot_planes<transpose4>(blk + qs_at + 32 * q, lo);
      for (uint32_t c = 0; c < 2; ++c) {
        store_pairs(lo, c, out0(2 * q + c));
        if constexpr (Fmt == PL_Q5K) store_bits1(hi, 2 * q + c, out1(2 * q + c));
      }
    }
    std::memcpy(meta, blk, 16);
  } else if constexpr (Fmt == PL_Q6K) {
    // Group j = 4 hb + quarter: the low nibbles (quarter < 2) or high of ql[64 hb + 32 (quarter & 1)..], and the
    // 2-bit field quarter of qh[32 hb..].
    for (uint32_t hb = 0; hb < 2; ++hb) {
      slot_planes<transpose2>(blk + 128 + 32 * hb, hi);
      for (uint32_t half = 0; half < 2; ++half) {
        slot_planes<transpose4>(blk + 64 * hb + 32 * half, lo);
        for (uint32_t c = 0; c < 2; ++c) {
          const uint32_t quarter = 2 * c + half;
          store_pairs(lo, c, out0(4 * hb + quarter));
          store_bits2(hi, quarter, out1(4 * hb + quarter));
        }
      }
    }
    std::memcpy(meta, blk + 192, 18);  // scales[16], d
  } else if constexpr (Fmt == PL_Q3K) {
    // Group j = 4 hb + jj: the 2-bit field jj of qs[32 hb..] (at 32 in the block), and bit j of hmask[e].
    slot_planes<transpose1>(blk, hi);
    for (uint32_t hb = 0; hb < 2; ++hb) {
      slot_planes<transpose2>(blk + 32 + 32 * hb, lo);
      for (uint32_t jj = 0; jj < 4; ++jj) {
        store_bits2(lo, jj, out0(4 * hb + jj));
        store_bits1(hi, 4 * hb + jj, out1(4 * hb + jj));
      }
    }
    meta[0] = blk[108], meta[1] = blk[109];  // d
    std::memcpy(meta + 2, blk + 96, 12);
  } else {
    static_assert(Fmt == PL_Q80, "planes: no plane layout for this format");
    slot_words(blk + 2, lo);
    std::memcpy(out0(0), lo, 32);  // 8-bit codes: slot i is byte i
    meta[0] = blk[0], meta[1] = blk[1];
  }
}

// repack_into at format Fmt.
template <uint32_t Fmt>
inline void repack_tiles(const uint8_t* src, uint8_t* dst, uint64_t rows, uint64_t k) {
  const pl_offsets o = pl_layout(Fmt, rows, k);
  const uint64_t row_bytes = o.tile_bytes / PL_TILE_ROWS;
  const uint32_t blocks = uint32_t(k / kPlFormats[Fmt].block_elements);
  std::vector<uint8_t> rows_copy(o.tile_bytes);
  for (uint64_t at = 0; at < o.bytes; at += o.tile_bytes) {
    std::memcpy(rows_copy.data(), src + at, o.tile_bytes);
    for (uint32_t r = 0; r < PL_TILE_ROWS; ++r)
      for (uint32_t b = 0; b < blocks; ++b) repack_block<Fmt>(rows_copy.data() + r * row_bytes, o, r, b, dst + at);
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
  switch (fmt) {
    case PL_Q4K: return repack_tiles<PL_Q4K>(src, dst, rows, k);
    case PL_Q5K: return repack_tiles<PL_Q5K>(src, dst, rows, k);
    case PL_Q6K: return repack_tiles<PL_Q6K>(src, dst, rows, k);
    case PL_Q3K: return repack_tiles<PL_Q3K>(src, dst, rows, k);
    case PL_Q80: return repack_tiles<PL_Q80>(src, dst, rows, k);
    default: throw std::invalid_argument("planes: no plane layout for this format");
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
