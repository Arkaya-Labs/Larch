// larch_planes_repack (larch.h): GGUF rows as Splash's planes in 64-row tiles (metal/planes_abi.h), on the host for
// every backend, through planes_host.h's repack.
#include <algorithm>
#include <new>

#include "backend.hpp"
#include "metal/planes_host.h"

larch_status larch_planes_repack(larch_dtype native, const void* src, void* dst, uint64_t rows, uint64_t k) try {
  uint32_t fmt = PL_FORMATS;
  switch (native) {
    case LARCH_Q4_K: fmt = PL_Q4K; break;
    case LARCH_Q5_K: fmt = PL_Q5K; break;
    case LARCH_Q6_K: fmt = PL_Q6K; break;
    case LARCH_Q3_K: fmt = PL_Q3K; break;
    case LARCH_Q8_0: fmt = PL_Q80; break;
    default: return vv_fail(LARCH_ERR_INVALID_ARG, "larch_planes_repack: no plane format of this dtype");
  }
  if (!src || !dst) return vv_fail(LARCH_ERR_INVALID_ARG, "larch_planes_repack: null src or dst");
  if (!planes::takes(fmt, rows, k))
    return vv_fail(LARCH_ERR_INVALID_ARG, "larch_planes_repack: rows must be a multiple of 64 and k of the block");
  // The tensor's bytes and a tile's, rows (or 64) times the row's, within uint64_t.
  const pl_format& f = kPlFormats[fmt];
  const uint64_t blocks = k / f.block_elements;
  if (blocks > UINT64_MAX / f.block_bytes || blocks * f.block_bytes > UINT64_MAX / std::max<uint64_t>(rows, PL_TILE_ROWS))
    return vv_fail(LARCH_ERR_INVALID_ARG, "larch_planes_repack: the tensor's bytes are past uint64_t");
  if (rows) planes::repack_into(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), fmt, rows, k);
  return LARCH_OK;
} catch (const std::bad_alloc&) {
  return LARCH_ERR_OOM;
} catch (...) {
  return LARCH_ERR_LAUNCH;
}
