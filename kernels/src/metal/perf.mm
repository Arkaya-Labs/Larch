#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../tests/testdata.h"
#include "args.h"
#include "larch.h"
#include "planes_host.h"

extern "C" const unsigned char larch_metallib[];
extern "C" const std::size_t larch_metallib_len;
extern "C" const unsigned char larch_nax_metallib[];  // attn_full_nax.metal, built for macOS 26.2
extern "C" const std::size_t larch_nax_metallib_len;
extern "C" const unsigned char larch_mpp_metallib[];  // planes_staged.metal, built for macOS 26.4
extern "C" const std::size_t larch_mpp_metallib_len;

namespace {

constexpr uint64_t kMaxIterations = 1000;
constexpr uint64_t kMaxDimension = 1U << 20;
constexpr uint64_t kMaxCopyBytes = 1ULL << 30;
constexpr uint64_t kMaxCopyPayloadPerCommandBuffer = kMaxCopyBytes;
constexpr uint64_t kZeroChunkBytes = 1ULL << 20;
constexpr uint64_t kCopyVectorBytes = sizeof(uint32_t) * 4;

struct arguments {
  std::string mode;
  std::unordered_map<std::string, std::string> values;
};

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

// How far a kernel's value is from its reference. A NaN is infinitely far: std::max(err, NaN) keeps err, so a check
// that folds plain differences passes a NaN output.
double off_by(float mine, float ref) {
  const double off = std::fabs(mine - ref);
  return std::isnan(off) ? INFINITY : off;
}

void usage() {
  std::puts("usage:");
  std::puts("  metal_perf copy --device ORDINAL --bytes BYTES --iterations COUNT");
  std::puts("  metal_perf mmvq --device ORDINAL --format FORMAT --rows ROWS --n COLS --k WIDTH --iterations COUNT "
            "[--copies C] [--verify 0|1] [--matrix 0|1]");
  std::puts("  metal_perf st --device ORDINAL --format FORMAT|all --n COLS --k WIDTH --iterations COUNT");
  std::puts("  metal_perf dequant --device ORDINAL --format FORMAT --n ROWS --k WIDTH --iterations COUNT");
  std::puts("  metal_perf mmvq-id --device ORDINAL --format FORMAT --experts COUNT --rows ROWS --slots USED --n COLS "
            "--k WIDTH --weighted 0|1 --iterations COUNT [--pool P]");
  std::puts("  metal_perf pl --device ORDINAL --format FORMAT --rows ROWS --n COLS --k WIDTH --iterations COUNT "
            "[--copies C] [--tile 1|2|4|8] [--splits S]   (Splash's column tile on its weight planes)");
  std::puts("  metal_perf pl-id --device ORDINAL --gate FORMAT --down FORMAT --experts COUNT --rows ROWS --slots USED "
            "--n COLS --k WIDTH --iterations COUNT [--pool P] [--tile 2|4|8, staged 8|16] [--partitions 1|2] "
            "[--path column|planes|native] [--in-place 0|1] [--exact 0|1]   (Splash's expert passes)");
  std::puts("  metal_perf repack-id --device ORDINAL --experts COUNT --rows ROWS --slots USED --n COLS --k WIDTH "
            "--weighted 0|1 --iterations COUNT   (Q3_K, k a multiple of 512: the repacked-expert prototype)");
  std::puts("  metal_perf affine-q3 --device ORDINAL --rows ROWS --n COLS --k WIDTH --iterations COUNT   (Q3_K, k a "
            "multiple of 512: the exact MLX-style affine prototype)");
  std::puts("  metal_perf gemm --device ORDINAL --m ROWS --n COLS --k WIDTH --iterations COUNT");
  std::puts("  metal_perf gemm-f32 --device ORDINAL --m ROWS --n COLS --k WIDTH --iterations COUNT");
  std::puts("  metal_perf add --device ORDINAL --d WIDTH --iterations COUNT");
  std::puts("  metal_perf linear --device ORDINAL --format FORMAT --m ROWS --n COLS --k WIDTH --iterations COUNT "
            "[--add 0|1]   (1: f32 out, beta 1: the product added onto it, a residual add's call)");
  std::puts("  metal_perf attn-decode --device ORDINAL --rows ROWS --seq-len TOKENS --heads HEADS --kv-heads HEADS "
            "--head-dim DIM --splits 0..16 --scale SCALE --iterations COUNT [--kv f16|q8_0]");
  std::puts("  metal_perf attn-rel-decode (attn-decode's options) --window 0|TOKENS");
  std::puts("  metal_perf depth-mix --device ORDINAL --rows ROWS --states N --queries Q --d WIDTH --iterations COUNT");
  std::puts("  metal_perf short-conv --device ORDINAL --rows ROWS --seqs SEQUENCES --c CHANNELS --iterations COUNT");
  std::puts("  metal_perf elementwise --device ORDINAL --op softcap|loop-gate|situ-mul|clip-norm --rows ROWS "
            "--d WIDTH --iterations COUNT");
  std::puts("  metal_perf attn-prefill --device ORDINAL --rows CHUNK --seq-len TOKENS --heads HEADS --kv-heads HEADS "
            "--head-dim DIM --scale SCALE --iterations COUNT [--kv f16|q8_0]");
  std::puts("  metal_perf sample --device ORDINAL --rows ROWS --vocab IDS --top-k 0..64 --iterations COUNT");
  std::puts("formats: q3_k q4_k q5_k q6_k q8_0 q4_0 q5_0, and for mmvq, dequant and linear pl_q3_k pl_q4_k pl_q5_k "
            "pl_q6_k pl_q8_0 (LARCH_METAL_DENSE_PLANES=1)");
  std::puts("All shape and timing inputs are required. Run timing commands under flock ~/src/gpu.lock.");
}

arguments parse_arguments(int argc, char** argv) {
  if (argc < 2) fail("missing measurement mode; pass --help for usage");
  arguments parsed{argv[1], {}};
  if (parsed.mode != "copy" && parsed.mode != "mmvq" && parsed.mode != "st" && parsed.mode != "mmvq-id" && parsed.mode != "repack-id" && parsed.mode != "pl" && parsed.mode != "pl-id" && parsed.mode != "affine-q3" && parsed.mode != "add" && parsed.mode != "dequant" &&
      parsed.mode != "attn-decode" &&
      parsed.mode != "attn-prefill" && parsed.mode != "gemm" && parsed.mode != "linear" && parsed.mode != "sample" &&
      parsed.mode != "gemm-f32" && parsed.mode != "attn-rel-decode" &&
      parsed.mode != "depth-mix" && parsed.mode != "short-conv" && parsed.mode != "elementwise")
    fail("unknown measurement mode '" + parsed.mode + "'");
  for (int index = 2; index < argc; ++index) {
    const std::string flag = argv[index];
    if (flag.rfind("--", 0) != 0) fail("expected an option, got '" + flag + "'");
    if (index + 1 == argc) fail("missing value for " + flag);
    const std::string value = argv[++index];
    if (!parsed.values.emplace(flag, value).second) fail("duplicate option " + flag);
  }
  return parsed;
}

const std::string& required(const arguments& parsed, const char* name) {
  const auto found = parsed.values.find(name);
  if (found == parsed.values.end()) fail(std::string("missing required option ") + name);
  return found->second;
}

void require_only(const arguments& parsed, std::initializer_list<const char*> names) {
  for (const auto& [name, value] : parsed.values) {
    (void)value;
    bool known = false;
    for (const char* allowed : names) known = known || name == allowed;
    if (!known) fail("option " + name + " does not apply to " + parsed.mode);
  }
}

uint64_t parse_u64(const std::string& text, const char* name) {
  uint64_t value = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, value);
  if (result.ec != std::errc{} || result.ptr != end) fail(std::string(name) + " must be an unsigned integer");
  return value;
}

uint64_t bounded(const arguments& parsed, const char* name, uint64_t minimum, uint64_t maximum) {
  const uint64_t value = parse_u64(required(parsed, name), name);
  if (value < minimum || value > maximum)
    fail(std::string(name) + " must be in [" + std::to_string(minimum) + ", " + std::to_string(maximum) + "]");
  return value;
}

// --kv, the pool's page dtype: f16 (the default) or q8_0, whose head_dim must be a multiple of 32.
larch_dtype parse_kv(const arguments& parsed, uint64_t head_dim) {
  const auto found = parsed.values.find("--kv");
  if (found == parsed.values.end() || found->second == "f16") return LARCH_F16;
  if (found->second != "q8_0") fail("--kv must be f16 or q8_0");
  if (head_dim % 32) fail("--kv q8_0 needs --head-dim a multiple of 32");
  return LARCH_Q8_0;
}

// Bytes of `elements` pool values of dtype kv.
uint64_t kv_bytes(larch_dtype kv, uint64_t elements) { return kv == LARCH_Q8_0 ? elements / 32 * 34 : elements * 2; }

float parse_scale(const arguments& parsed) {
  const std::string& text = required(parsed, "--scale");
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (end != text.c_str() + text.size() || !std::isfinite(value) || value <= 0 ||
      value > std::numeric_limits<float>::max())
    fail("--scale must be a finite positive number");
  return static_cast<float>(value);
}

uint64_t product(uint64_t left, uint64_t right, const char* what) {
  if (left && right > std::numeric_limits<uint64_t>::max() / left)
    fail(std::string(what) + " is too large");
  return left * right;
}

uint64_t sum(uint64_t left, uint64_t right, const char* what) {
  if (right > std::numeric_limits<uint64_t>::max() - left) fail(std::string(what) + " is too large");
  return left + right;
}

int64_t dimension(uint64_t value, const char* name) {
  if (value > uint64_t(std::numeric_limits<int64_t>::max())) fail(std::string(name) + " is too large");
  return static_cast<int64_t>(value);
}

void check(larch_status status, const larch_device* device, const char* operation) {
  if (status == LARCH_OK) return;
  const char* detail = larch_last_error(device);
  fail(std::string(operation) + " failed" + (detail && *detail ? ": " + std::string(detail) : ""));
}

struct session {
  larch_device* device = nullptr;
  larch_stream* stream = nullptr;
  larch_device_props props = {};
  std::vector<larch_buffer*> buffers;

  explicit session(uint64_t ordinal) {
    int32_t count = 0;
    check(larch_device_count(&count), nullptr, "larch_device_count");
    if (count <= 0) {  // 77, ctest's skip, as every GPU test without one (a hosted runner's virtual GPU)
      std::printf("skipped: no Metal device with Metal 4 and unified memory is available\n");
      std::exit(77);
    }
    if (ordinal >= uint64_t(count)) fail("Metal device " + std::to_string(ordinal) + " is unavailable");
    check(larch_device_open(static_cast<int32_t>(ordinal), &device), nullptr, "larch_device_open");
    check(larch_stream_create(device, &stream), device, "larch_stream_create");
    check(larch_device_props_get(device, &props), device, "larch_device_props_get");
  }

  session(const session&) = delete;
  session& operator=(const session&) = delete;

  ~session() {
    if (stream) (void)larch_stream_sync(stream);
    for (larch_buffer* buffer : buffers) larch_buffer_free(buffer);
    if (stream) larch_stream_destroy(stream);
    if (device) larch_device_close(device);
  }

  larch_buffer* allocate(uint64_t bytes, const char* label) {
    larch_buffer* buffer = nullptr;
    check(larch_buffer_alloc(device, bytes, &buffer), device, label);
    buffers.push_back(buffer);
    return buffer;
  }

  void zero(larch_buffer* buffer, uint64_t bytes, const char* label) {
    const uint64_t chunk = std::min(bytes, kZeroChunkBytes);
    std::vector<uint8_t> zeros(static_cast<size_t>(chunk), 0);
    for (uint64_t offset = 0; offset < bytes;) {
      const uint64_t count = std::min(chunk, bytes - offset);
      check(larch_upload(stream, buffer, offset, zeros.data(), count), device, label);
      offset += count;
    }
  }

  void upload(larch_buffer* buffer, const void* data, uint64_t bytes, const char* label) {
    check(larch_upload(stream, buffer, 0, data, bytes), device, label);
  }

  void sync(const char* operation) { check(larch_stream_sync(stream), device, operation); }
};

struct event {
  larch_event* value = nullptr;
  ~event() {
    if (value) larch_event_destroy(value);
  }
};

template <class F>
uint64_t gpu_elapsed(session& run, F&& encode) {
  event begin;
  event end;
  check(larch_event_record(run.stream, &begin.value), run.device, "larch_event_record(start)");
  std::forward<F>(encode)();
  check(larch_event_record(run.stream, &end.value), run.device, "larch_event_record(end)");
  uint64_t elapsed_ns = 0;
  check(larch_event_elapsed_ns(begin.value, end.value, &elapsed_ns), run.device, "larch_event_elapsed_ns");
  if (!elapsed_ns) fail("Metal returned a zero GPU elapsed time");
  return elapsed_ns;
}

larch_tensor tensor(larch_buffer* buffer, larch_dtype dtype, uint32_t ndim, std::initializer_list<int64_t> shape,
                     std::initializer_list<int64_t> stride) {
  larch_tensor value = {};
  value.buf = buffer;
  value.dtype = dtype;
  value.ndim = ndim;
  size_t index = 0;
  for (int64_t dimension_value : shape) value.shape[index++] = dimension_value;
  index = 0;
  for (int64_t stride_value : stride) value.stride[index++] = stride_value;
  return value;
}

struct quant_format {
  larch_dtype dtype;
  uint64_t block_elements;
  uint64_t block_bytes;
};

quant_format format(const std::string& name) {
  if (name == "q3_k") return {LARCH_Q3_K, 256, 110};
  if (name == "q4_k") return {LARCH_Q4_K, 256, 144};
  if (name == "q5_k") return {LARCH_Q5_K, 256, 176};
  if (name == "q6_k") return {LARCH_Q6_K, 256, 210};
  if (name == "q8_0") return {LARCH_Q8_0, 32, 34};
  if (name == "q4_0") return {LARCH_Q4_0, 32, 18};
  if (name == "q5_0") return {LARCH_Q5_0, 32, 22};
  if (name == "nvfp4") return {LARCH_NVFP4, 64, 36};
  // Splash's planes of the same blocks (LARCH_PL_*): mmvq, dequant and linear time the dense planes kernels
  // (LARCH_METAL_DENSE_PLANES=1) on a zero image, which is the same bytes in either layout.
  if (name == "pl_q3_k") return {LARCH_PL_Q3_K, 256, 110};
  if (name == "pl_q4_k") return {LARCH_PL_Q4_K, 256, 144};
  if (name == "pl_q5_k") return {LARCH_PL_Q5_K, 256, 176};
  if (name == "pl_q6_k") return {LARCH_PL_Q6_K, 256, 210};
  if (name == "pl_q8_0") return {LARCH_PL_Q8_0, 32, 34};
  fail("--format must be one of: q3_k q4_k q5_k q6_k q8_0 q4_0 q5_0 nvfp4 pl_q3_k pl_q4_k pl_q5_k pl_q6_k pl_q8_0");
}

double bytes_per_ns(uint64_t bytes, uint64_t elapsed_ns) {
  return static_cast<double>(bytes) / static_cast<double>(elapsed_ns);
}

NSArray<id<MTLDevice>>* direct_devices() {
  NSMutableArray<id<MTLDevice>>* devices = [NSMutableArray array];
  for (id<MTLDevice> device in MTLCopyAllDevices()) {
    if ([device supportsFamily:MTLGPUFamilyMetal4] && device.hasUnifiedMemory) [devices addObject:device];
  }
  return devices;
}

id<MTLDevice> direct_device(uint64_t ordinal) {
  NSArray<id<MTLDevice>>* devices = direct_devices();
  if (ordinal >= devices.count) fail("Metal device " + std::to_string(ordinal) + " is unavailable");
  return devices[NSUInteger(ordinal)];
}

void wait_for(id<MTLCommandBuffer> command_buffer, const char* operation) {
  [command_buffer waitUntilCompleted];
  if (command_buffer.status == MTLCommandBufferStatusError) {
    const char* detail = command_buffer.error.localizedDescription.UTF8String;
    fail(std::string(operation) + " failed" + (detail ? ": " + std::string(detail) : ""));
  }
}

// `lib`: 0 larch.metallib, 1 larch_nax (macOS 26.2), 2 larch_mpp (macOS 26.4); load 1 and 2 only on those.
id<MTLComputePipelineState> metal_pipeline(id<MTLDevice> device, const std::string& name, int lib = 0) {
  static id<MTLLibrary> libraries[3] = {nil, nil, nil};  // loaded once a device: st builds 45 pipelines from it
  __strong id<MTLLibrary>& library = libraries[lib];
  NSError* error = nil;
  if (library.device != device) {
    const unsigned char* const images[3] = {larch_metallib, larch_nax_metallib, larch_mpp_metallib};
    const std::size_t lengths[3] = {larch_metallib_len, larch_nax_metallib_len, larch_mpp_metallib_len};
    dispatch_data_t data = dispatch_data_create(images[lib], lengths[lib], nullptr, ^{});
    library = [device newLibraryWithData:data error:&error];
    if (!library) {
      const char* detail = error.localizedDescription.UTF8String;
      fail(std::string("larch.metallib could not load") + (detail ? ": " + std::string(detail) : ""));
    }
  }
  id<MTLFunction> function = [library newFunctionWithName:@(name.c_str())];
  if (!function) fail("larch.metallib has no compute kernel " + name);
  id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
  if (!pipeline) {
    const char* detail = error.localizedDescription.UTF8String;
    fail(name + " pipeline failed" + (detail ? ": " + std::string(detail) : ""));
  }
  return pipeline;
}

MTLSize copy_threads(id<MTLComputePipelineState> pipeline, id<MTLDevice> device) {
  const NSUInteger width = pipeline.threadExecutionWidth;
  const NSUInteger limit = std::min(pipeline.maxTotalThreadsPerThreadgroup, device.maxThreadsPerThreadgroup.width);
  if (!width || limit < width) fail("vv_perf_copy has no usable SIMD-width threadgroup");
  return MTLSizeMake(limit / width * width, 1, 1);
}

void encode_copy(id<MTLCommandBuffer> command_buffer, id<MTLComputePipelineState> pipeline, id<MTLBuffer> source,
                 id<MTLBuffer> destination, uint64_t bytes, uint64_t iterations) {
  const uint64_t vectors = (bytes + kCopyVectorBytes - 1) / kCopyVectorBytes;
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:source offset:0 atIndex:0];
  [encoder setBuffer:destination offset:0 atIndex:1];
  [encoder setBytes:&bytes length:sizeof bytes atIndex:2];
  const MTLSize grid = MTLSizeMake(NSUInteger(vectors), 1, 1);
  const MTLSize threads = copy_threads(pipeline, command_buffer.device);
  for (uint64_t iteration = 0; iteration < iterations; ++iteration)
    [encoder dispatchThreads:grid threadsPerThreadgroup:threads];
  [encoder endEncoding];
}

void verify_copy(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline, id<MTLDevice> device) {
  constexpr uint64_t bytes = kCopyVectorBytes + 3;
  id<MTLBuffer> source = [device newBufferWithLength:NSUInteger(bytes) options:MTLResourceStorageModeShared];
  id<MTLBuffer> destination = [device newBufferWithLength:NSUInteger(bytes) options:MTLResourceStorageModeShared];
  if (!source || !destination) fail("copy correctness buffers could not be allocated");
  auto* source_bytes = static_cast<uint8_t*>(source.contents);
  auto* destination_bytes = static_cast<uint8_t*>(destination.contents);
  for (uint64_t index = 0; index < bytes; ++index) {
    source_bytes[index] = static_cast<uint8_t>(index * 17 + 3);
    destination_bytes[index] = 0xA5;
  }
  id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
  encode_copy(command_buffer, pipeline, source, destination, bytes, 1);
  [command_buffer commit];
  wait_for(command_buffer, "copy correctness check");
  for (uint64_t index = 0; index < bytes; ++index)
    if (destination_bytes[index] != source_bytes[index])
      fail("compute copy correctness check failed at byte " + std::to_string(index));
}

uint64_t measure_copy(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline, id<MTLBuffer> source,
                      id<MTLBuffer> destination, uint64_t bytes, uint64_t iterations) {
  const uint64_t per_command_buffer = std::max<uint64_t>(1, kMaxCopyPayloadPerCommandBuffer / bytes);
  uint64_t remaining = iterations, elapsed_ns = 0;
  while (remaining) {
    const uint64_t batch = std::min(remaining, per_command_buffer);
    id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
    encode_copy(command_buffer, pipeline, source, destination, bytes, batch);
    [command_buffer commit];
    wait_for(command_buffer, "copy measurement");
    const double seconds = command_buffer.GPUEndTime - command_buffer.GPUStartTime;
    if (!(seconds > 0.0)) fail("Metal returned no GPU timestamps for copy");
    const uint64_t batch_ns = static_cast<uint64_t>(seconds * 1e9);
    if (!batch_ns) fail("Metal returned a zero GPU elapsed time for copy");
    elapsed_ns = sum(elapsed_ns, batch_ns, "copy GPU elapsed");
    remaining -= batch;
  }
  return elapsed_ns;
}

void run_copy(const arguments& parsed) {
  require_only(parsed, {"--device", "--bytes", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t bytes = bounded(parsed, "--bytes", 1, kMaxCopyBytes);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  id<MTLDevice> device = direct_device(ordinal);
  if (bytes > device.maxBufferLength) fail("--bytes exceeds this device's maxBufferLength");
  id<MTLCommandQueue> queue = [device newCommandQueue];
  if (!queue) fail("newCommandQueue failed");
  id<MTLComputePipelineState> pipeline = metal_pipeline(device, "vv_perf_copy");
  verify_copy(queue, pipeline, device);
  id<MTLBuffer> source = [device newBufferWithLength:NSUInteger(bytes) options:MTLResourceStorageModePrivate];
  id<MTLBuffer> destination = [device newBufferWithLength:NSUInteger(bytes) options:MTLResourceStorageModePrivate];
  if (!source || !destination) fail("copy buffers could not be allocated");

  id<MTLCommandBuffer> initialize = [queue commandBuffer];
  id<MTLBlitCommandEncoder> initialize_blit = [initialize blitCommandEncoder];
  [initialize_blit fillBuffer:source range:NSMakeRange(0, NSUInteger(bytes)) value:0];
  [initialize_blit fillBuffer:destination range:NSMakeRange(0, NSUInteger(bytes)) value:0];
  [initialize_blit endEncoding];
  [initialize commit];
  wait_for(initialize, "copy initialization");

  id<MTLCommandBuffer> warmup = [queue commandBuffer];
  encode_copy(warmup, pipeline, source, destination, bytes, 1);
  [warmup commit];
  wait_for(warmup, "copy warmup");

  const uint64_t elapsed_ns = measure_copy(queue, pipeline, source, destination, bytes, iterations);
  const uint64_t payload_bytes = product(bytes, iterations, "copy payload");
  std::printf("mode=copy device=%llu bytes=%llu iterations=%llu gpu_ns=%llu payload_gbps=%.6f read_write_gbps=%.6f\n",
              static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(bytes),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns),
              bytes_per_ns(payload_bytes, elapsed_ns), bytes_per_ns(product(payload_bytes, 2, "copy traffic"), elapsed_ns));
}

// The prefill path's dequant of one weight to f16: quant bytes read plus f16 bytes written, per second.
void run_dequant(const arguments& parsed) {
  require_only(parsed, {"--device", "--format", "--n", "--k", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const quant_format quant = format(required(parsed, "--format"));
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 1, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (k % quant.block_elements) fail("--k must be a whole number of the selected quantization blocks");
  const uint64_t weight_bytes = product(product(n, k / quant.block_elements, "dequant blocks"), quant.block_bytes,
                                        "dequant weight bytes");
  const uint64_t out_bytes = product(product(n, k, "dequant elements"), 2, "dequant output bytes");
  session run(ordinal);
  larch_buffer* weights = run.allocate(weight_bytes, "dequant weights");
  larch_buffer* out = run.allocate(out_bytes, "dequant output");
  run.zero(weights, weight_bytes, "dequant weight upload");
  run.sync("dequant setup");
  const larch_tensor weight = tensor(weights, quant.dtype, 2, {dimension(n, "--n"), dimension(k, "--k")},
                                      {dimension(k / quant.block_elements, "--k"), 1});
  const larch_tensor output = tensor(out, LARCH_F16, 2, {dimension(n, "--n"), dimension(k, "--k")},
                                      {dimension(k, "--k"), 1});
  check(larch_dequant(run.stream, &weight, &output), run.device, "dequant warmup");
  run.sync("dequant warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration)
      check(larch_dequant(run.stream, &weight, &output), run.device, "larch_dequant");
  });
  const uint64_t moved = product(sum(weight_bytes, out_bytes, "dequant bytes"), iterations, "dequant traffic");
  std::printf("mode=dequant device=%llu format=%s n=%llu k=%llu iterations=%llu gpu_ns=%llu traffic_gbps=%.6f\n",
              static_cast<unsigned long long>(ordinal), required(parsed, "--format").c_str(),
              static_cast<unsigned long long>(n), static_cast<unsigned long long>(k),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns),
              bytes_per_ns(moved, elapsed_ns));
}

void run_mmvq(const arguments& parsed) {
  require_only(parsed,
               {"--device", "--format", "--rows", "--n", "--k", "--iterations", "--copies", "--verify", "--matrix"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const quant_format quant = format(required(parsed, "--format"));
  // --verify 1 times larch_mmvq_verify (an exact check step's GEMV; its route follows LARCH_METAL_VERIFY_ONE_ROW)
  // in place of larch_mmvq, up to its 32 rows.
  const bool verify = parsed.values.count("--verify") && bounded(parsed, "--verify", 0, 1);
  // --matrix 1 times larch_quant_gemm (a step's 17 to 128 dense rows, Splash's matrix tile) up to 128 rows.
  const bool matrix = !verify && parsed.values.count("--matrix") && bounded(parsed, "--matrix", 0, 1);
  const auto op = verify ? larch_mmvq_verify : matrix ? larch_quant_gemm : larch_mmvq;
  const char* name = verify ? "mmvq_verify" : matrix ? "quant_gemm" : "mmvq";
  const uint64_t rows = bounded(parsed, "--rows", 1, verify ? 32 : matrix ? 128 : 16);
  // --copies C (default 1): C weight copies, iteration i reading copy i % C, so with C x the weight past the
  // system cache each call reads from memory, as a model step's once-per-step weights do.
  const uint64_t copies = parsed.values.count("--copies") ? bounded(parsed, "--copies", 1, 4096) : 1;
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 1, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (k % quant.block_elements) fail("--k must be a whole number of the selected quantization blocks");

  const uint64_t weight_blocks = product(n, k / quant.block_elements, "mmvq weight blocks");
  const uint64_t weight_bytes = product(weight_blocks, quant.block_bytes, "mmvq weight bytes");
  const uint64_t x_bytes = product(product(rows, k, "mmvq x elements"), 2, "mmvq x bytes");
  const uint64_t out_bytes = product(product(rows, n, "mmvq output elements"), 2, "mmvq output bytes");
  session run(ordinal);
  larch_buffer* weights = run.allocate(product(weight_bytes, copies, "mmvq weight copies"), "mmvq weights");
  larch_buffer* x = run.allocate(x_bytes, "mmvq x");
  larch_buffer* out = run.allocate(out_bytes, "mmvq output");
  run.zero(weights, weight_bytes * copies, "mmvq weight upload");
  run.zero(x, x_bytes, "mmvq x upload");
  run.sync("mmvq setup");

  larch_tensor weight = tensor(weights, quant.dtype, 2, {dimension(n, "--n"), dimension(k, "--k")},
                                {dimension(k / quant.block_elements, "--k"), 1});
  const larch_tensor activation = tensor(x, LARCH_F16, 2, {dimension(rows, "--rows"), dimension(k, "--k")},
                                          {dimension(k, "--k"), 1});
  const larch_tensor output = tensor(out, LARCH_F16, 2, {dimension(rows, "--rows"), dimension(n, "--n")},
                                      {dimension(n, "--n"), 1});
  check(op(run.stream, &weight, &activation, nullptr, &output), run.device, "mmvq warmup");
  run.sync("mmvq warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) {
      weight.offset = (iteration % copies) * weight_bytes;
      check(op(run.stream, &weight, &activation, nullptr, &output), run.device, name);
    }
  });
  const uint64_t logical_weight_bytes = product(weight_bytes, iterations, "mmvq logical weight bytes");
  std::printf("mode=%s device=%llu format=%s rows=%llu n=%llu k=%llu iterations=%llu gpu_ns=%llu "
              "weight_bytes=%llu logical_weight_gbps=%.6f\n",
              name, static_cast<unsigned long long>(ordinal),
              required(parsed, "--format").c_str(),
              static_cast<unsigned long long>(rows), static_cast<unsigned long long>(n), static_cast<unsigned long long>(k),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns),
              static_cast<unsigned long long>(weight_bytes), bytes_per_ns(logical_weight_bytes, elapsed_ns));
}

// The staged tile's steps and walks, by config: k32 .. k128 spread from a tile's own unit, k32ls .. lockstep.
constexpr uint32_t kStSteps[] = {32, 64, 128};
constexpr uint64_t kStRows[] = {1, 2, 4, 8, 16, 32};
constexpr uint64_t kStMaxRows = 32;
constexpr const char* kStFormats[] = {"q3_k", "q4_k", "q5_k", "q6_k", "q8_0"};

// metal_perf st on one format: the staged decode tile (staged.metal, f32 out) on one weight shape against
// larch_mmvq at 1 row (what plain decode runs today) on the same weights, both cache-warm. For each config (step
// 32, 64 or 128; spread or lockstep walk) on 32 random x rows: every row of a 2-, 4-, 8-, 16- and 32-row call must
// have the bytes of that row alone (with st_splits' K split for the shape), and every row alone must match
// larch_mmvq to 1e-2. Then each config is timed at each row count. One line per row count, with design 6.1's rule
// on rows 1, 2, 4 and 8 (at most 1.01, 1.04, 1.10 and 1.18 times mmvq at 1 row; 1.10 at 8 rows for a vocab-wide
// lm_head, n of 65536 or more), and a summary of the configs that pass at all four. False when a check failed.
bool run_st_format(const arguments& parsed, const std::string& name) {
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const quant_format qf = format(name);
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", ST_UNIT, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (k % ST_UNIT) fail("--k must be a multiple of 128 (the staged tile's unit)");
  id<MTLDevice> device = direct_device(ordinal);
  session run(ordinal);
  const uint32_t cores = run.props.compute_units;
  if (!cores) fail("the device reports no GPU core count, which st_splits needs");
  const uint32_t splits = st_splits(uint32_t(n), uint32_t(k), cores);
  const uint64_t tiles = (n + ST_N - 1) / ST_N, row_bytes = k / qf.block_elements * qf.block_bytes;

  rng g(35);
  const bytes w = quant(qf.dtype, int64_t(n), int64_t(k), g);
  const bytes x = halves(kStMaxRows * k, g);

  // The reference: larch_mmvq at 1 row on each x row, then its time on row 0.
  larch_buffer* w_vv = run.allocate(w.size(), "st mmvq weights");
  larch_buffer* x_vv = run.allocate(2 * k, "st mmvq x");
  larch_buffer* out_vv = run.allocate(n * 4, "st mmvq output");
  run.upload(w_vv, w.data(), w.size(), "st mmvq weight upload");
  const int64_t nn = dimension(n, "--n"), kk = dimension(k, "--k");
  const larch_tensor weight = tensor(w_vv, qf.dtype, 2, {nn, kk}, {kk / int64_t(qf.block_elements), 1});
  const larch_tensor activation = tensor(x_vv, LARCH_F16, 2, {1, kk}, {kk, 1});
  const larch_tensor output = tensor(out_vv, LARCH_F32, 2, {1, nn}, {nn, 1});
  std::vector<std::vector<float>> ref(kStMaxRows, std::vector<float>(size_t(n)));
  for (uint64_t r = kStMaxRows; r-- > 0;) {  // row 0 last, so it stays in x_vv for the timing
    run.upload(x_vv, x.data() + r * 2 * k, 2 * k, "st mmvq x upload");
    check(larch_mmvq(run.stream, &weight, &activation, nullptr, &output), run.device, "st mmvq reference");
    check(larch_download(run.stream, out_vv, 0, ref[r].data(), n * 4), run.device, "st mmvq download");
    run.sync("st mmvq reference");
  }
  const uint64_t mmvq_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i)
      check(larch_mmvq(run.stream, &weight, &activation, nullptr, &output), run.device, "larch_mmvq");
  });
  const double mmvq_us = double(mmvq_ns) / 1e3 / double(iterations);

  // A step whose pipelines do not build is reported and skipped, so the other steps still run; the format fails.
  id<MTLComputePipelineState> pipes[3][3];  // [step][8-row tiles: 1, 2, 4]
  bool built[3] = {true, true, true};
  for (int s = 0; s < 3; ++s) {
    try {
      for (int t = 0; t < 3; ++t)
        pipes[s][t] = metal_pipeline(device, "vv_mmvq_st" + std::to_string(kStSteps[s]) + "_m" +
                                                 std::to_string(8 << t) + "_" + name);
    } catch (const std::exception& error) {
      built[s] = false;
      std::printf("mode=st-missing format=%s step=%u reason=%s\n", name.c_str(), kStSteps[s], error.what());
    }
  }
  id<MTLCommandQueue> queue = [device newCommandQueue];
  constexpr uint64_t check_rows = kStMaxRows + 2 + 4 + 8 + 16 + 32;  // each row alone, then each multi-row call
  id<MTLBuffer> w_buf = [device newBufferWithBytes:w.data() length:w.size() options:MTLResourceStorageModeShared];
  id<MTLBuffer> x_buf = [device newBufferWithBytes:x.data() length:x.size() options:MTLResourceStorageModeShared];
  id<MTLBuffer> out_buf = [device newBufferWithLength:NSUInteger(check_rows * n * 4)
                                              options:MTLResourceStorageModeShared];
  id<MTLBuffer> parts = [device newBufferWithLength:NSUInteger(splits * kStMaxRows * n * 4)
                                            options:MTLResourceStorageModeShared];
  id<MTLBuffer> counters = [device newBufferWithLength:NSUInteger(tiles * 4) options:MTLResourceStorageModeShared];
  if (!queue || !w_buf || !x_buf || !out_buf || !parts || !counters) fail("st buffers could not be allocated");
  std::memset(counters.contents, 0, NSUInteger(tiles * 4));  // the tile keeps them zero between calls
  st_args args = {};
  args.mm.a_rs = k * 2;
  args.mm.b_rs = row_bytes;
  args.mm.c_rs = n * 4;
  args.mm.n = uint32_t(n);
  args.mm.k = uint32_t(k);
  args.mm.c_f32 = 1;
  args.mm.alpha = 1.0f;
  args.splits = splits;
  const auto encode = [&](id<MTLComputeCommandEncoder> encoder, int step, bool spread, uint64_t rows, uint64_t x_row,
                          uint64_t out_row) {
    args.mm.m = uint32_t(rows);
    args.spread = spread;
    [encoder setComputePipelineState:pipes[step][rows <= 8 ? 0 : rows <= 16 ? 1 : 2]];
    [encoder setBuffer:w_buf offset:0 atIndex:0];
    [encoder setBuffer:x_buf offset:NSUInteger(x_row * k * 2) atIndex:1];
    [encoder setBuffer:w_buf offset:0 atIndex:2];  // no bias (has_bias 0): any bound buffer
    [encoder setBuffer:out_buf offset:NSUInteger(out_row * n * 4) atIndex:3];
    [encoder setBuffer:parts offset:0 atIndex:4];
    [encoder setBuffer:counters offset:0 atIndex:5];
    [encoder setBytes:&args length:sizeof args atIndex:6];  // last, as backend.mm's encode binds it
    [encoder dispatchThreadgroups:MTLSizeMake(NSUInteger(tiles), NSUInteger(splits), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];  // one simdgroup (staged.metal)
  };

  constexpr int configs = 6;  // step s, spread: config s; lockstep: config 3 + s
  const auto config_name = [](int c) { return "k" + std::to_string(kStSteps[c % 3]) + (c >= 3 ? "ls" : ""); };
  uint64_t unequal[std::size(kStRows)] = {};
  double max_rel = 0;
  double us[configs][std::size(kStRows)] = {};
  const auto* out = static_cast<const uint8_t*>(out_buf.contents);
  for (int c = 0; c < configs; ++c) {
    if (!built[c % 3]) {
      std::fill(std::begin(us[c]), std::end(us[c]), NAN);  // compares false: never best, never passing
      continue;
    }
    id<MTLCommandBuffer> checks = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [checks computeCommandEncoder];
    for (uint64_t r = 0; r < kStMaxRows; ++r) encode(encoder, c % 3, c < 3, 1, r, r);
    for (uint64_t ri = 1, at = kStMaxRows; ri < std::size(kStRows); at += kStRows[ri++])
      encode(encoder, c % 3, c < 3, kStRows[ri], 0, at);
    [encoder endEncoding];
    [checks commit];
    wait_for(checks, "st row checks");
    for (uint64_t ri = 1, at = kStMaxRows; ri < std::size(kStRows); at += kStRows[ri++])
      for (uint64_t r = 0; r < kStRows[ri]; ++r)
        unequal[ri] += std::memcmp(out + (at + r) * n * 4, out + r * n * 4, n * 4) != 0;
    for (uint64_t r = 0; r < kStMaxRows; ++r) {
      const auto* mine = reinterpret_cast<const float*>(out + r * n * 4);
      double peak = 0, err = 0;
      for (uint64_t col = 0; col < n; ++col) {
        peak = std::max(peak, double(std::fabs(ref[r][col])));
        err = std::max(err, off_by(mine[col], ref[r][col]));
      }
      const double rel = peak > 0 ? err / peak : err;
      max_rel = std::isnan(rel) ? INFINITY : std::max(max_rel, rel);
    }
    for (size_t ri = 0; ri < std::size(kStRows); ++ri) {
      id<MTLCommandBuffer> warm = [queue commandBuffer];
      encoder = [warm computeCommandEncoder];
      encode(encoder, c % 3, c < 3, kStRows[ri], 0, 0);
      [encoder endEncoding];
      [warm commit];
      wait_for(warm, "st warmup");
      id<MTLCommandBuffer> timed = [queue commandBuffer];
      encoder = [timed computeCommandEncoder];
      for (uint64_t i = 0; i < iterations; ++i) encode(encoder, c % 3, c < 3, kStRows[ri], 0, 0);
      [encoder endEncoding];
      [timed commit];
      wait_for(timed, "st timing");
      us[c][ri] = (timed.GPUEndTime - timed.GPUStartTime) * 1e6 / double(iterations);
    }
  }

  const bool head = n >= 65536, values_ok = max_rel < 1e-2 && built[0] && built[1] && built[2];
  const double limits[] = {1.01, 1.04, 1.10, head ? 1.10 : 1.18};
  bool rows_ok = values_ok, passing[configs];
  std::fill(std::begin(passing), std::end(passing), true);
  for (size_t ri = 0; ri < std::size(kStRows); ++ri) {
    int best = 0;
    for (int c = 1; c < configs; ++c) best = std::isnan(us[best][ri]) || us[c][ri] < us[best][ri] ? c : best;
    const bool ruled = ri < std::size(limits);
    for (int c = 0; ruled && c < configs; ++c) passing[c] = passing[c] && us[c][ri] <= limits[ri] * mmvq_us;
    rows_ok = rows_ok && !unequal[ri];
    std::printf("mode=st format=%s n=%llu k=%llu rows=%llu cores=%u splits=%u mmvq_us=%.3f", name.c_str(),
                static_cast<unsigned long long>(n), static_cast<unsigned long long>(k),
                static_cast<unsigned long long>(kStRows[ri]), cores, splits, mmvq_us);
    for (int c = 0; c < configs; ++c) std::printf(" %s_us=%.3f", config_name(c).c_str(), us[c][ri]);
    const double ratio = us[best][ri] / mmvq_us;
    std::printf(" best=%s ratio=%.3f", config_name(best).c_str(), ratio);
    if (ruled)
      std::printf(" limit=%.2f speed=%s", limits[ri], ratio <= limits[ri] ? "pass" : "FAIL");
    else
      std::printf(" limit=none speed=none");
    std::printf(" unequal=%llu max_rel_vs_mmvq=%.2e rows_ok=%s\n", static_cast<unsigned long long>(unequal[ri]),
                max_rel, !unequal[ri] && values_ok ? "pass" : "FAIL");
  }
  std::string pass;
  for (int c = 0; c < configs; ++c)
    if (passing[c]) pass += (pass.empty() ? "" : ",") + config_name(c);
  std::printf("mode=st-summary format=%s n=%llu k=%llu passing=%s rows_ok=%s\n", name.c_str(),
              static_cast<unsigned long long>(n), static_cast<unsigned long long>(k),
              pass.empty() ? "none" : pass.c_str(), rows_ok ? "pass" : "FAIL");
  return rows_ok;
}

// metal_perf st: run_st_format on --format, or on each of the five with --format all. Exits 1 when a row check
// failed, 77 (ctest's skip) without an Apple GPU family 10 device: the tile needs the tensor API.
void run_st(const arguments& parsed) {
  require_only(parsed, {"--device", "--format", "--n", "--k", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  NSArray<id<MTLDevice>>* devices = direct_devices();
  if (ordinal >= devices.count || ![devices[NSUInteger(ordinal)] supportsFamily:MTLGPUFamilyApple10]) {
    std::printf("mode=st skipped: no Apple GPU family 10 device %llu\n", static_cast<unsigned long long>(ordinal));
    std::exit(77);
  }
  const std::string& name = required(parsed, "--format");
  std::vector<std::string> names;
  if (name == "all") names.assign(std::begin(kStFormats), std::end(kStFormats));
  else if (std::find(std::begin(kStFormats), std::end(kStFormats), name) != std::end(kStFormats)) names = {name};
  else fail("--format must be one of: q3_k q4_k q5_k q6_k q8_0 all");
  bool ok = true;
  for (const std::string& each : names) ok = run_st_format(parsed, each) && ok;
  if (!ok) fail("a staged row differs from that row alone, or from larch_mmvq by 1e-2 or more (rows_ok=FAIL above)");
}

// The expert ids of `rows` rows of `slots` routes over `experts`: row r slot j picks (r slots + j) % experts, or with
// pool P Splash's gguf-moe-benchmark "pooled" draw (run_mmvq_id).
std::vector<int32_t> draw_ids(uint64_t rows, uint64_t slots, uint64_t experts, uint64_t pool) {
  std::vector<int32_t> ids(static_cast<size_t>(rows * slots));
  if (!pool) {
    for (uint64_t p = 0; p < rows * slots; ++p) ids[size_t(p)] = int32_t(p % experts);
    return ids;
  }
  std::mt19937 local(9);
  std::vector<int32_t> order(static_cast<size_t>(experts));
  for (uint64_t e = 0; e < experts; ++e) order[size_t(e)] = int32_t(e);
  for (uint64_t r = 0; r < rows; ++r) {
    if (r % 8 == 0) std::shuffle(order.begin(), order.end(), local);
    std::vector<int32_t> candidates(order.begin(), order.begin() + int64_t(pool));
    std::shuffle(candidates.begin(), candidates.end(), local);
    for (uint64_t j = 0; j < slots; ++j) ids[size_t(r * slots + j)] = candidates[size_t(j)];
  }
  return ids;
}

// An MoE layer's expert matmul at decode or a small prefill: row r, slot j picks expert (r * slots + j) % experts,
// so up to rows * slots experts are read. Weighted is the down projection: x per slot, out their weighted sum.
// --pool P (default 0, the above): the rows of a check share experts as Splash's gguf-moe-benchmark "pooled"
// routing draws them (dev/benchmarks/gguf_moe_benchmark.mm at 26e237f): per lane of 8 rows the experts are
// shuffled and the first P form the lane's pool, from which each row picks `slots` distinct ones at random
// (std::mt19937 seed 9). Splash uses P = 3 x top-k (24 for the 35B's top 8). The traffic counts distinct experts.
void run_mmvq_id(const arguments& parsed) {
  require_only(parsed, {"--device", "--format", "--experts", "--rows", "--slots", "--n", "--k", "--weighted",
                        "--iterations", "--pool"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const quant_format quant = format(required(parsed, "--format"));
  const uint64_t experts = bounded(parsed, "--experts", 1, 512);
  const uint64_t rows = bounded(parsed, "--rows", 1, 4096);
  const uint64_t slots = bounded(parsed, "--slots", 1, experts);
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 1, kMaxDimension);
  const bool weighted = bounded(parsed, "--weighted", 0, 1) == 1;
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (k % quant.block_elements) fail("--k must be a whole number of the selected quantization blocks");

  const uint64_t expert_bytes = product(product(n, k / quant.block_elements, "expert blocks"), quant.block_bytes,
                                        "expert bytes");
  const uint64_t weight_bytes = product(expert_bytes, experts, "mmvq-id weight bytes");
  const uint64_t pairs = product(rows, slots, "mmvq-id pairs");
  const uint64_t x_bytes = product(product(weighted ? pairs : rows, k, "mmvq-id x elements"), 2, "mmvq-id x bytes");
  const uint64_t out_bytes = product(product(weighted ? rows : pairs, n, "mmvq-id output elements"), 2, "out bytes");
  const uint64_t pool = parsed.values.count("--pool") ? bounded(parsed, "--pool", 0, experts) : 0;
  if (pool && pool < slots) fail("--pool must be 0 or at least --slots");
  const std::vector<int32_t> ids = draw_ids(rows, slots, experts, pool);
  std::vector<int32_t> seen(ids);
  std::sort(seen.begin(), seen.end());
  const uint64_t distinct = uint64_t(std::unique(seen.begin(), seen.end()) - seen.begin());
  const std::vector<float> weights(static_cast<size_t>(pairs), 1.0f / float(slots));
  session run(ordinal);
  larch_buffer* w_buffer = run.allocate(weight_bytes, "mmvq-id weights");
  larch_buffer* x = run.allocate(x_bytes, "mmvq-id x");
  larch_buffer* id_buffer = run.allocate(pairs * 4, "mmvq-id ids");
  larch_buffer* wt_buffer = run.allocate(pairs * 4, "mmvq-id combine weights");
  larch_buffer* out = run.allocate(out_bytes, "mmvq-id output");
  run.zero(w_buffer, weight_bytes, "mmvq-id weight upload");
  run.zero(x, x_bytes, "mmvq-id x upload");
  run.upload(id_buffer, ids.data(), pairs * 4, "mmvq-id ids upload");
  run.upload(wt_buffer, weights.data(), pairs * 4, "mmvq-id combine weights upload");
  run.sync("mmvq-id setup");

  const int64_t r = dimension(rows, "--rows"), m = dimension(slots, "--slots"), kk = dimension(k, "--k"),
                nn = dimension(n, "--n");
  const larch_tensor weight = tensor(w_buffer, quant.dtype, 2, {dimension(experts * n, "--experts"), kk},
                                      {dimension(k / quant.block_elements, "--k"), 1});
  const larch_tensor activation = weighted ? tensor(x, LARCH_F16, 3, {r, m, kk}, {m * kk, kk, 1})
                                            : tensor(x, LARCH_F16, 2, {r, kk}, {kk, 1});
  const larch_tensor chosen = tensor(id_buffer, LARCH_I32, 2, {r, m}, {m, 1});
  const larch_tensor combine = tensor(wt_buffer, LARCH_F32, 2, {r, m}, {m, 1});
  const larch_tensor output = weighted ? tensor(out, LARCH_F16, 2, {r, nn}, {nn, 1})
                                        : tensor(out, LARCH_F16, 3, {r, m, nn}, {m * nn, nn, 1});
  const larch_tensor* wt = weighted ? &combine : nullptr;
  check(larch_mmvq_id(run.stream, &weight, &activation, &chosen, nullptr, wt, &output), run.device,
        "mmvq_id warmup");
  run.sync("mmvq_id warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration)
      check(larch_mmvq_id(run.stream, &weight, &activation, &chosen, nullptr, wt, &output), run.device,
            "larch_mmvq_id");
  });
  const uint64_t read = product(product(distinct, expert_bytes, "read bytes"), iterations, "traffic");
  std::printf("mode=mmvq-id device=%llu format=%s experts=%llu rows=%llu slots=%llu n=%llu k=%llu weighted=%d "
              "pool=%llu distinct=%llu iterations=%llu gpu_ns=%llu us_per_call=%.3f expert_gbps=%.6f\n",
              static_cast<unsigned long long>(ordinal), required(parsed, "--format").c_str(),
              static_cast<unsigned long long>(experts), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(slots), static_cast<unsigned long long>(n),
              static_cast<unsigned long long>(k), int(weighted), static_cast<unsigned long long>(pool),
              static_cast<unsigned long long>(distinct), static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(elapsed_ns), double(elapsed_ns) / 1e3 / double(iterations),
              bytes_per_ns(read, elapsed_ns));
}

// Q3_K rows of nb blocks rearranged for vv_mmvq_id_rq3 (ops.metal), bits moved and none changed: weight i of
// block b (as ggml orders it: sub-block c = i / 32, n = c / 4, bit pair u = c % 4, l = i % 32) has its low bits
// at qs[32 n + l] >> 2 u and its high bit at hmask[l] bit 4 n + u. Rows land rs bytes apart (16-byte aligned).
bytes repack_q3_k(const bytes& w, uint64_t rows, uint64_t nb, uint64_t rs) {
  bytes out(size_t(rows * rs), 0);
  for (uint64_t r = 0; r < rows; ++r) {
    uint8_t* o = out.data() + r * rs;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t* q = w.data() + (r * nb + b) * 110;
      for (int i = 0; i < 256; ++i) {
        const int c = i / 32, n = c / 4, u = c % 4, l = i % 32;
        const int lo = (q[32 + 32 * n + l] >> (2 * u)) & 3, hi = (q[l] >> (4 * n + u)) & 1;
        o[b * 64 + i / 4] |= uint8_t(lo << (2 * (i % 4)));
        o[nb * 64 + b * 32 + i / 8] |= uint8_t(hi << (i % 8));
      }
      std::memcpy(o + nb * 96 + b * 12, q + 96, 12);
      std::memcpy(o + nb * 108 + b * 2, q + 108, 2);
    }
  }
  return out;
}

// metal_perf repack-id: run_mmvq_id's shapes and expert choice on Q3_K, larch_mmvq_id on the GGUF blocks against
// vv_mmvq_id_rq3 on the same blocks repacked, f32 out. Prints both times and the largest difference relative to
// the output's peak; exits 1 past 1e-3.
void run_repack_id(const arguments& parsed) {
  require_only(parsed, {"--device", "--experts", "--rows", "--slots", "--n", "--k", "--weighted", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t experts = bounded(parsed, "--experts", 1, 512);
  const uint64_t rows = bounded(parsed, "--rows", 1, 64);
  const uint64_t slots = bounded(parsed, "--slots", 1, experts);
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 512, kMaxDimension);
  const bool weighted = bounded(parsed, "--weighted", 0, 1) == 1;
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (k % 512) fail("--k must be a multiple of 512");
  const uint64_t nb = k / 256, rs = (nb * 110 + 15) / 16 * 16, pairs = rows * slots;
  rng g(41);
  const bytes w = quant(LARCH_Q3_K, int64_t(experts * n), int64_t(k), g);
  const bytes wr = repack_q3_k(w, experts * n, nb, rs);
  const bytes x = halves(size_t((weighted ? pairs : rows) * k), g);
  std::vector<int32_t> ids(static_cast<size_t>(pairs));
  for (uint64_t p = 0; p < pairs; ++p) ids[size_t(p)] = int32_t(p % experts);
  std::vector<float> wts(static_cast<size_t>(pairs));
  for (auto& v : wts) v = std::uniform_real_distribution<float>(0, 1)(g);
  const uint64_t out_elems = (weighted ? rows : pairs) * n;

  session run(ordinal);
  larch_buffer* w_vv = run.allocate(w.size(), "repack-id weights");
  larch_buffer* x_vv = run.allocate(x.size(), "repack-id x");
  larch_buffer* id_vv = run.allocate(pairs * 4, "repack-id ids");
  larch_buffer* wt_vv = run.allocate(pairs * 4, "repack-id combine weights");
  larch_buffer* out_vv = run.allocate(out_elems * 4, "repack-id output");
  run.upload(w_vv, w.data(), w.size(), "repack-id weight upload");
  run.upload(x_vv, x.data(), x.size(), "repack-id x upload");
  run.upload(id_vv, ids.data(), pairs * 4, "repack-id ids upload");
  run.upload(wt_vv, wts.data(), pairs * 4, "repack-id combine weights upload");
  run.sync("repack-id setup");
  const int64_t r = int64_t(rows), m = int64_t(slots), kk = int64_t(k), nn = int64_t(n);
  const larch_tensor weight = tensor(w_vv, LARCH_Q3_K, 2, {int64_t(experts) * nn, kk}, {int64_t(nb), 1});
  const larch_tensor activation = weighted ? tensor(x_vv, LARCH_F16, 3, {r, m, kk}, {m * kk, kk, 1})
                                            : tensor(x_vv, LARCH_F16, 2, {r, kk}, {kk, 1});
  const larch_tensor chosen = tensor(id_vv, LARCH_I32, 2, {r, m}, {m, 1});
  const larch_tensor combine = tensor(wt_vv, LARCH_F32, 2, {r, m}, {m, 1});
  const larch_tensor output = weighted ? tensor(out_vv, LARCH_F32, 2, {r, nn}, {nn, 1})
                                        : tensor(out_vv, LARCH_F32, 3, {r, m, nn}, {m * nn, nn, 1});
  const larch_tensor* wt = weighted ? &combine : nullptr;
  check(larch_mmvq_id(run.stream, &weight, &activation, &chosen, nullptr, wt, &output), run.device, "repack-id ref");
  std::vector<float> ref(static_cast<size_t>(out_elems));
  check(larch_download(run.stream, out_vv, 0, ref.data(), out_elems * 4), run.device, "repack-id ref download");
  run.sync("repack-id reference");
  const uint64_t ref_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i)
      check(larch_mmvq_id(run.stream, &weight, &activation, &chosen, nullptr, wt, &output), run.device,
            "larch_mmvq_id");
  });
  run.sync("repack-id reference timing");

  id<MTLDevice> device = direct_device(ordinal);
  id<MTLComputePipelineState> pipe = metal_pipeline(device, "vv_mmvq_id_rq3");
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLBuffer> w_buf = [device newBufferWithBytes:wr.data() length:wr.size() options:MTLResourceStorageModeShared];
  id<MTLBuffer> x_buf = [device newBufferWithBytes:x.data() length:x.size() options:MTLResourceStorageModeShared];
  id<MTLBuffer> id_buf = [device newBufferWithBytes:ids.data() length:pairs * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> wt_buf = [device newBufferWithBytes:wts.data() length:pairs * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> out_buf = [device newBufferWithLength:out_elems * 4 options:MTLResourceStorageModeShared];
  if (!queue || !w_buf || !x_buf || !id_buf || !wt_buf || !out_buf) fail("repack-id buffers could not be allocated");
  id_args a = {};
  a.x_rs = (weighted ? slots : 1) * k * 2;
  a.x_slot_rs = weighted ? k * 2 : 0;
  a.w_rs = rs;
  a.ids_rs = slots * 4;
  a.wt_rs = weighted ? slots * 4 : 0;
  a.out_rs = (weighted ? 1 : slots) * n * 4;
  a.out_slot_rs = weighted ? 0 : n * 4;
  a.n = uint32_t(n);
  a.k = uint32_t(k);
  a.slots = uint32_t(slots);
  a.out_f32 = 1;
  a.weighted = weighted ? 1 : 0;
  a.experts = uint32_t(experts);
  a.rows = uint32_t(rows);
  const auto encode = [&](id<MTLComputeCommandEncoder> e) {
    [e setComputePipelineState:pipe];
    [e setBuffer:w_buf offset:0 atIndex:0];
    [e setBuffer:x_buf offset:0 atIndex:1];
    [e setBuffer:id_buf offset:0 atIndex:2];
    [e setBuffer:w_buf offset:0 atIndex:3];  // no bias
    [e setBuffer:wt_buf offset:0 atIndex:4];
    [e setBuffer:out_buf offset:0 atIndex:5];
    [e setBytes:&a length:sizeof a atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(NSUInteger((n + 7) / 8), NSUInteger(weighted ? rows : pairs), 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  };
  {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    encode(e);
    [e endEncoding];
    [cb commit];
    wait_for(cb, "repack-id check");
  }
  const auto* mine = static_cast<const float*>(out_buf.contents);
  double peak = 0, err = 0;
  for (uint64_t i = 0; i < out_elems; ++i) {
    peak = std::max(peak, double(std::fabs(ref[size_t(i)])));
    err = std::max(err, off_by(mine[i], ref[size_t(i)]));
  }
  const double rel = peak > 0 ? err / peak : err;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];  // serial: each call waits for the one before
  for (uint64_t i = 0; i < iterations; ++i) encode(e);
  [e endEncoding];
  [cb commit];
  wait_for(cb, "repack-id timing");
  const double rq_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
  const uint64_t read = std::min(pairs, experts) * n * nb * 110;
  std::printf("mode=repack-id experts=%llu rows=%llu slots=%llu n=%llu k=%llu weighted=%d iterations=%llu "
              "ref_us=%.3f repacked_us=%.3f ref_gbps=%.3f repacked_gbps=%.3f max_rel=%.3g %s\n",
              static_cast<unsigned long long>(experts), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(slots), static_cast<unsigned long long>(n),
              static_cast<unsigned long long>(k), int(weighted), static_cast<unsigned long long>(iterations),
              double(ref_ns) / 1e3 / double(iterations), rq_ns / 1e3 / double(iterations),
              double(read) * double(iterations) / double(ref_ns), double(read) * double(iterations) / rq_ns, rel,
              rel <= 1e-3 ? "pass" : "FAIL");
  if (rel > 1e-3) fail("vv_mmvq_id_rq3 differs from larch_mmvq_id by more than 1e-3 of the output's peak");
}

// ggml's dequantize_row_q3_K for one 110-byte block, written out on its own here (not from repack_aq3's indexing)
// so the affine prototype's weights are checked against Q3_K's: 256 f32 weights in ggml's order.
float half_to_float(uint16_t h) {  // exact: arm64's native fp16
  _Float16 v;
  std::memcpy(&v, &h, 2);
  return float(v);
}

void q3_k_block_ref(const uint8_t* blk, float* y) {
  uint16_t dh;
  std::memcpy(&dh, blk + 108, 2);
  const float d_all = half_to_float(dh);
  const uint8_t *hm = blk, *q = blk + 32;
  uint32_t aux[4];
  std::memcpy(aux, blk + 96, 12);
  const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f, tmp = aux[2];
  aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
  aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
  aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
  aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
  int8_t scales[16];
  std::memcpy(scales, aux, 16);
  int is = 0;
  uint8_t m = 1;
  for (int n = 0; n < 256; n += 128) {
    int shift = 0;
    for (int j = 0; j < 4; ++j) {
      float dl = d_all * float(scales[is++] - 32);
      for (int l = 0; l < 16; ++l) *y++ = dl * float(int8_t((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
      dl = d_all * float(scales[is++] - 32);
      for (int l = 0; l < 16; ++l) *y++ = dl * float(int8_t((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
      shift += 2;
      m <<= 1;
    }
    q += 32;
  }
}

// Q3_K rows of nb blocks in vv_mmvq_aq3's layout (ops.metal): codes q + 4, 8 in 3 bytes; int8 sc - 32 per 16
// weights; fp16 d per block. Rows rs bytes apart (16-byte aligned). Weight i of block b: sub-block c = i / 32,
// n = c / 4, bit pair u = c % 4, l = i % 32; scale index 8 n + 2 u + l / 16, which is i / 16.
bytes repack_aq3(const bytes& w, uint64_t rows, uint64_t nb, uint64_t rs) {
  bytes out(size_t(rows * rs), 0);
  const uint64_t k = nb * 256, code_bytes = k * 3 / 8, groups = k / 16;
  for (uint64_t r = 0; r < rows; ++r) {
    uint8_t* o = out.data() + r * rs;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t* q = w.data() + (r * nb + b) * 110;
      uint32_t aux[3];
      std::memcpy(aux, q + 96, 12);
      for (int i = 0; i < 256; ++i) {
        const int c = i / 32, n = c / 4, u = c % 4, l = i % 32;
        const int lo = (q[32 + 32 * n + l] >> (2 * u)) & 3, hi = (q[l] >> (4 * n + u)) & 1;
        const uint64_t e = b * 256 + i, bit = 3 * e;
        const uint32_t code = uint32_t(lo | hi << 2);  // q + 4
        o[bit / 8] |= uint8_t(code << (bit % 8));
        if (bit % 8 > 5) o[bit / 8 + 1] |= uint8_t(code >> (8 - bit % 8));
      }
      for (int si = 0; si < 16; ++si) {  // ggml's get_scale: low nibble from bytes 0-7, top 2 bits from 8-11
        const int lo = si < 8 ? (q[96 + si] & 0xF) : (q[96 + si - 8] >> 4);
        const int hi = (q[104 + si % 4] >> (2 * (si / 4))) & 3;
        o[code_bytes + b * 16 + si] = uint8_t(int8_t((lo | hi << 4) - 32));
      }
      std::memcpy(o + code_bytes + groups + b * 2, q + 108, 2);
      (void)aux;
    }
  }
  return out;
}

// metal_perf affine-q3: larch_mmvq on Q3_K blocks (today's kernels) against vv_mmvq_aq3 on the same weights in the
// exact affine layout, f32 out. First checks every repacked weight equals ggml's Q3_K value bit for bit, then prints
// both times, the bytes per weight and the largest output difference relative to the output's peak; exits 1 on a
// weight mismatch or past 1e-3.
void run_affine_q3(const arguments& parsed) {
  require_only(parsed, {"--device", "--rows", "--n", "--k", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t rows = bounded(parsed, "--rows", 1, 64);
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 512, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (k % 512) fail("--k must be a multiple of 512");
  const uint64_t nb = k / 256, code_bytes = k * 3 / 8, groups = k / 16;
  const uint64_t rs = (code_bytes + groups + nb * 2 + 15) / 16 * 16;
  rng g(43);
  const bytes w = quant(LARCH_Q3_K, int64_t(n), int64_t(k), g);
  const bytes wr = repack_aq3(w, n, nb, rs);
  uint64_t mismatched = 0;
  for (uint64_t r = 0; r < n; ++r) {
    const uint8_t* o = wr.data() + r * rs;
    for (uint64_t b = 0; b < nb; ++b) {
      float ref[256];
      q3_k_block_ref(w.data() + (r * nb + b) * 110, ref);
      uint16_t dh;
      std::memcpy(&dh, o + code_bytes + groups + b * 2, 2);
      for (int i = 0; i < 256; ++i) {
        const uint64_t e = b * 256 + i, bit = 3 * e;
        const uint32_t word = uint32_t(o[bit / 8]) | (bit / 8 + 1 < code_bytes ? uint32_t(o[bit / 8 + 1]) << 8 : 0);
        const int code = int(word >> (bit % 8) & 7);
        const float s = half_to_float(dh) * float(int8_t(o[code_bytes + e / 16]));
        const float mine = s * float(code - 4);
        if (std::memcmp(&mine, &ref[i], 4)) ++mismatched;
      }
    }
  }
  const bytes x = halves(size_t(rows * k), g);
  session run(ordinal);
  larch_buffer* w_vv = run.allocate(w.size(), "affine-q3 weights");
  larch_buffer* x_vv = run.allocate(x.size(), "affine-q3 x");
  larch_buffer* out_vv = run.allocate(rows * n * 4, "affine-q3 output");
  run.upload(w_vv, w.data(), w.size(), "affine-q3 weight upload");
  run.upload(x_vv, x.data(), x.size(), "affine-q3 x upload");
  run.sync("affine-q3 setup");
  const int64_t rr = int64_t(rows), kk = int64_t(k), nn = int64_t(n);
  const larch_tensor weight = tensor(w_vv, LARCH_Q3_K, 2, {nn, kk}, {int64_t(nb), 1});
  const larch_tensor activation = tensor(x_vv, LARCH_F16, 2, {rr, kk}, {kk, 1});
  const larch_tensor output = tensor(out_vv, LARCH_F32, 2, {rr, nn}, {nn, 1});
  check(larch_mmvq(run.stream, &weight, &activation, nullptr, &output), run.device, "affine-q3 ref");
  std::vector<float> ref(static_cast<size_t>(rows * n));
  check(larch_download(run.stream, out_vv, 0, ref.data(), rows * n * 4), run.device, "affine-q3 ref download");
  run.sync("affine-q3 reference");
  const uint64_t ref_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i)
      check(larch_mmvq(run.stream, &weight, &activation, nullptr, &output), run.device, "larch_mmvq");
  });
  run.sync("affine-q3 reference timing");

  id<MTLDevice> device = direct_device(ordinal);
  id<MTLComputePipelineState> pipe = metal_pipeline(device, "vv_mmvq_aq3");
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLBuffer> w_buf = [device newBufferWithBytes:wr.data() length:wr.size() options:MTLResourceStorageModeShared];
  id<MTLBuffer> x_buf = [device newBufferWithBytes:x.data() length:x.size() options:MTLResourceStorageModeShared];
  id<MTLBuffer> out_buf = [device newBufferWithLength:rows * n * 4 options:MTLResourceStorageModeShared];
  if (!queue || !w_buf || !x_buf || !out_buf) fail("affine-q3 buffers could not be allocated");
  mm_args a = {};
  a.a_rs = k * 2;
  a.b_rs = rs;
  a.c_rs = n * 4;
  a.m = uint32_t(rows);
  a.n = uint32_t(n);
  a.k = uint32_t(k);
  a.c_f32 = 1;
  const auto encode = [&](id<MTLComputeCommandEncoder> e) {
    [e setComputePipelineState:pipe];
    [e setBuffer:w_buf offset:0 atIndex:0];
    [e setBuffer:x_buf offset:0 atIndex:1];
    [e setBuffer:out_buf offset:0 atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(rows), NSUInteger((n + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  };
  {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    encode(e);
    [e endEncoding];
    [cb commit];
    wait_for(cb, "affine-q3 check");
  }
  const auto* mine = static_cast<const float*>(out_buf.contents);
  double peak = 0, err = 0;
  for (uint64_t i = 0; i < rows * n; ++i) {
    peak = std::max(peak, double(std::fabs(ref[size_t(i)])));
    err = std::max(err, off_by(mine[i], ref[size_t(i)]));
  }
  const double rel = peak > 0 ? err / peak : err;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];  // serial: each call waits for the one before
  for (uint64_t i = 0; i < iterations; ++i) encode(e);
  [e endEncoding];
  [cb commit];
  wait_for(cb, "affine-q3 timing");
  const double aq_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
  std::printf("mode=affine-q3 rows=%llu n=%llu k=%llu iterations=%llu ref_us=%.3f affine_us=%.3f "
              "q3k_bits_per_weight=%.4f affine_bits_per_weight=%.4f weight_mismatches=%llu max_rel=%.3g %s\n",
              static_cast<unsigned long long>(rows), static_cast<unsigned long long>(n),
              static_cast<unsigned long long>(k), static_cast<unsigned long long>(iterations),
              double(ref_ns) / 1e3 / double(iterations), aq_ns / 1e3 / double(iterations), 110.0 * 8 / 256,
              double(code_bytes + groups + nb * 2) * 8 / double(k), static_cast<unsigned long long>(mismatched), rel,
              !mismatched && rel <= 1e-3 ? "pass" : "FAIL");
  if (mismatched) fail("affine-q3 weights differ from ggml's Q3_K values");
  if (rel > 1e-3) fail("vv_mmvq_aq3 differs from larch_mmvq by more than 1e-3 of the output's peak");
}

// A chain of dependent one-row adds, x += h: at a small d, the cost of one dispatch in a serial encoder, which
// a decode pays for each of its few-microsecond ops.
void run_add(const arguments& parsed) {
  require_only(parsed, {"--device", "--d", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t d = bounded(parsed, "--d", 1, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  session run(ordinal);
  larch_buffer* x = run.allocate(d * 4, "add x");
  larch_buffer* h = run.allocate(d * 2, "add h");
  run.zero(x, d * 4, "add x upload");
  run.zero(h, d * 2, "add h upload");
  run.sync("add setup");
  const int64_t dd = dimension(d, "--d");
  const larch_tensor xt = tensor(x, LARCH_F32, 2, {1, dd}, {dd, 1});
  const larch_tensor ht = tensor(h, LARCH_F16, 2, {1, dd}, {dd, 1});
  check(larch_add(run.stream, &xt, &ht, &xt), run.device, "add warmup");
  run.sync("add warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration)
      check(larch_add(run.stream, &xt, &ht, &xt), run.device, "larch_add");
  });
  std::printf("mode=add device=%llu d=%llu iterations=%llu gpu_ns=%llu us_per_dispatch=%.3f\n",
              static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(d),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns),
              double(elapsed_ns) / 1e3 / double(iterations));
}

// inkling2's depth mix: --states f32 [rows, d] states and --queries queries; reports the bytes it must move (each
// state read once, the output written once) a second.
void run_depth_mix(const arguments& parsed) {
  require_only(parsed, {"--device", "--rows", "--states", "--queries", "--d", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t rows = bounded(parsed, "--rows", 1, 8192), n = bounded(parsed, "--states", 1, 16);
  const uint64_t q = bounded(parsed, "--queries", 1, 4), d = bounded(parsed, "--d", 1, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  const uint64_t state_bytes = n * rows * d * 4, query_bytes = q * d * 4, out_bytes = rows * q * d * 4;
  session run(ordinal);
  larch_buffer* s_buffer = run.allocate(state_bytes, "depth-mix states");
  larch_buffer* q_buffer = run.allocate(query_bytes, "depth-mix queries");
  larch_buffer* o_buffer = run.allocate(out_bytes, "depth-mix out");
  run.zero(s_buffer, state_bytes, "depth-mix states upload");
  run.zero(q_buffer, query_bytes, "depth-mix queries upload");
  run.sync("depth-mix setup");
  const int64_t N = int64_t(n), R = int64_t(rows), Q = int64_t(q), D = int64_t(d);
  const larch_tensor st = tensor(s_buffer, LARCH_F32, 3, {N, R, D}, {R * D, D, 1});
  const larch_tensor qt = tensor(q_buffer, LARCH_F32, 2, {Q, D}, {D, 1});
  const larch_tensor ot = tensor(o_buffer, LARCH_F32, 3, {R, Q, D}, {Q * D, D, 1});
  check(larch_depth_mix(run.stream, &st, &qt, &ot), run.device, "depth-mix warmup");
  run.sync("depth-mix warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i) check(larch_depth_mix(run.stream, &st, &qt, &ot), run.device, "depth_mix");
  });
  std::printf("mode=depth-mix device=%llu rows=%llu states=%llu queries=%llu d=%llu iterations=%llu gpu_ns=%llu "
              "gbps=%.6f\n",
              static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(n), static_cast<unsigned long long>(q), static_cast<unsigned long long>(d),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns),
              bytes_per_ns((state_bytes + out_bytes) * iterations, elapsed_ns));
}

// inkling2's short convolution after attention: --rows rows split evenly over --seqs sequences (each its own
// slot), 4 taps over --c channels, f16 x, the f32 residual added, f32 out; reports the bytes of x, the residual
// and out a second.
void run_short_conv(const arguments& parsed) {
  require_only(parsed, {"--device", "--rows", "--seqs", "--c", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t rows = bounded(parsed, "--rows", 1, 8192), seqs = bounded(parsed, "--seqs", 1, rows);
  const uint64_t c = bounded(parsed, "--c", 1, 65536), iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (rows % seqs) fail("--rows must be a multiple of --seqs");
  constexpr int64_t taps = 4;
  const uint64_t x_bytes = rows * c * 2, w_bytes = c * taps * 4, res_bytes = rows * c * 4, state_bytes = seqs * (taps - 1) * c * 2;
  session run(ordinal);
  larch_buffer* x_buffer = run.allocate(x_bytes, "short-conv x");
  larch_buffer* w_buffer = run.allocate(w_bytes, "short-conv w");
  larch_buffer* r_buffer = run.allocate(res_bytes, "short-conv residual");
  larch_buffer* o_buffer = run.allocate(res_bytes, "short-conv out");
  larch_buffer* s_buffer = run.allocate(state_bytes, "short-conv state");
  larch_buffer* i_buffer = run.allocate(seqs * 8, "short-conv slots and lens");
  for (auto [b, n] : {std::pair{x_buffer, x_bytes}, {w_buffer, w_bytes}, {r_buffer, res_bytes}, {s_buffer, state_bytes}})
    run.zero(b, n, "short-conv upload");
  std::vector<int32_t> ints(seqs * 2);
  for (uint64_t s = 0; s < seqs; ++s) ints[s] = int32_t(s), ints[seqs + s] = int32_t(rows / seqs);
  run.upload(i_buffer, ints.data(), seqs * 8, "short-conv slots and lens upload");
  run.sync("short-conv setup");
  const int64_t R = int64_t(rows), C = int64_t(c), S = int64_t(seqs);
  const larch_tensor x = tensor(x_buffer, LARCH_F16, 2, {R, C}, {C, 1}), w = tensor(w_buffer, LARCH_F32, 2, {C, taps}, {taps, 1});
  const larch_tensor res = tensor(r_buffer, LARCH_F32, 2, {R, C}, {C, 1}), out = tensor(o_buffer, LARCH_F32, 2, {R, C}, {C, 1});
  const larch_tensor slots = tensor(i_buffer, LARCH_I32, 1, {S}, {1});
  larch_tensor lens = tensor(i_buffer, LARCH_I32, 1, {S}, {1});
  lens.offset = seqs * 4;
  const larch_conv_state state = {s_buffer, uint32_t(seqs), 1, 0, uint32_t(taps), uint32_t(c)};
  const auto call = [&] { return larch_short_conv(run.stream, &x, &w, nullptr, &res, &state, 0, &slots, &lens, nullptr, &out); };
  check(call(), run.device, "short-conv warmup");
  run.sync("short-conv warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i) check(call(), run.device, "short_conv");
  });
  std::printf("mode=short-conv device=%llu rows=%llu seqs=%llu c=%llu iterations=%llu gpu_ns=%llu gbps=%.6f\n",
              static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(seqs), static_cast<unsigned long long>(c),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns),
              bytes_per_ns((x_bytes + 2 * res_bytes) * iterations, elapsed_ns));
}

// inkling2's element-wise entries at the model's shapes (handoff C7): softcap on f32 [rows, d] in place; loop_gate
// with f32 x, msg, gain and forget [rows, d]; situ_mul on f32 gate-up [rows, 8, 2 d] with expert scales into f16
// [rows, 8, d]; clip_norm on f16 [rows, 24, d] in place with per-head scales and log positions (Q on a full
// layer). Reports the bytes each call must read and write a second.
void run_elementwise(const arguments& parsed) {
  require_only(parsed, {"--device", "--op", "--rows", "--d", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const std::string& op = required(parsed, "--op");
  const uint64_t rows = bounded(parsed, "--rows", 1, 8192), d = bounded(parsed, "--d", 1, 1u << 20);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  constexpr uint64_t slots = 8, experts = 128, heads = 24;
  const int64_t R = int64_t(rows), D = int64_t(d), J = int64_t(slots), H = int64_t(heads);
  session run(ordinal);
  std::vector<larch_buffer*> owned;
  const auto buffer = [&](uint64_t bytes) {
    larch_buffer* b = run.allocate(bytes, "elementwise buffer");
    run.zero(b, bytes, "elementwise upload");
    owned.push_back(b);
    return b;
  };
  std::function<larch_status()> call;
  uint64_t moved = 0;
  if (op == "softcap") {
    const larch_tensor x = tensor(buffer(rows * d * 4), LARCH_F32, 2, {R, D}, {D, 1});
    call = [&run, x] { return larch_softcap(run.stream, &x, 30.0f, &x); };
    moved = 2 * rows * d * 4;
  } else if (op == "loop-gate") {
    std::vector<larch_tensor> t;
    for (int i = 0; i < 4; ++i) t.push_back(tensor(buffer(rows * d * 4), LARCH_F32, 2, {R, D}, {D, 1}));
    call = [&run, t] { return larch_loop_gate(run.stream, &t[0], &t[1], &t[2], &t[3], &t[0]); };
    moved = 5 * rows * d * 4;
  } else if (op == "situ-mul") {
    const larch_tensor gu = tensor(buffer(rows * slots * 2 * d * 4), LARCH_F32, 3, {R, J, 2 * D}, {J * 2 * D, 2 * D, 1});
    const larch_tensor ids = tensor(buffer(rows * slots * 4), LARCH_I32, 2, {R, J}, {J, 1});
    const larch_tensor scale = tensor(buffer(experts * 4), LARCH_F32, 1, {int64_t(experts)}, {1});
    const larch_tensor out = tensor(buffer(rows * slots * d * 2), LARCH_F16, 3, {R, J, D}, {J * D, D, 1});
    call = [&run, gu, ids, scale, out] { return larch_situ_mul(run.stream, &gu, &ids, &scale, 1.0f, 1.0f, &out); };
    moved = rows * slots * (2 * d * 4 + d * 2);
  } else if (op == "clip-norm") {
    const larch_tensor x = tensor(buffer(rows * heads * d * 2), LARCH_F16, 3, {R, H, D}, {H * D, D, 1});
    const larch_tensor scale = tensor(buffer(heads * d * 4), LARCH_F32, 2, {H, D}, {D, 1});
    const larch_tensor pos = tensor(buffer(rows * 4), LARCH_I32, 1, {R}, {1});
    call = [&run, x, scale, pos] { return larch_clip_norm(run.stream, &x, &scale, 1.0f, &pos, 128, 0.1f, &x); };
    moved = 2 * rows * heads * d * 2;
  } else {
    fail("--op must be softcap, loop-gate, situ-mul or clip-norm");
  }
  run.sync("elementwise setup");
  check(call(), run.device, "elementwise warmup");
  run.sync("elementwise warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i) check(call(), run.device, "elementwise");
  });
  std::printf("mode=elementwise device=%llu op=%s rows=%llu d=%llu iterations=%llu gpu_ns=%llu us_per_call=%.3f "
              "gbps=%.6f\n",
              static_cast<unsigned long long>(ordinal), op.c_str(), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(d), static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(elapsed_ns), double(elapsed_ns) / 1000.0 / double(iterations),
              bytes_per_ns(moved * iterations, elapsed_ns));
}

// gemm: larch_gemm on f16; gemm-f32: larch_gemm_ex on f32 (Inkling's router and controllers), c = a b^T both.
void run_gemm(const arguments& parsed, bool f32) {
  require_only(parsed, {"--device", "--m", "--n", "--k", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t m = bounded(parsed, "--m", 1, kMaxDimension);
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 1, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  const uint64_t width = f32 ? 4 : 2;
  const larch_dtype dtype = f32 ? LARCH_F32 : LARCH_F16;
  const uint64_t a_bytes = product(product(m, k, "gemm A elements"), width, "gemm A bytes");
  const uint64_t b_bytes = product(product(n, k, "gemm B elements"), width, "gemm B bytes");
  const uint64_t c_bytes = product(product(m, n, "gemm C elements"), width, "gemm C bytes");

  session run(ordinal);
  larch_buffer* a_buffer = run.allocate(a_bytes, "gemm A");
  larch_buffer* b_buffer = run.allocate(b_bytes, "gemm B");
  larch_buffer* c_buffer = run.allocate(c_bytes, "gemm C");
  run.zero(a_buffer, a_bytes, "gemm A upload");
  run.zero(b_buffer, b_bytes, "gemm B upload");
  run.zero(c_buffer, c_bytes, "gemm C upload");
  run.sync("gemm setup");

  const larch_tensor a = tensor(a_buffer, dtype, 2, {dimension(m, "--m"), dimension(k, "--k")},
                                 {dimension(k, "--k"), 1});
  const larch_tensor b = tensor(b_buffer, dtype, 2, {dimension(n, "--n"), dimension(k, "--k")},
                                 {dimension(k, "--k"), 1});
  const larch_tensor c = tensor(c_buffer, dtype, 2, {dimension(m, "--m"), dimension(n, "--n")},
                                 {dimension(n, "--n"), 1});
  const auto call = [&] {
    return f32 ? larch_gemm_ex(run.stream, &a, &b, &c, 0, 1, 1.0f, 0.0f)
               : larch_gemm(run.stream, &a, &b, nullptr, &c, 1.0f, 0.0f);
  };
  check(call(), run.device, "gemm warmup");
  run.sync("gemm warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) check(call(), run.device, "gemm");
  });
  const uint64_t operations = product(product(product(product(m, n, "gemm operations"), k, "gemm operations"),
                                              2, "gemm operations"), iterations, "gemm operations");
  const uint64_t logical_bytes_per_iteration =
      sum(sum(a_bytes, b_bytes, "gemm logical bytes"), c_bytes, "gemm logical bytes");
  const uint64_t logical_bytes = product(logical_bytes_per_iteration, iterations, "gemm logical bytes");
  const double logical_tflops = static_cast<double>(operations) / static_cast<double>(elapsed_ns) / 1000.0;
  std::printf("mode=%s device=%llu m=%llu n=%llu k=%llu iterations=%llu gpu_ns=%llu logical_tflops=%.6f "
              "logical_read_write_gbps=%.6f\n",
              f32 ? "gemm-f32" : "gemm", static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(m),
              static_cast<unsigned long long>(n), static_cast<unsigned long long>(k),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns), logical_tflops,
              bytes_per_ns(logical_bytes, elapsed_ns));
}

// The model's linear layer above mmvq's rows: dequant w into an f16 scratch, then gemm on it; with --add 1, onto an f32
// c (beta 1), as the model's residual add calls it (LARCH_GEMM_ADD).
void run_linear(const arguments& parsed) {
  require_only(parsed, {"--device", "--format", "--m", "--n", "--k", "--iterations", "--add"});
  const bool add = parsed.values.count("--add") && bounded(parsed, "--add", 0, 1);
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const quant_format quant = format(required(parsed, "--format"));
  const uint64_t m = bounded(parsed, "--m", 1, kMaxDimension);
  const uint64_t n = bounded(parsed, "--n", 1, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 1, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (k % quant.block_elements) fail("--k must be a whole number of the selected quantization blocks");
  const uint64_t w_bytes = product(product(n, k / quant.block_elements, "linear blocks"), quant.block_bytes,
                                   "linear weight bytes");
  const uint64_t dq_bytes = product(product(n, k, "linear scratch elements"), 2, "linear scratch bytes");
  const uint64_t a_bytes = product(product(m, k, "linear x elements"), 2, "linear x bytes");
  const uint64_t c_bytes = product(product(m, n, "linear out elements"), add ? 4 : 2, "linear out bytes");
  session run(ordinal);
  larch_buffer* w_buffer = run.allocate(w_bytes, "linear weights");
  larch_buffer* dq_buffer = run.allocate(dq_bytes, "linear scratch");
  larch_buffer* a_buffer = run.allocate(a_bytes, "linear x");
  larch_buffer* c_buffer = run.allocate(c_bytes, "linear out");
  run.zero(w_buffer, w_bytes, "linear weight upload");
  run.zero(a_buffer, a_bytes, "linear x upload");
  if (add) run.zero(c_buffer, c_bytes, "linear out upload");
  run.sync("linear setup");
  const int64_t mi = dimension(m, "--m"), ni = dimension(n, "--n"), ki = dimension(k, "--k");
  const larch_tensor w = tensor(w_buffer, quant.dtype, 2, {ni, ki}, {dimension(k / quant.block_elements, "--k"), 1});
  const larch_tensor dq = tensor(dq_buffer, LARCH_F16, 2, {ni, ki}, {ki, 1});
  const larch_tensor a = tensor(a_buffer, LARCH_F16, 2, {mi, ki}, {ki, 1});
  const larch_tensor c = tensor(c_buffer, add ? LARCH_F32 : LARCH_F16, 2, {mi, ni}, {ni, 1});
  const auto step = [&] {
    check(larch_dequant(run.stream, &w, &dq), run.device, "larch_dequant");
    check(larch_gemm(run.stream, &a, &dq, nullptr, &c, 1.0f, add ? 1.0f : 0.0f), run.device, "larch_gemm");
  };
  step();
  run.sync("linear warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) step();
  });
  const double flops = 2.0 * double(m) * double(n) * double(k) * double(iterations);
  std::printf("mode=linear device=%llu format=%s m=%llu n=%llu k=%llu add=%d iterations=%llu gpu_ns=%llu "
              "logical_tflops=%.6f\n",
              static_cast<unsigned long long>(ordinal), required(parsed, "--format").c_str(),
              static_cast<unsigned long long>(m), static_cast<unsigned long long>(n), static_cast<unsigned long long>(k),
              add ? 1 : 0, static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns),
              flops / double(elapsed_ns) / 1000.0);
}

// attn-decode: larch_attn_decode; attn-rel-decode: larch_attn_rel's decode form at the same shape, with inkling2's
// relative bias (n_rel 32, extent 1,024), sinks and --window.
void run_attention(const arguments& parsed, bool rel) {
  if (rel)
    require_only(parsed, {"--device", "--rows", "--seq-len", "--heads", "--kv-heads", "--head-dim", "--splits",
                          "--scale", "--iterations", "--window", "--kv"});
  else
    require_only(parsed, {"--device", "--rows", "--seq-len", "--heads", "--kv-heads", "--head-dim", "--splits",
                          "--scale", "--iterations", "--kv"});
  const uint64_t window = rel ? bounded(parsed, "--window", 0, 8192) : 0;
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t rows = bounded(parsed, "--rows", 1, 16);
  const uint64_t sequence_length = bounded(parsed, "--seq-len", 1, 131072);
  const uint64_t heads = bounded(parsed, "--heads", 1, 128);
  const uint64_t kv_heads = bounded(parsed, "--kv-heads", 1, heads);
  const uint64_t head_dim = bounded(parsed, "--head-dim", 1, 256);
  const uint64_t splits = bounded(parsed, "--splits", 0, 16);
  const float scale = parse_scale(parsed);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (heads % kv_heads) fail("--heads must be divisible by --kv-heads");
  const larch_dtype kv = parse_kv(parsed, head_dim);

  constexpr uint64_t block_tokens = 16;
  const uint64_t blocks = (sequence_length + block_tokens - 1) / block_tokens;
  const uint64_t q_elements = product(product(rows, heads, "attention q rows"), head_dim, "attention q elements");
  const uint64_t q_bytes = product(q_elements, 2, "attention q bytes");
  const uint64_t pool_elements =
      product(product(product(rows, blocks, "attention pool blocks") * block_tokens, kv_heads, "attention pool slots"),
              head_dim, "attention pool elements");
  const uint64_t pool_bytes = kv == LARCH_Q8_0 ? kv_bytes(kv, pool_elements) : product(pool_elements, 2, "attention pool bytes");
  const uint64_t table_elements = product(rows, blocks, "attention block table elements");
  const uint64_t table_bytes = product(table_elements, sizeof(int32_t), "attention block table bytes");
  const uint64_t lens_bytes = product(rows, sizeof(int32_t), "attention sequence length bytes");

  session run(ordinal);
  larch_buffer* q_buffer = run.allocate(q_bytes, "attention q");
  larch_buffer* out_buffer = run.allocate(q_bytes, "attention output");
  larch_buffer* key_buffer = run.allocate(pool_bytes, "attention key pool");
  larch_buffer* value_buffer = run.allocate(pool_bytes, "attention value pool");
  larch_buffer* table_buffer = run.allocate(table_bytes, "attention block table");
  larch_buffer* lens_buffer = run.allocate(lens_bytes, "attention sequence lengths");
  run.zero(q_buffer, q_bytes, "attention q upload");
  run.zero(key_buffer, pool_bytes, "attention key upload");
  run.zero(value_buffer, pool_bytes, "attention value upload");
  std::vector<int32_t> table(static_cast<size_t>(table_elements));
  for (uint64_t row = 0; row < rows; ++row)
    for (uint64_t block = 0; block < blocks; ++block)
      table[static_cast<size_t>(row * blocks + block)] = static_cast<int32_t>(row * blocks + block);  // a row's own
  std::vector<int32_t> lengths(static_cast<size_t>(rows), static_cast<int32_t>(sequence_length));
  run.upload(table_buffer, table.data(), table_bytes, "attention block table upload");
  run.upload(lens_buffer, lengths.data(), lens_bytes, "attention sequence length upload");
  run.sync("attention setup");

  const larch_tensor q = tensor(q_buffer, LARCH_F16, 3,
                                 {dimension(rows, "--rows"), dimension(heads, "--heads"), dimension(head_dim, "--head-dim")},
                                 {dimension(heads * head_dim, "--heads"), dimension(head_dim, "--head-dim"), 1});
  const larch_tensor out = tensor(out_buffer, LARCH_F16, 3,
                                   {dimension(rows, "--rows"), dimension(heads, "--heads"), dimension(head_dim, "--head-dim")},
                                   {dimension(heads * head_dim, "--heads"), dimension(head_dim, "--head-dim"), 1});
  const larch_tensor block_table = tensor(table_buffer, LARCH_I32, 2,
                                            {dimension(rows, "--rows"), dimension(blocks, "attention blocks")},
                                            {dimension(blocks, "attention blocks"), 1});
  const larch_tensor seq_lens = tensor(lens_buffer, LARCH_I32, 1, {dimension(rows, "--rows")}, {1});
  const larch_kv_pool pool = {key_buffer, value_buffer, static_cast<uint32_t>(rows * blocks), static_cast<uint32_t>(block_tokens),
                               1, static_cast<uint32_t>(kv_heads), static_cast<uint32_t>(head_dim), kv, 0};
  constexpr int64_t n_rel = 32, extent = 1024;
  const int64_t r = dimension(rows, "--rows"), h = dimension(heads, "--heads");
  const uint64_t rel_bytes = uint64_t(r * h * n_rel * 2 + extent * n_rel * 4 + r * h * 4);
  larch_buffer* rel_buffer = run.allocate(rel_bytes, "attn_rel extras");
  run.zero(rel_buffer, rel_bytes, "attn_rel extras upload");
  const larch_tensor rel_q = tensor(rel_buffer, LARCH_F16, 3, {r, h, n_rel}, {h * n_rel, n_rel, 1});
  larch_tensor rel_w = tensor(rel_buffer, LARCH_F32, 2, {extent, n_rel}, {n_rel, 1}),
               sink = tensor(rel_buffer, LARCH_F32, 2, {r, h}, {h, 1});
  rel_w.offset = uint64_t(r * h * n_rel * 2);
  sink.offset = rel_w.offset + uint64_t(extent * n_rel * 4);
  const auto call = [&] {
    return rel ? larch_attn_rel(run.stream, &q, &pool, &block_table, &seq_lens, nullptr, nullptr, &rel_q, &rel_w, &sink,
                                static_cast<uint32_t>(window), static_cast<uint32_t>(splits), scale, &out)
               : larch_attn_decode(run.stream, &q, &pool, &block_table, &seq_lens, static_cast<uint32_t>(splits), scale,
                                   &out);
  };
  check(call(), run.device, "attention warmup");
  run.sync("attention warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) check(call(), run.device, "attention");
  });
  const uint64_t kv_bytes_per_iteration =
      product(product(product(product(rows, heads, "attention rows and heads"), sequence_length, "attention positions"), head_dim,
                      "attention dimensions"),
              4, "attention key/value bytes");
  const uint64_t logical_kv_bytes = product(kv_bytes_per_iteration, iterations, "attention logical key/value bytes");
  const uint64_t decoded_rows = product(rows, iterations, "attention decoded rows");
  const double rows_per_second = static_cast<double>(decoded_rows) * 1e9 / static_cast<double>(elapsed_ns);
  std::printf("mode=%s kv=%s device=%llu rows=%llu seq_len=%llu heads=%llu kv_heads=%llu head_dim=%llu splits=%llu "
              "iterations=%llu gpu_ns=%llu logical_kv_gbps=%.6f decoded_rows_per_s=%.6f\n",
              rel ? "attn-rel-decode" : "attn-decode", kv == LARCH_Q8_0 ? "q8_0" : "f16",
              static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(sequence_length), static_cast<unsigned long long>(heads),
              static_cast<unsigned long long>(kv_heads), static_cast<unsigned long long>(head_dim),
              static_cast<unsigned long long>(splits), static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(elapsed_ns), bytes_per_ns(logical_kv_bytes, elapsed_ns), rows_per_second);
}

// One prefill chunk of --rows tokens, the last of a --seq-len sequence (causal: row j sees positions up to
// seq_len - rows + j), the shape a chunked prompt's attention has.
void run_attention_prefill(const arguments& parsed) {
  require_only(parsed, {"--device", "--rows", "--seq-len", "--heads", "--kv-heads", "--head-dim", "--scale",
                        "--iterations", "--kv"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t sequence_length = bounded(parsed, "--seq-len", 1, 131072);
  const uint64_t rows = bounded(parsed, "--rows", 1, sequence_length);
  const uint64_t heads = bounded(parsed, "--heads", 1, 128);
  const uint64_t kv_heads = bounded(parsed, "--kv-heads", 1, heads);
  const uint64_t head_dim = bounded(parsed, "--head-dim", 1, 256);
  const float scale = parse_scale(parsed);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  if (heads % kv_heads) fail("--heads must be divisible by --kv-heads");
  const larch_dtype kv = parse_kv(parsed, head_dim);
  constexpr uint64_t block_tokens = 16;
  const uint64_t blocks = (sequence_length + block_tokens - 1) / block_tokens;
  const uint64_t q_bytes = rows * heads * head_dim * 2, pool_bytes = kv_bytes(kv, blocks * block_tokens * kv_heads * head_dim);
  session run(ordinal);
  larch_buffer* q_buffer = run.allocate(q_bytes, "prefill q");
  larch_buffer* out_buffer = run.allocate(q_bytes, "prefill output");
  larch_buffer* key_buffer = run.allocate(pool_bytes, "prefill key pool");
  larch_buffer* value_buffer = run.allocate(pool_bytes, "prefill value pool");
  larch_buffer* table_buffer = run.allocate(blocks * sizeof(int32_t), "prefill block table");
  larch_buffer* meta_buffer = run.allocate(2 * sizeof(int32_t), "prefill start and length");
  run.zero(q_buffer, q_bytes, "prefill q upload");
  run.zero(key_buffer, pool_bytes, "prefill key upload");
  run.zero(value_buffer, pool_bytes, "prefill value upload");
  std::vector<int32_t> table(static_cast<size_t>(blocks));
  for (uint64_t block = 0; block < blocks; ++block) table[static_cast<size_t>(block)] = static_cast<int32_t>(block);
  const int32_t meta[2] = {static_cast<int32_t>(sequence_length - rows), static_cast<int32_t>(rows)};
  run.upload(table_buffer, table.data(), blocks * sizeof(int32_t), "prefill block table upload");
  run.upload(meta_buffer, meta, sizeof meta, "prefill start and length upload");
  run.sync("prefill setup");
  const int64_t r = dimension(rows, "--rows"), h = dimension(heads, "--heads"), d = dimension(head_dim, "--head-dim");
  const larch_tensor q = tensor(q_buffer, LARCH_F16, 3, {r, h, d}, {h * d, d, 1});
  const larch_tensor out = tensor(out_buffer, LARCH_F16, 3, {r, h, d}, {h * d, d, 1});
  const larch_tensor block_table = tensor(table_buffer, LARCH_I32, 2, {1, dimension(blocks, "blocks")},
                                           {dimension(blocks, "blocks"), 1});
  larch_tensor start = tensor(meta_buffer, LARCH_I32, 1, {1}, {1}), lengths = start;
  lengths.offset = sizeof(int32_t);
  const larch_kv_pool pool = {key_buffer, value_buffer, static_cast<uint32_t>(blocks), static_cast<uint32_t>(block_tokens),
                               1, static_cast<uint32_t>(kv_heads), static_cast<uint32_t>(head_dim), kv, 0};
  check(larch_attn_prefill(run.stream, &q, &pool, &block_table, &start, &lengths, scale, &out), run.device,
        "attn-prefill warmup");
  run.sync("attn-prefill warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration)
      check(larch_attn_prefill(run.stream, &q, &pool, &block_table, &start, &lengths, scale, &out), run.device,
            "larch_attn_prefill");
  });
  std::printf("mode=attn-prefill kv=%s device=%llu rows=%llu seq_len=%llu heads=%llu kv_heads=%llu head_dim=%llu "
              "iterations=%llu gpu_ns=%llu\n",
              kv == LARCH_Q8_0 ? "q8_0" : "f16", static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(sequence_length), static_cast<unsigned long long>(heads),
              static_cast<unsigned long long>(kv_heads), static_cast<unsigned long long>(head_dim),
              static_cast<unsigned long long>(iterations), static_cast<unsigned long long>(elapsed_ns));
}

// sample_prep of `rows` decode rows (no penalty) over random logits.
void run_sample(const arguments& parsed) {
  require_only(parsed, {"--device", "--rows", "--vocab", "--top-k", "--iterations"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const uint64_t rows = bounded(parsed, "--rows", 1, 4096);
  const uint64_t vocab = bounded(parsed, "--vocab", 1, kMaxDimension);
  const uint64_t top_k = bounded(parsed, "--top-k", 0, 64);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  const uint64_t elements = product(rows, vocab, "sample logits");
  std::vector<float> host(elements);
  std::mt19937 random(1);
  for (float& x : host) x = std::uniform_real_distribution<float>(-8, 8)(random);
  session run(ordinal);
  larch_buffer* logits = run.allocate(elements * 4, "sample logits");
  larch_buffer* out = run.allocate(rows * (64 * 8 + 4), "sample outputs");
  check(larch_upload(run.stream, logits, 0, host.data(), elements * 4), run.device, "sample logits upload");
  run.sync("sample setup");
  const int64_t r = dimension(rows, "--rows");
  const larch_tensor lg = tensor(logits, LARCH_F32, 2, {r, dimension(vocab, "--vocab")}, {dimension(vocab, "--vocab"), 1});
  larch_tensor vals = tensor(out, LARCH_F32, 2, {r, 64}, {64, 1}), ids = vals, lse = tensor(out, LARCH_F32, 1, {r}, {1});
  ids.dtype = LARCH_I32;
  ids.offset = rows * 256;
  lse.offset = rows * 512;
  const std::vector<larch_sample_params> per_row(rows, larch_sample_params{1, uint32_t(top_k), 1, 0});
  const auto once = [&] {
    check(larch_sample_prep(run.stream, &lg, per_row.data(), nullptr, &vals, &ids, &lse), run.device, "larch_sample_prep");
  };
  once();
  run.sync("sample warmup");
  const uint64_t elapsed_ns = gpu_elapsed(run, [&] {
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) once();
  });
  std::printf("mode=sample device=%llu rows=%llu vocab=%llu iterations=%llu gpu_ns=%llu\n",
              static_cast<unsigned long long>(ordinal), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(vocab), static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(elapsed_ns));
}


// ---- Splash's column tile on its weight planes (planes.metal, planes_host.h): metal_perf pl and pl-id ----

uint32_t pl_format(larch_dtype t) {
  switch (t) {
    case LARCH_Q3_K: return PL_Q3K;
    case LARCH_Q4_K: return PL_Q4K;
    case LARCH_Q5_K: return PL_Q5K;
    case LARCH_Q6_K: return PL_Q6K;
    case LARCH_Q8_0: return PL_Q80;
    default: fail("the plane layout takes q3_k, q4_k, q5_k, q6_k and q8_0");
  }
}

// Splash's ColumnLaw on Apple10 (ops/KernelSelection.cpp columnSplits, ops/KernelCalibration.hpp kColumnLaw: 72
// sixteenths of a bit a core, partitions of at least 512 inputs, 8 at most): K splits while the grid of 32-column
// threadgroups holds too few bits a core.
uint32_t pl_column_splits(uint64_t n, uint64_t k, const quant_format& q, uint32_t cores) {
  const uint64_t grid = n / PL_COLUMN_COLUMNS, bits16 = q.block_bytes * 128 / q.block_elements;
  uint32_t splits = 1;
  while (splits < 8 && grid * splits * bits16 < 72ull * cores && k / (2 * splits) >= 512 &&
         (k / 32) % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

struct pl_bind {
  id<MTLBuffer> buffer;
  NSUInteger offset;
};
void pl_encode(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pipe, std::initializer_list<pl_bind> binds,
               const void* args, NSUInteger args_bytes, MTLSize grid, NSUInteger threads) {
  [e setComputePipelineState:pipe];
  NSUInteger index = 0;
  for (const pl_bind& b : binds) [e setBuffer:b.buffer offset:b.offset atIndex:index++];
  [e setBytes:args length:args_bytes atIndex:index];
  [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}
template <class Encode>
double pl_run(id<MTLCommandQueue> queue, uint64_t times, Encode encode, const char* what) {
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];  // serial: each dispatch waits for the one before
  for (uint64_t i = 0; i < times; ++i) encode(e, i);
  [e endEncoding];
  [cb commit];
  wait_for(cb, what);
  return (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
}
id<MTLBuffer> pl_buffer(id<MTLDevice> device, const void* data, uint64_t bytes) {
  id<MTLBuffer> b = data ? [device newBufferWithBytes:data length:NSUInteger(bytes) options:MTLResourceStorageModeShared]
                         : [device newBufferWithLength:NSUInteger(bytes) options:MTLResourceStorageModeShared];
  if (!b) fail("pl: a buffer could not be allocated");
  if (!data) std::memset(b.contents, 0, NSUInteger(bytes));
  return b;
}
double pl_max_rel(const float* mine, const float* ref, uint64_t count) {
  // Equal values (an f16 inf both sides included, and nan both sides: random weights can overflow f16 activations,
  // then inf - inf) add no error; an inf or nan on one side only fails.
  double peak = 0, err = 0;
  for (uint64_t i = 0; i < count; ++i) {
    if (mine[i] == ref[i] || (std::isnan(mine[i]) && std::isnan(ref[i]))) continue;
    if (!std::isfinite(mine[i]) || !std::isfinite(ref[i])) return std::numeric_limits<double>::infinity();
    err = std::max(err, double(std::fabs(mine[i] - ref[i])));
  }
  for (uint64_t i = 0; i < count; ++i)
    if (std::isfinite(ref[i])) peak = std::max(peak, double(std::fabs(ref[i])));
  return peak > 0 ? err / peak : err;
}

// metal_perf pl: Splash's dense column tile (vv_pl_col_r<T>, T = --tile, default 2 as Splash's GGUF_COLUMN_ROWS) on
// random --format weights repacked into planes, at --rows rows (in calls of T rows), its K split by Splash's law
// unless --splits. Checks: every row within 1e-2 of the output peak of larch_mmvq of that row alone (today's
// decode; the planes round each weight to half as Splash does), and every row byte-equal to vv_pl_col_r1 on that
// row alone (so a check row gets a one-row decode's bytes on this tile). Then times, each call reading one of
// --copies weight copies (past the system cache): the tile at --rows, larch_mmvq at --rows (today's few-row route)
// and larch_mmvq at 1 row. Exits 1 when a check fails.
void run_pl(const arguments& parsed) {
  require_only(parsed, {"--device", "--format", "--rows", "--n", "--k", "--iterations", "--copies", "--tile",
                        "--splits"});
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const quant_format q = format(required(parsed, "--format"));
  const uint32_t fmt = pl_format(q.dtype);
  const uint64_t rows = bounded(parsed, "--rows", 1, 64);
  const uint64_t n = bounded(parsed, "--n", PL_TILE_ROWS, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", 256, kMaxDimension);
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  const uint64_t copies = parsed.values.count("--copies") ? bounded(parsed, "--copies", 1, 64) : 1;
  const uint64_t tile = parsed.values.count("--tile") ? bounded(parsed, "--tile", 1, 8) : 2;
  if (tile != 1 && tile != 2 && tile != 4 && tile != 8) fail("--tile must be 1, 2, 4 or 8");
  if (n % PL_TILE_ROWS) fail("--n must be a multiple of 64 (the plane tile)");
  if (k % q.block_elements || k % 64) fail("--k must be whole blocks and a multiple of 64");
  session run(ordinal);
  const uint32_t cores = run.props.compute_units;
  const uint32_t splits = parsed.values.count("--splits") ? uint32_t(bounded(parsed, "--splits", 1, 8))
                                                          : pl_column_splits(n, k, q, cores ? cores : 10);
  if ((k / 32) % splits) fail("--splits must divide k / 32");

  rng g(61);
  const bytes w = quant(q.dtype, int64_t(n), int64_t(k), g);
  const bytes x = halves(size_t(rows * k), g);
  const uint64_t row_bytes = k / q.block_elements * q.block_bytes;
  const std::vector<uint8_t> planes_bytes = planes::repack(w.data(), fmt, n, k, row_bytes);
  const pl_offsets o = pl_layout(fmt, n, k);

  // Today's decode, each row alone (f32), and today's routes timed through larch.h on native copies.
  larch_buffer* w_vv = run.allocate(w.size() * copies, "pl native weights");
  larch_buffer* x_vv = run.allocate(x.size(), "pl x");
  larch_buffer* out_vv = run.allocate(rows * n * 4, "pl reference output");
  for (uint64_t c = 0; c < copies; ++c)
    check(larch_upload(run.stream, w_vv, c * w.size(), w.data(), w.size()), run.device, "pl weight upload");
  run.upload(x_vv, x.data(), x.size(), "pl x upload");
  const int64_t nn = int64_t(n), kk = int64_t(k);
  larch_tensor weight = tensor(w_vv, q.dtype, 2, {nn, kk}, {kk / int64_t(q.block_elements), 1});
  std::vector<float> ref(size_t(rows * n));
  for (uint64_t r = 0; r < rows; ++r) {
    larch_tensor xr = tensor(x_vv, LARCH_F16, 2, {1, kk}, {kk, 1});
    xr.offset = r * k * 2;
    larch_tensor orow = tensor(out_vv, LARCH_F32, 2, {1, nn}, {nn, 1});
    orow.offset = r * n * 4;
    check(larch_mmvq(run.stream, &weight, &xr, nullptr, &orow), run.device, "pl reference mmvq");
  }
  check(larch_download(run.stream, out_vv, 0, ref.data(), rows * n * 4), run.device, "pl reference download");
  run.sync("pl reference");
  const auto larch_time = [&](uint64_t r) {
    const larch_tensor xa = tensor(x_vv, LARCH_F16, 2, {int64_t(r), kk}, {kk, 1});
    const larch_tensor oa = tensor(out_vv, LARCH_F32, 2, {int64_t(r), nn}, {nn, 1});
    check(larch_mmvq(run.stream, &weight, &xa, nullptr, &oa), run.device, "pl mmvq warmup");
    run.sync("pl mmvq warmup");
    const uint64_t ns = gpu_elapsed(run, [&] {
      for (uint64_t i = 0; i < iterations; ++i) {
        weight.offset = (i % copies) * w.size();
        check(larch_mmvq(run.stream, &weight, &xa, nullptr, &oa), run.device, "larch_mmvq");
      }
    });
    run.sync("pl mmvq timing");
    weight.offset = 0;
    return double(ns) / 1e3 / double(iterations);
  };
  const double larch_us = larch_time(rows), larch1_us = larch_time(1);

  id<MTLDevice> device = direct_device(ordinal);
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLComputePipelineState> pipe = metal_pipeline(device, "vv_pl_col_r" + std::to_string(tile));
  id<MTLComputePipelineState> one = metal_pipeline(device, "vv_pl_col_r1");
  std::vector<uint8_t> copied(size_t(o.bytes * copies));
  for (uint64_t c = 0; c < copies; ++c) std::memcpy(copied.data() + c * o.bytes, planes_bytes.data(), o.bytes);
  id<MTLBuffer> w_buf = pl_buffer(device, copied.data(), copied.size());
  id<MTLBuffer> x_buf = pl_buffer(device, x.data(), x.size());
  id<MTLBuffer> out_buf = pl_buffer(device, nullptr, rows * n * 4);
  id<MTLBuffer> alone_buf = pl_buffer(device, nullptr, rows * n * 4);
  id<MTLBuffer> parts = pl_buffer(device, nullptr, uint64_t(splits) * tile * n * 4);
  id<MTLBuffer> counters = pl_buffer(device, nullptr, n / PL_COLUMN_COLUMNS * 4);
  // Rows [r0, r0 + live) with pipeline p (live at most its tile) from weight copy c into dst.
  const auto call = [&](id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, uint64_t r0, uint64_t live,
                        uint64_t c, id<MTLBuffer> dst) {
    pl_column_args a = {};
    a.x_rs = k * 2;
    a.out_rs = n * 4;
    a.rows = uint32_t(live);
    a.k = uint32_t(k);
    a.n = uint32_t(n);
    a.fmt = fmt;
    a.splits = splits;
    a.out_f16 = 0;
    a.plane1 = o.plane1;
    a.meta = o.meta;
    pl_encode(e, p,
              {{x_buf, NSUInteger(r0 * k * 2)}, {w_buf, NSUInteger(c * o.bytes)}, {dst, NSUInteger(r0 * n * 4)},
               {parts, 0}, {counters, 0}},
              &a, sizeof a, MTLSizeMake(NSUInteger(n / PL_COLUMN_COLUMNS), splits, 1), PL_COLUMN_THREADS);
  };
  const auto all_rows = [&](id<MTLComputeCommandEncoder> e, uint64_t c, id<MTLBuffer> dst) {
    for (uint64_t r0 = 0; r0 < rows; r0 += tile) call(e, pipe, r0, std::min(tile, rows - r0), c, dst);
  };
  pl_run(queue, 1, [&](id<MTLComputeCommandEncoder> e, uint64_t) { all_rows(e, 0, out_buf); }, "pl check");
  pl_run(queue, rows, [&](id<MTLComputeCommandEncoder> e, uint64_t r) { call(e, one, r, 1, 0, alone_buf); },
         "pl rows alone");
  const auto* mine = static_cast<const float*>(out_buf.contents);
  const double rel = pl_max_rel(mine, ref.data(), rows * n);
  const bool same = std::memcmp(out_buf.contents, alone_buf.contents, size_t(rows * n * 4)) == 0;
  const double pl_ns = pl_run(queue, iterations, [&](id<MTLComputeCommandEncoder> e, uint64_t i) {
    all_rows(e, i % copies, out_buf);
  }, "pl timing");
  const bool ok = rel <= 1e-2 && same;
  std::printf("mode=pl format=%s rows=%llu n=%llu k=%llu tile=%llu splits=%u copies=%llu iterations=%llu "
              "pl_us=%.3f larch_us=%.3f larch_1row_us=%.3f pl_vs_larch=%.3f max_rel=%.3g rows_alone=%s %s\n",
              required(parsed, "--format").c_str(), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(n), static_cast<unsigned long long>(k),
              static_cast<unsigned long long>(tile), splits, static_cast<unsigned long long>(copies),
              static_cast<unsigned long long>(iterations), pl_ns / 1e3 / double(iterations), larch_us, larch1_us,
              pl_ns / 1e3 / double(iterations) / larch_us, rel, same ? "byte-equal" : "DIFFER", ok ? "pass" : "FAIL");
  if (!ok) fail("pl: a row differs from larch_mmvq by more than 1e-2 of the peak, or from the row alone");
}

// The expert tiles of routes [r0 r_slots, r1 r_slots): each expert's routes in route order, `tile_rows` a tile.
struct pl_plan {
  std::vector<pl_moe_tile> tiles;
  std::vector<uint32_t> routes;
  uint64_t experts = 0;
};
pl_plan pl_tiles(const std::vector<int32_t>& ids, uint64_t slots, uint64_t r0, uint64_t r1, uint64_t tile_rows) {
  std::vector<std::pair<int32_t, uint32_t>> by;  // (expert, route), sorted: experts ascending, routes ascending
  for (uint64_t route = r0 * slots; route < r1 * slots; ++route) by.emplace_back(ids[size_t(route)], uint32_t(route));
  std::sort(by.begin(), by.end());
  pl_plan plan;
  for (size_t i = 0; i < by.size();) {
    size_t end = i;
    while (end < by.size() && by[end].first == by[i].first) ++end;
    ++plan.experts;
    for (size_t t = i; t < end; t += tile_rows) {
      const uint32_t live = uint32_t(std::min<size_t>(tile_rows, end - t));
      plan.tiles.push_back({uint32_t(by[i].first), uint32_t(plan.routes.size()), live, 0});
      for (size_t u = t; u < t + live; ++u) plan.routes.push_back(by[u].second);
    }
    i = end;
  }
  return plan;
}

// metal_perf pl-id: an MoE layer's routed experts on Splash's column path (vv_pl_moe_gu, vv_pl_moe_down, then
// vv_moe_reduce) against today's (larch_fused_moe_gate_up, then the weighted larch_mmvq_id), on random --gate (gate
// and up) and --down weights in planes, --experts experts of --n wide gate/up over --k inputs, --rows rows of --slots
// routes (--pool as mmvq-id), each expert's routes in tiles of --tile (default 2, Splash's) routes, --partitions K
// partitions (default 1). Checks: the activation within 1e-2 of today's, the layer's output within 1e-2 of today's
// down on the same activation, and every row's activation and output byte-equal to that row alone through the same
// kernels. Then times both paths. Exits 1 when a check fails.
// --path planes (native): Splash's staged passes (planes_staged.metal) on the planes (on the GGUF rows as they are)
// instead of the column path: vv_pl_moe_group plans tiles of 8 routes on the GPU, vv_pl_moe_gather groups their x
// rows, then the staged gate/up (each route's activation at its route's row), vv_pl_moe_gather again for the
// activation rows, the staged down and vv_moe_reduce, on tiles of --tile routes (8, or 16 on the planes: the m16
// passes a check step of 9 to 16 rows takes). The plan must equal pl_tiles' (a tile column where its expert has at
// most 2 routes); the staged passes are not row-invariant, so no row-alone check (rows_alone=n/a). --in-place 1
// (planes, --rows at most --tile and 16): the gate/up pass reads x's rows in place (pl_moe_args::in_place,
// LARCH_METAL_MOE_IN_PLACE) without the first gather, its activation checked byte-equal to the gathered pass's
// (in_place=byte-equal). --exact 1 (staged): the passes' grids hold the plan's live tiles alone, pl_tiles' count
// (the GPU's plan must equal it: grouping=match), as Splash's passes launch them by an indirect dispatch of its
// grouping's count, not `pairs` tiles of which those past the last are empty (launched= says which). Prints each
// staged pass's time alone and the GB/s at which it streams its distinct experts' weights. Exits 77 (ctest's skip)
// before macOS 26.4.
void run_pl_id(const arguments& parsed) {
  require_only(parsed, {"--device", "--gate", "--down", "--experts", "--rows", "--slots", "--n", "--k", "--pool",
                        "--iterations", "--tile", "--partitions", "--path", "--in-place", "--exact"});
  const std::string path = parsed.values.count("--path") ? required(parsed, "--path") : std::string("column");
  if (path != "column" && path != "planes" && path != "native") fail("--path must be column, planes or native");
  const bool staged = path != "column", native = path == "native";
  const uint64_t ordinal = bounded(parsed, "--device", 0, std::numeric_limits<int32_t>::max());
  const quant_format gq = format(required(parsed, "--gate")), dq = format(required(parsed, "--down"));
  const uint32_t gfmt = pl_format(gq.dtype), dfmt = pl_format(dq.dtype);
  const uint64_t experts = bounded(parsed, "--experts", 1, 512);
  const uint64_t rows = bounded(parsed, "--rows", 1, 64);
  const uint64_t slots = bounded(parsed, "--slots", 1, experts);
  const uint64_t n = bounded(parsed, "--n", PL_TILE_ROWS, kMaxDimension);
  const uint64_t k = bounded(parsed, "--k", PL_TILE_ROWS, kMaxDimension);
  const uint64_t pool = parsed.values.count("--pool") ? bounded(parsed, "--pool", 0, experts) : 0;
  const uint64_t iterations = bounded(parsed, "--iterations", 1, kMaxIterations);
  const uint64_t tile = parsed.values.count("--tile") ? bounded(parsed, "--tile", 2, 16) : staged ? 8 : 2;
  const uint64_t partitions = parsed.values.count("--partitions") ? bounded(parsed, "--partitions", 1, 2) : 1;
  const bool in_place = parsed.values.count("--in-place") && bounded(parsed, "--in-place", 0, 1) == 1;
  const bool exact = parsed.values.count("--exact") && bounded(parsed, "--exact", 0, 1) == 1;
  if (partitions != 1 && path != "column") fail("the staged passes run 1 K partition (planes_staged.metal)");
  if (!staged && tile != 2 && tile != 4 && tile != 8) fail("--tile must be 2, 4 or 8");
  if (staged && tile != 8 && (tile != 16 || native)) fail("--tile must be 8 on the staged passes, or 16 on the planes");
  if (in_place && (path != "planes" || rows > tile || rows > 16))
    fail("--in-place 1 takes --path planes and --rows at most --tile and 16");
  if (exact && !staged) fail("--exact 1 takes --path planes or native");
  if (pool && pool < slots) fail("--pool must be 0 or at least --slots");
  if (n % PL_TILE_ROWS || k % PL_TILE_ROWS) fail("--n and --k must be multiples of 64");
  if (k % gq.block_elements || n % dq.block_elements) fail("--k must be whole --gate blocks and --n whole --down blocks");
  const uint64_t pairs = rows * slots;
  // vv_pl_moe_gather: 256 columns a threadgroup; vv_pl_moe_group scans past PL_GROUP_MAX_PAIRS routes in blocks, up
  // to backend.mm's LARCH_METAL_MOE_GROUP_PAIRS bound.
  if (staged && (pairs > 65536 || k % 256 || n % 256))
    fail("--path planes|native takes at most 65536 routes (--rows times --slots) and --n and --k multiples of 256");
  bool mpp = false;  // larch_mpp, the staged passes' metallib, is built for macOS 26.4
  if (@available(macOS 26.4, *)) mpp = true;
  if (staged && !mpp) {
    std::printf("mode=pl-id path=%s skipped: the staged passes need macOS 26.4\n", path.c_str());
    std::exit(77);
  }

  rng g(67);
  const bytes gw = quant(gq.dtype, int64_t(experts * n), int64_t(k), g);
  const bytes uw = quant(gq.dtype, int64_t(experts * n), int64_t(k), g);
  const bytes dw = quant(dq.dtype, int64_t(experts * k), int64_t(n), g);
  // x in [2^-6, 2^-5): random expert weights (up to ~100) would push larger activations past f16 (inf, then nan).
  const bytes x = halves(size_t(rows * k), g, -5);
  const std::vector<int32_t> ids = draw_ids(rows, slots, experts, pool);
  std::vector<float> wts(static_cast<size_t>(pairs));
  for (auto& v : wts) v = std::uniform_real_distribution<float>(0.05f, 1.0f)(g);

  // Today's path through larch.h.
  session run(ordinal);
  larch_buffer* gw_vv = run.allocate(gw.size(), "pl-id gate");
  larch_buffer* uw_vv = run.allocate(uw.size(), "pl-id up");
  larch_buffer* dw_vv = run.allocate(dw.size(), "pl-id down");
  larch_buffer* x_vv = run.allocate(x.size(), "pl-id x");
  larch_buffer* id_vv = run.allocate(pairs * 4, "pl-id ids");
  larch_buffer* wt_vv = run.allocate(pairs * 4, "pl-id weights");
  larch_buffer* act_vv = run.allocate(pairs * n * 2, "pl-id activation");
  larch_buffer* out_vv = run.allocate(rows * k * 4, "pl-id output");
  run.upload(gw_vv, gw.data(), gw.size(), "pl-id gate upload");
  run.upload(uw_vv, uw.data(), uw.size(), "pl-id up upload");
  run.upload(dw_vv, dw.data(), dw.size(), "pl-id down upload");
  run.upload(x_vv, x.data(), x.size(), "pl-id x upload");
  run.upload(id_vv, ids.data(), pairs * 4, "pl-id ids upload");
  run.upload(wt_vv, wts.data(), pairs * 4, "pl-id weights upload");
  const int64_t E = int64_t(experts), N = int64_t(n), K = int64_t(k), R = int64_t(rows), S = int64_t(slots);
  const larch_tensor gate_t = tensor(gw_vv, gq.dtype, 2, {E * N, K}, {K / int64_t(gq.block_elements), 1});
  const larch_tensor up_t = tensor(uw_vv, gq.dtype, 2, {E * N, K}, {K / int64_t(gq.block_elements), 1});
  const larch_tensor down_t = tensor(dw_vv, dq.dtype, 2, {E * K, N}, {N / int64_t(dq.block_elements), 1});
  const larch_tensor x_t = tensor(x_vv, LARCH_F16, 2, {R, K}, {K, 1});
  const larch_tensor ids_t = tensor(id_vv, LARCH_I32, 2, {R, S}, {S, 1});
  const larch_tensor wt_t = tensor(wt_vv, LARCH_F32, 2, {R, S}, {S, 1});
  const larch_tensor act_t = tensor(act_vv, LARCH_F16, 3, {R, S, N}, {S * N, N, 1});
  const larch_tensor out_t = tensor(out_vv, LARCH_F32, 2, {R, K}, {K, 1});
  check(larch_fused_moe_gate_up(run.stream, &gate_t, &up_t, &x_t, &ids_t, &act_t), run.device, "pl-id gate/up");
  std::vector<uint16_t> act_ref(size_t(pairs * n));
  check(larch_download(run.stream, act_vv, 0, act_ref.data(), pairs * n * 2), run.device, "pl-id act download");
  run.sync("pl-id reference");
  const uint64_t gu_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i)
      check(larch_fused_moe_gate_up(run.stream, &gate_t, &up_t, &x_t, &ids_t, &act_t), run.device, "gate/up");
  });
  run.sync("pl-id gate/up timing");
  const uint64_t down_ns = gpu_elapsed(run, [&] {
    for (uint64_t i = 0; i < iterations; ++i)
      check(larch_mmvq_id(run.stream, &down_t, &act_t, &ids_t, nullptr, &wt_t, &out_t), run.device, "down");
  });
  run.sync("pl-id down timing");

  // Splash's path.
  id<MTLDevice> device = direct_device(ordinal);
  id<MTLCommandQueue> queue = [device newCommandQueue];
  const int lib = staged ? 2 : 0;  // the staged passes are in larch_mpp
  const std::string prefix = native ? "vv_nat_moe_st_" : staged ? "vv_pl_moe_st_" : "vv_pl_moe_";
  const std::string suffix = (staged ? std::string(tile == 16 ? "_m16" : "") : "_r" + std::to_string(tile)) + "_k" +
                             std::to_string(partitions);
  id<MTLComputePipelineState> gu_pipe = metal_pipeline(device, prefix + "gu" + suffix, lib);
  id<MTLComputePipelineState> down_pipe = metal_pipeline(device, prefix + "down" + suffix, lib);
  id<MTLComputePipelineState> group_pipe = staged ? metal_pipeline(device, "vv_pl_moe_group", 2) : nil;
  id<MTLComputePipelineState> gather_pipe = staged ? metal_pipeline(device, "vv_pl_moe_gather", 2) : nil;
  id<MTLComputePipelineState> reduce_pipe = metal_pipeline(device, "vv_moe_reduce");
  // vv_pl_moe_group's one threadgroup: the routes rounded up to a power of two, at most 1024 threads
  NSUInteger group_threads = 32;
  while (group_threads < pairs && group_threads < 1024) group_threads *= 2;
  if (staged && group_threads > group_pipe.maxTotalThreadsPerThreadgroup)
    fail("vv_pl_moe_group cannot take a thread a route");
  const pl_offsets go = pl_layout(gfmt, experts * n, k), dof = pl_layout(dfmt, experts * k, n);
  // native binds the GGUF rows as they are, plane1 their row bytes (planes_abi.h); the other paths the planes.
  const uint64_t g_rs = k / gq.block_elements * gq.block_bytes, d_rs = n / dq.block_elements * dq.block_bytes;
  const std::vector<uint8_t> gp = native ? gw : planes::repack(gw.data(), gfmt, experts * n, k, g_rs);
  const std::vector<uint8_t> up = native ? uw : planes::repack(uw.data(), gfmt, experts * n, k, g_rs);
  const std::vector<uint8_t> dp = native ? dw : planes::repack(dw.data(), dfmt, experts * k, n, d_rs);
  const uint64_t g_plane1 = native ? g_rs : go.plane1, g_meta = native ? 0 : go.meta;
  const uint64_t d_plane1 = native ? d_rs : dof.plane1, d_meta = native ? 0 : dof.meta;
  // x's rows, then zeros to 16 rows: the in-place gate/up's matmuls read up to 8 or 16 rows of x
  id<MTLBuffer> x_buf = pl_buffer(device, nullptr, std::max<uint64_t>(rows, 16) * k * 2);
  std::memcpy(x_buf.contents, x.data(), x.size());
  id<MTLBuffer> g_buf = pl_buffer(device, gp.data(), gp.size()), u_buf = pl_buffer(device, up.data(), up.size()),
                d_buf = pl_buffer(device, dp.data(), dp.size()), wt_buf = pl_buffer(device, wts.data(), pairs * 4);
  id<MTLBuffer> act_buf = pl_buffer(device, nullptr, pairs * n * 2),
                part_buf = pl_buffer(device, nullptr, pairs * k * 4),
                out_buf = pl_buffer(device, nullptr, rows * k * 4);
  id<MTLBuffer> act_alone = pl_buffer(device, nullptr, pairs * n * 2), out_alone = pl_buffer(device, nullptr, rows * k * 4);
  // The staged passes' plan (`pairs` tiles, those past the last of 0 rows), grouped x and activation rows (a tile's
  // rows past the last for the matmul).
  id<MTLBuffer> ids_buf = nil, tiles_buf = nil, routes_buf = nil, xg_buf = nil, ag_buf = nil;
  if (staged) {
    ids_buf = pl_buffer(device, ids.data(), pairs * 4);
    tiles_buf = pl_buffer(device, nullptr, pairs * sizeof(pl_moe_tile));
    routes_buf = pl_buffer(device, nullptr, pairs * 4);
    xg_buf = pl_buffer(device, nullptr, (pairs + tile) * k * 2);
    ag_buf = pl_buffer(device, nullptr, (pairs + tile) * n * 2);
  }
  // The plan of rows [r0, r1): its tiles and routes in buffers of their own.
  struct plan_buffers {
    id<MTLBuffer> tiles, routes;
    uint32_t count;
  };
  const auto buffers_of = [&](const pl_plan& plan) {
    return plan_buffers{pl_buffer(device, plan.tiles.data(), plan.tiles.size() * sizeof(pl_moe_tile)),
                        pl_buffer(device, plan.routes.data(), plan.routes.size() * 4), uint32_t(plan.tiles.size())};
  };
  const pl_plan whole = pl_tiles(ids, slots, 0, rows, tile);
  // The staged passes launch `pairs` tiles (those past the plan's last empty), or with --exact its live tiles alone.
  const plan_buffers whole_b =
      staged ? plan_buffers{tiles_buf, routes_buf, uint32_t(exact ? whole.tiles.size() : pairs)} : buffers_of(whole);
  // The gate/up pass of a plan into act (staged: on x in place where `place`), then the layer's rest for rows
  // [r0, r1) into out.
  const auto gate_up = [&](id<MTLComputeCommandEncoder> e, const plan_buffers& b, id<MTLBuffer> act, bool place) {
    pl_moe_args a = {};
    a.x_rs = k * 2;
    a.out_rs = n * 2;
    a.n = uint32_t(n);
    a.k = uint32_t(k);
    a.fmt = gfmt;
    a.slots = uint32_t(slots);
    a.tiles = b.count;
    a.plane1 = g_plane1;
    a.meta = g_meta;
    a.up_plane1 = g_plane1;
    a.up_meta = g_meta;
    a.in_place = place ? uint32_t(rows) : 0u;
    id<MTLBuffer> xs = place ? x_buf : xg_buf;
    // The staged pass reads the grouped x rows (or x in place) and binds its kept rows after out (a.keep 0: none
    // stored).
    const MTLSize grid = MTLSizeMake(NSUInteger(n / 32), b.count, 1);
    if (staged)
      pl_encode(e, gu_pipe,
                {{xs, 0}, {g_buf, 0}, {u_buf, 0}, {b.tiles, 0}, {b.routes, 0}, {act, 0}, {act, 0}, {xs, 0},
                 {g_buf, 0}, {u_buf, 0}, {act, 0}},  // a.sh_tiles 0: no shared expert tiles, those four unread
                &a, sizeof a, grid, NSUInteger(64 * partitions));
    else
      pl_encode(e, gu_pipe, {{x_buf, 0}, {g_buf, 0}, {u_buf, 0}, {b.tiles, 0}, {b.routes, 0}, {act, 0}}, &a,
                sizeof a, grid, NSUInteger(64 * partitions));
  };
  // The staged gate/up's x rows into grouped order (vv_pl_moe_gather), the plan's tiles and routes in place.
  const auto gather_x = [&](id<MTLComputeCommandEncoder> e) {
    pl_moe_args xa = {};
    xa.x_rs = k * 2;
    xa.k = uint32_t(k);
    xa.slots = uint32_t(slots);
    xa.tiles = whole_b.count;
    pl_encode(e, gather_pipe, {{x_buf, 0}, {tiles_buf, 0}, {routes_buf, 0}, {xg_buf, 0}}, &xa, sizeof xa,
              MTLSizeMake(NSUInteger(whole_b.count), NSUInteger(k / 256), 1), 256);
  };
  // The down pass of a plan into part_buf's f32 sums: on the grouped activation rows (staged) or act.
  const auto down_pass = [&](id<MTLComputeCommandEncoder> e, const plan_buffers& b, id<MTLBuffer> act) {
    pl_moe_args d = {};
    d.x_rs = n * 2;
    d.out_rs = k * 4;
    d.n = uint32_t(k);
    d.k = uint32_t(n);
    d.fmt = dfmt;
    d.slots = uint32_t(slots);
    d.tiles = b.count;
    d.weighted = 0;  // f32 sums
    d.plane1 = d_plane1;
    d.meta = d_meta;
    if (staged)  // d.sh_tiles 0: the shared expert's two bindings unread
      pl_encode(e, down_pipe,
                {{ag_buf, 0}, {d_buf, 0}, {b.tiles, 0}, {b.routes, 0}, {part_buf, 0}, {ag_buf, 0}, {d_buf, 0}}, &d,
                sizeof d, MTLSizeMake(NSUInteger(k / 64), b.count, 1), NSUInteger(64 * partitions));
    else
      pl_encode(e, down_pipe, {{act, 0}, {d_buf, 0}, {b.tiles, 0}, {b.routes, 0}, {part_buf, 0}}, &d, sizeof d,
                MTLSizeMake(NSUInteger(k / 64), b.count, 1), NSUInteger(64 * partitions));
  };
  const auto layer = [&](id<MTLComputeCommandEncoder> e, const plan_buffers& b, uint64_t r0, uint64_t r1,
                         id<MTLBuffer> act, id<MTLBuffer> out) {
    if (staged) {  // the plan, then the tiles' x rows grouped (none in place)
      // As backend.mm's pl_grouping: no grids (zeroed), so the field list may grow.
      pl_group_args ga = {};
      ga.pairs = uint32_t(pairs), ga.experts = uint32_t(experts), ga.tile_rows = uint32_t(tile), ga.column_rows = 2;
      pl_encode(e, group_pipe, {{ids_buf, 0}, {tiles_buf, 0}, {routes_buf, 0}, {ids_buf, 0}}, &ga, sizeof ga,
                MTLSizeMake(1, 1, 1),
                group_threads);
    }
    if (staged && !in_place) gather_x(e);
    gate_up(e, b, act, in_place);
    if (staged) {  // the activation rows grouped as x's: route p's row is act row p
      pl_moe_args aa = {};
      aa.x_rs = n * 2;
      aa.k = uint32_t(n);
      aa.slots = 1;
      aa.tiles = b.count;
      pl_encode(e, gather_pipe, {{act, 0}, {tiles_buf, 0}, {routes_buf, 0}, {ag_buf, 0}}, &aa, sizeof aa,
                MTLSizeMake(NSUInteger(b.count), NSUInteger(n / 256), 1), 256);
    }
    down_pass(e, b, act);
    id_args r = {};
    r.wt_rs = slots * 4;
    r.out_rs = k * 4;
    r.n = uint32_t(k);
    r.slots = uint32_t(slots);
    r.out_f32 = 1;
    [e setComputePipelineState:reduce_pipe];
    [e setBuffer:part_buf offset:NSUInteger(r0 * slots * k * 4) atIndex:0];
    [e setBuffer:wt_buf offset:NSUInteger(r0 * slots * 4) atIndex:1];
    [e setBuffer:out offset:NSUInteger(r0 * k * 4) atIndex:2];
    [e setBytes:&r length:sizeof r atIndex:3];
    [e dispatchThreads:MTLSizeMake(NSUInteger(k), NSUInteger(r1 - r0), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  };
  pl_run(queue, 1, [&](id<MTLComputeCommandEncoder> e, uint64_t) { layer(e, whole_b, 0, rows, act_buf, out_buf); },
         "pl-id check");
  bool same = true, grouped = true;  // the column path's rows alone; the staged plan against pl_tiles'
  if (!staged) {
    std::vector<plan_buffers> alone;
    for (uint64_t r = 0; r < rows; ++r) alone.push_back(buffers_of(pl_tiles(ids, slots, r, r + 1, tile)));
    pl_run(queue, rows,
           [&](id<MTLComputeCommandEncoder> e, uint64_t r) { layer(e, alone[r], r, r + 1, act_alone, out_alone); },
           "pl-id rows alone");
    same = std::memcmp(act_buf.contents, act_alone.contents, size_t(pairs * n * 2)) == 0 &&
           std::memcmp(out_buf.contents, out_alone.contents, size_t(rows * k * 4)) == 0;
  } else {
    const auto* t = static_cast<const pl_moe_tile*>(tiles_buf.contents);
    grouped = std::memcmp(routes_buf.contents, whole.routes.data(), size_t(pairs * 4)) == 0;
    for (size_t i = 0; i < size_t(pairs); ++i) {
      if (i >= whole.tiles.size()) {
        grouped = grouped && t[i].rows == 0;
        continue;
      }
      const pl_moe_tile& w = whole.tiles[i];
      const uint32_t column = std::count(ids.begin(), ids.end(), int32_t(w.expert)) <= 2 ? 1 : 0;
      grouped = grouped && t[i].expert == w.expert && t[i].first == w.first && t[i].rows == w.rows &&
                t[i].column == column;
    }
  }
  // In place: the gathered rows' gate/up (on the plan the check left) must give the in-place activation's bytes.
  bool place_same = true;
  if (in_place) {
    pl_run(queue, 1, [&](id<MTLComputeCommandEncoder> e, uint64_t) {
      gather_x(e);
      gate_up(e, whole_b, act_alone, false);
    }, "pl-id gathered gate/up");
    place_same = std::memcmp(act_buf.contents, act_alone.contents, size_t(pairs * n * 2)) == 0;
  }
  // The activation (in route order) against today's; today's down on it against Splash's down.
  const auto* act_routed = static_cast<const uint16_t*>(act_buf.contents);
  std::vector<float> act_mine(static_cast<size_t>(pairs * n)), act_today(static_cast<size_t>(pairs * n));
  for (uint64_t i = 0; i < pairs * n; ++i) {
    act_mine[size_t(i)] = planes::half_bits_to_float(act_routed[size_t(i)]);
    act_today[size_t(i)] = planes::half_bits_to_float(act_ref[size_t(i)]);
  }
  const double act_rel = pl_max_rel(act_mine.data(), act_today.data(), pairs * n);
  run.upload(act_vv, act_routed, pairs * n * 2, "pl-id activation upload");
  check(larch_mmvq_id(run.stream, &down_t, &act_t, &ids_t, nullptr, &wt_t, &out_t), run.device, "pl-id down ref");
  std::vector<float> out_ref(size_t(rows * k));
  check(larch_download(run.stream, out_vv, 0, out_ref.data(), rows * k * 4), run.device, "pl-id out download");
  run.sync("pl-id down reference");
  const double out_rel = pl_max_rel(static_cast<const float*>(out_buf.contents), out_ref.data(), rows * k);
  const double pl_ns = pl_run(queue, iterations, [&](id<MTLComputeCommandEncoder> e, uint64_t) {
    layer(e, whole_b, 0, rows, act_buf, out_buf);
  }, "pl-id timing");
  const double pl_gu_ns = pl_run(queue, iterations, [&](id<MTLComputeCommandEncoder> e, uint64_t) {
    gate_up(e, whole_b, act_buf, in_place);
  }, "pl-id gate/up timing");
  const double pl_down_ns = pl_run(queue, iterations, [&](id<MTLComputeCommandEncoder> e, uint64_t) {
    down_pass(e, whole_b, act_buf);
  }, "pl-id down timing");
  const double it = double(iterations);
  // The distinct experts' weights each pass streams, over its time alone (bytes per ns = GB/s).
  const double gu_bytes = double(whole.experts) * 2.0 * double(n) * double(k / gq.block_elements * gq.block_bytes),
               down_bytes = double(whole.experts) * double(k) * double(n / dq.block_elements * dq.block_bytes);
  const bool ok = act_rel <= 1e-2 && out_rel <= 1e-2 && same && grouped && place_same;
  std::printf("mode=pl-id path=%s gate=%s down=%s experts=%llu rows=%llu slots=%llu n=%llu k=%llu pool=%llu "
              "distinct=%llu tiles=%u launched=%u tile=%llu partitions=%llu in_place=%s iterations=%llu pl_us=%.3f "
              "pl_gu_us=%.3f pl_down_us=%.3f gu_gbs=%.1f down_gbs=%.1f larch_us=%.3f larch_gu_us=%.3f "
              "larch_down_us=%.3f pl_vs_larch=%.3f act_rel=%.3g out_rel=%.3g rows_alone=%s grouping=%s %s\n",
              path.c_str(), required(parsed, "--gate").c_str(), required(parsed, "--down").c_str(),
              static_cast<unsigned long long>(experts), static_cast<unsigned long long>(rows),
              static_cast<unsigned long long>(slots), static_cast<unsigned long long>(n),
              static_cast<unsigned long long>(k), static_cast<unsigned long long>(pool),
              static_cast<unsigned long long>(whole.experts), uint32_t(whole.tiles.size()), whole_b.count,
              static_cast<unsigned long long>(tile), static_cast<unsigned long long>(partitions),
              !in_place ? "0" : place_same ? "byte-equal" : "DIFFER", static_cast<unsigned long long>(iterations),
              pl_ns / 1e3 / it, pl_gu_ns / 1e3 / it, pl_down_ns / 1e3 / it, gu_bytes * it / pl_gu_ns,
              down_bytes * it / pl_down_ns, double(gu_ns + down_ns) / 1e3 / it, double(gu_ns) / 1e3 / it,
              double(down_ns) / 1e3 / it, pl_ns / double(gu_ns + down_ns), act_rel, out_rel,
              staged ? "n/a" : same ? "byte-equal" : "DIFFER", !staged ? "n/a" : grouped ? "match" : "DIFFER",
              ok ? "pass" : "FAIL");
  if (!ok)
    fail("pl-id: an output differs from today's by more than 1e-2 of the peak, or from the row alone, or the staged "
         "plan from pl_tiles', or the in-place gate/up from the gathered one");
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      for (int index = 1; index < argc; ++index) {
        if (std::string_view(argv[index]) == "--help") {
          usage();
          return 0;
        }
      }
      const arguments parsed = parse_arguments(argc, argv);
      if (parsed.mode == "copy") run_copy(parsed);
      else if (parsed.mode == "mmvq") run_mmvq(parsed);
      else if (parsed.mode == "st") run_st(parsed);
      else if (parsed.mode == "mmvq-id") run_mmvq_id(parsed);
      else if (parsed.mode == "repack-id") run_repack_id(parsed);
      else if (parsed.mode == "pl") run_pl(parsed);
      else if (parsed.mode == "pl-id") run_pl_id(parsed);
      else if (parsed.mode == "affine-q3") run_affine_q3(parsed);
      else if (parsed.mode == "add") run_add(parsed);
      else if (parsed.mode == "dequant") run_dequant(parsed);
      else if (parsed.mode == "attn-prefill") run_attention_prefill(parsed);
      else if (parsed.mode == "gemm") run_gemm(parsed, false);
      else if (parsed.mode == "gemm-f32") run_gemm(parsed, true);
      else if (parsed.mode == "linear") run_linear(parsed);
      else if (parsed.mode == "sample") run_sample(parsed);
      else if (parsed.mode == "depth-mix") run_depth_mix(parsed);
      else if (parsed.mode == "short-conv") run_short_conv(parsed);
      else if (parsed.mode == "elementwise") run_elementwise(parsed);
      else run_attention(parsed, parsed.mode == "attn-rel-decode");
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "metal_perf: %s\n", error.what());
      return 1;
    }
  }
}
