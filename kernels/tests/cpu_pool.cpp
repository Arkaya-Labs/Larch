// The fast CPU backend's thread pool (cpu::fast_pool_run, which mmvq_id runs on) at its two edges: a helper thread
// that cannot start, and a process that exits while a job runs. It ends in exit() with the job still running, so a
// pool that waits for its threads there hangs, which ctest's TIMEOUT fails.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#if defined(__linux__)
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#endif

namespace cpu {
void fast_pool_run(int64_t n, int64_t grain, uint32_t threads, const std::function<void(int64_t, int64_t)>& f);
}  // namespace cpu

#if defined(__linux__)
// Threads this process may still start; past them pthread_create answers EAGAIN, as at a container's process limit.
static std::atomic<int> allowed{1 << 20};
extern "C" int pthread_create(pthread_t* t, const pthread_attr_t* a, void* (*f)(void*), void* arg) {
  static const auto real = reinterpret_cast<decltype(&pthread_create)>(dlsym(RTLD_NEXT, "pthread_create"));
  return allowed.fetch_sub(1) > 0 ? real(t, a, f, arg) : EAGAIN;
}

// A job for 4 threads where only `may_start` of its helpers can start: every chunk still runs once.
static bool runs_with(int may_start) {
  allowed = may_start;
  std::atomic<int> ran[8] = {};
  try {
    cpu::fast_pool_run(8, 1, 4, [&](int64_t at, int64_t end) {
      for (; at < end; ++at) ++ran[at];
    });
  } catch (const std::exception& e) {
    std::printf("cpu_pool: %d of 3 helpers may start: the job failed: %s\n", may_start, e.what());
    return false;
  }
  for (const auto& r : ran)
    if (r != 1) return std::printf("cpu_pool: %d of 3 helpers may start: a chunk ran %d times\n", may_start, int(r)), false;
  return true;
}
#endif

int main() {
#if defined(__linux__)
  // No helper, then one, then all: a pool short of threads grows again once it can.
  for (const int n : {0, 1, 1 << 20})
    if (!runs_with(n)) return 1;
#endif
  static std::atomic<int> inside{0};
  std::thread([] {
    cpu::fast_pool_run(4, 1, 4, [](int64_t, int64_t) {
      for (++inside;;) std::this_thread::sleep_for(std::chrono::hours(1));
    });
  }).detach();
  while (inside < 4) std::this_thread::yield();
  std::printf("cpu_pool: exit with a job running\n");
  std::exit(0);
}
