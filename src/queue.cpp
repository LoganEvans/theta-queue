// FILENAME: src/queue.cpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <theta/arch.hpp>
#include <theta/queue/detail/common.hpp>
#include <theta/queue/detail/ring_common.hpp>

#if THETA_OS_LINUX
#include <linux/futex.h>
#include <linux/membarrier.h>
#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#ifndef MEMBARRIER_CMD_FLAG_CPU
#define MEMBARRIER_CMD_FLAG_CPU (1 << 0)
#endif
#endif

#if THETA_ARCH_X86_64
#include <cpuid.h>
#endif

namespace theta::queue::detail {

#if THETA_OS_LINUX && (THETA_ARCH_X86_64 || THETA_ARCH_AARCH64) && \
    !THETA_QUEUE_SANITIZED
[[gnu::visibility("hidden")]] __thread std::uint8_t g_rseq_slot_m1[2]
    __attribute__((tls_model("initial-exec"))) = {0U, 0U};
#endif

#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED
[[gnu::visibility("hidden")]] constinit std::atomic<std::uint8_t>
    g_x86_has_waitpkg{0U};
#endif

namespace {

[[gnu::tls_model(
    "initial-exec")]] constinit thread_local std::uint32_t g_steal_cursor = 0;

#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
constinit std::atomic<std::uint8_t> g_membarrier_exp_state{0};
constinit ColdSpinLock g_membarrier_reg_lock{};
#endif

#if THETA_OS_LINUX && THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
constinit std::atomic<std::uint8_t> g_membarrier_rseq_state{0};
#endif

#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
// Eagerly registers `PRIVATE_EXPEDITED` (and `PRIVATE_EXPEDITED_RSEQ`) while
// `mm->mm_users == 1 && get_nr_threads(p) == 1` (`~12 us`, avoiding Linux
// `membarrier_register_private_expedited`'s `~5.9 ms` `synchronize_rcu()` stall
// once worker threads exist) both at `.init_array.00101` startup and in the
// child immediately after `fork()` (`copy_mm` clears `mm->membarrier_state`).
[[gnu::noinline, gnu::aligned(64)]] void
register_queue_membarrier_current_mm() noexcept {
  const bool exp_ok =
      ::syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0,
                0) == 0;
  g_membarrier_exp_state.store(exp_ok ? 1U : 2U, std::memory_order_release);
#if THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
  const bool rseq_ok =
      ::syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_RSEQ,
                0, 0) == 0;
  g_membarrier_rseq_state.store(rseq_ok ? 1U : 2U, std::memory_order_release);
#endif
}

[[gnu::constructor(101), gnu::used, gnu::aligned(64)]] void
eager_register_queue_membarrier() noexcept {
  register_queue_membarrier_current_mm();
  (void)::pthread_atfork(nullptr, nullptr,
                         &register_queue_membarrier_current_mm);
#if THETA_ARCH_X86_64
  unsigned int max_leaf = __get_cpuid_max(0U, nullptr);
  if (max_leaf >= 7U) {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    __cpuid_count(7U, 0U, eax, ebx, ecx, edx);
    if ((ecx & (1U << 5U)) != 0U) {
      int tsc_mode = PR_TSC_ENABLE;
      if (::prctl(PR_GET_TSC, &tsc_mode, 0, 0, 0) == 0 &&
          tsc_mode == PR_TSC_ENABLE) {
        g_x86_has_waitpkg.store(1U, std::memory_order_release);
      }
    }
  }
  if (g_x86_has_waitpkg.load(std::memory_order_relaxed) == 0U) {
    const unsigned int max_ext = __get_cpuid_max(0x80000000U, nullptr);
    if (max_ext >= 0x80000001U) {
      unsigned int eax = 0;
      unsigned int ebx = 0;
      unsigned int ecx = 0;
      unsigned int edx = 0;
      __cpuid(0x80000001U, eax, ebx, ecx, edx);
      if ((ecx & (1U << 29U)) != 0U) {
        g_x86_has_waitpkg.store(2U, std::memory_order_release);
      }
    }
  }
#endif
}
#endif

THETA_FORCE_INLINE void futex_wake_one_u32(
    std::atomic<std::uint32_t>* addr) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                  FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#else
  addr->notify_one();
#endif
}

THETA_FORCE_INLINE void futex_wake_n_u32(std::atomic<std::uint32_t>* addr,
                                         std::size_t count) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  const int n = count >= static_cast<std::size_t>(INT_MAX)
                    ? INT_MAX
                    : static_cast<int>(count);
  (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                  FUTEX_WAKE_PRIVATE, n, nullptr, nullptr, 0);
#else
  if (count <= 1U) {
    addr->notify_one();
  } else {
    addr->notify_all();
  }
#endif
}

THETA_FORCE_INLINE void futex_wake_all_u32(
    std::atomic<std::uint32_t>* addr) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                  FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
#else
  addr->notify_all();
#endif
}

#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
[[nodiscard]] THETA_FORCE_INLINE std::uint64_t mono_now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
#endif

THETA_FORCE_INLINE void futex_park_u32(std::atomic<std::uint32_t>* addr,
                                       std::uint32_t expected,
                                       std::uint8_t mode) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  static constexpr struct timespec kBriefParkTimeout{
      .tv_sec = 0,
      .tv_nsec = 100'000L,
  };
  if (mode == 2U) [[likely]] {
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                    FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
  } else {
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                    FUTEX_WAIT_PRIVATE, expected, &kBriefParkTimeout, nullptr,
                    0);
  }
#else
  (void)addr;
  (void)expected;
  (void)mode;
  ::theta::arch::cpu_relax();
#endif
}

THETA_FORCE_INLINE void futex_park_adaptive_u32(
    std::atomic<std::uint32_t>* addr, std::uint32_t expected, std::uint8_t mode,
    std::atomic<std::uint32_t>& spin_shift) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  static constexpr struct timespec kBriefParkTimeout{
      .tv_sec = 0,
      .tv_nsec = 100'000L,
  };
  const std::uint32_t cur_sh = spin_shift.load(std::memory_order_relaxed);
  const std::uint64_t t0 = mono_now_ns();
  if (mode == 2U) [[likely]] {
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                    FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
  } else {
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                    FUTEX_WAIT_PRIVATE, expected, &kBriefParkTimeout, nullptr,
                    0);
  }
  const std::uint64_t slept_ns = mono_now_ns() - t0;
  const std::uint64_t est_spin_ns =
      750ULL << (cur_sh <= kMaxParkSpinShift ? cur_sh : kMaxParkSpinShift);
  // Promote to max user-space spin iff `est_spin_ns + slept_ns < 11 us`
  // (strictly inside `kMaxParkSpinShift`'s ~12-13 us window); otherwise decay
  // step-by-step down to `~0.8 us` so slower or idle queues never waste CPU.
  if (est_spin_ns + slept_ns < 11'000ULL) {
    if (cur_sh != kMaxParkSpinShift) {
      spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
    }
  } else if (cur_sh > 0U) {
    spin_shift.store(cur_sh - 1U, std::memory_order_relaxed);
  }
#else
  (void)addr;
  (void)expected;
  (void)mode;
  (void)spin_shift;
  ::theta::arch::cpu_relax();
#endif
}

}  // namespace

#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED
[[gnu::noinline, gnu::aligned(64)]] bool spin_turn_waitpkg(
    const std::atomic<std::uint64_t>& turn, std::uint64_t expected) noexcept {
  const auto* addr = static_cast<const void*>(&turn);
  const std::uint8_t kind = g_x86_has_waitpkg.load(std::memory_order_relaxed);
  if (kind == 2U) {
    THETA_DISABLE_UNROLL
    for (int round = 0; round < 6; ++round) {
      // WHY ASM: (b) Missing baseline ISA construct — AMD `monitorx` (`0f 01
      // fa`) + `mwaitx` (`0f 01 fb`, `ecx = 2` timer-enable, `ebx = 2048` TSC
      // cycles) user-mode CPL=3 coherence monitor sleep on `&turn`.
      asm volatile("monitorx" : : "a"(addr), "c"(0U), "d"(0U) : "memory");
      if (turn.load(std::memory_order_acquire) == expected) {
        return true;
      }
      asm volatile("mwaitx" : : "a"(0U), "c"(2U), "b"(2048U) : "memory");
      if (turn.load(std::memory_order_acquire) == expected) {
        return true;
      }
    }
    return false;
  }
  THETA_DISABLE_UNROLL
  for (int round = 0; round < 6; ++round) {
    // WHY ASM: (b) Missing baseline ISA construct — `umonitor %rax` (`f3 0f ae
    // f0`) arms the hardware coherence monitor on `&turn`; the subsequent
    // acquire load closes any pre-monitor store race, and `umwait %ecx` (`f2 0f
    // ae f1`, `ecx = 1` -> C0.1 lightweight fast-wakeup state) sleeps until the
    // producer writes `turn` or the ~2048-cycle TSC slice expires.
    asm volatile(".byte 0xf3, 0x0f, 0xae, 0xf0" : : "a"(addr) : "memory");
    if (turn.load(std::memory_order_acquire) == expected) {
      return true;
    }
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    asm volatile("rdtsc" : "=a"(lo), "=d"(hi));
    const std::uint64_t deadline =
        ((static_cast<std::uint64_t>(hi) << 32U) | lo) + 2048ULL;
    const auto d_lo = static_cast<std::uint32_t>(deadline);
    const auto d_hi = static_cast<std::uint32_t>(deadline >> 32U);
    const std::uint32_t ctrl = 1U;  // C0.1 fast-wakeup state
    asm volatile(".byte 0xf2, 0x0f, 0xae, 0xf1"
                 :
                 : "c"(ctrl), "a"(d_lo), "d"(d_hi)
                 : "memory", "cc");
    if (turn.load(std::memory_order_acquire) == expected) {
      return true;
    }
  }
  return false;
}
#endif

[[gnu::noinline, gnu::aligned(64)]] std::int32_t
current_cpu_os_fallback() noexcept {
#if THETA_OS_LINUX
  const std::int32_t cpu = ::sched_getcpu();
  return cpu >= 0 ? cpu : 0;
#else
  return 0;
#endif
}

[[gnu::noinline, gnu::aligned(64)]] bool
asymmetric_membarrier_expedited() noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  std::uint8_t st = g_membarrier_exp_state.load(std::memory_order_acquire);
  if (st == 1U) [[likely]] {
    if (::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0) == 0)
        [[likely]] {
      return true;
    }
    if (errno != EPERM) {
      return false;
    }
    st = 0U;
  }
  if (st == 0U) [[unlikely]] {
    const ColdSpinGuard guard(g_membarrier_reg_lock);
    const bool ok =
        ::syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0,
                  0) == 0;
    st = ok ? 1U : 2U;
    g_membarrier_exp_state.store(st, std::memory_order_release);
    if (ok) {
      return ::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0,
                       0) == 0;
    }
  }
#endif
  return false;
}

[[gnu::noinline, gnu::aligned(64)]] bool
asymmetric_membarrier_rseq_expedited() noexcept {
#if THETA_OS_LINUX && THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
  std::uint8_t st = g_membarrier_rseq_state.load(std::memory_order_acquire);
  if (st == 1U) [[likely]] {
    if (::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED_RSEQ, 0,
                  0) == 0) [[likely]] {
      return true;
    }
    if (errno != EPERM) {
      return false;
    }
    st = 0U;
  }
  if (st == 0U) [[unlikely]] {
    const ColdSpinGuard guard(g_membarrier_reg_lock);
    const bool ok =
        ::syscall(SYS_membarrier,
                  MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_RSEQ, 0, 0) == 0;
    st = ok ? 1U : 2U;
    g_membarrier_rseq_state.store(st, std::memory_order_release);
    if (ok) {
      return ::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED_RSEQ, 0,
                       0) == 0;
    }
  }
#endif
  return false;
}

[[gnu::noinline, gnu::aligned(64)]] bool asymmetric_membarrier_rseq_cpu(
    std::int32_t target_cpu) noexcept {
#if THETA_OS_LINUX && THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
  if (target_cpu < 0) [[unlikely]] {
    return asymmetric_membarrier_rseq_expedited();
  }
  if (ArchBackend::current_cpu() == target_cpu) {
    return true;
  }
  const std::uint8_t st =
      g_membarrier_rseq_state.load(std::memory_order_acquire);
  if (st == 1U) [[likely]] {
    if (::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED_RSEQ,
                  MEMBARRIER_CMD_FLAG_CPU, target_cpu) == 0) [[likely]] {
      return true;
    }
  }
  return asymmetric_membarrier_rseq_expedited();
#else
  (void)target_cpu;
  return false;
#endif
}

[[gnu::noinline, gnu::aligned(64)]] void AsymmetricParkLot::wake_active_slow(
    AsymmetricParkState* s) noexcept {
  if (s->needs_wake.exchange(0U, std::memory_order_acq_rel) != 0U) {
    s->epoch.fetch_add(1U, std::memory_order_acq_rel);
    futex_wake_all_u32(&s->epoch);
  }
}

[[gnu::noinline, gnu::aligned(64)]] AsymmetricParkState*
AsymmetricParkLot::get_or_activate_state_slow(
    std::atomic<AsymmetricParkState*>& slot) noexcept {
  AsymmetricParkState* s = slot.load(std::memory_order_acquire);
  if (s == nullptr) {
    auto* fresh = aligned_alloc_uninit<AsymmetricParkState>(1U);
    std::construct_at(fresh);
    if (slot.compare_exchange_strong(s, fresh, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
      s = fresh;
    } else {
      std::destroy_at(fresh);
      aligned_free_uninit(fresh);
    }
  }
  std::uint32_t m = s->mode.load(std::memory_order_acquire);
  if (m < 2U) {
    const ColdSpinGuard guard(s->activate_lock);
    m = s->mode.load(std::memory_order_relaxed);
    if (m < 2U) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      const bool ok = asymmetric_membarrier_expedited();
      m = ok ? 2U : 3U;
      s->mode.store(m, std::memory_order_release);
    }
  }
  return s;
}

[[gnu::noinline, gnu::aligned(64)]] std::uint8_t
AsymmetricParkLot::arm_fence_slow(AsymmetricParkState* s) noexcept {
  const ColdSpinGuard guard(s->activate_lock);
  std::uint32_t m = s->mode.load(std::memory_order_relaxed);
  if ((s->sleep_state.load(std::memory_order_relaxed) & kParkFenceReadyBit) ==
      0U) {
    s->sleep_state.fetch_or(kParkFenceArmedBit, std::memory_order_seq_cst);
    const bool ok = asymmetric_membarrier_expedited();
    if (!ok) [[unlikely]] {
      m = 3U;
      s->mode.store(3U, std::memory_order_release);
    }
    s->sleep_state.fetch_or(kParkFenceReadyBit, std::memory_order_release);
  }
  return static_cast<std::uint8_t>(m);
}

[[gnu::noinline, gnu::aligned(64)]] void AsymmetricParkLot::park_epoch(
    AsymmetricParkState* s, std::uint32_t ep, std::uint8_t mode) noexcept {
  futex_park_adaptive_u32(&s->epoch, ep, mode, s->spin_shift);
}

[[gnu::noinline, gnu::aligned(64)]] void AsymmetricParkLot::destroy_state_slow(
    AsymmetricParkState* s) noexcept {
  std::destroy_at(s);
  aligned_free_uninit(s);
}

[[gnu::noinline, gnu::aligned(64)]] void destroy_spsc_core(
    void* slots, std::size_t align, AsymmetricParkState* prod,
    AsymmetricParkState* cons) noexcept {
  ::operator delete[](slots, std::align_val_t{align});
  if (prod != nullptr) [[unlikely]] {
    std::destroy_at(prod);
    aligned_free_uninit(prod);
  }
  if (cons != nullptr) [[unlikely]] {
    std::destroy_at(cons);
    aligned_free_uninit(cons);
  }
}

[[gnu::noinline, gnu::aligned(64)]] StripedParkState*
StripedParkLotBase::get_or_activate_state_slow(
    std::atomic<StripedParkState*>& slot) noexcept {
  StripedParkState* s = slot.load(std::memory_order_acquire);
  if (s == nullptr) {
    auto* fresh = aligned_alloc_uninit<StripedParkState>(1U);
    std::construct_at(fresh);
    if (slot.compare_exchange_strong(s, fresh, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
      s = fresh;
    } else {
      std::destroy_at(fresh);
      aligned_free_uninit(fresh);
    }
  }
  std::uint32_t m = s->mode.load(std::memory_order_acquire);
  if (m < 2U) {
    const ColdSpinGuard guard(s->activate_lock);
    m = s->mode.load(std::memory_order_relaxed);
    if (m < 2U) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      const bool ok = asymmetric_membarrier_expedited();
      m = ok ? 2U : 3U;
      s->mode.store(m, std::memory_order_release);
    }
  }
  return s;
}

[[gnu::noinline, gnu::aligned(64)]] std::uint8_t
StripedParkLotBase::arm_fence_slow(StripedParkState* s) noexcept {
  const ColdSpinGuard guard(s->activate_lock);
  std::uint32_t m = s->mode.load(std::memory_order_relaxed);
  if ((s->fence_state.load(std::memory_order_relaxed) & kParkFenceReadyBit) ==
      0U) {
    s->fence_state.store(kParkFenceArmedBit, std::memory_order_seq_cst);
    const bool ok = asymmetric_membarrier_expedited();
    if (!ok) [[unlikely]] {
      m = 3U;
      s->mode.store(3U, std::memory_order_release);
    }
    s->fence_state.store(kParkFenceBothBits, std::memory_order_release);
  }
  return static_cast<std::uint8_t>(m);
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::try_disarm_fence_slow(StripedParkState* s) noexcept {
  s->spin_catches.store(0U, std::memory_order_relaxed);
  const ColdSpinGuard guard(s->activate_lock);
  if (s->mode.load(std::memory_order_relaxed) != 2U ||
      s->fence_state.load(std::memory_order_relaxed) != kParkFenceBothBits ||
      s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    return;
  }
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < StripedParkState::kMaxStripes; ++i) {
    if (s->stripes[i].waiters.load(std::memory_order_acquire) != 0U) {
      return;
    }
  }
  s->fence_state.store(0U, std::memory_order_seq_cst);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  bool raced = (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U);
  if (!raced) {
    THETA_SCALAR_LOOP
    for (std::size_t i = 0; i < StripedParkState::kMaxStripes; ++i) {
      if (s->stripes[i].waiters.load(std::memory_order_acquire) != 0U) {
        raced = true;
        break;
      }
    }
  }
  if (raced) [[unlikely]] {
    s->fence_state.store(kParkFenceArmedBit, std::memory_order_seq_cst);
    const bool ok = asymmetric_membarrier_expedited();
    if (!ok) [[unlikely]] {
      s->mode.store(3U, std::memory_order_release);
    }
    s->fence_state.store(kParkFenceBothBits, std::memory_order_release);
    if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
      s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
      futex_wake_all_u32(&s->unclaimed_epoch);
    }
    THETA_SCALAR_LOOP
    for (std::size_t i = 0; i < StripedParkState::kMaxStripes; ++i) {
      if (s->stripes[i].waiters.load(std::memory_order_acquire) != 0U) {
        (void)s->stripes[i].needs_wake.exchange(0U, std::memory_order_acq_rel);
        s->stripes[i].epoch.fetch_add(1U, std::memory_order_acq_rel);
        futex_wake_all_u32(&s->stripes[i].epoch);
      }
    }
  }
}

[[gnu::noinline, gnu::aligned(64)]] void StripedParkLotBase::wake_stripe_slow(
    ParkStripe& stripe) noexcept {
  if (stripe.needs_wake.exchange(0U, std::memory_order_acq_rel) != 0U) {
    stripe.epoch.fetch_add(1U, std::memory_order_acq_rel);
    futex_wake_all_u32(&stripe.epoch);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::wake_unclaimed_one_slow(StripedParkState* s) noexcept {
  if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    futex_wake_one_u32(&s->unclaimed_epoch);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::wake_unclaimed_all_slow(StripedParkState* s) noexcept {
  if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    futex_wake_all_u32(&s->unclaimed_epoch);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::notify_range_active_slow(StripedParkState* state,
                                             std::size_t ring_mask,
                                             std::size_t stripe_mask,
                                             std::uint64_t base_ticket,
                                             std::size_t count) noexcept {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (state->unclaimed_waiters.load(kParkFastLoadOrder) != 0U &&
      (count > 1U || state->unclaimed_spinner.load(kParkFastLoadOrder) == 0U))
      [[unlikely]] {
    state->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    futex_wake_n_u32(&state->unclaimed_epoch, count);
  }
  ParkStripe* stripes = state->stripes.data();
  const std::size_t max_unique = std::min(ring_mask + 1U, stripe_mask + 1U);
  const std::size_t n = std::min(count, max_unique);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t idx =
        (static_cast<std::size_t>(base_ticket + i) & ring_mask) & stripe_mask;
    if (stripes[idx].needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
      if (stripes[idx].needs_wake.exchange(0U, std::memory_order_acq_rel) !=
          0U) {
        stripes[idx].epoch.fetch_add(1U, std::memory_order_acq_rel);
        futex_wake_all_u32(&stripes[idx].epoch);
      }
    }
  }
}

[[gnu::noinline, gnu::aligned(64)]] void StripedParkLotBase::park_stripe_epoch(
    ParkStripe& stripe, std::uint32_t ep, std::uint8_t mode) noexcept {
  futex_park_u32(&stripe.epoch, ep, mode);
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::park_unclaimed_epoch(StripedParkState* s, std::uint32_t ep,
                                         std::uint8_t mode) noexcept {
  futex_park_adaptive_u32(&s->unclaimed_epoch, ep, mode, s->spin_shift);
}

[[gnu::noinline, gnu::aligned(64)]] void StripedParkLotBase::destroy_state_slow(
    StripedParkState* s) noexcept {
  std::destroy_at(s);
  aligned_free_uninit(s);
}

[[gnu::noinline, gnu::aligned(64)]] void RseqLaneCore::init(
    std::size_t cap, bool multi_consumer) {
  lane_cap = cap;
  lane_buf = aligned_alloc_uninit<std::uint64_t>(kMaxRseqPreferred * cap);
  rich_turn_base = nullptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 0U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  high_water_cons.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxRseqPreferred; ++i) {
    meta[i].data_prod = lane_buf + (i * cap);
    meta[i].cap_prod = cap;
    meta[i].mask_prod = m;
    meta[i].data_cons = lane_buf + (i * cap);
    meta[i].mask_cons = m;
    meta[i].cons_exclusive = multi_consumer ? 1U : 0U;
    meta[i].cons_steal_ready = multi_consumer ? 0U : 1U;
  }
}

[[gnu::noinline, gnu::aligned(64)]] void RseqLaneCore::init_rich_turns(
    std::size_t cap, bool multi_consumer,
    std::uint64_t* base_turn_ptr) noexcept {
  lane_cap = cap;
  lane_buf = nullptr;
  rich_turn_base = base_turn_ptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 1U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  high_water_cons.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  THETA_SCALAR_LOOP
  for (std::size_t j = 0; j < cap; ++j) {
    base_turn_ptr[j * kU64PerTurnLine] = static_cast<std::uint64_t>(j) * 2ULL;
  }
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxRseqPreferred; ++i) {
    std::uint64_t* const lt = base_turn_ptr + (i * cap * kU64PerTurnLine);
    meta[i].data_prod = lt;
    meta[i].cap_prod = cap;
    meta[i].mask_prod = m;
    meta[i].data_cons = lt;
    meta[i].mask_cons = m;
    meta[i].cons_exclusive = multi_consumer ? 1U : 0U;
    meta[i].cons_steal_ready = multi_consumer ? 0U : 1U;
  }
}

[[gnu::noinline, gnu::aligned(64)]] void RseqLaneCore::destroy() noexcept {
  aligned_free_uninit(lane_buf);
  lane_buf = nullptr;
  rich_turn_base = nullptr;
  lane_cap = 0U;
  prod_biased = 0U;
  cons_biased = 0U;
}

[[gnu::noinline, gnu::aligned(64)]] std::size_t RseqLaneCore::approx_size()
    const noexcept {
  std::size_t total = 0U;
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < hw; ++i) {
    const std::uint64_t h = __atomic_load_n(&meta[i].head, __ATOMIC_ACQUIRE);
    const std::uint64_t t = __atomic_load_n(&meta[i].tail, __ATOMIC_ACQUIRE);
    if (t > h) {
      const auto d = static_cast<std::size_t>(t - h);
      total += (d < lane_cap ? d : lane_cap);
    }
  }
  return total;
}

namespace {

// Borrow-free 64-bit GPR SWAR lookup across `cam[1..15]` for `target` in
// `[1 .. 8192]` (bit 15 guaranteed zero).
[[nodiscard]] THETA_FORCE_INLINE std::uint32_t find_cam15_slot_fast(
    const std::uint16_t* cam, std::uint16_t target) noexcept {
  const std::uint64_t b =
      static_cast<std::uint64_t>(target) * 0x0001000100010001ULL;
  std::uint64_t w0 = 0;
  std::memcpy(&w0, cam, sizeof(w0));
  const std::uint64_t z0 =
      ((w0 ^ b) | 0x8000800080008000ULL) - 0x0001000100010001ULL;
  const std::uint64_t m0 = (~z0) & 0x8000800080000000ULL;
  if (m0 != 0U) {
    return static_cast<std::uint32_t>(std::countr_zero(m0) >> 4U);
  }
  THETA_SCALAR_LOOP
  for (std::uint32_t grp = 1U; grp < 4U; ++grp) {
    std::uint64_t w = 0;
    std::memcpy(&w, cam + (grp * 4U), sizeof(w));
    const std::uint64_t z =
        ((w ^ b) | 0x8000800080008000ULL) - 0x0001000100010001ULL;
    const std::uint64_t m = (~z) & 0x8000800080008000ULL;
    if (m != 0U) {
      return (grp * 4U) + static_cast<std::uint32_t>(std::countr_zero(m) >> 4U);
    }
  }
  return 0U;
}

}  // namespace

// Returns: `1` if `head_cache` refreshed with free space, `0` if lane is
// genuinely full, `-1` if `sm1` no longer matches current CPU.
[[gnu::noinline, gnu::aligned(64)]] int RseqLaneCore::refresh_push_state_slow(
    std::uint32_t sm1) noexcept {
  const std::int32_t cpu = ArchBackend::current_cpu();
  if (cpu >= 0 && cpu < kMaxTrackedQueueCpus && sm1 < kMaxRseqPreferred) {
    const auto target = static_cast<std::uint16_t>(cpu + 1);
    if (__atomic_load_n(&prod_cam[sm1 + 1U], __ATOMIC_RELAXED) == target) {
      LaneMeta& m = meta[sm1];
      const std::uint64_t h = __atomic_load_n(&m.head, __ATOMIC_ACQUIRE);
      __atomic_store_n(&m.head_cache, h, __ATOMIC_RELAXED);
      if ((__atomic_load_n(&m.tail, __ATOMIC_RELAXED) - h) >= lane_cap) {
        return 0;
      }
      return 1;
    }
  }
  return -1;
}

[[gnu::noinline, gnu::aligned(64)]] int
RseqLaneCore::resolve_or_assign_prod_slot_slow() noexcept {
  const std::int32_t cpu = ArchBackend::current_cpu();
  if (cpu < 0 || cpu >= kMaxTrackedQueueCpus) {
    return -1;
  }
  const auto target = static_cast<std::uint16_t>(cpu + 1);
  const std::uint32_t existing = find_cam15_slot_fast(prod_cam.data(), target);
  if (existing != 0U) {
    set_rseq_prod_slot_m1(existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (num_prod.load(std::memory_order_relaxed) >= kMaxRseqPreferred) {
    return -1;
  }
  const ColdSpinGuard guard(cam_lock);
  THETA_SCALAR_LOOP
  for (std::uint8_t s = 1; s <= kMaxRseqPreferred; ++s) {
    if (prod_cam[s] == target) {
      set_rseq_prod_slot_m1(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  const std::uint32_t n = num_prod.load(std::memory_order_relaxed);
  if (n >= kMaxRseqPreferred) {
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
    std::uint64_t* const lt = rich_turn_base + (static_cast<std::size_t>(idx) *
                                                lane_cap * kU64PerTurnLine);
    THETA_SCALAR_LOOP
    for (std::size_t j = 0; j < lane_cap; ++j) {
      lt[j * kU64PerTurnLine] = static_cast<std::uint64_t>(j) * 2ULL;
    }
    rich_lane_init_mask |= bit;
  }
  if (s > high_water_prod.load(std::memory_order_relaxed)) {
    high_water_prod.store(s, std::memory_order_release);
  }
  __atomic_store_n(&prod_cam[s], target, __ATOMIC_RELEASE);
  if (s == 1U) {
    __atomic_store_n(&prod_biased, std::uint32_t{1}, __ATOMIC_RELEASE);
  } else if (__atomic_load_n(&prod_biased, __ATOMIC_RELAXED) != 0U) {
    __atomic_store_n(&prod_biased, std::uint32_t{0}, __ATOMIC_RELEASE);
  }
  num_prod.store(s, std::memory_order_release);
  set_rseq_prod_slot_m1(idx);
  return static_cast<int>(idx);
}

[[gnu::noinline, gnu::aligned(64)]] void
RseqLaneCore::maybe_recycle_prod_cam() noexcept {
  if (!cam_lock.try_lock()) {
    return;
  }
  std::uint64_t tail_sum = 0;
  const std::uint32_t hw = high_water_prod.load(std::memory_order_relaxed);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < hw; ++i) {
    tail_sum += __atomic_load_n(&meta[i].tail, __ATOMIC_RELAXED);
  }
  if (tail_sum == last_recycle_tail_sum &&
      num_prod.load(std::memory_order_relaxed) == kMaxRseqPreferred) {
    auto* cam_words = reinterpret_cast<std::uint64_t*>(prod_cam.data());
    THETA_SCALAR_LOOP
    for (std::size_t w = 0; w < 4U; ++w) {
      __atomic_store_n(&cam_words[w], std::uint64_t{0}, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&prod_biased, std::uint32_t{0}, __ATOMIC_RELEASE);
    (void)asymmetric_membarrier_rseq_expedited();
    num_prod.store(0U, std::memory_order_release);
  }
  last_recycle_tail_sum = tail_sum;
  cam_lock.unlock();
}

[[gnu::noinline, gnu::aligned(64)]] int
RseqLaneCore::resolve_or_assign_cons_slot_slow() noexcept {
  const std::int32_t cpu = ArchBackend::current_cpu();
  if (cpu < 0 || cpu >= kMaxTrackedQueueCpus) {
    return -1;
  }
  const auto target = static_cast<std::uint16_t>(cpu + 1);
  const std::uint32_t existing = find_cam15_slot_fast(cons_cam.data(), target);
  if (existing != 0U) {
    set_rseq_cons_slot_m1(existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (num_cons.load(std::memory_order_relaxed) >= kMaxRseqPreferred) {
    return -1;
  }
  const ColdSpinGuard guard(cam_lock);
  THETA_SCALAR_LOOP
  for (std::uint8_t s = 1; s <= kMaxRseqPreferred; ++s) {
    if (cons_cam[s] == target) {
      set_rseq_cons_slot_m1(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  const std::uint32_t n = num_cons.load(std::memory_order_relaxed);
  if (n >= kMaxRseqPreferred) {
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
    std::uint64_t* const lt = rich_turn_base + (static_cast<std::size_t>(idx) *
                                                lane_cap * kU64PerTurnLine);
    THETA_SCALAR_LOOP
    for (std::size_t j = 0; j < lane_cap; ++j) {
      lt[j * kU64PerTurnLine] = static_cast<std::uint64_t>(j) * 2ULL;
    }
    rich_lane_init_mask |= bit;
  }
  if (s > high_water_cons.load(std::memory_order_relaxed)) {
    high_water_cons.store(s, std::memory_order_release);
  }
  __atomic_store_n(&cons_cam[s], target, __ATOMIC_RELEASE);
  if (s == 1U &&
      __atomic_load_n(&meta[0].cons_exclusive, __ATOMIC_RELAXED) != 0U) {
    __atomic_store_n(&cons_biased, std::uint32_t{1}, __ATOMIC_RELEASE);
  } else if (__atomic_load_n(&cons_biased, __ATOMIC_RELAXED) != 0U) {
    __atomic_store_n(&cons_biased, std::uint32_t{0}, __ATOMIC_RELEASE);
  }
  num_cons.store(s, std::memory_order_release);
  set_rseq_cons_slot_m1(idx);
  g_steal_cursor = idx + 1U;
  return static_cast<int>(idx);
}

// Returns `{val, status}`: `status == 1` if item stolen, `-1` if caller's own
// exclusive `rseq` lane became non-empty (caller retries `rseq` without
// self-demoting `cons_exclusive`), `0` if all active lanes are empty.
[[gnu::noinline, gnu::aligned(64)]] WordStealResult
RseqLaneCore::try_steal_lane_word_slow() noexcept {
  const std::int32_t cpu = ArchBackend::current_cpu();
  const std::uint16_t self_target = (cpu >= 0 && cpu < kMaxTrackedQueueCpus)
                                        ? static_cast<std::uint16_t>(cpu + 1)
                                        : std::uint16_t{0};
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  std::uint32_t idx = wrap_lane_index(g_steal_cursor, hw);

  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < hw;
       ++step, idx = step_lane_index(idx, hw)) {
    LaneMeta& m = meta[idx];
    std::uint64_t h = __atomic_load_n(&m.head, __ATOMIC_ACQUIRE);
    std::uint64_t t = __atomic_load_n(&m.tail, __ATOMIC_ACQUIRE);
    if (h >= t) {
      continue;
    }

    if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_ACQUIRE) == 0U) {
      // Never self-demote our own exclusive home lane!
      if (__atomic_load_n(&m.cons_exclusive, __ATOMIC_ACQUIRE) != 0U &&
          self_target != 0U &&
          __atomic_load_n(&cons_cam[idx + 1U], __ATOMIC_RELAXED) ==
              self_target) {
        set_rseq_cons_slot_m1(idx);
        return {0U, -1};
      }
      const ColdSpinGuard guard(cam_lock);
      if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_RELAXED) == 0U) {
        __atomic_store_n(&cons_biased, std::uint32_t{0}, __ATOMIC_SEQ_CST);
        __atomic_store_n(&m.cons_exclusive, std::uint8_t{0}, __ATOMIC_SEQ_CST);
        const std::uint16_t owner_target =
            __atomic_load_n(&cons_cam[idx + 1U], __ATOMIC_ACQUIRE);
        if (owner_target != 0U) {
          (void)asymmetric_membarrier_rseq_cpu(
              static_cast<std::int32_t>(owner_target) - 1);
        }
        __atomic_store_n(&m.cons_steal_ready, std::uint32_t{1},
                         __ATOMIC_RELEASE);
      }
    }

    h = __atomic_load_n(&m.head, __ATOMIC_ACQUIRE);
    for (;;) {
      t = __atomic_load_n(&m.tail, __ATOMIC_ACQUIRE);
      if (h >= t) {
        break;
      }
      const std::uint64_t val =
          __atomic_load_n(&m.data_cons[h & m.mask_cons], __ATOMIC_RELAXED);
      const std::uint64_t next_h = h + 1U;
      if (__atomic_compare_exchange_n(&m.head, &h, next_h, true,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        g_steal_cursor = idx;
        return {val, 1};
      }
    }
  }
  return {0U, 0};
}

[[gnu::noinline, gnu::aligned(64)]] int RseqLaneCore::try_steal_rich_slot_slow(
    std::uint32_t& out_lane, std::uint64_t& out_ticket) noexcept {
  const std::int32_t cpu = ArchBackend::current_cpu();
  const std::uint16_t self_target = (cpu >= 0 && cpu < kMaxTrackedQueueCpus)
                                        ? static_cast<std::uint16_t>(cpu + 1)
                                        : std::uint16_t{0};
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  std::uint32_t idx = wrap_lane_index(g_steal_cursor, hw);

  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < hw;
       ++step, idx = step_lane_index(idx, hw)) {
    LaneMeta& m = meta[idx];
    std::uint64_t h = __atomic_load_n(&m.head, __ATOMIC_ACQUIRE);
    const std::size_t off0 =
        static_cast<std::size_t>(h & m.mask_cons) * kU64PerTurnLine;
    if (__atomic_load_n(&m.data_cons[off0], __ATOMIC_ACQUIRE) !=
        (h * 2ULL) + 1ULL) {
      continue;
    }

    if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_ACQUIRE) == 0U) {
      if (__atomic_load_n(&m.cons_exclusive, __ATOMIC_ACQUIRE) != 0U &&
          self_target != 0U &&
          __atomic_load_n(&cons_cam[idx + 1U], __ATOMIC_RELAXED) ==
              self_target) {
        set_rseq_cons_slot_m1(idx);
        return -1;
      }
      const ColdSpinGuard guard(cam_lock);
      if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_RELAXED) == 0U) {
        __atomic_store_n(&cons_biased, std::uint32_t{0}, __ATOMIC_SEQ_CST);
        __atomic_store_n(&m.cons_exclusive, std::uint8_t{0}, __ATOMIC_SEQ_CST);
        const std::uint16_t owner_target =
            __atomic_load_n(&cons_cam[idx + 1U], __ATOMIC_ACQUIRE);
        if (owner_target != 0U) {
          (void)asymmetric_membarrier_rseq_cpu(
              static_cast<std::int32_t>(owner_target) - 1);
        }
        __atomic_store_n(&m.cons_steal_ready, std::uint32_t{1},
                         __ATOMIC_RELEASE);
      }
    }

    h = __atomic_load_n(&m.head, __ATOMIC_ACQUIRE);
    for (;;) {
      const std::size_t off =
          static_cast<std::size_t>(h & m.mask_cons) * kU64PerTurnLine;
      if (__atomic_load_n(&m.data_cons[off], __ATOMIC_ACQUIRE) !=
          (h * 2ULL) + 1ULL) {
        break;
      }
      const std::uint64_t next_h = h + 1U;
      if (__atomic_compare_exchange_n(&m.head, &h, next_h, true,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        out_lane = idx;
        out_ticket = h;
        g_steal_cursor = idx;
        return 1;
      }
    }
  }
  return 0;
}

}  // namespace theta::queue::detail
