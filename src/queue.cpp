// FILENAME: src/queue.cpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <theta/arch.hpp>
#include <theta/queue/detail/common.hpp>
#include <theta/queue/detail/ring_common.hpp>

#if THETA_OS_LINUX
#include <linux/futex.h>
#include <linux/membarrier.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#ifndef MEMBARRIER_CMD_FLAG_CPU
#define MEMBARRIER_CMD_FLAG_CPU (1 << 0)
#endif
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define THETA_QUEUE_HAS_PTHREAD_KEY 1
#else
#define THETA_QUEUE_HAS_PTHREAD_KEY 0
#endif

namespace theta::queue::detail {

#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND && !THETA_QUEUE_SANITIZED
[[gnu::visibility("hidden")]] __thread RseqQueueTls g_rseq_tls
    __attribute__((tls_model("initial-exec"))) = {};
#endif

#if THETA_OS_LINUX
[[gnu::visibility("hidden")]] __thread PortableQueueTls g_portable_queue_tls
    __attribute__((tls_model("initial-exec"))) = {};
#else
thread_local PortableQueueTls g_portable_queue_tls = {};
#endif

namespace {

[[gnu::tls_model(
    "initial-exec")]] constinit thread_local std::uint32_t g_steal_cursor = 0;

constinit std::atomic<std::uint32_t> g_next_queue_tls_slot{0U};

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
}
#endif

[[nodiscard]] bool is_rseq_membarrier_ready() noexcept {
#if THETA_OS_LINUX && THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
  std::uint8_t st = g_membarrier_rseq_state.load(std::memory_order_acquire);
  if (st == 1U) [[likely]] {
    return true;
  }
  if (st == 2U) {
    return false;
  }
  const ColdSpinGuard guard(g_membarrier_reg_lock);
  st = g_membarrier_rseq_state.load(std::memory_order_relaxed);
  if (st == 0U) {
    const bool ok =
        ::syscall(SYS_membarrier,
                  MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_RSEQ, 0, 0) == 0;
    st = ok ? 1U : 2U;
    g_membarrier_rseq_state.store(st, std::memory_order_release);
  }
  return st == 1U;
#else
  return false;
#endif
}

// ============================================================================
// Pure ISO C++23 Striped Condition-Variable Wait Table (`mode == 4` & TSan)
// - Guarantees 100% standard C++23 wakeup liveness with zero OS syscalls and
//   zero `sleep_for` fake-barrier stalls (including across the initial lazy
//   `state_ == nullptr` -> `non-null` transition via 100us bounded `wait_for`).
// - Uses an intentionally non-destructed (immortal) 64-bucket static storage
//   array so shutdown threads never hit static-destruction-order hazards, and
//   always calls `notify_all()` so bucket hash collisions across distinct
//   queues can never steal or drop a single-waiter notification.
// ============================================================================
inline constexpr std::size_t kPortableWaitBuckets = 64U;
inline constexpr std::size_t kPortableWaitBucketMask =
    kPortableWaitBuckets - 1U;

struct alignas(kHardwareDestructiveInterferenceSize) PortableWaitBucket {
  std::mutex mtx;
  std::condition_variable cv;
};

[[nodiscard]] PortableWaitBucket& portable_wait_bucket(
    const void* addr) noexcept {
  using Table = std::array<PortableWaitBucket, kPortableWaitBuckets>;
  struct ImmortalTable {
    alignas(Table) std::byte storage[sizeof(Table)];
    Table* ptr;
    ImmortalTable() noexcept
        : ptr(::new (static_cast<void*>(storage)) Table{}) {}
  };
  static ImmortalTable table{};
  const auto x = reinterpret_cast<std::uintptr_t>(addr) >> 6U;
  return (*table.ptr)[(x ^ (x >> 6U)) & kPortableWaitBucketMask];
}

void portable_wake_u32(std::atomic<std::uint32_t>* addr) noexcept {
  PortableWaitBucket& b = portable_wait_bucket(addr);
  {
    const std::lock_guard<std::mutex> lk(b.mtx);
  }
  b.cv.notify_all();
}

void portable_park_u32(std::atomic<std::uint32_t>* addr,
                       std::uint32_t expected) noexcept {
  PortableWaitBucket& b = portable_wait_bucket(addr);
  std::unique_lock<std::mutex> lk(b.mtx);
  if (addr->load(std::memory_order_acquire) != expected) {
    return;
  }
  (void)b.cv.wait_for(lk, std::chrono::microseconds(100), [addr, expected] {
    return addr->load(std::memory_order_acquire) != expected;
  });
}

[[nodiscard]] THETA_FORCE_INLINE std::uint64_t mono_now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

THETA_FORCE_INLINE void update_adaptive_spin_shift(
    std::uint32_t cur_sh, std::uint64_t slept_ns,
    std::atomic<std::uint32_t>& spin_shift) noexcept {
  const std::uint64_t est_spin_ns =
      750ULL << (cur_sh <= kMaxParkSpinShift ? cur_sh : kMaxParkSpinShift);
  if (est_spin_ns + slept_ns < 11'000ULL) {
    if (cur_sh != kMaxParkSpinShift) {
      spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
    }
  } else if (cur_sh > 0U) {
    spin_shift.store(cur_sh - 1U, std::memory_order_relaxed);
  }
}

THETA_FORCE_INLINE void wake_epoch_one(std::atomic<std::uint32_t>* addr,
                                       std::uint32_t mode) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  if (mode != 4U) [[likely]] {
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                    FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    return;
  }
#else
  (void)mode;
#endif
  portable_wake_u32(addr);
}

THETA_FORCE_INLINE void wake_epoch_n(std::atomic<std::uint32_t>* addr,
                                     std::size_t count,
                                     std::uint32_t mode) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  if (mode != 4U) [[likely]] {
    const int n = count >= static_cast<std::size_t>(INT_MAX)
                      ? INT_MAX
                      : static_cast<int>(count);
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                    FUTEX_WAKE_PRIVATE, n, nullptr, nullptr, 0);
    return;
  }
#else
  (void)mode, (void)count;
#endif
  portable_wake_u32(addr);
}

THETA_FORCE_INLINE void wake_epoch_all(std::atomic<std::uint32_t>* addr,
                                       std::uint32_t mode) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  if (mode != 4U) [[likely]] {
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(addr),
                    FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    return;
  }
#else
  (void)mode;
#endif
  portable_wake_u32(addr);
}

THETA_FORCE_INLINE void park_epoch_u32(std::atomic<std::uint32_t>* addr,
                                       std::uint32_t expected,
                                       std::uint8_t mode) noexcept {
#if THETA_OS_LINUX && !THETA_TSAN_ENABLED
  if (mode != 4U) [[likely]] {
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
    return;
  }
#else
  (void)mode;
#endif
  portable_park_u32(addr, expected);
}

THETA_FORCE_INLINE void park_epoch_adaptive_u32(
    std::atomic<std::uint32_t>* addr, std::uint32_t expected, std::uint8_t mode,
    std::atomic<std::uint32_t>& spin_shift) noexcept {
  const std::uint32_t cur_sh = spin_shift.load(std::memory_order_relaxed);
  const std::uint64_t t0 = mono_now_ns();
  park_epoch_u32(addr, expected, mode);
  const std::uint64_t slept_ns = mono_now_ns() - t0;
  update_adaptive_spin_shift(cur_sh, slept_ns, spin_shift);
}

template <typename State>
State* activate_park_state_common(std::atomic<State*>& slot,
                                  bool linux_futex) noexcept {
  State* s = slot.load(std::memory_order_acquire);
  if (s == nullptr) {
    auto* fresh = aligned_alloc_uninit_nothrow<State>(1U);
    if (fresh == nullptr) [[unlikely]] {
      return slot.load(std::memory_order_acquire);
    }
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
      if (linux_futex) {
        const bool ok = asymmetric_membarrier_expedited();
        m = ok ? 2U : 3U;
      } else {
        m = 4U;
      }
      s->mode.store(m, std::memory_order_release);
    }
  }
  return s;
}

THETA_FORCE_INLINE void init_rich_lane_turns(std::uint64_t* base_turn_ptr,
                                             std::size_t lane_idx,
                                             std::size_t lane_cap) noexcept {
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  std::uint64_t* const lt =
      base_turn_ptr + (lane_idx * lane_cap * kU64PerTurnLine);
  THETA_SCALAR_LOOP
  for (std::size_t j = 0; j < lane_cap; ++j) {
    std::atomic_ref<std::uint64_t>(lt[j * kU64PerTurnLine])
        .store(static_cast<std::uint64_t>(j) * 2ULL, std::memory_order_relaxed);
  }
}

}  // namespace

[[gnu::noinline, gnu::aligned(64)]] std::uint8_t
alloc_queue_tls_slot() noexcept {
  return static_cast<std::uint8_t>(
      g_next_queue_tls_slot.fetch_add(1U, std::memory_order_relaxed) &
      kQueueTlsHintMask);
}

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

// ============================================================================
// Asymmetric & Striped ParkLot Slow Paths
// ============================================================================
[[gnu::noinline, gnu::aligned(64)]] void
AsymmetricParkLotBase::wake_active_slow(AsymmetricParkState* s) noexcept {
  if (s->needs_wake.exchange(0U, std::memory_order_acq_rel) != 0U) {
    const std::uint32_t mode = s->mode.load(std::memory_order_acquire);
    s->epoch.fetch_add(1U, std::memory_order_acq_rel);
    wake_epoch_all(&s->epoch, mode);
  }
}

[[gnu::noinline, gnu::aligned(64)]] AsymmetricParkState*
AsymmetricParkLotBase::get_or_activate_state_slow(
    std::atomic<AsymmetricParkState*>& slot, bool linux_futex) noexcept {
  return activate_park_state_common(slot, linux_futex);
}

[[gnu::noinline, gnu::aligned(64)]] std::uint8_t
AsymmetricParkLotBase::arm_fence_slow(AsymmetricParkState* s,
                                      bool linux_futex) noexcept {
  const ColdSpinGuard guard(s->activate_lock);
  std::uint32_t m = s->mode.load(std::memory_order_relaxed);
  if ((s->sleep_state.load(std::memory_order_relaxed) & kParkFenceReadyBit) ==
      0U) {
    s->sleep_state.fetch_or(kParkFenceArmedBit, std::memory_order_seq_cst);
    if (linux_futex) {
      if (!asymmetric_membarrier_expedited()) [[unlikely]] {
        m = 3U;
        s->mode.store(3U, std::memory_order_release);
      }
    } else {
      m = 4U;
      s->mode.store(4U, std::memory_order_release);
    }
    s->sleep_state.fetch_or(kParkFenceReadyBit, std::memory_order_release);
  }
  return static_cast<std::uint8_t>(m);
}

[[gnu::noinline, gnu::aligned(64)]] void AsymmetricParkLotBase::park_epoch(
    AsymmetricParkState* s, std::uint32_t ep, std::uint8_t mode) noexcept {
  park_epoch_adaptive_u32(&s->epoch, ep, mode, s->spin_shift);
}

[[gnu::noinline, gnu::aligned(64)]] void
AsymmetricParkLotBase::destroy_state_slow(AsymmetricParkState* s) noexcept {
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

[[gnu::noinline, gnu::aligned(64)]] void StripedParkLotBase::wait_ticket_slow(
    std::atomic<StripedParkState*>& slot, std::uint64_t ticket,
    const std::atomic<std::uint64_t>& turn, std::uint64_t expected,
    bool enable_work_conserving, bool linux_futex) noexcept {
  const std::size_t stripe_idx = static_cast<std::size_t>(ticket) & kStripeMask;
  StripedParkState* s = slot.load(std::memory_order_acquire);
  if (s == nullptr ||
      s->stripes[stripe_idx].waiters.load(std::memory_order_relaxed) == 0U) {
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kFastSpinIters; ++spin) {
      if (turn.load(std::memory_order_acquire) == expected) {
        if (s != nullptr) [[unlikely]] {
          on_spin_catch(s);
        }
        return;
      }
      if (linux_futex) {
        ArchBackend::stlf_micro_pause();
      } else {
        PortableBackend::stlf_micro_pause();
      }
    }
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kStripeTicketRelaxIters; ++spin) {
      if (turn.load(std::memory_order_acquire) == expected) {
        if (s != nullptr) [[unlikely]] {
          on_spin_catch(s);
        }
        return;
      }
      if (linux_futex) {
        ArchBackend::polite_relax();
      } else {
        PortableBackend::polite_relax();
      }
    }
  }
  if (turn.load(std::memory_order_acquire) == expected) {
    if (s != nullptr) [[unlikely]] {
      on_spin_catch(s);
    }
    return;
  }
  std::uint8_t mode = 0U;
  if (s == nullptr) [[unlikely]] {
    s = get_or_activate_state_slow(slot, linux_futex);
    if (s == nullptr) [[unlikely]] {
      while (turn.load(std::memory_order_acquire) != expected) {
        if (linux_futex) {
          ArchBackend::polite_relax();
        } else {
          PortableBackend::polite_relax();
        }
      }
      return;
    }
    mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
  } else {
    mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
    if (mode < 2U) [[unlikely]] {
      s = get_or_activate_state_slow(slot, linux_futex);
      mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
    }
  }
  bool tracked_tw = false;
  if (enable_work_conserving &&
      s->work_conserving.load(std::memory_order_relaxed) == 0U) [[unlikely]] {
    tracked_tw = true;
    if (s->ticket_waiters.fetch_add(1U, std::memory_order_acq_rel) >= 1U) {
      s->work_conserving.store(1U, std::memory_order_release);
    }
  }
  if (s->spin_catches.load(std::memory_order_relaxed) != 0U) [[unlikely]] {
    s->spin_catches.store(0U, std::memory_order_relaxed);
  }
  ParkStripe& st = s->stripes[stripe_idx];
  st.waiters.fetch_add(1U, std::memory_order_seq_cst);
  if (linux_futex) {
    park_store_load_fence<true>();
  } else {
    park_store_load_fence<false>();
  }
  if (s->fence_state.load(std::memory_order_acquire) != kParkFenceBothBits)
      [[unlikely]] {
    mode = arm_fence_slow(s, linux_futex);
  }
  do {
    const std::uint32_t ep = st.epoch.load(std::memory_order_acquire);
    (void)st.needs_wake.exchange(1U, std::memory_order_seq_cst);
    if (linux_futex) {
      park_store_load_fence<true>();
    } else {
      park_store_load_fence<false>();
    }
    if (turn.load(std::memory_order_acquire) == expected) {
      break;
    }
    park_stripe_epoch(st, ep, mode);
  } while (turn.load(std::memory_order_acquire) != expected);
  st.waiters.fetch_sub(1U, std::memory_order_release);
  if (tracked_tw) [[unlikely]] {
    s->ticket_waiters.fetch_sub(1U, std::memory_order_release);
  }
}

[[gnu::noinline, gnu::aligned(64)]] StripedParkState*
StripedParkLotBase::get_or_activate_state_slow(
    std::atomic<StripedParkState*>& slot, bool linux_futex) noexcept {
  return activate_park_state_common(slot, linux_futex);
}

[[gnu::noinline, gnu::aligned(64)]] std::uint8_t
StripedParkLotBase::arm_fence_slow(StripedParkState* s,
                                   bool linux_futex) noexcept {
  const ColdSpinGuard guard(s->activate_lock);
  std::uint32_t m = s->mode.load(std::memory_order_relaxed);
  if ((s->fence_state.load(std::memory_order_relaxed) & kParkFenceReadyBit) ==
      0U) {
    s->fence_state.store(kParkFenceArmedBit, std::memory_order_seq_cst);
    if (linux_futex) {
      if (!asymmetric_membarrier_expedited()) [[unlikely]] {
        m = 3U;
        s->mode.store(3U, std::memory_order_release);
      }
    } else {
      m = 4U;
      s->mode.store(4U, std::memory_order_release);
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
    std::uint32_t m = 2U;
    if (!ok) [[unlikely]] {
      m = 3U;
      s->mode.store(3U, std::memory_order_release);
    }
    s->fence_state.store(kParkFenceBothBits, std::memory_order_release);
    if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
      s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
      wake_epoch_all(&s->unclaimed_epoch, m);
    }
    THETA_SCALAR_LOOP
    for (std::size_t i = 0; i < StripedParkState::kMaxStripes; ++i) {
      if (s->stripes[i].waiters.load(std::memory_order_acquire) != 0U) {
        (void)s->stripes[i].needs_wake.exchange(0U, std::memory_order_acq_rel);
        s->stripes[i].epoch.fetch_add(1U, std::memory_order_acq_rel);
        wake_epoch_all(&s->stripes[i].epoch, m);
      }
    }
  }
}

[[gnu::noinline, gnu::aligned(64)]] void StripedParkLotBase::wake_stripe_slow(
    StripedParkState* s, ParkStripe& stripe) noexcept {
  if (stripe.needs_wake.exchange(0U, std::memory_order_acq_rel) != 0U) {
    const std::uint32_t mode = s->mode.load(std::memory_order_acquire);
    stripe.epoch.fetch_add(1U, std::memory_order_acq_rel);
    wake_epoch_all(&stripe.epoch, mode);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::wake_unclaimed_one_slow(StripedParkState* s) noexcept {
  if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    const std::uint32_t mode = s->mode.load(std::memory_order_acquire);
    s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    wake_epoch_one(&s->unclaimed_epoch, mode);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::wake_unclaimed_all_slow(StripedParkState* s) noexcept {
  if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    const std::uint32_t mode = s->mode.load(std::memory_order_acquire);
    s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    wake_epoch_all(&s->unclaimed_epoch, mode);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::notify_range_active_slow(
    StripedParkState* state, std::size_t ring_mask, std::uint64_t base_ticket,
    std::size_t count, const std::atomic<std::uint64_t>* head,
    bool linux_futex) noexcept {
  if (linux_futex) {
    park_store_load_fence<true>();
  } else {
    park_store_load_fence<false>();
  }
  const std::uint32_t mode = state->mode.load(std::memory_order_acquire);
  if (state->unclaimed_waiters.load(std::memory_order_acquire) != 0U)
      [[unlikely]] {
    if (count > 1U ||
        state->unclaimed_spinner.load(std::memory_order_acquire) == 0U ||
        (head != nullptr &&
         base_ticket != head->load(std::memory_order_acquire))) {
      state->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
      wake_epoch_n(&state->unclaimed_epoch, count, mode);
    }
  }
  ParkStripe* stripes = state->stripes.data();
  const std::size_t max_unique = std::min(ring_mask + 1U, kStripes);
  const std::size_t n = std::min(count, max_unique);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t idx =
        (static_cast<std::size_t>(base_ticket + i) & ring_mask) & kStripeMask;
    if (stripes[idx].needs_wake.load(std::memory_order_acquire) != 0U)
        [[unlikely]] {
      if (stripes[idx].needs_wake.exchange(0U, std::memory_order_acq_rel) !=
          0U) {
        stripes[idx].epoch.fetch_add(1U, std::memory_order_acq_rel);
        wake_epoch_all(&stripes[idx].epoch, mode);
      }
    }
  }
}

[[gnu::noinline, gnu::aligned(64)]] void StripedParkLotBase::park_stripe_epoch(
    ParkStripe& stripe, std::uint32_t ep, std::uint8_t mode) noexcept {
  park_epoch_u32(&stripe.epoch, ep, mode);
}

[[gnu::noinline, gnu::aligned(64)]] void
StripedParkLotBase::park_unclaimed_epoch(StripedParkState* s, std::uint32_t ep,
                                         std::uint8_t mode) noexcept {
  park_epoch_adaptive_u32(&s->unclaimed_epoch, ep, mode, s->spin_shift);
}

[[gnu::noinline, gnu::aligned(64)]] void StripedParkLotBase::destroy_state_slow(
    StripedParkState* s) noexcept {
  std::destroy_at(s);
  aligned_free_uninit(s);
}

// ============================================================================
// Linux `rseq` + 15-Slot GPR SWAR CPU CAM Core & Slow Paths
// ============================================================================
[[gnu::noinline, gnu::aligned(64)]] void RseqLaneCore::init(
    std::size_t cap, bool multi_consumer) {
  lane_cap = cap;
  tls_slot = alloc_queue_tls_slot();
  lane_buf = aligned_alloc_uninit<std::uint64_t>(kMaxLaneCount * cap);
  rich_turn_base = nullptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 0U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxLaneCount; ++i) {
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
  tls_slot = alloc_queue_tls_slot();
  lane_buf = nullptr;
  rich_turn_base = base_turn_ptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 1U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  init_rich_lane_turns(base_turn_ptr, 0U, cap);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxLaneCount; ++i) {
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

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t find_cam15_slot_atomic(
    const std::uint16_t* cam, std::uint16_t target) noexcept {
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= kMaxLaneCount; ++s) {
    if (__atomic_load_n(&cam[s], __ATOMIC_ACQUIRE) == target) {
      return s;
    }
  }
  return 0U;
}

}  // namespace

[[gnu::noinline, gnu::aligned(64)]] int RseqLaneCore::refresh_push_state_slow(
    std::uint32_t sm1) noexcept {
  const std::int32_t cpu = ArchBackend::current_cpu();
  if (cpu >= 0 && cpu < kMaxTrackedQueueCpus && sm1 < kMaxLaneCount) {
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
  if (!is_rseq_membarrier_ready()) [[unlikely]] {
    return -1;
  }
  const std::int32_t cpu = ArchBackend::current_cpu();
  if (cpu < 0 || cpu >= kMaxTrackedQueueCpus) {
    return -1;
  }
  const auto target = static_cast<std::uint16_t>(cpu + 1);
  const std::uint32_t existing =
      find_cam15_slot_atomic(prod_cam.data(), target);
  if (existing != 0U) {
    set_rseq_prod_slot_m1(tls_slot, existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (num_prod.load(std::memory_order_relaxed) >= kMaxLaneCount) {
    return -1;
  }
  const ColdSpinGuard guard(cam_lock);
  THETA_SCALAR_LOOP
  for (std::uint8_t s = 1; s <= kMaxLaneCount; ++s) {
    if (__atomic_load_n(&prod_cam[s], __ATOMIC_RELAXED) == target) {
      set_rseq_prod_slot_m1(tls_slot, s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  const std::uint32_t n = num_prod.load(std::memory_order_relaxed);
  if (n >= kMaxLaneCount) {
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    init_rich_lane_turns(rich_turn_base, idx, lane_cap);
    rich_lane_init_mask |= bit;
  }
  if (s > high_water_prod.load(std::memory_order_relaxed)) {
    high_water_prod.store(s, std::memory_order_release);
  }
  __atomic_store_n(&prod_cam[s], target, __ATOMIC_RELEASE);
  num_prod.store(s, std::memory_order_release);
  set_rseq_prod_slot_m1(tls_slot, idx);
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
      num_prod.load(std::memory_order_relaxed) == kMaxLaneCount) {
    std::uint16_t zero = 0U;
#if THETA_ARCH_X86_64
    // WHY ASM: (c) >= 15% compiler codegen gap (`lcp_stall`) — materializes `0`
    // in a GPR (`xor eax, eax; mov [dst], ax`) instead of `66 c7` (`movw $0`).
    asm("" : "+r"(zero));
#endif
    THETA_SCALAR_LOOP
    for (std::size_t s = 0U; s <= kMaxLaneCount; ++s) {
      __atomic_store_n(&prod_cam[s], zero, __ATOMIC_RELEASE);
    }
    if (asymmetric_membarrier_rseq_expedited()) [[likely]] {
      num_prod.store(0U, std::memory_order_release);
    }
  }
  last_recycle_tail_sum = tail_sum;
  cam_lock.unlock();
}

[[gnu::noinline, gnu::aligned(64)]] int
RseqLaneCore::resolve_or_assign_cons_slot_slow() noexcept {
  if (!is_rseq_membarrier_ready()) [[unlikely]] {
    return -1;
  }
  const std::int32_t cpu = ArchBackend::current_cpu();
  if (cpu < 0 || cpu >= kMaxTrackedQueueCpus) {
    return -1;
  }
  const auto target = static_cast<std::uint16_t>(cpu + 1);
  const std::uint32_t existing =
      find_cam15_slot_atomic(cons_cam.data(), target);
  if (existing != 0U) {
    set_rseq_cons_slot_m1(tls_slot, existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (num_cons.load(std::memory_order_relaxed) >= kMaxLaneCount) {
    return -1;
  }
  const ColdSpinGuard guard(cam_lock);
  THETA_SCALAR_LOOP
  for (std::uint8_t s = 1; s <= kMaxLaneCount; ++s) {
    if (__atomic_load_n(&cons_cam[s], __ATOMIC_RELAXED) == target) {
      set_rseq_cons_slot_m1(tls_slot, s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  const std::uint32_t n = num_cons.load(std::memory_order_relaxed);
  if (n >= kMaxLaneCount) {
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    init_rich_lane_turns(rich_turn_base, idx, lane_cap);
    rich_lane_init_mask |= bit;
  }
  __atomic_store_n(&cons_cam[s], target, __ATOMIC_RELEASE);
  num_cons.store(s, std::memory_order_release);
  set_rseq_cons_slot_m1(tls_slot, idx);
  g_steal_cursor = idx + 1U;
  return static_cast<int>(idx);
}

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
      if (__atomic_load_n(&m.cons_exclusive, __ATOMIC_ACQUIRE) != 0U &&
          self_target != 0U &&
          __atomic_load_n(&cons_cam[idx + 1U], __ATOMIC_RELAXED) ==
              self_target) {
        set_rseq_cons_slot_m1(tls_slot, idx);
        return {0U, -1};
      }
      const ColdSpinGuard guard(cam_lock);
      if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_RELAXED) == 0U) {
        __atomic_store_n(&m.cons_exclusive, std::uint8_t{0}, __ATOMIC_SEQ_CST);
        const std::uint16_t owner_target =
            __atomic_load_n(&cons_cam[idx + 1U], __ATOMIC_ACQUIRE);
        const bool fenced = (owner_target == 0U) ||
                            asymmetric_membarrier_rseq_cpu(
                                static_cast<std::int32_t>(owner_target) - 1);
        if (!fenced) [[unlikely]] {
          continue;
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
        set_rseq_cons_slot_m1(tls_slot, idx);
        return -1;
      }
      const ColdSpinGuard guard(cam_lock);
      if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_RELAXED) == 0U) {
        __atomic_store_n(&m.cons_exclusive, std::uint8_t{0}, __ATOMIC_SEQ_CST);
        const std::uint16_t owner_target =
            __atomic_load_n(&cons_cam[idx + 1U], __ATOMIC_ACQUIRE);
        const bool fenced = (owner_target == 0U) ||
                            asymmetric_membarrier_rseq_cpu(
                                static_cast<std::int32_t>(owner_target) - 1);
        if (!fenced) [[unlikely]] {
          continue;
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

[[gnu::noinline, gnu::aligned(64)]] WordHomePopResult
try_pop_word_mc_shared_lane(RseqLaneCore& core, std::uint32_t sm1,
                            AsymmetricParkLot& prod_pk) noexcept {
  LaneMeta& m = core.meta[sm1];
  if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_ACQUIRE) == 0U)
      [[unlikely]] {
    return {0U, -1};
  }
  std::uint64_t h = __atomic_load_n(&m.head, __ATOMIC_ACQUIRE);
  std::uint64_t tc = __atomic_load_n(&m.tail_cache, __ATOMIC_ACQUIRE);
  if (h >= tc) {
    tc = __atomic_load_n(&m.tail, __ATOMIC_ACQUIRE);
    if (h >= tc) {
      if (sm1 == 0U &&
          core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
          core.overflow_ops.load(std::memory_order_acquire) == 0U) {
        return {0U, 0};
      }
      return {0U, -1};
    }
    __atomic_store_n(&m.tail_cache, tc, __ATOMIC_RELEASE);
  }
  const std::uint64_t val =
      __atomic_load_n(&m.data_cons[h & m.mask_cons], __ATOMIC_RELAXED);
  if (__atomic_compare_exchange_n(&m.head, &h, h + 1U, true, __ATOMIC_ACQ_REL,
                                  __ATOMIC_ACQUIRE)) [[likely]] {
    prod_pk.notify_if_waiters();
    return {val, 1};
  }
  return {0U, -1};
}

[[gnu::noinline, gnu::aligned(64)]] RichSlotClaim try_claim_rich_mc_shared_lane(
    RseqLaneCore& core, std::uint32_t sm1) noexcept {
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  LaneMeta& m = core.meta[sm1];
  if (__atomic_load_n(&m.cons_steal_ready, __ATOMIC_ACQUIRE) == 0U)
      [[unlikely]] {
    return {0U, -3};
  }
  std::uint64_t h = __atomic_load_n(&m.head, __ATOMIC_ACQUIRE);
  const std::size_t off =
      static_cast<std::size_t>(h & m.mask_cons) * kU64PerTurnLine;
  if (__atomic_load_n(&m.data_cons[off], __ATOMIC_ACQUIRE) !=
      (h * 2ULL) + 1ULL) {
    if (sm1 == 0U &&
        core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
        core.overflow_ops.load(std::memory_order_acquire) == 0U) {
      return {0U, -1};
    }
    return {0U, -3};
  }
  if (__atomic_compare_exchange_n(&m.head, &h, h + 1U, true, __ATOMIC_ACQ_REL,
                                  __ATOMIC_ACQUIRE)) [[likely]] {
    return {h, static_cast<std::int32_t>(sm1)};
  }
  return {0U, -3};
}

[[gnu::noinline, gnu::aligned(64)]] RseqPushResult try_push_word_rseq_slow(
    RseqLaneCore& core, AsymmetricParkLot& cons_pk, std::uint64_t val,
    int initial_rc) noexcept {
#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND && !THETA_QUEUE_SANITIZED
  if (initial_rc == 0) {
    const std::uint32_t sm1 = get_rseq_prod_slot_m1(core.tls_slot);
    const int st = core.refresh_push_state_slow(sm1);
    if (st == 0) {
      return RseqPushResult::Full;
    }
    if (st > 0) {
      const int rc = ArchAsmBackend::try_push_word_once(core, sm1, val);
      if (rc > 0) {
        cons_pk.notify_if_waiters();
        return RseqPushResult::Pushed;
      }
      if (rc == 0) {
        return RseqPushResult::Full;
      }
    }
  }
  for (int tries = 0; tries < 4; ++tries) {
    const int resolved = core.resolve_or_assign_prod_slot_slow();
    if (resolved < 0) {
      return RseqPushResult::Overflow;
    }
    const auto sm1 = static_cast<std::uint32_t>(resolved);
    int rc = ArchAsmBackend::try_push_word_once(core, sm1, val);
    if (rc > 0) {
      cons_pk.notify_if_waiters();
      return RseqPushResult::Pushed;
    }
    if (rc == 0) {
      const int st = core.refresh_push_state_slow(sm1);
      if (st == 0) {
        return RseqPushResult::Full;
      }
      if (st > 0) {
        rc = ArchAsmBackend::try_push_word_once(core, sm1, val);
        if (rc > 0) {
          cons_pk.notify_if_waiters();
          return RseqPushResult::Pushed;
        }
        if (rc == 0) {
          return RseqPushResult::Full;
        }
      }
    }
  }
#else
  (void)core;
  (void)cons_pk;
  (void)val;
  (void)initial_rc;
#endif
  return RseqPushResult::Overflow;
}

[[gnu::noinline, gnu::aligned(64)]] WordHomePopResult try_pop_word_mc_miss_slow(
    RseqLaneCore& core, AsymmetricParkLot& prod_pk) noexcept {
#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND && !THETA_QUEUE_SANITIZED
  for (int tries = 0; tries < 3; ++tries) {
    const int resolved = core.resolve_or_assign_cons_slot_slow();
    if (resolved < 0) {
      return {0U, -1};
    }
    const auto sm1 = static_cast<std::uint32_t>(resolved);
    std::uint64_t val = 0;
    const int rc = ArchAsmBackend::try_pop_word_mc_once(core, sm1, val);
    if (rc > 0) {
      prod_pk.notify_if_waiters();
      return {val, 1};
    }
    if (rc == 0) {
      if (sm1 == 0U &&
          core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
          core.overflow_ops.load(std::memory_order_acquire) == 0U) {
        return {0U, 0};
      }
      return {0U, -1};
    }
    if (rc == -2) {
      return try_pop_word_mc_shared_lane(core, sm1, prod_pk);
    }
  }
#else
  (void)core;
  (void)prod_pk;
#endif
  return {0U, -1};
}

[[gnu::noinline, gnu::aligned(64)]] RichSlotClaim
try_reserve_rich_slot_rseq_slow(RseqLaneCore& core) noexcept {
#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND && !THETA_QUEUE_SANITIZED
  for (int tries = 0; tries < 4; ++tries) {
    const int resolved = core.resolve_or_assign_prod_slot_slow();
    if (resolved < 0) {
      return {0U, -2};
    }
    const RichSlotClaim claim = ArchAsmBackend::try_reserve_rich_once(
        core, static_cast<std::uint32_t>(resolved));
    if (claim.lane >= -1) {
      return claim;
    }
  }
#else
  (void)core;
#endif
  return {0U, -2};
}

[[gnu::noinline, gnu::aligned(64)]] RichSlotClaim
try_claim_rich_pop_mc_miss_slow(RseqLaneCore& core) noexcept {
#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND && !THETA_QUEUE_SANITIZED
  for (int tries = 0; tries < 3; ++tries) {
    const int resolved = core.resolve_or_assign_cons_slot_slow();
    if (resolved < 0) {
      return {0U, -3};
    }
    const auto sm1 = static_cast<std::uint32_t>(resolved);
    const RichSlotClaim claim =
        ArchAsmBackend::try_claim_rich_pop_mc_once(core, sm1);
    if (claim.lane >= 0) {
      return claim;
    }
    if (claim.lane == -1) {
      if (sm1 == 0U &&
          core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
          core.overflow_ops.load(std::memory_order_acquire) == 0U) {
        return {0U, -1};
      }
      return {0U, -3};
    }
    if (claim.lane == -3) {
      return try_claim_rich_mc_shared_lane(core, sm1);
    }
  }
#else
  (void)core;
#endif
  return {0U, -3};
}

// ============================================================================
// Portable 64-Bit Thread-Token Registry & Multi-Lane Core (`0` ABA Ever)
// ============================================================================
namespace {

struct alignas(64) PortableThreadSlot {
  ColdSpinLock lifecycle_lock{};
  std::atomic<std::uint64_t> live_token{0U};
};

constinit std::array<PortableThreadSlot, kMaxPortableThreads>
    g_portable_threads{};
constinit std::atomic<std::uint32_t> g_next_slot_hint{0U};
constinit std::atomic<std::uint64_t> g_next_portable_token_gen{1U};
alignas(kHardwareDestructiveInterferenceSize) constinit std::atomic<
    std::uint64_t> g_portable_thread_exits{1U};

void release_portable_thread_slot(std::uint32_t slot_idx) noexcept {
  g_portable_queue_tls.token = 0U;
  g_portable_queue_tls.flags |= kPortableTlsThreadExitedBit;
  if (slot_idx < kMaxPortableThreads) {
    PortableThreadSlot& slot = g_portable_threads[slot_idx];
    const ColdSpinGuard guard(slot.lifecycle_lock);
    slot.live_token.store(0U, std::memory_order_release);
    g_portable_thread_exits.fetch_add(1U, std::memory_order_release);
  }
}

#if THETA_QUEUE_HAS_PTHREAD_KEY
pthread_key_t g_portable_exit_key{};
constinit std::atomic<std::uint32_t> g_portable_exit_key_state{0U};
constinit ColdSpinLock g_portable_exit_key_lock{};

void on_portable_pthread_exit(void* arg) noexcept {
  const auto packed = reinterpret_cast<std::uintptr_t>(arg);
  if (packed > 0U) {
    release_portable_thread_slot(static_cast<std::uint32_t>(packed - 1U));
  }
}

THETA_FORCE_INLINE void register_thread_exit_cleanup(
    std::uint32_t slot_idx) noexcept {
  std::uint32_t st = g_portable_exit_key_state.load(std::memory_order_acquire);
  if (st == 0U) [[unlikely]] {
    const ColdSpinGuard guard(g_portable_exit_key_lock);
    st = g_portable_exit_key_state.load(std::memory_order_relaxed);
    if (st == 0U) {
      const bool ok = (::pthread_key_create(&g_portable_exit_key,
                                            &on_portable_pthread_exit) == 0);
      st = ok ? 1U : 2U;
      g_portable_exit_key_state.store(st, std::memory_order_release);
    }
  }
  if (st == 1U) [[likely]] {
    (void)::pthread_setspecific(
        g_portable_exit_key,
        reinterpret_cast<void*>(static_cast<std::uintptr_t>(slot_idx + 1U)));
  }
}
#else
struct PortableThreadExitCleaner {
  std::uint32_t slot_idx{0U};
  bool armed{false};

  ~PortableThreadExitCleaner() noexcept {
    if (armed) {
      release_portable_thread_slot(slot_idx);
      armed = false;
    }
  }
};

thread_local PortableThreadExitCleaner g_portable_exit_cleaner{};

THETA_FORCE_INLINE void register_thread_exit_cleanup(
    std::uint32_t slot_idx) noexcept {
  g_portable_exit_cleaner.slot_idx = slot_idx;
  g_portable_exit_cleaner.armed = true;
}
#endif

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t find_cam15_slot_atomic(
    const std::array<std::atomic<std::uint64_t>, 16>& cam, std::uint32_t count,
    std::uint64_t target) noexcept {
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= count; ++s) {
    if (cam[s].load(std::memory_order_acquire) == target) {
      return s;
    }
  }
  return 0U;
}

[[nodiscard]] THETA_FORCE_INLINE bool is_token_permanently_exited(
    std::uint64_t old_tok) noexcept {
  if (old_tok == 0U) {
    return true;
  }
  const std::uint32_t idx = static_cast<std::uint32_t>(old_tok) & 511U;
  PortableThreadSlot& slot = g_portable_threads[idx];
  if (slot.live_token.load(std::memory_order_acquire) == old_tok) {
    return false;
  }
  const ColdSpinGuard guard(slot.lifecycle_lock);
  return slot.live_token.load(std::memory_order_relaxed) != old_tok;
}

}  // namespace

[[gnu::noinline, gnu::aligned(64)]] std::uint64_t
ensure_portable_thread_token_slow() noexcept {
  if ((g_portable_queue_tls.flags & kPortableTlsThreadExitedBit) != 0U)
      [[unlikely]] {
    return 0U;
  }
  if (g_portable_queue_tls.token != 0U) {
    return g_portable_queue_tls.token;
  }
  if ((g_portable_queue_tls.flags & kPortableTlsInitAttemptedBit) != 0U)
      [[unlikely]] {
    return 0U;
  }
  g_portable_queue_tls.flags |= kPortableTlsInitAttemptedBit;
  const std::uint32_t start =
      g_next_slot_hint.fetch_add(1U, std::memory_order_relaxed);
  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < kMaxPortableThreads; ++step) {
    const std::uint32_t idx = (start + step) & (kMaxPortableThreads - 1U);
    PortableThreadSlot& slot = g_portable_threads[idx];
    if (slot.live_token.load(std::memory_order_relaxed) != 0U) {
      continue;
    }
    const ColdSpinGuard guard(slot.lifecycle_lock);
    if (slot.live_token.load(std::memory_order_relaxed) != 0U) {
      continue;
    }
    const std::uint64_t gen =
        g_next_portable_token_gen.fetch_add(1U, std::memory_order_relaxed);
    const std::uint64_t tok = (gen << 9U) | static_cast<std::uint64_t>(idx);
    slot.live_token.store(tok, std::memory_order_release);
    g_portable_queue_tls.token = tok;
    g_portable_queue_tls.steal_cursor = idx & 15U;
    register_thread_exit_cleanup(idx);
    return tok;
  }
  return 0U;
}

[[gnu::noinline, gnu::aligned(64)]] void PortableLaneCore::init(
    std::size_t cap, bool /*multi_consumer*/) {
  lane_cap = cap;
  tls_slot = alloc_queue_tls_slot();
  const std::size_t total = kMaxLaneCount * cap;
  lane_buf = aligned_alloc_uninit<std::uint64_t>(total);
  for (std::size_t i = 0; i < total; ++i) {
    std::construct_at(&lane_buf[i], std::uint64_t{0});
  }
  rich_turn_base = nullptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 0U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxLaneCount; ++i) {
    meta[i].data_prod = lane_buf + (i * cap);
    meta[i].cap_prod = cap;
    meta[i].mask_prod = m;
    meta[i].data_cons = lane_buf + (i * cap);
    meta[i].mask_cons = m;
  }
}

[[gnu::noinline, gnu::aligned(64)]] void PortableLaneCore::init_rich_turns(
    std::size_t cap, bool /*multi_consumer*/,
    std::uint64_t* base_turn_ptr) noexcept {
  lane_cap = cap;
  tls_slot = alloc_queue_tls_slot();
  lane_buf = nullptr;
  rich_turn_base = base_turn_ptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 1U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  init_rich_lane_turns(base_turn_ptr, 0U, cap);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxLaneCount; ++i) {
    std::uint64_t* const lt = base_turn_ptr + (i * cap * kU64PerTurnLine);
    meta[i].data_prod = lt;
    meta[i].cap_prod = cap;
    meta[i].mask_prod = m;
    meta[i].data_cons = lt;
    meta[i].mask_cons = m;
  }
}

[[gnu::noinline, gnu::aligned(64)]] void PortableLaneCore::destroy() noexcept {
  aligned_free_uninit(lane_buf);
  lane_buf = nullptr;
  rich_turn_base = nullptr;
  lane_cap = 0U;
}

[[gnu::noinline, gnu::aligned(64)]] std::size_t PortableLaneCore::approx_size()
    const noexcept {
  std::size_t total = 0U;
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < hw; ++i) {
    const std::uint64_t h = std::atomic_ref<const std::uint64_t>(meta[i].head)
                                .load(std::memory_order_acquire);
    const std::uint64_t t = std::atomic_ref<const std::uint64_t>(meta[i].tail)
                                .load(std::memory_order_acquire);
    if (t > h) {
      const auto d = static_cast<std::size_t>(t - h);
      total += (d < lane_cap ? d : lane_cap);
    }
  }
  return total;
}

[[gnu::noinline, gnu::aligned(64)]] int
PortableLaneCore::resolve_or_assign_prod_slot_slow() noexcept {
  const std::uint64_t tok = current_portable_token();
  if (tok == 0U) [[unlikely]] {
    return -1;
  }
  const std::size_t h_idx = tls_slot & kQueueTlsHintMask;
  const std::uint32_t n_fast = num_prod.load(std::memory_order_acquire);
  const std::uint32_t existing = find_cam15_slot_atomic(prod_cam, n_fast, tok);
  if (existing != 0U) {
    g_portable_queue_tls.prod_sm1[h_idx] =
        static_cast<std::uint8_t>(existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (n_fast >= kMaxLaneCount &&
      prod_full_exit_epoch.load(std::memory_order_acquire) ==
          g_portable_thread_exits.load(std::memory_order_acquire)) {
    return -1;
  }

  const ColdSpinGuard guard(cam_lock);
  const std::uint64_t exit_ep =
      g_portable_thread_exits.load(std::memory_order_acquire);
  const std::uint32_t n = num_prod.load(std::memory_order_relaxed);
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (prod_cam[s].load(std::memory_order_relaxed) == tok) {
      g_portable_queue_tls.prod_sm1[h_idx] = static_cast<std::uint8_t>(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (is_token_permanently_exited(
            prod_cam[s].load(std::memory_order_relaxed))) {
      prod_cam[s].store(tok, std::memory_order_release);
      g_portable_queue_tls.prod_sm1[h_idx] = static_cast<std::uint8_t>(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  if (n >= kMaxLaneCount) {
    prod_full_exit_epoch.store(exit_ep, std::memory_order_release);
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    init_rich_lane_turns(rich_turn_base, idx, lane_cap);
    rich_lane_init_mask |= bit;
  }
  if (s > high_water_prod.load(std::memory_order_relaxed)) {
    high_water_prod.store(s, std::memory_order_release);
  }
  prod_cam[s].store(tok, std::memory_order_release);
  num_prod.store(s, std::memory_order_release);
  g_portable_queue_tls.prod_sm1[h_idx] = static_cast<std::uint8_t>(idx);
  return static_cast<int>(idx);
}

[[gnu::noinline, gnu::aligned(64)]] int
PortableLaneCore::resolve_or_assign_cons_slot_slow() noexcept {
  const std::uint64_t tok = current_portable_token();
  if (tok == 0U) [[unlikely]] {
    return -1;
  }
  const std::size_t h_idx = tls_slot & kQueueTlsHintMask;
  const std::uint32_t n_fast = num_cons.load(std::memory_order_acquire);
  const std::uint32_t existing = find_cam15_slot_atomic(cons_cam, n_fast, tok);
  if (existing != 0U) {
    g_portable_queue_tls.cons_sm1[h_idx] =
        static_cast<std::uint8_t>(existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (n_fast >= kMaxLaneCount &&
      cons_full_exit_epoch.load(std::memory_order_acquire) ==
          g_portable_thread_exits.load(std::memory_order_acquire)) {
    return -1;
  }

  const ColdSpinGuard guard(cam_lock);
  const std::uint64_t exit_ep =
      g_portable_thread_exits.load(std::memory_order_acquire);
  const std::uint32_t n = num_cons.load(std::memory_order_relaxed);
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (cons_cam[s].load(std::memory_order_relaxed) == tok) {
      g_portable_queue_tls.cons_sm1[h_idx] = static_cast<std::uint8_t>(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (is_token_permanently_exited(
            cons_cam[s].load(std::memory_order_relaxed))) {
      const std::uint32_t idx = s - 1U;
      cons_cam[s].store(tok, std::memory_order_release);
      g_portable_queue_tls.cons_sm1[h_idx] = static_cast<std::uint8_t>(idx);
      g_portable_queue_tls.steal_cursor = idx + 1U;
      return static_cast<int>(idx);
    }
  }
  if (n >= kMaxLaneCount) {
    cons_full_exit_epoch.store(exit_ep, std::memory_order_release);
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    init_rich_lane_turns(rich_turn_base, idx, lane_cap);
    rich_lane_init_mask |= bit;
  }
  cons_cam[s].store(tok, std::memory_order_release);
  num_cons.store(s, std::memory_order_release);
  g_portable_queue_tls.cons_sm1[h_idx] = static_cast<std::uint8_t>(idx);
  g_portable_queue_tls.steal_cursor = idx + 1U;
  return static_cast<int>(idx);
}

[[gnu::noinline, gnu::aligned(64)]] WordStealResult
PortableLaneCore::try_steal_lane_word_slow() noexcept {
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  std::uint32_t idx = wrap_lane_index(g_portable_queue_tls.steal_cursor, hw);
  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < hw;
       ++step, idx = step_lane_index(idx, hw)) {
    LaneMeta& m = meta[idx];
    std::uint64_t h =
        std::atomic_ref<std::uint64_t>(m.head).load(std::memory_order_acquire);
    for (;;) {
      const std::uint64_t t = std::atomic_ref<std::uint64_t>(m.tail).load(
          std::memory_order_acquire);
      if (h >= t) {
        break;
      }
      const std::uint64_t val =
          std::atomic_ref<std::uint64_t>(m.data_cons[h & m.mask_cons])
              .load(std::memory_order_relaxed);
      if (std::atomic_ref<std::uint64_t>(m.head).compare_exchange_weak(
              h, h + 1U, std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        g_portable_queue_tls.steal_cursor = idx;
        return {val, 1};
      }
    }
  }
  return {0U, 0};
}

[[gnu::noinline, gnu::aligned(64)]] int
PortableLaneCore::try_steal_rich_slot_slow(std::uint32_t& out_lane,
                                           std::uint64_t& out_ticket) noexcept {
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  std::uint32_t idx = wrap_lane_index(g_portable_queue_tls.steal_cursor, hw);
  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < hw;
       ++step, idx = step_lane_index(idx, hw)) {
    LaneMeta& m = meta[idx];
    std::uint64_t h =
        std::atomic_ref<std::uint64_t>(m.head).load(std::memory_order_acquire);
    for (;;) {
      const std::size_t off =
          static_cast<std::size_t>(h & m.mask_cons) * kU64PerTurnLine;
      if (std::atomic_ref<std::uint64_t>(m.data_cons[off])
              .load(std::memory_order_acquire) != (h * 2ULL) + 1ULL) {
        break;
      }
      if (std::atomic_ref<std::uint64_t>(m.head).compare_exchange_weak(
              h, h + 1U, std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        out_lane = idx;
        out_ticket = h;
        g_portable_queue_tls.steal_cursor = idx;
        return 1;
      }
    }
  }
  return 0;
}

[[gnu::noinline, gnu::aligned(64)]] RseqPushResult try_push_word_portable_slow(
    PortableLaneCore& core, PortableAsymmetricParkLot& cons_pk,
    std::uint64_t val) noexcept {
  const int resolved = core.resolve_or_assign_prod_slot_slow();
  if (resolved < 0) {
    return RseqPushResult::Overflow;
  }
  const auto sm1 = static_cast<std::uint32_t>(resolved);
  LaneMeta& m = core.meta[sm1];
  const std::uint64_t cur_t =
      std::atomic_ref<std::uint64_t>(m.tail).load(std::memory_order_relaxed);
  std::uint64_t hc = std::atomic_ref<std::uint64_t>(m.head_cache)
                         .load(std::memory_order_relaxed);
  if (cur_t - hc >= m.cap_prod) {
    hc = std::atomic_ref<std::uint64_t>(m.head).load(std::memory_order_acquire);
    std::atomic_ref<std::uint64_t>(m.head_cache)
        .store(hc, std::memory_order_relaxed);
    if (cur_t - hc >= m.cap_prod) {
      return RseqPushResult::Full;
    }
  }
  std::atomic_ref<std::uint64_t>(m.data_prod[cur_t & m.mask_prod])
      .store(val, std::memory_order_relaxed);
  std::atomic_ref<std::uint64_t>(m.tail).store(cur_t + 1U,
                                               std::memory_order_release);
  cons_pk.notify_if_waiters();
  return RseqPushResult::Pushed;
}

[[gnu::noinline, gnu::aligned(64)]] WordHomePopResult
try_pop_word_mc_portable_miss_slow(
    PortableLaneCore& core, PortableAsymmetricParkLot& prod_pk) noexcept {
  const int resolved = core.resolve_or_assign_cons_slot_slow();
  if (resolved >= 0) {
    const auto sm1 = static_cast<std::uint32_t>(resolved);
    LaneMeta& m = core.meta[sm1];
    std::uint64_t h =
        std::atomic_ref<std::uint64_t>(m.head).load(std::memory_order_acquire);
    for (;;) {
      const std::uint64_t t = std::atomic_ref<std::uint64_t>(m.tail).load(
          std::memory_order_acquire);
      if (h >= t) {
        if (sm1 == 0U &&
            core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
            core.overflow_ops.load(std::memory_order_acquire) == 0U) {
          return {0U, 0};
        }
        break;
      }
      std::atomic_ref<std::uint64_t>(m.tail_cache)
          .store(t, std::memory_order_release);
      const std::uint64_t val =
          std::atomic_ref<std::uint64_t>(m.data_cons[h & m.mask_cons])
              .load(std::memory_order_relaxed);
      if (std::atomic_ref<std::uint64_t>(m.head).compare_exchange_weak(
              h, h + 1U, std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        prod_pk.notify_if_waiters();
        return {val, 1};
      }
    }
  }
  return {0U, -1};
}

[[gnu::noinline, gnu::aligned(64)]] RichSlotClaim
try_reserve_rich_slot_portable_slow(PortableLaneCore& core) noexcept {
  const int resolved = core.resolve_or_assign_prod_slot_slow();
  if (resolved < 0) {
    return {0U, -2};
  }
  constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
  const auto sm1 = static_cast<std::uint32_t>(resolved);
  LaneMeta& m = core.meta[sm1];
  const std::uint64_t cur_t =
      std::atomic_ref<std::uint64_t>(m.tail).load(std::memory_order_relaxed);
  const std::size_t off =
      static_cast<std::size_t>(cur_t & m.mask_prod) * kU64PerTurnLine;
  if (std::atomic_ref<std::uint64_t>(m.data_prod[off])
          .load(std::memory_order_acquire) != (cur_t * 2ULL)) {
    return {0U, -1};
  }
  std::atomic_ref<std::uint64_t>(m.tail).store(cur_t + 1U,
                                               std::memory_order_release);
  return {cur_t, static_cast<std::int32_t>(sm1)};
}

[[gnu::noinline, gnu::aligned(64)]] RichSlotClaim
try_claim_rich_pop_mc_portable_miss_slow(PortableLaneCore& core) noexcept {
  const int resolved = core.resolve_or_assign_cons_slot_slow();
  if (resolved >= 0) {
    constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
    const auto sm1 = static_cast<std::uint32_t>(resolved);
    LaneMeta& m = core.meta[sm1];
    std::uint64_t h =
        std::atomic_ref<std::uint64_t>(m.head).load(std::memory_order_acquire);
    for (;;) {
      const std::size_t off =
          static_cast<std::size_t>(h & m.mask_cons) * kU64PerTurnLine;
      if (std::atomic_ref<std::uint64_t>(m.data_cons[off])
              .load(std::memory_order_acquire) != (h * 2ULL) + 1ULL) {
        if (sm1 == 0U &&
            core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
            core.overflow_ops.load(std::memory_order_acquire) == 0U) {
          return {0U, -1};
        }
        break;
      }
      if (std::atomic_ref<std::uint64_t>(m.head).compare_exchange_weak(
              h, h + 1U, std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        return {h, static_cast<std::int32_t>(sm1)};
      }
    }
  }
  return {0U, -3};
}

}  // namespace theta::queue::detail
