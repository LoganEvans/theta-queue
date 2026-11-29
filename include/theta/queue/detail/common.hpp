// FILENAME: include/theta/queue/detail/common.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <theta/arch.hpp>
#include <type_traits>
#include <utility>

#if THETA_TSAN_ENABLED || THETA_ASAN_ENABLED
#define THETA_QUEUE_SANITIZED 1
#else
#define THETA_QUEUE_SANITIZED 0
#endif

#if defined(__clang__)
#define THETA_QUEUE_CAPABILITY(x) __attribute__((capability(x)))
#define THETA_QUEUE_SCOPED_LOCKABLE __attribute__((scoped_lockable))
#define THETA_QUEUE_ACQUIRE(...) \
  __attribute__((acquire_capability(__VA_ARGS__)))
#define THETA_QUEUE_RELEASE(...) \
  __attribute__((release_capability(__VA_ARGS__)))
#define THETA_QUEUE_TRY_ACQUIRE(...) \
  __attribute__((try_acquire_capability(__VA_ARGS__)))
#define THETA_QUEUE_GUARDED_BY(x) __attribute__((guarded_by(x)))
#else
#define THETA_QUEUE_CAPABILITY(x)
#define THETA_QUEUE_SCOPED_LOCKABLE
#define THETA_QUEUE_ACQUIRE(...)
#define THETA_QUEUE_RELEASE(...)
#define THETA_QUEUE_TRY_ACQUIRE(...)
#define THETA_QUEUE_GUARDED_BY(x)
#endif

namespace theta {

inline constexpr std::size_t kHardwareConstructiveInterferenceSize =
    arch::kCacheLineBytes;
inline constexpr std::size_t kHardwareDestructiveInterferenceSize =
    2U * arch::kCacheLineBytes;

namespace queue::detail {

struct QueueTestPeer;

template <typename T>
inline constexpr bool kIsAlwaysLockFreeAtomic = false;

template <typename T>
  requires(std::is_trivially_copyable_v<T>)
inline constexpr bool kIsAlwaysLockFreeAtomic<std::atomic<T>> =
    std::atomic<T>::is_always_lock_free;

template <typename T>
inline constexpr bool kCanBeAtomic = kIsAlwaysLockFreeAtomic<std::atomic<T>>;

// Cold OS & barrier helpers implemented in `src/queue.cpp`.
[[nodiscard]] std::int32_t current_cpu_os_fallback() noexcept;
bool asymmetric_membarrier_expedited() noexcept;
bool asymmetric_membarrier_rseq_expedited() noexcept;
bool asymmetric_membarrier_rseq_cpu(std::int32_t target_cpu) noexcept;
#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED
[[gnu::visibility("hidden")]] extern std::atomic<std::uint8_t>
    g_x86_has_waitpkg;
[[nodiscard]] bool spin_turn_waitpkg(const std::atomic<std::uint64_t>& turn,
                                     std::uint64_t expected) noexcept;
#endif

// Cache-line-friendly TTAS spinlock used only on cold 1-in-N slab/lane
// maintenance paths so `theta-queue` remains zero-external-dependency.
class THETA_QUEUE_CAPABILITY("mutex") ColdSpinLock {
 public:
  THETA_FORCE_INLINE void lock() noexcept THETA_QUEUE_ACQUIRE() {
    while (flag_.exchange(1U, std::memory_order_acquire) != 0U) [[unlikely]] {
      while (flag_.load(std::memory_order_relaxed) != 0U) {
        ::theta::arch::cpu_relax();
      }
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE bool try_lock() noexcept
      THETA_QUEUE_TRY_ACQUIRE(true) {
    return flag_.load(std::memory_order_relaxed) == 0U &&
           flag_.exchange(1U, std::memory_order_acquire) == 0U;
  }

  THETA_FORCE_INLINE void unlock() noexcept THETA_QUEUE_RELEASE() {
    flag_.store(0U, std::memory_order_release);
  }

 private:
  std::atomic<std::uint32_t> flag_{0};
};

class THETA_QUEUE_SCOPED_LOCKABLE ColdSpinGuard {
 public:
  explicit THETA_FORCE_INLINE ColdSpinGuard(ColdSpinLock& lk) noexcept
      THETA_QUEUE_ACQUIRE(lk)
      : lk_(lk) {
    lk_.lock();
  }

  THETA_FORCE_INLINE ~ColdSpinGuard() noexcept THETA_QUEUE_RELEASE() {
    lk_.unlock();
  }

  ColdSpinGuard(const ColdSpinGuard&) = delete;
  ColdSpinGuard& operator=(const ColdSpinGuard&) = delete;

 private:
  ColdSpinLock& lk_;
};

struct alignas(kHardwareConstructiveInterferenceSize) ParkStripe {
  std::atomic<std::uint32_t> waiters{0};
  std::atomic<std::uint32_t> needs_wake{0};
  std::atomic<std::uint32_t> epoch{0};
};

#if THETA_TSAN_ENABLED
inline constexpr std::memory_order kParkFastLoadOrder =
    std::memory_order_acquire;
#else
inline constexpr std::memory_order kParkFastLoadOrder =
    std::memory_order_relaxed;
#endif

THETA_FORCE_INLINE void park_store_load_fence() noexcept {
#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED && !defined(_WIN32)
  // WHY ASM: (b) Missing ISA/C++ construct — drains x86 Store Buffer + AMD
  // Zen 5 Write-Coalescing Buffer against a private L1D M-state stack red-zone
  // word (~4.8 ns vs ~14 ns pipeline-serializing `mfence`).
  asm volatile("lock orl $0, -8(%%rsp)" ::: "memory", "cc");
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

// Stage-1 ultra-low-latency spin (`stlf_micro_pause` on x86-64 covering
// ~220-280 ns without 64-140 cycle `pause` quantization; 1-cycle `yield` on
// AArch64 covering ~170-250 ns before Stage-2 `isb` avoids MSHR snoop flood).
inline constexpr int kFastSpinIters = ::theta::arch::kIsAarch64 ? 512 : 64;

// Stage-2 polite spin (`pause` on x86-64; ~8-10 ns `isb` on AArch64 -> ~4.5-5.5
// us total spin window, bridging cloud-mesh cross-core jitter without `futex`).
inline constexpr int kStripeTicketRelaxIters =
    ::theta::arch::kIsAarch64 ? 512
                              : (::theta::arch::kX86VendorAmd ? 224 : 160);

inline constexpr std::uint8_t kMaxParkSpinShift = 4U;

// Packed `sleep_state` / `fence_state` bits:
// - `kParkFenceArmedBit` (`1`): fast-path wakers issue `seq_cst` StoreLoad
//   fence before checking `needs_wake` / `unclaimed_waiters`.
// - `kParkFenceReadyBit` (`2`): set after `SYS_membarrier` completes so
//   concurrent sleepers wait on `activate_lock` until prior waker store buffers
//   have drained.
// - After `kParkDisarmSpinCatches` consecutive user-space spin catches with 0
//   active sleepers (`mode == 2`), `fence_state` disarms to `0` (`0` `mfence` /
//   `dmb ish` in steady state) and re-arms via `SYS_membarrier` only if a
//   thread actually sleeps again.
inline constexpr std::uint32_t kParkFenceArmedBit = 1U;
inline constexpr std::uint32_t kParkFenceReadyBit = 2U;
inline constexpr std::uint32_t kParkFenceBothBits =
    kParkFenceArmedBit | kParkFenceReadyBit;
inline constexpr std::uint32_t kParkOneSleeper = 4U;
inline constexpr std::uint32_t kParkDisarmSpinCatches = 64U;

// Adaptive polite spin budget (`shift` in `[0..4]` -> `~0.8 us .. ~13 us` on
// both x86 `pause` and AArch64 `isb`): stays at `kMaxParkSpinShift` while
// user-space spinning catches sub-11us arrivals (`0` `SYS_futex` syscalls), and
// decays step-by-step inside `src/queue.cpp` whenever `FUTEX_WAIT` sleeps past
// the spin window.
[[nodiscard]] THETA_FORCE_INLINE constexpr int park_relax_budget(
    std::uint8_t shift) noexcept {
  constexpr int kBase =
      ::theta::arch::kIsAarch64 ? 96 : (::theta::arch::kX86VendorAmd ? 36 : 24);
  const std::uint8_t clamped =
      shift <= kMaxParkSpinShift ? shift : kMaxParkSpinShift;
  return kBase << clamped;
}

template <typename P>
inline constexpr bool kPassPredByVal =
    std::is_trivially_copyable_v<std::remove_cvref_t<P>> &&
    (sizeof(std::remove_cvref_t<P>) <= 16U);

struct alignas(kHardwareDestructiveInterferenceSize) AsymmetricParkState {
  std::atomic<std::uint32_t> sleep_state{kParkFenceBothBits};
  std::atomic<std::uint32_t> needs_wake{0};
  std::atomic<std::uint32_t> epoch{0};
  std::atomic<std::uint32_t> mode{1};
  std::atomic<std::uint32_t> spin_shift{kMaxParkSpinShift};
  std::atomic<std::uint32_t> spin_catches{0};
  ColdSpinLock activate_lock;
};

// Compact 8-byte lazy 2-Tier eventcount handle:
// - Tier 1 (`state_ == nullptr`, default until a thread actually parks):
//   frameless pointer test (`0` `LOCK`s, `0` `StoreLoad` fences, `0` `asm`,
//   `0` heap allocs, and never escapes `&this` so unescaped local queues stay
//   100% SROA-promotable into registers).
// - Tier 2 (`state_ != nullptr`): hysteresis-disarmed `sleep_state` (`0`
//   `seq_cst` fences in steady-state spin-caught traffic; inline `seq_cst`
//   fence + `Shared` `needs_wake` read when sleepers are active).
class AsymmetricParkLot {
  friend struct QueueTestPeer;

 public:
  constexpr AsymmetricParkLot() noexcept = default;

  ~AsymmetricParkLot() {
    if (auto* s = state_.load(std::memory_order_relaxed); s != nullptr)
        [[unlikely]] {
      destroy_state_slow(s);
    }
  }

  AsymmetricParkLot(const AsymmetricParkLot&) = delete;
  AsymmetricParkLot& operator=(const AsymmetricParkLot&) = delete;
  AsymmetricParkLot(AsymmetricParkLot&&) = delete;
  AsymmetricParkLot& operator=(AsymmetricParkLot&&) = delete;

  THETA_FORCE_INLINE void notify_if_waiters() noexcept { notify_slot(state_); }

  [[nodiscard]] std::uint8_t blocking_mode() const noexcept {
    return blocking_mode_slot(state_);
  }

  template <typename StopPred>
  THETA_FORCE_INLINE void wait_until(StopPred&& pred) noexcept {
    wait_slot_until(state_, std::forward<StopPred>(pred));
  }

  static THETA_FORCE_INLINE void notify_slot(
      std::atomic<AsymmetricParkState*>& slot) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = slot.load(kParkFastLoadOrder); s != nullptr) [[unlikely]] {
      if ((s->sleep_state.load(kParkFastLoadOrder) & kParkFenceArmedBit) != 0U)
          [[unlikely]] {
        park_store_load_fence();
        if (s->needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          wake_active_slow(s);
        }
      }
    }
  }

  [[nodiscard]] static std::uint8_t blocking_mode_slot(
      const std::atomic<AsymmetricParkState*>& slot) noexcept {
    const auto* s = slot.load(std::memory_order_acquire);
    return s != nullptr ? static_cast<std::uint8_t>(
                              s->mode.load(std::memory_order_acquire))
                        : 0U;
  }

  template <typename StopPred>
  static THETA_FORCE_INLINE void wait_slot_until(
      std::atomic<AsymmetricParkState*>& slot, StopPred&& pred) noexcept {
    if constexpr (kPassPredByVal<StopPred>) {
      wait_slot_until_val(slot, std::forward<StopPred>(pred));
    } else {
      wait_slot_until_ref(slot, pred);
    }
  }

 private:
  template <typename StopPred>
  static THETA_ALIGNED_NOINLINE void wait_slot_until_val(
      std::atomic<AsymmetricParkState*>& slot, StopPred pred) noexcept;

  template <typename StopPred>
  static THETA_ALIGNED_NOINLINE void wait_slot_until_ref(
      std::atomic<AsymmetricParkState*>& slot, StopPred& pred) noexcept;

  static THETA_FORCE_INLINE void on_spin_catch(
      AsymmetricParkState* s) noexcept {
    if (s->sleep_state.load(std::memory_order_relaxed) == kParkFenceBothBits &&
        s->mode.load(std::memory_order_relaxed) == 2U) [[unlikely]] {
      const std::uint32_t c =
          s->spin_catches.load(std::memory_order_relaxed) + 1U;
      if (c >= kParkDisarmSpinCatches) {
        s->spin_catches.store(0U, std::memory_order_relaxed);
        std::uint32_t expected = kParkFenceBothBits;
        (void)s->sleep_state.compare_exchange_strong(
            expected, 0U, std::memory_order_acq_rel, std::memory_order_relaxed);
      } else {
        s->spin_catches.store(c, std::memory_order_relaxed);
      }
    }
  }

  [[gnu::cold]] static void wake_active_slow(AsymmetricParkState* s) noexcept;
  [[gnu::cold]] static AsymmetricParkState* get_or_activate_state_slow(
      std::atomic<AsymmetricParkState*>& slot) noexcept;
  [[gnu::cold]] static std::uint8_t arm_fence_slow(
      AsymmetricParkState* s) noexcept;
  [[gnu::cold]] static void park_epoch(AsymmetricParkState* s, std::uint32_t ep,
                                       std::uint8_t mode) noexcept;
  [[gnu::cold]] static void destroy_state_slow(AsymmetricParkState* s) noexcept;

  std::atomic<AsymmetricParkState*> state_{nullptr};
};

void destroy_spsc_core(void* slots, std::size_t align,
                       AsymmetricParkState* prod,
                       AsymmetricParkState* cons) noexcept;

struct alignas(kHardwareDestructiveInterferenceSize) StripedParkState {
  static constexpr std::size_t kMaxStripes = 16;

  std::atomic<std::uint32_t> mode{1};
  std::atomic<std::uint32_t> fence_state{kParkFenceBothBits};
  std::atomic<std::uint32_t> work_conserving{0};
  std::atomic<std::uint32_t> spin_shift{kMaxParkSpinShift};
  std::atomic<std::uint32_t> spin_catches{0};
  std::atomic<std::uint32_t> ticket_waiters{0};
  std::atomic<std::uint32_t> unclaimed_spinner{0};
  std::atomic<std::uint32_t> unclaimed_waiters{0};
  std::atomic<std::uint32_t> unclaimed_epoch{0};
  ColdSpinLock activate_lock;
  std::array<ParkStripe, kMaxStripes> stripes{};
};

struct StripedParkLotBase {
  static THETA_FORCE_INLINE void on_spin_catch(StripedParkState* s) noexcept {
    if (s->fence_state.load(std::memory_order_relaxed) == kParkFenceBothBits &&
        s->mode.load(std::memory_order_relaxed) == 2U &&
        s->unclaimed_waiters.load(std::memory_order_relaxed) == 0U)
        [[unlikely]] {
      const std::uint32_t c =
          s->spin_catches.load(std::memory_order_relaxed) + 1U;
      if (c >= kParkDisarmSpinCatches) {
        try_disarm_fence_slow(s);
      } else {
        s->spin_catches.store(c, std::memory_order_relaxed);
      }
    }
  }

  [[gnu::cold]] static StripedParkState* get_or_activate_state_slow(
      std::atomic<StripedParkState*>& slot) noexcept;
  [[gnu::cold]] static std::uint8_t arm_fence_slow(
      StripedParkState* s) noexcept;
  [[gnu::cold]] static void try_disarm_fence_slow(StripedParkState* s) noexcept;
  [[gnu::cold]] static void wake_stripe_slow(ParkStripe& stripe) noexcept;
  [[gnu::cold]] static void wake_unclaimed_one_slow(
      StripedParkState* s) noexcept;
  [[gnu::cold]] static void wake_unclaimed_all_slow(
      StripedParkState* s) noexcept;
  [[gnu::cold]] static void notify_range_active_slow(
      StripedParkState* state, std::size_t ring_mask, std::size_t stripe_mask,
      std::uint64_t base_ticket, std::size_t count) noexcept;
  [[gnu::cold]] static void park_stripe_epoch(ParkStripe& stripe,
                                              std::uint32_t ep,
                                              std::uint8_t mode) noexcept;
  [[gnu::cold]] static void park_unclaimed_epoch(StripedParkState* s,
                                                 std::uint32_t ep,
                                                 std::uint8_t mode) noexcept;
  [[gnu::cold]] static void destroy_state_slow(StripedParkState* s) noexcept;
};

// Compact 8-byte lazy ticket-striped + work-conserving 2-Tier eventcount:
// eliminates thundering herds, cross-stripe false sharing, ongoing
// `SYS_membarrier` IPIs, redundant `FUTEX_WAKE` storms, permanent `seq_cst`
// fences after transient parks, and empty-queue ticket pre-claiming churn.
template <std::size_t kStripes = 16>
class StripedParkLot {
  static_assert((kStripes & (kStripes - 1U)) == 0U && kStripes >= 2U &&
                kStripes <= StripedParkState::kMaxStripes);
  static constexpr std::size_t kStripeMask = kStripes - 1U;
  friend struct QueueTestPeer;

 public:
  constexpr StripedParkLot() noexcept = default;

  ~StripedParkLot() {
    if (auto* s = state_.load(std::memory_order_relaxed); s != nullptr)
        [[unlikely]] {
      StripedParkLotBase::destroy_state_slow(s);
    }
  }

  StripedParkLot(const StripedParkLot&) = delete;
  StripedParkLot& operator=(const StripedParkLot&) = delete;
  StripedParkLot(StripedParkLot&&) = delete;
  StripedParkLot& operator=(StripedParkLot&&) = delete;

  [[nodiscard]] THETA_FORCE_INLINE bool is_work_conserving() const noexcept {
    const auto* s = state_.load(kParkFastLoadOrder);
    return s != nullptr && s->work_conserving.load(kParkFastLoadOrder) != 0U;
  }

  [[nodiscard]] THETA_FORCE_INLINE bool has_unclaimed_waiters() const noexcept {
    const auto* s = state_.load(kParkFastLoadOrder);
    return s != nullptr && s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U;
  }

  THETA_FORCE_INLINE void wake_one_unclaimed() noexcept {
    if (auto* s = state_.load(kParkFastLoadOrder); s != nullptr) [[unlikely]] {
      StripedParkLotBase::wake_unclaimed_one_slow(s);
    }
  }

  THETA_FORCE_INLINE void promote_to_flood_mode() noexcept {
    if (auto* s = state_.load(kParkFastLoadOrder); s != nullptr) {
      if (s->work_conserving.load(kParkFastLoadOrder) != 0U) {
        s->work_conserving.store(0U, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U) {
          StripedParkLotBase::wake_unclaimed_all_slow(s);
        }
      }
    }
  }

  THETA_FORCE_INLINE void notify_ticket(std::uint64_t ticket) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = state_.load(kParkFastLoadOrder); s != nullptr) [[unlikely]] {
      if ((s->fence_state.load(kParkFastLoadOrder) & kParkFenceArmedBit) != 0U)
          [[unlikely]] {
        park_store_load_fence();
        if (s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          StripedParkLotBase::wake_unclaimed_one_slow(s);
        }
        ParkStripe& stripe =
            s->stripes[static_cast<std::size_t>(ticket) & kStripeMask];
        if (stripe.needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          StripedParkLotBase::wake_stripe_slow(stripe);
        }
      }
    }
  }

  template <typename HeadAtomic>
  THETA_FORCE_INLINE void notify_consumer_ticket(
      std::size_t ring_slot, std::uint64_t pos,
      const HeadAtomic& head) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = state_.load(kParkFastLoadOrder); s != nullptr) [[unlikely]] {
      if ((s->fence_state.load(kParkFastLoadOrder) & kParkFenceArmedBit) != 0U)
          [[unlikely]] {
        park_store_load_fence();
        if (s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          // Elide `FUTEX_WAKE(1)` only when `unclaimed_spinner` is actively
          // watching `head` (before `head` advances) AND `pos == head` (no
          // older queued item proving spinner preemption or >= 2-item burst).
          if (s->unclaimed_spinner.load(kParkFastLoadOrder) == 0U ||
              pos != head.load(kParkFastLoadOrder)) {
            StripedParkLotBase::wake_unclaimed_one_slow(s);
          }
        }
        ParkStripe& stripe = s->stripes[ring_slot & kStripeMask];
        if (stripe.needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          StripedParkLotBase::wake_stripe_slow(stripe);
        }
      }
    }
  }

  THETA_FORCE_INLINE void notify_range(std::uint64_t base_ticket,
                                       std::size_t count,
                                       std::size_t ring_mask) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = state_.load(kParkFastLoadOrder); s != nullptr) [[unlikely]] {
      if ((s->fence_state.load(kParkFastLoadOrder) & kParkFenceArmedBit) != 0U)
          [[unlikely]] {
        StripedParkLotBase::notify_range_active_slow(s, ring_mask, kStripeMask,
                                                     base_ticket, count);
      }
    }
  }

  [[nodiscard]] std::uint8_t blocking_mode() const noexcept {
    const auto* s = state_.load(std::memory_order_acquire);
    return s != nullptr ? static_cast<std::uint8_t>(
                              s->mode.load(std::memory_order_acquire))
                        : 0U;
  }

  THETA_ALIGNED_NOINLINE void wait_ticket(
      std::uint64_t ticket, const std::atomic<std::uint64_t>& turn,
      std::uint64_t expected, bool enable_work_conserving = false) noexcept;

  template <typename TryClaimFn, typename HasReadyFn>
  THETA_ALIGNED_NOINLINE void wait_unclaimed(TryClaimFn&& try_claim,
                                             HasReadyFn&& has_ready) noexcept;

 private:
  std::atomic<StripedParkState*> state_{nullptr};
};

inline constexpr std::uint8_t kMaxRseqPreferred = 15U;
inline constexpr std::uint32_t kRseqScQuantum = 64U;
inline constexpr std::int32_t kMaxTrackedQueueCpus = 8192;

[[nodiscard]] THETA_FORCE_INLINE constexpr std::uint32_t wrap_lane_index(
    std::uint32_t idx, std::uint32_t hw) noexcept {
  return idx < hw ? idx : 0U;
}

[[nodiscard]] THETA_FORCE_INLINE constexpr std::uint32_t step_lane_index(
    std::uint32_t idx, std::uint32_t hw) noexcept {
  ++idx;
  return idx < hw ? idx : 0U;
}

enum class RseqPushResult : std::uint8_t {
  Pushed = 0,
  Full = 1,
  Overflow = 2,
};

struct WordPopResult {
  std::uint64_t val;
  bool ok;
};

struct WordHomePopResult {
  std::uint64_t val;
  std::int8_t status;  // 1 = popped, 0 = all empty, -1 = need steal/fallback
};

struct WordStealResult {
  std::uint64_t val;
  int status;
};

struct RichSlotClaim {
  std::uint64_t ticket;
  std::int32_t lane;
};

#if THETA_OS_LINUX && (THETA_ARCH_X86_64 || THETA_ARCH_AARCH64) && \
    !THETA_QUEUE_SANITIZED
[[gnu::visibility("hidden")]] extern __thread std::uint8_t g_rseq_slot_m1[2]
    __attribute__((tls_model("initial-exec")));

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t
get_rseq_prod_slot_m1() noexcept {
  return g_rseq_slot_m1[0];
}

THETA_FORCE_INLINE void set_rseq_prod_slot_m1(std::uint32_t sm1) noexcept {
  g_rseq_slot_m1[0] = static_cast<std::uint8_t>(sm1);
}

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t
get_rseq_cons_slot_m1() noexcept {
  return g_rseq_slot_m1[1];
}

THETA_FORCE_INLINE void set_rseq_cons_slot_m1(std::uint32_t sm1) noexcept {
  g_rseq_slot_m1[1] = static_cast<std::uint8_t>(sm1);
}
#else
[[nodiscard]] THETA_FORCE_INLINE std::uint32_t
get_rseq_prod_slot_m1() noexcept {
  return 0U;
}

THETA_FORCE_INLINE void set_rseq_prod_slot_m1(std::uint32_t) noexcept {}

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t
get_rseq_cons_slot_m1() noexcept {
  return 0U;
}

THETA_FORCE_INLINE void set_rseq_cons_slot_m1(std::uint32_t) noexcept {}
#endif

// Exact 256-byte (`1 << 8`) lane metadata:
//   [0..127]   Producer cache-line pair (`tail`, `head_cache`, `data_prod`,
//              `cap_prod`, `mask_prod`)
//   [128..255] Consumer cache-line pair (`head`, `tail_cache`, `data_cons`,
//              `mask_cons`, `cons_exclusive`)
struct alignas(256) LaneMeta {
  std::uint64_t tail{0};
  std::uint64_t head_cache{0};
  std::uint64_t* data_prod{nullptr};
  std::uint64_t cap_prod{0};
  std::uint64_t mask_prod{0};
  std::array<char, 128 - 40> pad_prod{};

  std::uint64_t head{0};
  std::uint64_t tail_cache{0};
  std::uint64_t* data_cons{nullptr};
  std::uint64_t mask_cons{0};
  std::uint8_t cons_exclusive{1};
  std::array<char, 3> pad_cons_flags{};
  std::uint32_t cons_steal_ready{0};
  std::array<char, 128 - 40> pad_cons{};
};
static_assert(sizeof(LaneMeta) == 256);
static_assert(offsetof(LaneMeta, tail) == 0);
static_assert(offsetof(LaneMeta, head_cache) == 8);
static_assert(offsetof(LaneMeta, data_prod) == 16);
static_assert(offsetof(LaneMeta, cap_prod) == 24);
static_assert(offsetof(LaneMeta, mask_prod) == 32);
static_assert(offsetof(LaneMeta, head) == 128);
static_assert(offsetof(LaneMeta, tail_cache) == 136);
static_assert(offsetof(LaneMeta, data_cons) == 144);
static_assert(offsetof(LaneMeta, mask_cons) == 152);
static_assert(offsetof(LaneMeta, cons_exclusive) == 160);
static_assert(offsetof(LaneMeta, cons_steal_ready) == 164);

struct alignas(64) RichTurnLine {
  std::uint64_t turn{0};
};
static_assert(sizeof(RichTurnLine) == 64);

// Type-erased Hint-First `rseq` + 15-Slot CAM state block; cold slot
// resolution/assignment, quiescent CAM recycling (`MEMBARRIER_RSEQ`), and
// work-stealing state transitions live out-of-line in `src/queue.cpp`.
struct RseqLaneCore {
  std::size_t lane_cap{0};
  std::uint64_t* lane_buf{nullptr};
  std::uint64_t* rich_turn_base{nullptr};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::uint16_t, 16> prod_cam{};
  std::uint32_t prod_biased{0};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::uint16_t, 16> cons_cam{};
  std::uint32_t cons_biased{0};
  std::uint8_t sc_cursor{0};
  alignas(4) std::uint32_t sc_quantum{kRseqScQuantum};

  alignas(kHardwareDestructiveInterferenceSize) ColdSpinLock cam_lock;
  std::atomic<std::uint32_t> num_prod{0};
  std::atomic<std::uint32_t> high_water_prod{1};
  std::atomic<std::uint32_t> num_cons{0};
  std::atomic<std::uint32_t> high_water_cons{1};
  std::atomic<std::uint32_t> overflow_ops{0};
  std::uint32_t rich_lane_init_mask THETA_QUEUE_GUARDED_BY(cam_lock){0};
  std::uint64_t last_recycle_tail_sum THETA_QUEUE_GUARDED_BY(cam_lock){0};

  std::array<LaneMeta, kMaxRseqPreferred> meta{};

  void init(std::size_t cap, bool multi_consumer);
  void init_rich_turns(std::size_t cap, bool multi_consumer,
                       std::uint64_t* base_turn_ptr) noexcept;
  void destroy() noexcept;
  [[nodiscard]] std::size_t approx_size() const noexcept;

  [[gnu::cold]] int refresh_push_state_slow(std::uint32_t sm1) noexcept;
  [[gnu::cold]] int resolve_or_assign_prod_slot_slow() noexcept;
  [[gnu::cold]] void maybe_recycle_prod_cam() noexcept;
  [[gnu::cold]] int resolve_or_assign_cons_slot_slow() noexcept;
  [[gnu::cold]] WordStealResult try_steal_lane_word_slow() noexcept;
  [[gnu::cold]] int try_steal_rich_slot_slow(
      std::uint32_t& out_lane, std::uint64_t& out_ticket) noexcept;
};

// Shared-mode home-lane consumer fast paths (`cons_steal_ready != 0`, entered
// only after `MEMBARRIER_CMD_PRIVATE_EXPEDITED_RSEQ` has permanently retired
// `cons_exclusive` on lane `sm1`). Preserves per-consumer home-lane affinity
// and `tail_cache` batching (`~4.5 ns` L1D-Modified `CAS`) without `rseq_cs`
// setup or cross-lane `tail` invalidations.
[[nodiscard]] THETA_ALIGNED_NOINLINE WordHomePopResult
try_pop_word_mc_shared_lane(RseqLaneCore& core, std::uint32_t sm1,
                            AsymmetricParkLot& prod_park) noexcept {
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
    prod_park.notify_if_waiters();
    return {val, 1};
  }
  return {0U, -1};
}

[[nodiscard]] THETA_ALIGNED_NOINLINE RichSlotClaim
try_claim_rich_mc_shared_lane(RseqLaneCore& core, std::uint32_t sm1) noexcept {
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

// Page-local cache-line index permutation: swaps low `kBits` [0..kBits-1] with
// [kBits..2*kBits-1] so consecutive tickets bounce across >= 128B (defeating
// both 64B false sharing and 128B L2 adjacent-line spatial prefetching) while
// staying inside a single 4 KiB TLB page.
template <std::size_t kBits = 3>
THETA_FORCE_INLINE constexpr std::size_t remap_slot_index(
    std::size_t raw_idx, std::size_t cap_log2) noexcept {
  if (cap_log2 < 2U * kBits) {
    return raw_idx;
  }
  constexpr std::size_t kMask = (std::size_t{1} << kBits) - 1U;
  const std::size_t mix = (raw_idx ^ (raw_idx >> kBits)) & kMask;
  return raw_idx ^ mix ^ (mix << kBits);
}

// Uninitialized aligned storage for `T` so empty queue slots never require `T`
// to be default-constructible and never run redundant constructors/destructors.
template <typename T>
struct RawSlotStorage {
  alignas(T) std::array<std::byte, sizeof(T)> bytes;

  template <typename... Args>
  THETA_FORCE_INLINE T* construct(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    return std::construct_at(reinterpret_cast<T*>(bytes.data()),
                             std::forward<Args>(args)...);
  }

  [[nodiscard]] THETA_FORCE_INLINE T* ptr() noexcept {
    return std::launder(reinterpret_cast<T*>(bytes.data()));
  }

  [[nodiscard]] THETA_FORCE_INLINE const T* ptr() const noexcept {
    return std::launder(reinterpret_cast<const T*>(bytes.data()));
  }

  THETA_FORCE_INLINE T move_and_destroy() noexcept {
    T* p = ptr();
    T out{std::move(*p)};
    std::destroy_at(p);
    return out;
  }

  THETA_FORCE_INLINE void move_into_and_destroy(T& dst) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    T* p = ptr();
    dst = std::move(*p);
    std::destroy_at(p);
  }

  THETA_FORCE_INLINE void destroy() noexcept { std::destroy_at(ptr()); }
};

template <typename Elem>
Elem* aligned_alloc_uninit(std::size_t count) {
  constexpr std::size_t kAlign = std::max<std::size_t>(
      kHardwareDestructiveInterferenceSize, alignof(Elem));
  return static_cast<Elem*>(
      ::operator new[](count * sizeof(Elem), std::align_val_t{kAlign}));
}

template <typename Elem>
void aligned_free_uninit(Elem* ptr) noexcept {
  constexpr std::size_t kAlign = std::max<std::size_t>(
      kHardwareDestructiveInterferenceSize, alignof(Elem));
  ::operator delete[](ptr, std::align_val_t{kAlign});
}

// Helper invoking user callback `fn(T&&)` during `drain()`. Supports both
// `void(T&&)` (always continues) and `bool(T&&)` (false = stop draining early).
template <typename Func, typename T>
[[nodiscard]] THETA_FORCE_INLINE bool invoke_drain_visitor(
    Func& fn, T&& item) noexcept(std::is_nothrow_invocable_v<Func&, T&&>) {
  if constexpr (std::is_invocable_r_v<bool, Func&, T&&>) {
    return static_cast<bool>(fn(std::forward<T>(item)));
  } else {
    fn(std::forward<T>(item));
    return true;
  }
}

}  // namespace queue::detail
}  // namespace theta
