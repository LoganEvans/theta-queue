// FILENAME: include/theta/queue/detail/common.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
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

#if THETA_HAS_LINUX_RSEQ && (THETA_ARCH_X86_64 || THETA_ARCH_AARCH64)
#define THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND 1
#else
#define THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND 0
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

// Cold OS, barrier, and TLS slot helpers implemented in `src/queue.cpp`.
[[nodiscard]] std::int32_t current_cpu_os_fallback() noexcept;
[[nodiscard]] std::uint8_t alloc_queue_tls_slot() noexcept;
bool asymmetric_membarrier_expedited() noexcept;
bool asymmetric_membarrier_rseq_expedited() noexcept;
bool asymmetric_membarrier_rseq_cpu(std::int32_t target_cpu) noexcept;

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

// Compile-time & runtime validation helper checking `[bit.pow.two]` range and
// `cap * elem_bytes * lanes` multiplication bounds without overflow.
[[nodiscard]] constexpr bool is_valid_pow2_cap(
    std::size_t want, std::size_t min_cap, std::size_t elem_bytes,
    std::size_t lanes = 1U) noexcept {
  const std::size_t clamped = want > min_cap ? want : min_cap;
  constexpr std::size_t kMaxPow2 = (SIZE_MAX >> 1U) + 1U;
  if (clamped > kMaxPow2) {
    return false;
  }
  const std::size_t cap = std::bit_ceil(clamped);
  if (elem_bytes != 0U && lanes != 0U) {
    if (cap > (SIZE_MAX / elem_bytes) / lanes) {
      return false;
    }
  }
  return true;
}

// Validates and rounds `want` up to a power of two >= `min_cap`, throwing
// `std::bad_array_new_length` before `std::bit_ceil` precondition violation or
// `cap * elem_bytes * lanes` multiplication wraparound.
[[nodiscard]] constexpr std::size_t checked_pow2_cap(std::size_t want,
                                                     std::size_t min_cap,
                                                     std::size_t elem_bytes,
                                                     std::size_t lanes = 1U) {
  if (!is_valid_pow2_cap(want, min_cap, elem_bytes, lanes)) [[unlikely]] {
    throw std::bad_array_new_length{};
  }
  return std::bit_ceil(want > min_cap ? want : min_cap);
}

#if defined(THETA_QUEUE_TEST_FAULT_INJECTION)
inline std::atomic<std::uint32_t> g_test_fail_alloc_countdown{0U};

[[nodiscard]] inline bool consume_test_alloc_fault() noexcept {
  std::uint32_t cur =
      g_test_fail_alloc_countdown.load(std::memory_order_relaxed);
  while (cur != 0U) {
    if (g_test_fail_alloc_countdown.compare_exchange_weak(
            cur, cur - 1U, std::memory_order_acq_rel,
            std::memory_order_relaxed)) {
      return cur == 1U;
    }
  }
  return false;
}

inline void maybe_throw_test_bad_alloc() {
  if (consume_test_alloc_fault()) [[unlikely]] {
    throw std::bad_alloc{};
  }
}
#endif

template <typename Elem>
Elem* aligned_alloc_uninit(std::size_t count) {
  if (count > (SIZE_MAX / sizeof(Elem))) [[unlikely]] {
    throw std::bad_array_new_length{};
  }
#if defined(THETA_QUEUE_TEST_FAULT_INJECTION)
  maybe_throw_test_bad_alloc();
#endif
  constexpr std::size_t kAlign = std::max<std::size_t>(
      kHardwareDestructiveInterferenceSize, alignof(Elem));
  return static_cast<Elem*>(
      ::operator new[](count * sizeof(Elem), std::align_val_t{kAlign}));
}

template <typename Elem>
[[nodiscard]] Elem* aligned_alloc_uninit_nothrow(std::size_t count) noexcept {
  if (count > (SIZE_MAX / sizeof(Elem))) [[unlikely]] {
    return nullptr;
  }
#if defined(THETA_QUEUE_TEST_FAULT_INJECTION)
  if (consume_test_alloc_fault()) [[unlikely]] {
    return nullptr;
  }
#endif
  constexpr std::size_t kAlign = std::max<std::size_t>(
      kHardwareDestructiveInterferenceSize, alignof(Elem));
  return static_cast<Elem*>(::operator new[](
      count * sizeof(Elem), std::align_val_t{kAlign}, std::nothrow));
}

template <typename Elem>
void aligned_free_uninit(Elem* ptr) noexcept {
  constexpr std::size_t kAlign = std::max<std::size_t>(
      kHardwareDestructiveInterferenceSize, alignof(Elem));
  ::operator delete[](ptr, std::align_val_t{kAlign});
}

// Zero-overhead RAII owner for `aligned_alloc_uninit` arrays so multi-buffer
// constructors (`TurnSlotArray`, `RichLanePool`) never leak on partial
// `bad_alloc`.
template <typename Elem>
class AlignedArrayPtr {
 public:
  constexpr AlignedArrayPtr() noexcept = default;

  explicit AlignedArrayPtr(std::size_t count)
      : ptr_(aligned_alloc_uninit<Elem>(count)) {}

  ~AlignedArrayPtr() { aligned_free_uninit(ptr_); }

  AlignedArrayPtr(const AlignedArrayPtr&) = delete;
  AlignedArrayPtr& operator=(const AlignedArrayPtr&) = delete;

  AlignedArrayPtr(AlignedArrayPtr&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)) {}

  AlignedArrayPtr& operator=(AlignedArrayPtr&& other) noexcept {
    if (this != &other) {
      aligned_free_uninit(ptr_);
      ptr_ = std::exchange(other.ptr_, nullptr);
    }
    return *this;
  }

  [[nodiscard]] THETA_FORCE_INLINE Elem* get() const noexcept { return ptr_; }

  [[nodiscard]] THETA_FORCE_INLINE Elem& operator[](
      std::size_t idx) const noexcept {
    return ptr_[idx];
  }

  void reset() noexcept {
    aligned_free_uninit(ptr_);
    ptr_ = nullptr;
  }

 private:
  Elem* ptr_{nullptr};
};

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

  THETA_FORCE_INLINE void destroy() noexcept { std::destroy_at(ptr()); }
};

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

struct alignas(kHardwareConstructiveInterferenceSize) ParkStripe {
  std::atomic<std::uint32_t> waiters{0};
  std::atomic<std::uint32_t> needs_wake{0};
  std::atomic<std::uint32_t> epoch{0};
};

template <bool kLinuxAsmFence>
THETA_FORCE_INLINE void park_store_load_fence() noexcept {
#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED && !defined(_WIN32)
  if constexpr (kLinuxAsmFence) {
    // WHY ASM: (b) Missing ISA/C++ construct — drains x86 Store Buffer + AMD
    // Zen 5 Write-Coalescing Buffer against a private L1D M-state stack
    // red-zone word (~4.8 ns vs ~14 ns pipeline-serializing `mfence`).
    asm volatile("lock orl $0, -8(%%rsp)" ::: "memory", "cc");
    return;
  }
#endif
  std::atomic_thread_fence(std::memory_order_seq_cst);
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
// - `kParkFenceReadyBit` (`2`): set after `SYS_membarrier` completes (`mode ==
//   2`) or permanently on `portable` (`mode == 4`).
// - `mode`: `1` = unactivated, `2` = Linux `SYS_membarrier` + `SYS_futex`,
//   `3` = Linux `100us`-bounded `SYS_futex`, `4` = pure ISO C++23 `100us`-
//   bounded `condition_variable` wait-table (`0` OS syscalls, sticky fence).
inline constexpr std::uint32_t kParkFenceArmedBit = 1U;
inline constexpr std::uint32_t kParkFenceReadyBit = 2U;
inline constexpr std::uint32_t kParkFenceBothBits =
    kParkFenceArmedBit | kParkFenceReadyBit;
inline constexpr std::uint32_t kParkOneSleeper = 4U;
inline constexpr std::uint32_t kParkDisarmSpinCatches = 64U;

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

struct AsymmetricParkLotBase {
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
      std::atomic<AsymmetricParkState*>& slot, bool linux_futex) noexcept;
  [[gnu::cold]] static std::uint8_t arm_fence_slow(AsymmetricParkState* s,
                                                   bool linux_futex) noexcept;
  [[gnu::cold]] static void park_epoch(AsymmetricParkState* s, std::uint32_t ep,
                                       std::uint8_t mode) noexcept;
  [[gnu::cold]] static void destroy_state_slow(AsymmetricParkState* s) noexcept;
};

// Compact 8-byte lazy 2-Tier eventcount handle parameterized over `kLinuxFutex`
// (`true` = Linux `SYS_membarrier` + `SYS_futex`; `false` = pure ISO C++23).
// Pointer publication uses unconditional `std::memory_order_acquire` so TSan
// and production builds execute the exact same atomic synchronization edges.
template <bool kLinuxFutex>
class BasicAsymmetricParkLot {
  friend struct QueueTestPeer;

 public:
  constexpr BasicAsymmetricParkLot() noexcept = default;

  ~BasicAsymmetricParkLot() {
    if (auto* s = state_.load(std::memory_order_acquire); s != nullptr)
        [[unlikely]] {
      AsymmetricParkLotBase::destroy_state_slow(s);
    }
  }

  BasicAsymmetricParkLot(const BasicAsymmetricParkLot&) = delete;
  BasicAsymmetricParkLot& operator=(const BasicAsymmetricParkLot&) = delete;
  BasicAsymmetricParkLot(BasicAsymmetricParkLot&&) = delete;
  BasicAsymmetricParkLot& operator=(BasicAsymmetricParkLot&&) = delete;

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
    if (auto* s = slot.load(std::memory_order_acquire); s != nullptr)
        [[unlikely]] {
      if ((s->sleep_state.load(std::memory_order_acquire) &
           kParkFenceArmedBit) != 0U) [[unlikely]] {
        park_store_load_fence<kLinuxFutex>();
        if (s->needs_wake.load(std::memory_order_acquire) != 0U) [[unlikely]] {
          AsymmetricParkLotBase::wake_active_slow(s);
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

  std::atomic<AsymmetricParkState*> state_{nullptr};
};

using AsymmetricParkLot = BasicAsymmetricParkLot<true>;
using PortableAsymmetricParkLot = BasicAsymmetricParkLot<false>;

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
  static constexpr std::size_t kStripes = StripedParkState::kMaxStripes;
  static constexpr std::size_t kStripeMask = kStripes - 1U;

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

  static void wait_ticket_slow(std::atomic<StripedParkState*>& slot,
                               std::uint64_t ticket,
                               const std::atomic<std::uint64_t>& turn,
                               std::uint64_t expected,
                               bool enable_work_conserving,
                               bool linux_futex) noexcept;

  [[gnu::cold]] static StripedParkState* get_or_activate_state_slow(
      std::atomic<StripedParkState*>& slot, bool linux_futex) noexcept;
  [[gnu::cold]] static std::uint8_t arm_fence_slow(StripedParkState* s,
                                                   bool linux_futex) noexcept;
  [[gnu::cold]] static void try_disarm_fence_slow(StripedParkState* s) noexcept;
  [[gnu::cold]] static void wake_stripe_slow(StripedParkState* s,
                                             ParkStripe& stripe) noexcept;
  [[gnu::cold]] static void wake_unclaimed_one_slow(
      StripedParkState* s) noexcept;
  [[gnu::cold]] static void wake_unclaimed_all_slow(
      StripedParkState* s) noexcept;
  [[gnu::cold]] static void notify_range_active_slow(
      StripedParkState* state, std::size_t ring_mask, std::uint64_t base_ticket,
      std::size_t count, const std::atomic<std::uint64_t>* head,
      bool linux_futex) noexcept;
  [[gnu::cold]] static void park_stripe_epoch(ParkStripe& stripe,
                                              std::uint32_t ep,
                                              std::uint8_t mode) noexcept;
  [[gnu::cold]] static void park_unclaimed_epoch(StripedParkState* s,
                                                 std::uint32_t ep,
                                                 std::uint8_t mode) noexcept;
  [[gnu::cold]] static void destroy_state_slow(StripedParkState* s) noexcept;
};

template <bool kLinuxFutex>
class BasicStripedParkLot {
  static constexpr std::size_t kStripeMask = StripedParkLotBase::kStripeMask;
  friend struct QueueTestPeer;

 public:
  constexpr BasicStripedParkLot() noexcept = default;

  ~BasicStripedParkLot() {
    if (auto* s = state_.load(std::memory_order_acquire); s != nullptr)
        [[unlikely]] {
      StripedParkLotBase::destroy_state_slow(s);
    }
  }

  BasicStripedParkLot(const BasicStripedParkLot&) = delete;
  BasicStripedParkLot& operator=(const BasicStripedParkLot&) = delete;
  BasicStripedParkLot(BasicStripedParkLot&&) = delete;
  BasicStripedParkLot& operator=(BasicStripedParkLot&&) = delete;

  [[nodiscard]] THETA_FORCE_INLINE bool is_work_conserving() const noexcept {
    const auto* s = state_.load(std::memory_order_acquire);
    return s != nullptr &&
           s->work_conserving.load(std::memory_order_acquire) != 0U;
  }

  [[nodiscard]] THETA_FORCE_INLINE bool has_unclaimed_waiters() const noexcept {
    const auto* s = state_.load(std::memory_order_acquire);
    return s != nullptr &&
           s->unclaimed_waiters.load(std::memory_order_acquire) != 0U;
  }

  THETA_FORCE_INLINE void wake_one_unclaimed() noexcept {
    if (auto* s = state_.load(std::memory_order_acquire); s != nullptr)
        [[unlikely]] {
      StripedParkLotBase::wake_unclaimed_one_slow(s);
    }
  }

  THETA_FORCE_INLINE void promote_to_flood_mode() noexcept {
    if (auto* s = state_.load(std::memory_order_acquire); s != nullptr) {
      if (s->work_conserving.load(std::memory_order_acquire) != 0U) {
        s->work_conserving.store(0U, std::memory_order_release);
        park_store_load_fence<kLinuxFutex>();
        if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
          StripedParkLotBase::wake_unclaimed_all_slow(s);
        }
      }
    }
  }

  THETA_FORCE_INLINE void notify_ticket(std::uint64_t ticket) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = state_.load(std::memory_order_acquire); s != nullptr)
        [[unlikely]] {
      if ((s->fence_state.load(std::memory_order_acquire) &
           kParkFenceArmedBit) != 0U) [[unlikely]] {
        park_store_load_fence<kLinuxFutex>();
        if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U)
            [[unlikely]] {
          StripedParkLotBase::wake_unclaimed_one_slow(s);
        }
        ParkStripe& stripe =
            s->stripes[static_cast<std::size_t>(ticket) & kStripeMask];
        if (stripe.needs_wake.load(std::memory_order_acquire) != 0U)
            [[unlikely]] {
          StripedParkLotBase::wake_stripe_slow(s, stripe);
        }
      }
    }
  }

  template <typename HeadAtomic>
  THETA_FORCE_INLINE void notify_consumer_ticket(
      std::size_t ring_slot, std::uint64_t pos,
      const HeadAtomic& head) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = state_.load(std::memory_order_acquire); s != nullptr)
        [[unlikely]] {
      if ((s->fence_state.load(std::memory_order_acquire) &
           kParkFenceArmedBit) != 0U) [[unlikely]] {
        park_store_load_fence<kLinuxFutex>();
        if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U)
            [[unlikely]] {
          if (s->unclaimed_spinner.load(std::memory_order_acquire) == 0U ||
              pos != head.load(std::memory_order_acquire)) {
            StripedParkLotBase::wake_unclaimed_one_slow(s);
          }
        }
        ParkStripe& stripe = s->stripes[ring_slot & kStripeMask];
        if (stripe.needs_wake.load(std::memory_order_acquire) != 0U)
            [[unlikely]] {
          StripedParkLotBase::wake_stripe_slow(s, stripe);
        }
      }
    }
  }

  THETA_FORCE_INLINE void notify_range(
      std::uint64_t base_ticket, std::size_t count, std::size_t ring_mask,
      const std::atomic<std::uint64_t>* head = nullptr) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = state_.load(std::memory_order_acquire); s != nullptr)
        [[unlikely]] {
      if ((s->fence_state.load(std::memory_order_acquire) &
           kParkFenceArmedBit) != 0U) [[unlikely]] {
        StripedParkLotBase::notify_range_active_slow(s, ring_mask, base_ticket,
                                                     count, head, kLinuxFutex);
      }
    }
  }

  [[nodiscard]] std::uint8_t blocking_mode() const noexcept {
    const auto* s = state_.load(std::memory_order_acquire);
    return s != nullptr ? static_cast<std::uint8_t>(
                              s->mode.load(std::memory_order_acquire))
                        : 0U;
  }

  THETA_FORCE_INLINE void wait_ticket(
      std::uint64_t ticket, const std::atomic<std::uint64_t>& turn,
      std::uint64_t expected, bool enable_work_conserving = false) noexcept {
    StripedParkLotBase::wait_ticket_slow(state_, ticket, turn, expected,
                                         enable_work_conserving, kLinuxFutex);
  }

  template <typename TryClaimFn, typename HasReadyFn>
  [[nodiscard]] THETA_ALIGNED_NOINLINE bool wait_unclaimed(
      TryClaimFn&& try_claim, HasReadyFn&& has_ready) noexcept;

 private:
  std::atomic<StripedParkState*> state_{nullptr};
};

using StripedParkLot = BasicStripedParkLot<true>;
using PortableStripedParkLot = BasicStripedParkLot<false>;

inline constexpr std::uint8_t kMaxLaneCount = 15U;
inline constexpr std::uint8_t kMaxRseqPreferred = kMaxLaneCount;
inline constexpr std::uint32_t kLaneScQuantum = 64U;
inline constexpr std::int32_t kMaxTrackedQueueCpus = 8192;
inline constexpr std::size_t kQueueTlsHintSlots = 32U;
inline constexpr std::size_t kQueueTlsHintMask = kQueueTlsHintSlots - 1U;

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

// 32-slot per-queue TLS hint array for `linux_rseq` lanes (`0` thrashing when
// a single thread alternates across up to 32 distinct `Fast*Queue` instances).
struct alignas(64) RseqQueueTls {
  std::array<std::uint8_t, kQueueTlsHintSlots> prod_sm1{};
  std::array<std::uint8_t, kQueueTlsHintSlots> cons_sm1{};
};
static_assert(sizeof(RseqQueueTls) == 64);

#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND && !THETA_QUEUE_SANITIZED
[[gnu::visibility("hidden")]] extern __thread RseqQueueTls g_rseq_tls
    __attribute__((tls_model("initial-exec")));

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t get_rseq_prod_slot_m1(
    std::uint32_t tls_slot) noexcept {
  return g_rseq_tls.prod_sm1[tls_slot & kQueueTlsHintMask];
}

THETA_FORCE_INLINE void set_rseq_prod_slot_m1(std::uint32_t tls_slot,
                                              std::uint32_t sm1) noexcept {
  g_rseq_tls.prod_sm1[tls_slot & kQueueTlsHintMask] =
      static_cast<std::uint8_t>(sm1);
}

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t get_rseq_cons_slot_m1(
    std::uint32_t tls_slot) noexcept {
  return g_rseq_tls.cons_sm1[tls_slot & kQueueTlsHintMask];
}

THETA_FORCE_INLINE void set_rseq_cons_slot_m1(std::uint32_t tls_slot,
                                              std::uint32_t sm1) noexcept {
  g_rseq_tls.cons_sm1[tls_slot & kQueueTlsHintMask] =
      static_cast<std::uint8_t>(sm1);
}
#else
[[nodiscard]] THETA_FORCE_INLINE std::uint32_t get_rseq_prod_slot_m1(
    std::uint32_t) noexcept {
  return 0U;
}

THETA_FORCE_INLINE void set_rseq_prod_slot_m1(std::uint32_t,
                                              std::uint32_t) noexcept {}

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t get_rseq_cons_slot_m1(
    std::uint32_t) noexcept {
  return 0U;
}

THETA_FORCE_INLINE void set_rseq_cons_slot_m1(std::uint32_t,
                                              std::uint32_t) noexcept {}
#endif

// Exact 256-byte (`1 << 8`) lane metadata shared by `RseqLaneCore` and
// `PortableLaneCore`:
//   [0..127]   Producer cache-line pair (`tail`, `head_cache`, `data_prod`,
//              `cap_prod`, `mask_prod`)
//   [128..255] Consumer cache-line pair (`head`, `tail_cache`, `data_cons`,
//              `mask_cons`, `cons_exclusive`, `cons_steal_ready`)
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
static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);

struct alignas(64) RichTurnLine {
  std::uint64_t turn{0};
};
static_assert(sizeof(RichTurnLine) == 64);

// Hint-First Linux `rseq` + 15-Slot GPR SWAR CPU CAM state block.
struct RseqLaneCore {
  std::size_t lane_cap{0};
  std::uint64_t* lane_buf{nullptr};
  std::uint64_t* rich_turn_base{nullptr};
  std::uint8_t tls_slot{0};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::uint16_t, 16> prod_cam{};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::uint16_t, 16> cons_cam{};
  std::uint8_t sc_cursor{0};
  alignas(4) std::uint32_t sc_quantum{kLaneScQuantum};

  alignas(kHardwareDestructiveInterferenceSize) ColdSpinLock cam_lock;
  std::atomic<std::uint32_t> num_prod{0};
  std::atomic<std::uint32_t> high_water_prod{1};
  std::atomic<std::uint32_t> num_cons{0};
  std::atomic<std::uint32_t> overflow_ops{0};
  std::uint32_t rich_lane_init_mask THETA_QUEUE_GUARDED_BY(cam_lock){0};
  std::uint64_t last_recycle_tail_sum THETA_QUEUE_GUARDED_BY(cam_lock){0};

  std::array<LaneMeta, kMaxLaneCount> meta{};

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

// Out-of-line `rseq` slow & shared-mode lane helpers in `src/queue.cpp`.
[[nodiscard]] RseqPushResult try_push_word_rseq_slow(RseqLaneCore& core,
                                                     AsymmetricParkLot& cons_pk,
                                                     std::uint64_t val,
                                                     int initial_rc) noexcept;
[[nodiscard]] WordHomePopResult try_pop_word_mc_miss_slow(
    RseqLaneCore& core, AsymmetricParkLot& prod_pk) noexcept;
[[nodiscard]] WordHomePopResult try_pop_word_mc_shared_lane(
    RseqLaneCore& core, std::uint32_t sm1, AsymmetricParkLot& prod_pk) noexcept;
[[nodiscard]] RichSlotClaim try_reserve_rich_slot_rseq_slow(
    RseqLaneCore& core) noexcept;
[[nodiscard]] RichSlotClaim try_claim_rich_pop_mc_miss_slow(
    RseqLaneCore& core) noexcept;
[[nodiscard]] RichSlotClaim try_claim_rich_mc_shared_lane(
    RseqLaneCore& core, std::uint32_t sm1) noexcept;

// ============================================================================
// Pure ISO C++23 Portable Thread-Token Multi-Lane State
// (`theta::arch::portable`)
// - Monotonic 64-bit thread token `(gen55 << 9) | slot_idx` (`0` wraparound ABA
//   across 2^55 thread lifecycles; dead-thread lanes reclaimed automatically).
// - 32-slot per-queue TLS hint array (`0` multi-queue CAM thrashing).
// ============================================================================
inline constexpr std::uint32_t kMaxPortableThreads = 512U;
inline constexpr std::uint32_t kPortableTlsInitAttemptedBit = 1U;
inline constexpr std::uint32_t kPortableTlsThreadExitedBit = 2U;

struct alignas(64) PortableQueueTls {
  std::uint64_t token{0};
  std::uint32_t steal_cursor{0};
  std::uint32_t flags{0};
  std::array<std::uint8_t, kQueueTlsHintSlots> prod_sm1{};
  std::array<std::uint8_t, kQueueTlsHintSlots> cons_sm1{};
};

#if THETA_OS_LINUX
[[gnu::visibility(
    "hidden")]] extern __thread PortableQueueTls g_portable_queue_tls
    __attribute__((tls_model("initial-exec")));
#else
extern thread_local PortableQueueTls g_portable_queue_tls;
#endif

[[gnu::cold]] std::uint64_t ensure_portable_thread_token_slow() noexcept;

[[nodiscard]] THETA_FORCE_INLINE std::uint64_t
current_portable_token() noexcept {
  const std::uint64_t tok = g_portable_queue_tls.token;
  if (tok != 0U) [[likely]] {
    return tok;
  }
  return ensure_portable_thread_token_slow();
}

// Pure ISO C++23 scalar/atomic backend (`0` inline `asm`, `0` OS syscalls).
struct PortableBackend {
  static constexpr bool kHasLanes = true;

  static THETA_FORCE_INLINE void cpu_relax() noexcept {
    ::theta::arch::cpu_relax();
  }

  static THETA_FORCE_INLINE void stlf_micro_pause() noexcept { cpu_relax(); }

  static THETA_FORCE_INLINE void polite_relax() noexcept {
#if THETA_ARCH_AARCH64 && defined(__clang__)
    __builtin_arm_isb(15);
#else
    cpu_relax();
#endif
  }

  static THETA_FORCE_INLINE void prefetch_for_write(const void* addr) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    __builtin_prefetch(addr, 1, 3);
#else
    (void)addr;
#endif
  }

  [[nodiscard]] static THETA_FORCE_INLINE std::int32_t
  current_worker_id() noexcept {
    return static_cast<std::int32_t>(current_portable_token() & 0x7FFFFFFFU);
  }
};

struct PortableLaneCore {
  std::size_t lane_cap{0};
  std::uint64_t* lane_buf{nullptr};
  std::uint64_t* rich_turn_base{nullptr};
  std::uint8_t tls_slot{0};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::atomic<std::uint64_t>, 16> prod_cam{};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::atomic<std::uint64_t>, 16> cons_cam{};
  std::uint8_t sc_cursor{0};
  alignas(4) std::uint32_t sc_quantum{kLaneScQuantum};

  alignas(kHardwareDestructiveInterferenceSize) ColdSpinLock cam_lock;
  std::atomic<std::uint32_t> num_prod{0};
  std::atomic<std::uint32_t> high_water_prod{1};
  std::atomic<std::uint32_t> num_cons{0};
  std::atomic<std::uint32_t> overflow_ops{0};
  std::atomic<std::uint64_t> prod_full_exit_epoch{0};
  std::atomic<std::uint64_t> cons_full_exit_epoch{0};
  std::uint32_t rich_lane_init_mask THETA_QUEUE_GUARDED_BY(cam_lock){0};

  std::array<LaneMeta, kMaxLaneCount> meta{};

  void init(std::size_t cap, bool multi_consumer);
  void init_rich_turns(std::size_t cap, bool multi_consumer,
                       std::uint64_t* base_turn_ptr) noexcept;
  void destroy() noexcept;
  [[nodiscard]] std::size_t approx_size() const noexcept;

  [[gnu::cold]] int resolve_or_assign_prod_slot_slow() noexcept;
  [[gnu::cold]] void maybe_recycle_prod_cam() noexcept {}
  [[gnu::cold]] int resolve_or_assign_cons_slot_slow() noexcept;
  [[gnu::cold]] WordStealResult try_steal_lane_word_slow() noexcept;
  [[gnu::cold]] int try_steal_rich_slot_slow(
      std::uint32_t& out_lane, std::uint64_t& out_ticket) noexcept;
};

[[nodiscard]] RseqPushResult try_push_word_portable_slow(
    PortableLaneCore& core, PortableAsymmetricParkLot& cons_pk,
    std::uint64_t val) noexcept;
[[nodiscard]] WordHomePopResult try_pop_word_mc_portable_miss_slow(
    PortableLaneCore& core, PortableAsymmetricParkLot& prod_pk) noexcept;
[[nodiscard]] RichSlotClaim try_reserve_rich_slot_portable_slow(
    PortableLaneCore& core) noexcept;
[[nodiscard]] RichSlotClaim try_claim_rich_pop_mc_portable_miss_slow(
    PortableLaneCore& core) noexcept;

}  // namespace queue::detail
}  // namespace theta
