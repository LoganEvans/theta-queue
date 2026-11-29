// FILENAME: include/theta/portable/queue/detail/common.hpp
// Copyright (c) 2026 Logan Evans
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
#include <theta/queue/detail/common.hpp>
#include <type_traits>
#include <utility>

namespace theta::portable::detail::queue {

struct PortableQueueTestPeer;

using ::theta::queue::detail::aligned_alloc_uninit;
using ::theta::queue::detail::aligned_free_uninit;
using ::theta::queue::detail::ColdSpinGuard;
using ::theta::queue::detail::ColdSpinLock;
using ::theta::queue::detail::invoke_drain_visitor;
using ::theta::queue::detail::kFastSpinIters;
using ::theta::queue::detail::kMaxParkSpinShift;
using ::theta::queue::detail::kParkDisarmSpinCatches;
using ::theta::queue::detail::kParkFastLoadOrder;
using ::theta::queue::detail::kParkFenceArmedBit;
using ::theta::queue::detail::kParkFenceBothBits;
using ::theta::queue::detail::kParkFenceReadyBit;
using ::theta::queue::detail::kParkOneSleeper;
using ::theta::queue::detail::kPassPredByVal;
using ::theta::queue::detail::kStripeTicketRelaxIters;
using ::theta::queue::detail::park_relax_budget;
using ::theta::queue::detail::ParkStripe;
using ::theta::queue::detail::RawSlotStorage;
using ::theta::queue::detail::remap_slot_index;
using ::theta::queue::detail::RichSlotClaim;
using ::theta::queue::detail::RichTurnLine;
using ::theta::queue::detail::step_lane_index;
using ::theta::queue::detail:: WordPopResult;
using ::theta::queue::detail::WordStealResult;
using ::theta::queue::detail::wrap_lane_index;

inline constexpr std::uint32_t kMaxPortableThreads = 512U;
inline constexpr std::uint8_t kMaxPortableLanes = 15U;
inline constexpr std::uint32_t kPortableScQuantum = 64U;

enum class PortablePushResult : std::uint8_t {
  Pushed = 0,
  Full = 1,
  Overflow = 2,
};

// 64B-isolated recyclable thread-registry slot & 2-party Dekker byte-gate:
// - Replaces Linux 8,192-CPU `rseq` indexing with a recyclable per-thread
//   `token = (gen6 << 9) | tid_idx` in `[512 .. 32767]` (bit 15 guaranteed 0
//   for borrow-free 64-bit GPR SWAR).
// - Because a thread cannot preempt or race against itself, its bound lane is a
//   true single-producer SPSC ring (`0` fences, `0` RMWs on `try_push`), and
//   exited threads' lanes are reclaimed safely via `in_use` + `token`.
struct alignas(64) PortableThreadSlot {
  std::atomic<std::uint8_t> harvester_busy{0U};
  std::atomic<std::uint8_t> owner_busy{0U};
  ColdSpinLock lifecycle_lock{};
  std::atomic<std::uint32_t> in_use{0U};
  std::atomic<std::uint32_t> token{0U};
  std::uint32_t generation{0U};
  std::atomic<const void*> hazard_ptr{nullptr};
};

// Packed 32-byte TLS block:
// - `fast` (`[0..15] = token`, `[16..23] = prod_slot_m1`, `[24..31] = cons_slot_m1`):
//   always written as a full 32-bit `uint32_t` (`0` partial-STLF, `0` `0x66`
//   LCP prefixes) and loaded in a single `%fs:` read with natural `[0..255]`
//   range proofs on slot indices.
// - `slot_ptr`: cached pointer to this thread's 64B-isolated `PortableThreadSlot`
//   for L1D-Modified 2-party Dekker consumer lane gates.
struct alignas(32) PortableQueueTls {
  std::uint32_t fast;
  PortableThreadSlot* slot_ptr;
  std::uint32_t steal_cursor;
  std::uint32_t flags;
};
static_assert(sizeof(PortableQueueTls) == 32);

inline constexpr std::uint32_t kPortableTlsInitAttemptedBit = 1U;
inline constexpr std::uint32_t kPortableTlsThreadExitedBit = 2U;

#if THETA_OS_LINUX
[[gnu::visibility(
    "hidden")]] extern __thread PortableQueueTls g_portable_queue_tls
    __attribute__((tls_model("initial-exec")));
#else
extern thread_local PortableQueueTls g_portable_queue_tls;
#endif

[[nodiscard]] THETA_FORCE_INLINE constexpr std::uint32_t
pack_portable_tls_fast(std::uint16_t tok, std::uint32_t prod_sm1,
                       std::uint32_t cons_sm1) noexcept {
  return static_cast<std::uint32_t>(tok) | ((prod_sm1 & 0xFFU) << 16U) |
         ((cons_sm1 & 0xFFU) << 24U);
}

[[nodiscard]] THETA_FORCE_INLINE std::uint16_t
get_portable_token_fast() noexcept {
  return static_cast<std::uint16_t>(g_portable_queue_tls.fast);
}

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t
get_portable_prod_slot_m1() noexcept {
  return (g_portable_queue_tls.fast >> 16U) & 0xFFU;
}

[[nodiscard]] THETA_FORCE_INLINE std::uint32_t
get_portable_cons_slot_m1() noexcept {
  return g_portable_queue_tls.fast >> 24U;
}

THETA_FORCE_INLINE void set_portable_prod_slot_m1(std::uint32_t sm1) noexcept {
  const std::uint32_t cur = g_portable_queue_tls.fast;
  g_portable_queue_tls.fast =
      (cur & 0xFF00FFFFU) | ((sm1 & 0xFFU) << 16U);
}

THETA_FORCE_INLINE void set_portable_cons_slot_m1(std::uint32_t sm1) noexcept {
  const std::uint32_t cur = g_portable_queue_tls.fast;
  g_portable_queue_tls.fast =
      (cur & 0x00FFFFFFU) | ((sm1 & 0xFFU) << 24U);
}

[[gnu::cold]] std::uint16_t ensure_portable_thread_token_slow() noexcept;

[[nodiscard]] THETA_FORCE_INLINE std::uint16_t
current_portable_token() noexcept {
  const auto tok = static_cast<std::uint16_t>(g_portable_queue_tls.fast);
  if (tok != 0U) [[likely]] {
    return tok;
  }
  return ensure_portable_thread_token_slow();
}

// Portable architectural helpers (100% functional in pure ISO C++23 with zero
// inline `asm`; surgical SysV x86-64 red-zone fast drains gated behind
// `!defined(_WIN32)` and `!THETA_TSAN_ENABLED`).
struct PortableBackend {
  static THETA_FORCE_INLINE void cpu_relax() noexcept {
    ::theta::arch::cpu_relax();
  }

  static THETA_FORCE_INLINE void stlf_micro_pause() noexcept {
#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED && !defined(_WIN32)
    std::uint64_t dep = 0;
    // WHY ASM: (b) Missing ISA/C++ construct — deliberate misaligned partial
    // Store-Buffer forwarding reject (`-6(%rsp)` -> `-8(%rsp)`) inside the
    // x86-64 System V 128B red-zone (~15-18 cycles vs ~140-cycle `pause`).
    asm volatile(
        "movw %w[dep], -6(%%rsp)\n\t"
        "movq -8(%%rsp), %[dep]\n\t"
        : [dep] "+r"(dep)
        :
        : "memory");
#else
    cpu_relax();
#endif
  }

  static THETA_FORCE_INLINE void polite_relax() noexcept {
#if THETA_ARCH_AARCH64 && defined(__clang__)
    __builtin_arm_isb(15);
#else
    cpu_relax();
#endif
  }

  static THETA_FORCE_INLINE void store_load_fence() noexcept {
#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED && !defined(_WIN32)
    // WHY ASM: (b) Missing ISA/C++ construct — drains x86 Store Buffer + AMD
    // Zen 5 Write-Coalescing Buffer against a private L1D M-state stack
    // red-zone word (~4.8 ns vs ~14 ns pipeline-serializing `mfence`).
    asm volatile("lock orl $0, -8(%%rsp)" ::: "memory", "cc");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
  }

  static THETA_FORCE_INLINE void prefetch_for_write(const void* addr) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    __builtin_prefetch(addr, 1, 3);
#else
    (void)addr;
#endif
  }

  // Disjoint-byte 2-party Dekker gate (`0` partial-STLF penalty on x86-64;
  // `0` `dmb ish` via `stlrb -> ldarb` RCsc ordering on AArch64).
  [[nodiscard]] static THETA_FORCE_INLINE bool enter_owner_gate(
      PortableThreadSlot* slot) noexcept {
#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED && !defined(_WIN32)
    slot->owner_busy.store(1U, std::memory_order_relaxed);
    store_load_fence();
    return slot->harvester_busy.load(std::memory_order_acquire) == 0U;
#else
    slot->owner_busy.store(1U, std::memory_order_seq_cst);
    return slot->harvester_busy.load(std::memory_order_seq_cst) == 0U;
#endif
  }

  static THETA_FORCE_INLINE void exit_owner_gate(
      PortableThreadSlot* slot) noexcept {
    slot->owner_busy.store(0U, std::memory_order_release);
  }

  // Lock-free 2-party Dekker exclusive consumer lane gate: `slot->owner_busy`
  // stays Modified in the owner's private L1D while `cons_exclusive` stays
  // Shared (`1`) until a cross-lane stealer permanently retires it (`0` CAS /
  // `0` cross-core `m.head` `S -> M` RFO stalls on unshared consumer lanes;
  // `0` `dmb ish` via `stlrb -> ldarb` RCsc ordering on AArch64).
  [[nodiscard]] static THETA_FORCE_INLINE bool try_enter_exclusive_cons_lane(
      PortableThreadSlot* slot,
      const std::atomic<std::uint8_t>& cons_exclusive) noexcept {
#if THETA_ARCH_X86_64 && !THETA_TSAN_ENABLED && !defined(_WIN32)
    slot->owner_busy.store(1U, std::memory_order_relaxed);
    store_load_fence();
    if (cons_exclusive.load(std::memory_order_acquire) != 0U) [[likely]] {
      return true;
    }
#else
    slot->owner_busy.store(1U, std::memory_order_seq_cst);
    if (cons_exclusive.load(std::memory_order_seq_cst) != 0U) [[likely]] {
      return true;
    }
#endif
    slot->owner_busy.store(0U, std::memory_order_release);
    return false;
  }

  static THETA_FORCE_INLINE void exit_exclusive_cons_lane(
      PortableThreadSlot* slot) noexcept {
    slot->owner_busy.store(0U, std::memory_order_release);
  }
};

struct alignas(kHardwareDestructiveInterferenceSize)
    PortableAsymmetricParkState {
  std::atomic<std::uint32_t> sleep_state{kParkFenceBothBits};
  std::atomic<std::uint32_t> needs_wake{0};
  std::atomic<std::uint32_t> epoch{0};
  std::atomic<std::uint32_t> mode{1};
  std::atomic<std::uint32_t> spin_shift{kMaxParkSpinShift};
  std::atomic<std::uint32_t> spin_catches{0};
  ColdSpinLock activate_lock;
};

// Zero-syscall portable 2-Tier eventcount (`std::atomic<uint32_t>::wait` /
// `notify_all`, `0` `SYS_membarrier`, `0` `SYS_futex`).
class PortableAsymmetricParkLot {
  friend struct PortableQueueTestPeer;

 public:
  constexpr PortableAsymmetricParkLot() noexcept = default;

  ~PortableAsymmetricParkLot() {
    if (auto* s = state_.load(std::memory_order_relaxed); s != nullptr)
        [[unlikely]] {
      destroy_state_slow(s);
    }
  }

  PortableAsymmetricParkLot(const PortableAsymmetricParkLot&) = delete;
  PortableAsymmetricParkLot& operator=(const PortableAsymmetricParkLot&) =
      delete;
  PortableAsymmetricParkLot(PortableAsymmetricParkLot&&) = delete;
  PortableAsymmetricParkLot& operator=(PortableAsymmetricParkLot&&) = delete;

  THETA_FORCE_INLINE void notify_if_waiters() noexcept { notify_slot(state_); }

  template <typename StopPred>
  THETA_FORCE_INLINE void wait_until(StopPred&& pred) noexcept {
    wait_slot_until(state_, std::forward<StopPred>(pred));
  }

  static THETA_FORCE_INLINE void notify_slot(
      std::atomic<PortableAsymmetricParkState*>& slot) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = slot.load(kParkFastLoadOrder); s != nullptr) [[unlikely]] {
      if ((s->sleep_state.load(kParkFastLoadOrder) & kParkFenceArmedBit) != 0U)
          [[unlikely]] {
        PortableBackend::store_load_fence();
        if (s->needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          wake_active_slow(s);
        }
      }
    }
  }

  template <typename StopPred>
  static THETA_FORCE_INLINE void wait_slot_until(
      std::atomic<PortableAsymmetricParkState*>& slot,
      StopPred&& pred) noexcept {
    if constexpr (kPassPredByVal<StopPred>) {
      wait_slot_until_val(slot, std::forward<StopPred>(pred));
    } else {
      wait_slot_until_ref(slot, pred);
    }
  }

 private:
  template <typename StopPred>
  static THETA_ALIGNED_NOINLINE void wait_slot_until_val(
      std::atomic<PortableAsymmetricParkState*>& slot, StopPred pred) noexcept;

  template <typename StopPred>
  static THETA_ALIGNED_NOINLINE void wait_slot_until_ref(
      std::atomic<PortableAsymmetricParkState*>& slot, StopPred& pred) noexcept;

  static THETA_FORCE_INLINE void on_spin_catch(
      PortableAsymmetricParkState* s) noexcept {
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

  [[gnu::cold]] static void wake_active_slow(
      PortableAsymmetricParkState* s) noexcept;
  [[gnu::cold]] static PortableAsymmetricParkState* get_or_activate_state_slow(
      std::atomic<PortableAsymmetricParkState*>& slot) noexcept;
  [[gnu::cold]] static void arm_fence_slow(
      PortableAsymmetricParkState* s) noexcept;
  [[gnu::cold]] static void park_epoch(PortableAsymmetricParkState* s,
                                       std::uint32_t ep) noexcept;
  [[gnu::cold]] static void destroy_state_slow(
      PortableAsymmetricParkState* s) noexcept;

  std::atomic<PortableAsymmetricParkState*> state_{nullptr};
};

void destroy_portable_spsc_core(void* slots, std::size_t align,
                                PortableAsymmetricParkState* prod,
                                PortableAsymmetricParkState* cons) noexcept;

struct alignas(kHardwareDestructiveInterferenceSize) PortableStripedParkState {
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

struct PortableStripedParkLotBase {
  static THETA_FORCE_INLINE void on_spin_catch(
      PortableStripedParkState* s) noexcept {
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

  [[gnu::cold]] static PortableStripedParkState* get_or_activate_state_slow(
      std::atomic<PortableStripedParkState*>& slot) noexcept;
  [[gnu::cold]] static void arm_fence_slow(
      PortableStripedParkState* s) noexcept;
  [[gnu::cold]] static void try_disarm_fence_slow(
      PortableStripedParkState* s) noexcept;
  [[gnu::cold]] static void wake_stripe_slow(ParkStripe& stripe) noexcept;
  [[gnu::cold]] static void wake_unclaimed_one_slow(
      PortableStripedParkState* s) noexcept;
  [[gnu::cold]] static void wake_unclaimed_all_slow(
      PortableStripedParkState* s) noexcept;
  [[gnu::cold]] static void notify_range_active_slow(
      PortableStripedParkState* state, std::size_t ring_mask,
      std::size_t stripe_mask, std::uint64_t base_ticket,
      std::size_t count) noexcept;
  [[gnu::cold]] static void park_stripe_epoch(ParkStripe& stripe,
                                              std::uint32_t ep) noexcept;
  [[gnu::cold]] static void park_unclaimed_epoch(PortableStripedParkState* s,
                                                 std::uint32_t ep) noexcept;
  [[gnu::cold]] static void destroy_state_slow(
      PortableStripedParkState* s) noexcept;
};

template <std::size_t kStripes = 16>
class PortableStripedParkLot {
  static_assert((kStripes & (kStripes - 1U)) == 0U && kStripes >= 2U &&
                kStripes <= PortableStripedParkState::kMaxStripes);
  static constexpr std::size_t kStripeMask = kStripes - 1U;
  friend struct PortableQueueTestPeer;

 public:
  constexpr PortableStripedParkLot() noexcept = default;

  ~PortableStripedParkLot() {
    if (auto* s = state_.load(std::memory_order_relaxed); s != nullptr)
        [[unlikely]] {
      PortableStripedParkLotBase::destroy_state_slow(s);
    }
  }

  PortableStripedParkLot(const PortableStripedParkLot&) = delete;
  PortableStripedParkLot& operator=(const PortableStripedParkLot&) = delete;
  PortableStripedParkLot(PortableStripedParkLot&&) = delete;
  PortableStripedParkLot& operator=(PortableStripedParkLot&&) = delete;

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
      PortableStripedParkLotBase::wake_unclaimed_one_slow(s);
    }
  }

  THETA_FORCE_INLINE void promote_to_flood_mode() noexcept {
    if (auto* s = state_.load(kParkFastLoadOrder); s != nullptr) {
      if (s->work_conserving.load(kParkFastLoadOrder) != 0U) {
        s->work_conserving.store(0U, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U) {
          PortableStripedParkLotBase::wake_unclaimed_all_slow(s);
        }
      }
    }
  }

  THETA_FORCE_INLINE void notify_ticket(std::uint64_t ticket) noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (auto* s = state_.load(kParkFastLoadOrder); s != nullptr) [[unlikely]] {
      if ((s->fence_state.load(kParkFastLoadOrder) & kParkFenceArmedBit) != 0U)
          [[unlikely]] {
        PortableBackend::store_load_fence();
        if (s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          PortableStripedParkLotBase::wake_unclaimed_one_slow(s);
        }
        ParkStripe& stripe =
            s->stripes[static_cast<std::size_t>(ticket) & kStripeMask];
        if (stripe.needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          PortableStripedParkLotBase::wake_stripe_slow(stripe);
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
        PortableBackend::store_load_fence();
        if (s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          if (s->unclaimed_spinner.load(kParkFastLoadOrder) == 0U ||
              pos != head.load(kParkFastLoadOrder)) {
            PortableStripedParkLotBase::wake_unclaimed_one_slow(s);
          }
        }
        ParkStripe& stripe = s->stripes[ring_slot & kStripeMask];
        if (stripe.needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
          PortableStripedParkLotBase::wake_stripe_slow(stripe);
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
        PortableStripedParkLotBase::notify_range_active_slow(
            s, ring_mask, kStripeMask, base_ticket, count);
      }
    }
  }

  THETA_ALIGNED_NOINLINE void wait_ticket(
      std::uint64_t ticket, const std::atomic<std::uint64_t>& turn,
      std::uint64_t expected, bool enable_work_conserving = false) noexcept;

  template <typename TryClaimFn, typename HasReadyFn>
  THETA_ALIGNED_NOINLINE void wait_unclaimed(TryClaimFn&& try_claim,
                                             HasReadyFn&& has_ready) noexcept;

 private:
  std::atomic<PortableStripedParkState*> state_{nullptr};
};

// 256-byte (`1 << 8`) portable lane metadata:
// - Producer side (`[0..127]`) is owned by a single live thread token
//   (`prod_cam[s] == tls.token`), enabling pure SPSC writes (`0` fences,
//   `0` RMWs).
// - Consumer side (`[128..255]`) uses zero-RMW Deficit Round-Robin in MPSC
//   mode and L1D-Modified home-lane `CAS` + lock-free stealing in MPMC mode.
struct alignas(256) PortableLaneMeta {
  std::atomic<std::uint64_t> tail{0};
  std::uint64_t head_cache{0};
  std::atomic<std::uint64_t>* data_prod{nullptr};
  std::uint64_t cap_prod{0};
  std::uint64_t mask_prod{0};
  std::array<char, 128 - 40> pad_prod{};

  std::atomic<std::uint64_t> head{0};
  std::atomic<std::uint64_t> tail_cache{0};
  std::atomic<std::uint64_t>* data_cons{nullptr};
  std::uint64_t mask_cons{0};
  std::atomic<std::uint8_t> cons_exclusive{1};
  std::array<char, 3> pad_cons_flags{};
  std::atomic<std::uint32_t> cons_steal_ready{0};
  std::array<char, 128 - 40> pad_cons{};
};
static_assert(sizeof(PortableLaneMeta) == 256);

struct PortableLaneCore {
  std::size_t lane_cap{0};
  std::atomic<std::uint64_t>* lane_buf{nullptr};
  std::atomic<std::uint64_t>* rich_turn_base{nullptr};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::atomic<std::uint16_t>, 16> prod_cam{};

  alignas(kHardwareDestructiveInterferenceSize)
      std::array<std::atomic<std::uint16_t>, 16> cons_cam{};
  std::uint8_t sc_cursor{0};
  alignas(4) std::uint32_t sc_quantum{kPortableScQuantum};

  alignas(kHardwareDestructiveInterferenceSize) ColdSpinLock cam_lock;
  std::atomic<std::uint32_t> num_prod{0};
  std::atomic<std::uint32_t> high_water_prod{1};
  std::atomic<std::uint32_t> num_cons{0};
  std::atomic<std::uint32_t> overflow_ops{0};
  std::atomic<std::uint64_t> prod_full_exit_epoch{0};
  std::atomic<std::uint64_t> cons_full_exit_epoch{0};
  std::uint32_t rich_lane_init_mask THETA_QUEUE_GUARDED_BY(cam_lock){0};

  std::array<PortableLaneMeta, kMaxPortableLanes> meta{};

  void init(std::size_t cap, bool multi_consumer);
  void init_rich_turns(std::size_t cap, bool multi_consumer,
                       std::atomic<std::uint64_t>* base_turn_ptr) noexcept;
  void destroy() noexcept;
  [[nodiscard]] std::size_t approx_size() const noexcept;

  [[gnu::cold]] int resolve_or_assign_prod_slot_slow() noexcept;
  [[gnu::cold]] int resolve_or_assign_cons_slot_slow() noexcept;
  [[gnu::cold]] WordStealResult try_steal_lane_word_slow() noexcept;
  [[gnu::cold]] RichSlotClaim try_steal_rich_slot_slow() noexcept;
};

}  // namespace theta::portable::detail::queue
