// FILENAME: include/theta/portable/queue/detail/ring_common.hpp
// Copyright (c) 2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <theta/arch.hpp>
#include <theta/portable/queue/detail/common.hpp>

namespace theta::portable::detail::queue {

// Suppresses write-prefetch hints on single-thread `1T` L1-hot loops using the
// portable thread token (`0` OS syscalls, `0` `__rseq_offset`).
class alignas(kHardwareDestructiveInterferenceSize)
    PortableContentionPrefetchGate {
 public:
  [[nodiscard]] THETA_FORCE_INLINE bool should_prefetch() noexcept {
    if (multi_thread_.load(std::memory_order_relaxed) != 0U) [[likely]] {
      return true;
    }
    const auto tok = static_cast<std::int32_t>(current_portable_token());
    const std::int32_t prev = first_tok_.load(std::memory_order_relaxed);
    if (prev == -2) [[unlikely]] {
      first_tok_.store(tok, std::memory_order_relaxed);
      return false;
    }
    if (prev != tok) [[unlikely]] {
      multi_thread_.store(1U, std::memory_order_relaxed);
      return true;
    }
    return false;
  }

 private:
  std::atomic<std::int32_t> first_tok_{-2};
  std::atomic<std::uint8_t> multi_thread_{0};
};

template <typename StopPred>
THETA_ALIGNED_NOINLINE void PortableAsymmetricParkLot::wait_slot_until_val(
    std::atomic<PortableAsymmetricParkState*>& slot, StopPred pred) noexcept {
  wait_slot_until_ref(slot, pred);
}

template <typename StopPred>
THETA_ALIGNED_NOINLINE void PortableAsymmetricParkLot::wait_slot_until_ref(
    std::atomic<PortableAsymmetricParkState*>& slot, StopPred& pred) noexcept {
  PortableAsymmetricParkState* s = slot.load(std::memory_order_acquire);
  if (s == nullptr) {
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kFastSpinIters; ++spin) {
      if (pred()) {
        return;
      }
      PortableBackend::stlf_micro_pause();
    }
    constexpr int kInitRelax = park_relax_budget(kMaxParkSpinShift);
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kInitRelax; ++spin) {
      if (pred()) {
        return;
      }
      PortableBackend::polite_relax();
    }
  } else if (s->sleep_state.load(std::memory_order_relaxed) < kParkOneSleeper) {
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kFastSpinIters; ++spin) {
      if (pred()) {
        if (s->spin_shift.load(std::memory_order_relaxed) != kMaxParkSpinShift)
            [[unlikely]] {
          s->spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
        }
        on_spin_catch(s);
        return;
      }
      PortableBackend::stlf_micro_pause();
    }
    const int relax_budget = park_relax_budget(static_cast<std::uint8_t>(
        s->spin_shift.load(std::memory_order_relaxed)));
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < relax_budget; ++spin) {
      if (pred()) {
        if (s->spin_shift.load(std::memory_order_relaxed) != kMaxParkSpinShift)
            [[unlikely]] {
          s->spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
        }
        on_spin_catch(s);
        return;
      }
      PortableBackend::polite_relax();
    }
  }
  if (pred()) {
    if (s != nullptr) [[unlikely]] {
      on_spin_catch(s);
    }
    return;
  }
  if (s == nullptr || s->mode.load(std::memory_order_acquire) < 2U)
      [[unlikely]] {
    s = get_or_activate_state_slow(slot);
  }
  if (s->spin_catches.load(std::memory_order_relaxed) != 0U) [[unlikely]] {
    s->spin_catches.store(0U, std::memory_order_relaxed);
  }
  const std::uint32_t prev_ss =
      s->sleep_state.fetch_add(kParkOneSleeper, std::memory_order_acq_rel);
  if ((prev_ss & kParkFenceReadyBit) == 0U) [[unlikely]] {
    arm_fence_slow(s);
  }
  do {
    const std::uint32_t ep = s->epoch.load(std::memory_order_acquire);
    (void)s->needs_wake.exchange(1U, std::memory_order_seq_cst);
#if !THETA_ARCH_X86_64 || THETA_TSAN_ENABLED
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    if (pred()) {
      break;
    }
    park_epoch(s, ep);
  } while (!pred());
  s->sleep_state.fetch_sub(kParkOneSleeper, std::memory_order_release);
}

template <std::size_t kStripes>
THETA_ALIGNED_NOINLINE void PortableStripedParkLot<kStripes>::wait_ticket(
    std::uint64_t ticket, const std::atomic<std::uint64_t>& turn,
    std::uint64_t expected, bool enable_work_conserving) noexcept {
  const std::size_t stripe_idx = static_cast<std::size_t>(ticket) & kStripeMask;
  PortableStripedParkState* s = state_.load(std::memory_order_acquire);
  if (s == nullptr ||
      s->stripes[stripe_idx].waiters.load(std::memory_order_relaxed) == 0U) {
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kFastSpinIters; ++spin) {
      if (turn.load(std::memory_order_acquire) == expected) {
        if (s != nullptr) [[unlikely]] {
          PortableStripedParkLotBase::on_spin_catch(s);
        }
        return;
      }
      PortableBackend::stlf_micro_pause();
    }
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kStripeTicketRelaxIters; ++spin) {
      if (turn.load(std::memory_order_acquire) == expected) {
        if (s != nullptr) [[unlikely]] {
          PortableStripedParkLotBase::on_spin_catch(s);
        }
        return;
      }
      PortableBackend::polite_relax();
    }
  }
  if (turn.load(std::memory_order_acquire) == expected) {
    if (s != nullptr) [[unlikely]] {
      PortableStripedParkLotBase::on_spin_catch(s);
    }
    return;
  }
  if (s == nullptr || s->mode.load(std::memory_order_acquire) < 2U)
      [[unlikely]] {
    s = PortableStripedParkLotBase::get_or_activate_state_slow(state_);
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
#if !THETA_ARCH_X86_64 || THETA_TSAN_ENABLED
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
  if (s->fence_state.load(std::memory_order_acquire) != kParkFenceBothBits)
      [[unlikely]] {
    PortableStripedParkLotBase::arm_fence_slow(s);
  }
  do {
    const std::uint32_t ep = st.epoch.load(std::memory_order_acquire);
    (void)st.needs_wake.exchange(1U, std::memory_order_seq_cst);
#if !THETA_ARCH_X86_64 || THETA_TSAN_ENABLED
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    if (turn.load(std::memory_order_acquire) == expected) {
      break;
    }
    PortableStripedParkLotBase::park_stripe_epoch(st, ep);
  } while (turn.load(std::memory_order_acquire) != expected);
  st.waiters.fetch_sub(1U, std::memory_order_release);
  if (tracked_tw) [[unlikely]] {
    s->ticket_waiters.fetch_sub(1U, std::memory_order_release);
  }
}

template <std::size_t kStripes>
template <typename TryClaimFn, typename HasReadyFn>
THETA_ALIGNED_NOINLINE void PortableStripedParkLot<kStripes>::wait_unclaimed(
    TryClaimFn&& try_claim, HasReadyFn&& has_ready) noexcept {
  PortableStripedParkState* s = state_.load(std::memory_order_acquire);
  if (s == nullptr || s->mode.load(std::memory_order_acquire) < 2U)
      [[unlikely]] {
    s = PortableStripedParkLotBase::get_or_activate_state_slow(state_);
  }
  if (s->work_conserving.load(std::memory_order_relaxed) == 0U) [[unlikely]] {
    s->work_conserving.store(1U, std::memory_order_release);
  }

  for (;;) {
    if (try_claim()) {
      return;
    }

    if (s->unclaimed_spinner.load(std::memory_order_relaxed) == 0U &&
        s->unclaimed_spinner.exchange(1U, std::memory_order_acquire) == 0U) {
      bool ready = false;
      THETA_DISABLE_UNROLL
      for (int spin = 0; spin < kFastSpinIters; ++spin) {
        if (has_ready()) {
          ready = true;
          break;
        }
        PortableBackend::stlf_micro_pause();
      }
      if (!ready) {
        const int relax_budget = park_relax_budget(static_cast<std::uint8_t>(
            s->spin_shift.load(std::memory_order_relaxed)));
        THETA_DISABLE_UNROLL
        for (int spin = 0; spin < relax_budget; ++spin) {
          if (has_ready()) {
            ready = true;
            break;
          }
          PortableBackend::polite_relax();
        }
      }
      (void)s->unclaimed_spinner.exchange(0U, std::memory_order_seq_cst);
#if !THETA_ARCH_X86_64 || THETA_TSAN_ENABLED
      std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
      if (ready) {
        if (s->spin_shift.load(std::memory_order_relaxed) != kMaxParkSpinShift)
            [[unlikely]] {
          s->spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
        }
        PortableStripedParkLotBase::on_spin_catch(s);
      }
      if (try_claim()) {
        if (s->unclaimed_waiters.load(kParkFastLoadOrder) != 0U && has_ready())
            [[unlikely]] {
          PortableStripedParkLotBase::wake_unclaimed_one_slow(s);
        }
        return;
      }
      if (ready) {
        continue;
      }
    }

    if (s->spin_catches.load(std::memory_order_relaxed) != 0U) [[unlikely]] {
      s->spin_catches.store(0U, std::memory_order_relaxed);
    }
    s->unclaimed_waiters.fetch_add(1U, std::memory_order_seq_cst);
#if !THETA_ARCH_X86_64 || THETA_TSAN_ENABLED
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    if (s->fence_state.load(std::memory_order_acquire) != kParkFenceBothBits)
        [[unlikely]] {
      PortableStripedParkLotBase::arm_fence_slow(s);
    }
    bool claimed = false;
    do {
      const std::uint32_t ep =
          s->unclaimed_epoch.load(std::memory_order_acquire);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      if (try_claim()) {
        claimed = true;
        break;
      }
      PortableStripedParkLotBase::park_unclaimed_epoch(s, ep);
      if (try_claim()) {
        claimed = true;
        break;
      }
    } while (s->unclaimed_spinner.load(std::memory_order_relaxed) != 0U &&
             s->work_conserving.load(std::memory_order_relaxed) != 0U);

    const std::uint32_t rem =
        s->unclaimed_waiters.fetch_sub(1U, std::memory_order_acq_rel) - 1U;
    if (claimed) {
      if (rem != 0U && has_ready()) [[unlikely]] {
        PortableStripedParkLotBase::wake_unclaimed_one_slow(s);
      }
      return;
    }
  }
}

template <typename T, bool kUseFused = (sizeof(T) <= 56 && alignof(T) <= 32)>
class PortableTurnSlotArray;

template <typename T>
class PortableTurnSlotArray<T, true> {
  static constexpr std::size_t kSlotAlign =
      (sizeof(T) <= 8 && alignof(T) <= 8) ? 16U : 64U;

  struct alignas(kSlotAlign) FusedSlot {
    std::atomic<std::uint64_t> turn{0};
    RawSlotStorage<T> val;
  };

 public:
  explicit PortableTurnSlotArray(std::size_t cap)
      : slots_(aligned_alloc_uninit<FusedSlot>(cap)) {
    for (std::size_t i = 0; i < cap; ++i) {
      std::construct_at(&slots_[i].turn, std::uint64_t{0});
    }
  }

  ~PortableTurnSlotArray() { aligned_free_uninit(slots_); }

  PortableTurnSlotArray(const PortableTurnSlotArray&) = delete;
  PortableTurnSlotArray& operator=(const PortableTurnSlotArray&) = delete;

  THETA_FORCE_INLINE void prefetch_write(std::size_t phys) noexcept {
    PortableBackend::prefetch_for_write(&slots_[phys]);
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic<std::uint64_t>& turn(
      std::size_t phys) noexcept {
    return slots_[phys].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE const std::atomic<std::uint64_t>& turn(
      std::size_t phys) const noexcept {
    return slots_[phys].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t phys) noexcept {
    return slots_[phys].val;
  }

 private:
  FusedSlot* const slots_;
};

template <typename T>
class PortableTurnSlotArray<T, false> {
 public:
  explicit PortableTurnSlotArray(std::size_t cap)
      : turns_(aligned_alloc_uninit<std::atomic<std::uint64_t>>(cap)),
        vals_(aligned_alloc_uninit<RawSlotStorage<T>>(cap)) {
    for (std::size_t i = 0; i < cap; ++i) {
      std::construct_at(&turns_[i], std::uint64_t{0});
    }
  }

  ~PortableTurnSlotArray() {
    aligned_free_uninit(turns_);
    aligned_free_uninit(vals_);
  }

  PortableTurnSlotArray(const PortableTurnSlotArray&) = delete;
  PortableTurnSlotArray& operator=(const PortableTurnSlotArray&) = delete;

  THETA_FORCE_INLINE void prefetch_write(std::size_t phys) noexcept {
    PortableBackend::prefetch_for_write(&turns_[phys]);
    PortableBackend::prefetch_for_write(&vals_[phys]);
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic<std::uint64_t>& turn(
      std::size_t phys) noexcept {
    return turns_[phys];
  }

  [[nodiscard]] THETA_FORCE_INLINE const std::atomic<std::uint64_t>& turn(
      std::size_t phys) const noexcept {
    return turns_[phys];
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t phys) noexcept {
    return vals_[phys];
  }

 private:
  std::atomic<std::uint64_t>* const turns_;
  RawSlotStorage<T>* const vals_;
};

}  // namespace theta::portable::detail::queue
