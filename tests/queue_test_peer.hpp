// FILENAME: tests/queue_test_peer.hpp
// Copyright (c) 2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <theta/queue.hpp>

namespace theta::queue::detail {

struct QueueTestPeer {
  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static std::uint8_t spsc_cons_blocking_mode(
      const BasicSPSCQueue<Policy, T, kCap>& q) noexcept {
    return Policy::AsymmetricPark::blocking_mode_slot(q.cons_park_);
  }

  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static std::uint8_t spsc_cons_spin_shift(
      const BasicSPSCQueue<Policy, T, kCap>& q) noexcept {
    const auto* s = q.cons_park_.load(std::memory_order_acquire);
    return s != nullptr ? static_cast<std::uint8_t>(
                              s->spin_shift.load(std::memory_order_acquire))
                        : kMaxParkSpinShift;
  }

  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static bool spsc_cons_fence_armed(
      const BasicSPSCQueue<Policy, T, kCap>& q) noexcept {
    const auto* s = q.cons_park_.load(std::memory_order_acquire);
    return s != nullptr && (s->sleep_state.load(std::memory_order_acquire) &
                            kParkFenceArmedBit) != 0U;
  }

  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static std::uint8_t mpmc_cons_blocking_mode(
      const BasicMPMCQueue<Policy, T, kCap, QueueOrder::StrictFIFO>&
          q) noexcept {
    return q.cons_park_.blocking_mode();
  }

  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static bool mpmc_cons_fence_armed(
      const BasicMPMCQueue<Policy, T, kCap, QueueOrder::StrictFIFO>&
          q) noexcept {
    const auto* s = q.cons_park_.state_.load(std::memory_order_acquire);
    return s != nullptr && (s->fence_state.load(std::memory_order_acquire) &
                            kParkFenceArmedBit) != 0U;
  }

  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static bool mpmc_cons_work_conserving(
      const BasicMPMCQueue<Policy, T, kCap, QueueOrder::StrictFIFO>&
          q) noexcept {
    return q.cons_park_.is_work_conserving();
  }

  template <typename Q>
  [[nodiscard]] static auto* unbounded_head_slab(const Q& q) noexcept {
    return q.head_slab_.load(std::memory_order_acquire);
  }

  template <typename Q>
  [[nodiscard]] static bool unbounded_try_advance_head(
      Q& q, auto* slab, auto* next, std::uint64_t id) noexcept {
    return q.try_advance_retired_head(slab, next, id);
  }

  template <typename Q>
  [[nodiscard]] static bool unbounded_retirement_ready(const Q& q) noexcept {
    return unbounded_head_slab(q)->retire_state.load(std::memory_order_acquire) ==
           Q::kFlagReadyToRecycle;
  }

  template <typename Q>
  [[nodiscard]] static ColdSpinLock& unbounded_grow_lock(Q& q) noexcept {
    return q.grow_lock_;
  }

  template <typename Q>
  [[nodiscard]] static ColdSpinLock& unbounded_pool_lock(Q& q) noexcept {
    return q.pool_lock_;
  }

  template <typename Q>
  [[nodiscard]] static std::uint8_t unbounded_blocking_mode(
      const Q& q) noexcept {
    return q.cons_park_.blocking_mode();
  }

  template <typename Policy, QueueElement T, bool kSP, bool kSC,
            std::size_t kLgSlab, typename OnScan>
  [[nodiscard]] static bool unbounded_publish_reserved(
      BasicUnboundedQueue<Policy, T, kSP, kSC, kLgSlab>& q, T value,
      OnScan on_scan) noexcept {
    // The test is the only producer and reserves the ticket before the scan.
    const std::uint64_t ticket = q.tail_.load(std::memory_order_relaxed);
    if (ticket >= q.alloc_limit_.load(std::memory_order_acquire)) {
      return false;
    }
    q.tail_.store(ticket + 1U, std::memory_order_relaxed);
    const std::uint64_t slab_id = ticket >> kLgSlab;
    auto* slab = q.template find_existing_slab<true>(slab_id, on_scan);
    if (slab == nullptr ||
        slab->slab_id.load(std::memory_order_acquire) != slab_id) {
      return false;
    }
    const std::size_t phys =
        remap_slot_index(static_cast<std::size_t>(ticket) & q.kMask, kLgSlab);
    slab->slots.storage(phys).construct(std::move(value));
    slab->slots.turn(phys).store(ticket + 1U, std::memory_order_release);
    return true;
  }

  template <typename FastQueue>
  [[nodiscard]] static std::uint8_t lane_num_prod(const FastQueue& q) noexcept {
    return static_cast<std::uint8_t>(
        q.core_.num_prod.load(std::memory_order_acquire));
  }

  template <typename FastQueue>
  [[nodiscard]] static std::uint8_t lane_high_water_prod(
      const FastQueue& q) noexcept {
    return static_cast<std::uint8_t>(
        q.core_.high_water_prod.load(std::memory_order_acquire));
  }

  template <typename FastQueue>
  [[nodiscard]] static std::uint32_t lane_overflow_ops(
      const FastQueue& q) noexcept {
    return q.core_.overflow_ops.load(std::memory_order_acquire);
  }

  template <typename FastQueue>
  [[nodiscard]] static constexpr bool uses_rseq_lanes() noexcept {
    return FastQueue::kUseRseqLanes;
  }

  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static std::uintptr_t spsc_cons_epoch_addr(
      BasicSPSCQueue<Policy, T, kCap>& q) noexcept {
    auto* s = AsymmetricParkLotBase::get_or_activate_state_slow(
        q.cons_park_, Policy::kLinuxFutex);
    return reinterpret_cast<std::uintptr_t>(&s->epoch);
  }

  template <typename Policy, typename T, std::size_t kCap>
  [[nodiscard]] static std::uintptr_t mpmc_cons_stripe0_epoch_addr(
      BasicMPMCQueue<Policy, T, kCap, QueueOrder::StrictFIFO>& q) noexcept {
    auto* s = StripedParkLotBase::get_or_activate_state_slow(
        q.cons_park_.state_, Policy::kLinuxFutex);
    return reinterpret_cast<std::uintptr_t>(&s->stripes[0].epoch);
  }

#if defined(THETA_QUEUE_TEST_FAULT_INJECTION)
  static void set_alloc_fail_countdown(std::uint32_t n) noexcept {
    g_test_fail_alloc_countdown.store(n, std::memory_order_seq_cst);
  }

  static void clear_alloc_fail_countdown() noexcept {
    g_test_fail_alloc_countdown.store(0U, std::memory_order_seq_cst);
  }
#endif
};

}  // namespace theta::queue::detail
