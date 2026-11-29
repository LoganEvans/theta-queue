// FILENAME: include/theta/queue/mpmc_queue.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <theta/arch.hpp>
#include <theta/queue/detail/lane_engine.hpp>
#include <theta/queue/detail/ring_common.hpp>
#include <theta/queue/queue_opts.hpp>
#include <type_traits>
#include <utility>

namespace theta {
namespace queue::detail {

// Bounded Multiple-Producer, Multiple-Consumer concurrent queue.
//
// Supports two ordering policies via `kOrder`:
// 1. `QueueOrder::StrictFIFO` (default):
//    - Blocking `push()` / `emplace()` / `pop()` use wait-free `fetch_add(1)`
//      (`LOCK XADD`) with contention-gated `PREFETCHW` and 16-way ticket-
//      striped + work-conserving `StripedParkLot`.
//    - Non-blocking `try_push()` / `try_emplace()` / `try_pop()` use strictly
//      lock-free Vyukov `CAS` (up to 64 verified slots per `CAS` in bulk ops).
// 2. `QueueOrder::PerProducer` (`FastMPMCQueue` alias):
//    - 15-slot GPR SWAR CAM lanes (`linux_rseq` CPU lanes or `portable` 64-bit
//      thread-token SPSC lanes) with work-stealing consumer promotion.
template <typename Policy, QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
class BasicMPMCQueue : public StrictFifoRingBase<Policy, T, kStaticBufferSize,
                                                 /*kConsumerStriped=*/true> {
  using Base = StrictFifoRingBase<Policy, T, kStaticBufferSize,
                                  /*kConsumerStriped=*/true>;
  using Backend = typename Policy::Backend;
  friend struct QueueTestPeer;

 public:
  using value_type = T;

  BasicMPMCQueue() : Base() {}

  explicit BasicMPMCQueue(const QueueOpts& opts)
    requires(kStaticBufferSize == 0)
      : Base(opts) {}

  ~BasicMPMCQueue() {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      while (try_pop().has_value()) {
      }
    }
  }

  BasicMPMCQueue(const BasicMPMCQueue&) = delete;
  BasicMPMCQueue& operator=(const BasicMPMCQueue&) = delete;
  BasicMPMCQueue(BasicMPMCQueue&&) = delete;
  BasicMPMCQueue& operator=(BasicMPMCQueue&&) = delete;

  T pop() noexcept {
    if (this->cons_park_.is_work_conserving()) [[unlikely]] {
      if (std::optional<T> wc = pop_work_conserving(); wc.has_value()) {
        return std::move(*wc);
      }
    }
    const std::size_t m = this->buf_mask();
    const std::size_t sh = this->buf_shift();
    const std::uint64_t pos =
        this->head_.fetch_add(1U, std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = remap_slot_index(ring_slot, sh);
    const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
    if (this->slots_.turn(phys).load(std::memory_order_acquire) != expected)
        [[unlikely]] {
      wait_cons_turn(pos, ring_slot, phys, expected);
    }
    T out{this->slots_.storage(phys).move_and_destroy()};
    this->slots_.turn(phys).store(expected + 1U, std::memory_order_release);
    this->prod_park_.notify_ticket(ring_slot);
    return out;
  }

  void pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    out = pop();
  }

  std::optional<T> try_pop() noexcept {
    const std::size_t m = this->buf_mask();
    const std::size_t sh = this->buf_shift();
    std::uint64_t pos = this->head_.load(std::memory_order_relaxed);
    for (;;) {
      const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
      const std::size_t phys = remap_slot_index(ring_slot, sh);
      const std::uint64_t seq =
          this->slots_.turn(phys).load(std::memory_order_acquire);
      const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
      const auto diff =
          static_cast<std::int64_t>(seq) - static_cast<std::int64_t>(expected);
      if (diff == 0) [[likely]] {
        if (this->head_.compare_exchange_weak(
                pos, pos + 1U, std::memory_order_relaxed,
                std::memory_order_acquire)) [[likely]] {
          std::optional<T> out{this->slots_.storage(phys).move_and_destroy()};
          this->slots_.turn(phys).store(expected + 1U,
                                        std::memory_order_release);
          this->prod_park_.notify_ticket(ring_slot);
          return out;
        }
        Backend::stlf_micro_pause();
      } else if (diff < 0) {
        return std::nullopt;
      } else {
        Backend::stlf_micro_pause();
        pos = this->head_.load(std::memory_order_relaxed);
      }
    }
  }

  bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    std::optional<T> res = try_pop();
    if (!res.has_value()) {
      return false;
    }
    out = std::move(*res);
    return true;
  }

  template <typename OutputIt>
  std::size_t
  try_pop_bulk(OutputIt out, std::size_t max_count = SIZE_MAX) noexcept(
      noexcept(*out = std::declval<T&&>()) && noexcept(++out)) {
    return drain(
        [&](T&& item) noexcept(
            noexcept(*out = std::move(item)) && noexcept(++out)) {
          *out = std::move(item);
          ++out;
        },
        max_count);
  }

  template <typename Func>
  std::size_t drain(Func&& fn, std::size_t max_count = SIZE_MAX) noexcept(
      std::is_nothrow_invocable_v<Func&, T&&>) {
    if (max_count == 0U) {
      return 0U;
    }
    if constexpr (std::is_invocable_r_v<bool, Func&, T&&> ||
                  !std::is_nothrow_invocable_v<Func&, T&&>) {
      std::size_t count = 0U;
      while (count < max_count) {
        std::optional<T> item = try_pop();
        if (!item.has_value()) {
          break;
        }
        ++count;
        if (!invoke_drain_visitor(fn, std::move(*item))) {
          break;
        }
      }
      return count;
    } else {
      const std::size_t m = this->buf_mask();
      const std::size_t sh = this->buf_shift();
      const std::size_t cap = m + 1U;
      std::size_t popped = 0U;
      std::uint64_t pos = this->head_.load(std::memory_order_relaxed);

      while (popped < max_count) {
        const std::size_t max_batch =
            std::min({max_count - popped, cap, std::size_t{64}});
        std::size_t ready = 0U;
        std::int64_t first_diff = 0;
        for (; ready < max_batch; ++ready) {
          const std::uint64_t p = pos + ready;
          const std::size_t ring_slot = static_cast<std::size_t>(p) & m;
          const std::size_t phys = remap_slot_index(ring_slot, sh);
          const std::uint64_t seq =
              this->slots_.turn(phys).load(std::memory_order_acquire);
          const std::uint64_t expected = ((p >> sh) << 1U) + 1U;
          const auto diff = static_cast<std::int64_t>(seq) -
                            static_cast<std::int64_t>(expected);
          if (diff != 0) {
            if (ready == 0U) {
              first_diff = diff;
            }
            break;
          }
        }
        if (ready > 0U) [[likely]] {
          if (this->head_.compare_exchange_weak(
                  pos, pos + ready, std::memory_order_relaxed,
                  std::memory_order_acquire)) [[likely]] {
            for (std::size_t i = 0; i < ready; ++i) {
              const std::uint64_t p = pos + i;
              const std::size_t ring_slot = static_cast<std::size_t>(p) & m;
              const std::size_t phys = remap_slot_index(ring_slot, sh);
              const std::uint64_t expected = ((p >> sh) << 1U) + 1U;
              T item = this->slots_.storage(phys).move_and_destroy();
              this->slots_.turn(phys).store(expected + 1U,
                                            std::memory_order_release);
              fn(std::move(item));
            }
            this->prod_park_.notify_range(pos, ready, m);
            popped += ready;
            pos += ready;
            continue;
          }
          Backend::stlf_micro_pause();
        } else if (first_diff < 0) {
          break;
        } else {
          Backend::stlf_micro_pause();
          pos = this->head_.load(std::memory_order_relaxed);
        }
      }
      return popped;
    }
  }

 private:
  THETA_ALIGNED_NOINLINE void wait_cons_turn(std::uint64_t pos,
                                             std::size_t ring_slot,
                                             std::size_t phys,
                                             std::uint64_t expected) noexcept {
    const bool queue_empty =
        (pos >= this->tail_.load(std::memory_order_relaxed));
    this->cons_park_.wait_ticket(ring_slot, this->slots_.turn(phys), expected,
                                 /*enable_work_conserving=*/queue_empty);
  }

  THETA_FORCE_INLINE void maybe_promote_to_flood_mode(std::uint64_t pos,
                                                      std::size_t m,
                                                      std::size_t sh) noexcept {
    if (((pos & 7U) == 0U) && (m >= 15U)) [[unlikely]] {
      const std::uint64_t p_ahead = pos + 8U;
      const std::size_t phys_ahead =
          remap_slot_index(static_cast<std::size_t>(p_ahead) & m, sh);
      if (this->slots_.turn(phys_ahead).load(std::memory_order_relaxed) ==
          ((p_ahead >> sh) << 1U) + 1U) [[unlikely]] {
        this->cons_park_.promote_to_flood_mode();
      }
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE bool has_ready_item() const noexcept {
    const std::size_t m = this->buf_mask();
    const std::size_t sh = this->buf_shift();
    for (;;) {
      const std::uint64_t pos = this->head_.load(std::memory_order_acquire);
      const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
      const std::size_t phys = remap_slot_index(ring_slot, sh);
      const std::uint64_t seq =
          this->slots_.turn(phys).load(std::memory_order_acquire);
      const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
      const auto diff =
          static_cast<std::int64_t>(seq) - static_cast<std::int64_t>(expected);
      if (diff == 0) {
        return true;
      }
      if (diff < 0) {
        if (this->head_.load(std::memory_order_acquire) == pos) {
          return false;
        }
      }
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE bool try_claim_work_conserving(
      std::optional<T>& out) noexcept {
    const std::size_t m = this->buf_mask();
    const std::size_t sh = this->buf_shift();
    std::uint64_t pos = this->head_.load(std::memory_order_relaxed);
    for (;;) {
      const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
      const std::size_t phys = remap_slot_index(ring_slot, sh);
      const std::uint64_t seq =
          this->slots_.turn(phys).load(std::memory_order_acquire);
      const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
      const auto diff =
          static_cast<std::int64_t>(seq) - static_cast<std::int64_t>(expected);
      if (diff == 0) [[likely]] {
        if (this->head_.compare_exchange_weak(
                pos, pos + 1U, std::memory_order_relaxed,
                std::memory_order_acquire)) [[likely]] {
          out.emplace(this->slots_.storage(phys).move_and_destroy());
          this->slots_.turn(phys).store(expected + 1U,
                                        std::memory_order_release);
          this->prod_park_.notify_ticket(ring_slot);
          maybe_promote_to_flood_mode(pos, m, sh);
          if (this->cons_park_.has_unclaimed_waiters() && has_ready_item())
              [[unlikely]] {
            this->cons_park_.wake_one_unclaimed();
          }
          return true;
        }
        Backend::stlf_micro_pause();
      } else if (diff < 0) {
        const std::uint64_t fresh = this->head_.load(std::memory_order_acquire);
        if (fresh == pos) {
          return false;
        }
        pos = fresh;
      } else {
        Backend::stlf_micro_pause();
        pos = this->head_.load(std::memory_order_relaxed);
      }
    }
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE std::optional<T>
  pop_work_conserving() noexcept {
    std::optional<T> out;
    if (try_claim_work_conserving(out)) [[likely]] {
      return out;
    }
    const bool claimed = this->cons_park_.wait_unclaimed(
        [this, &out]() noexcept { return try_claim_work_conserving(out); },
        [this]() noexcept { return has_ready_item(); });
    if (!claimed) {
      return std::nullopt;
    }
    return out;
  }
};

// Specialization for `QueueOrder::PerProducer`: 15-slot GPR SWAR CAM lanes
template <typename Policy, QueueElement T, std::size_t kStaticBufferSize>
class BasicMPMCQueue<Policy, T, kStaticBufferSize, QueueOrder::PerProducer>
    : public LaneEngine<Policy, T, kStaticBufferSize, /*kMultiConsumer=*/true,
                        BasicMPMCQueue<Policy, T, kStaticBufferSize,
                                       QueueOrder::StrictFIFO>> {
  using Base = LaneEngine<
      Policy, T, kStaticBufferSize, /*kMultiConsumer=*/true,
      BasicMPMCQueue<Policy, T, kStaticBufferSize, QueueOrder::StrictFIFO>>;

 public:
  using Base::Base;
};

}  // namespace queue::detail

namespace arch::portable {

template <QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
using MPMCQueue = ::theta::queue::detail::BasicMPMCQueue<
    ::theta::queue::detail::PortablePolicy, T, kStaticBufferSize, kOrder>;

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using FastMPMCQueue = MPMCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>;

}  // namespace arch::portable

#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
namespace arch::linux_rseq {

template <QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
using MPMCQueue = ::theta::queue::detail::BasicMPMCQueue<
    ::theta::queue::detail::LinuxRseqPolicy, T, kStaticBufferSize, kOrder>;

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using FastMPMCQueue = MPMCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>;

}  // namespace arch::linux_rseq
#endif

template <QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
using MPMCQueue = ::theta::queue::detail::BasicMPMCQueue<
    ::theta::queue::detail::DefaultQueuePolicy, T, kStaticBufferSize, kOrder>;

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using FastMPMCQueue = MPMCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>;

}  // namespace theta
