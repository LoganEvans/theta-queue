// FILENAME: include/theta/queue/mpsc_queue.hpp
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

// Bounded Multiple-Producer, Single-Consumer concurrent queue.
//
// Supports two ordering policies via `kOrder`:
// 1. `QueueOrder::StrictFIFO` (default):
//    - Blocking `push()` / `emplace()` uses wait-free `fetch_add(1)`
//      (`LOCK XADD`) with contention-gated `PREFETCHW` + ticket-striped
//      `StripedParkLot`.
//    - Non-blocking `try_push()` / `try_emplace()` / `try_push_bulk()` uses
//      strictly lock-free Vyukov `CAS` (up to 64 verified slots per `CAS` in
//      `try_push_bulk()`) + zero-RMW single-consumer `head_` + `drain()`.
// 2. `QueueOrder::PerProducer` (`FastMPSCQueue` alias):
//    - 15-slot GPR SWAR CAM lanes (`linux_rseq` CPU lanes or `portable` 64-bit
//      thread-token SPSC lanes) with zero-RMW deficit round-robin draining.
template <typename Policy, QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
class BasicMPSCQueue : public StrictFifoRingBase<Policy, T, kStaticBufferSize,
                                                 /*kConsumerStriped=*/false> {
  using Base = StrictFifoRingBase<Policy, T, kStaticBufferSize,
                                  /*kConsumerStriped=*/false>;
  friend struct QueueTestPeer;

 public:
  using value_type = T;
  using Base::try_emplace;
  using Base::try_push;

  static constexpr std::size_t next_pow_2(std::size_t val) {
    return checked_pow2_cap(val, 2U, 1U);
  }

  BasicMPSCQueue() : Base() {}

  explicit BasicMPSCQueue(const QueueOpts& opts)
    requires(kStaticBufferSize == 0)
      : Base(opts) {}

  ~BasicMPSCQueue() {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      while (try_pop().has_value()) {
      }
    }
  }

  BasicMPSCQueue(const BasicMPSCQueue&) = delete;
  BasicMPSCQueue& operator=(const BasicMPSCQueue&) = delete;
  BasicMPSCQueue(BasicMPSCQueue&&) = delete;
  BasicMPSCQueue& operator=(BasicMPSCQueue&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  bool try_emplace(std::size_t* num_items, Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    return this->try_emplace_impl(num_items, std::forward<Args>(args)...);
  }

  bool try_push(const T& val, std::size_t* num_items) noexcept(
      std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return this->try_emplace_impl(num_items, val);
  }

  bool try_push(T&& val, std::size_t* num_items) noexcept {
    return this->try_emplace_impl(num_items, std::move(val));
  }

  std::optional<T> try_pop() noexcept {
    const std::size_t m = this->buf_mask();
    const std::size_t sh = this->buf_shift();
    const std::uint64_t pos = this->head_.load(std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = remap_slot_index(ring_slot, sh);
    const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
    if (this->slots_.turn(phys).load(std::memory_order_acquire) != expected) {
      return std::nullopt;
    }
    this->head_.store(pos + 1U, std::memory_order_release);
    std::optional<T> out{this->slots_.storage(phys).move_and_destroy()};
    this->slots_.turn(phys).store(expected + 1U, std::memory_order_release);
    this->prod_park_.notify_ticket(ring_slot);
    return out;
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
    const std::size_t m = this->buf_mask();
    const std::size_t sh = this->buf_shift();
    const std::uint64_t start_pos = this->head_.load(std::memory_order_relaxed);
    std::size_t consumed = 0U;

    const struct DrainCommitGuard {
      BasicMPSCQueue* self;
      std::uint64_t base_pos;
      std::size_t ring_m;
      std::size_t* count;
      ~DrainCommitGuard() noexcept {
        if (*count > 0U) {
          self->head_.store(base_pos + *count, std::memory_order_release);
          self->prod_park_.notify_range(base_pos, *count, ring_m);
        }
      }
    } guard{this, start_pos, m, &consumed};

    while (consumed < max_count) {
      const std::uint64_t pos = start_pos + consumed;
      const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
      const std::size_t phys = remap_slot_index(ring_slot, sh);
      const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
      if (this->slots_.turn(phys).load(std::memory_order_acquire) != expected) {
        break;
      }
      T item = this->slots_.storage(phys).move_and_destroy();
      this->slots_.turn(phys).store(expected + 1U, std::memory_order_release);
      ++consumed;
      if (!invoke_drain_visitor(fn, std::move(item))) {
        break;
      }
    }
    return consumed;
  }

  T pop() noexcept {
    const std::size_t m = this->buf_mask();
    const std::size_t sh = this->buf_shift();
    const std::uint64_t pos = this->head_.load(std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = remap_slot_index(ring_slot, sh);
    const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
    const std::atomic<std::uint64_t>* const turn_ptr = &this->slots_.turn(phys);
    if (turn_ptr->load(std::memory_order_acquire) != expected) [[unlikely]] {
      this->cons_park_.wait_until([turn_ptr, expected]() noexcept {
        return turn_ptr->load(std::memory_order_acquire) == expected;
      });
    }
    this->head_.store(pos + 1U, std::memory_order_release);
    T out{this->slots_.storage(phys).move_and_destroy()};
    this->slots_.turn(phys).store(expected + 1U, std::memory_order_release);
    this->prod_park_.notify_ticket(ring_slot);
    return out;
  }

  void pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    out = pop();
  }
};

// Specialization for `QueueOrder::PerProducer`: 15-slot GPR SWAR CAM lanes
template <typename Policy, QueueElement T, std::size_t kStaticBufferSize>
class BasicMPSCQueue<Policy, T, kStaticBufferSize, QueueOrder::PerProducer>
    : public LaneEngine<Policy, T, kStaticBufferSize, /*kMultiConsumer=*/false,
                        BasicMPSCQueue<Policy, T, kStaticBufferSize,
                                       QueueOrder::StrictFIFO>> {
  using Base = LaneEngine<
      Policy, T, kStaticBufferSize, /*kMultiConsumer=*/false,
      BasicMPSCQueue<Policy, T, kStaticBufferSize, QueueOrder::StrictFIFO>>;

 public:
  using Base::Base;
};

}  // namespace queue::detail

namespace arch::portable {

template <QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
using MPSCQueue = ::theta::queue::detail::BasicMPSCQueue<
    ::theta::queue::detail::PortablePolicy, T, kStaticBufferSize, kOrder>;

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using FastMPSCQueue = MPSCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>;

}  // namespace arch::portable

#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
namespace arch::linux_rseq {

template <QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
using MPSCQueue = ::theta::queue::detail::BasicMPSCQueue<
    ::theta::queue::detail::LinuxRseqPolicy, T, kStaticBufferSize, kOrder>;

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using FastMPSCQueue = MPSCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>;

}  // namespace arch::linux_rseq
#endif

template <QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
using MPSCQueue = ::theta::queue::detail::BasicMPSCQueue<
    ::theta::queue::detail::DefaultQueuePolicy, T, kStaticBufferSize, kOrder>;

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using FastMPSCQueue = MPSCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>;

}  // namespace theta
