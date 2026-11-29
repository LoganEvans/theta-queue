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
#include <theta/queue/detail/ring_common.hpp>
#include <theta/queue/detail/rseq_lane_engine.hpp>
#include <theta/queue/queue_opts.hpp>
#include <type_traits>
#include <utility>

namespace theta {

// Bounded Multiple-Producer, Single-Consumer concurrent queue.
//
// Supports two ordering policies via `kOrder`:
// 1. `QueueOrder::StrictFIFO` (default):
//    - Blocking `push()` / `emplace()` uses wait-free `fetch_add(1)`
//      (`LOCK XADD`) with contention-gated `PREFETCHW` + ticket-striped
//      `StripedParkLot`.
//    - Non-blocking `try_push()` / `try_emplace()` / `try_push_bulk()` uses
//      strictly lock-free Vyukov `CAS` (up to 64 verified slots per `CAS` in
//      `try_push_bulk()`) + `stlf_micro_pause` contention backoff + zero-RMW
//      single-consumer `head_` line + bulk zero-copy `drain()`.
// 2. `QueueOrder::PerProducer` (`FastMPSCQueue` alias):
//    - 2-Tier Linux `rseq` + 7-slot SIMD CPU CAM lanes with zero-RMW deficit
//      round-robin single-consumer draining.
template <QueueElement T, std::size_t kStaticBufferSize = 0,
          QueueOrder kOrder = QueueOrder::StrictFIFO>
class MPSCQueue {
  friend struct queue::detail::QueueTestPeer;
  static_assert(kStaticBufferSize == 0 ||
                    (std::has_single_bit(kStaticBufferSize) &&
                     kStaticBufferSize >= 2),
                "kStaticBufferSize must be 0 (dynamic) or a power of 2 >= 2");

  static constexpr std::size_t resolve_cap(const QueueOpts& opts) noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return kStaticBufferSize;
    } else {
      constexpr std::size_t kMinSize = 2;
      return std::bit_ceil(std::max(opts.max_size(), kMinSize));
    }
  }

 public:
  using value_type = T;

  static constexpr std::size_t next_pow_2(std::size_t val) noexcept {
    constexpr std::size_t kMinSize = 2;
    return std::bit_ceil(std::max(val, kMinSize));
  }

  explicit MPSCQueue(QueueOpts opts = QueueOpts{})
      : cap_(resolve_cap(opts)),
        mask_(cap_ - 1U),
        shift_(static_cast<std::size_t>(std::countr_zero(cap_))),
        slots_(cap_) {}

  ~MPSCQueue() {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      while (try_pop().has_value()) {
      }
    }
  }

  MPSCQueue(const MPSCQueue&) = delete;
  MPSCQueue& operator=(const MPSCQueue&) = delete;
  MPSCQueue(MPSCQueue&&) = delete;
  MPSCQueue& operator=(MPSCQueue&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  bool try_emplace(std::size_t* num_items, Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    std::uint64_t pos = tail_.load(std::memory_order_relaxed);
    for (;;) {
      const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
      const std::size_t phys = queue::detail::remap_slot_index(ring_slot, sh);
      const std::uint64_t seq =
          slots_.turn(phys).load(std::memory_order_acquire);
      const std::uint64_t expected = (pos >> sh) << 1U;
      const auto diff =
          static_cast<std::int64_t>(seq) - static_cast<std::int64_t>(expected);
      if (diff == 0) [[likely]] {
        if (tail_.compare_exchange_weak(pos, pos + 1U,
                                        std::memory_order_relaxed,
                                        std::memory_order_acquire)) [[likely]] {
          if ((pos & 63U) == 0U) [[unlikely]] {
            pf_gate_.note_touch();
          }
          slots_.storage(phys).construct(std::forward<Args>(args)...);
          slots_.turn(phys).store(expected + 1U, std::memory_order_release);
          if (pf_gate_.is_multi_cpu()) {
            slots_.demote_handoff(phys);
          }
          cons_park_.notify_if_waiters();
          if (num_items != nullptr) {
            const std::uint64_t h = head_.load(std::memory_order_acquire);
            *num_items =
                (pos + 1U > h) ? static_cast<std::size_t>((pos + 1U) - h) : 1U;
          }
          return true;
        }
        queue::detail::ArchBackend::stlf_micro_pause();
      } else if (diff < 0) {
        if (num_items != nullptr) {
          *num_items = capacity();
        }
        return false;
      } else {
        queue::detail::ArchBackend::stlf_micro_pause();
        pos = tail_.load(std::memory_order_relaxed);
      }
    }
  }

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  bool try_emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    return try_emplace(nullptr, std::forward<Args>(args)...);
  }

  bool try_push(const T& val) noexcept(std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return try_emplace(nullptr, val);
  }

  bool try_push(T&& val) noexcept {
    return try_emplace(nullptr, std::move(val));
  }

  bool try_push(const T& val, std::size_t* num_items) noexcept(
      std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return try_emplace(num_items, val);
  }

  bool try_push(T&& val, std::size_t* num_items) noexcept {
    return try_emplace(num_items, std::move(val));
  }

  std::size_t try_push_bulk(std::span<const T> items) noexcept(
      std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return try_push_bulk(items.data(), items.size());
  }

  template <typename InputIt>
  std::size_t try_push_bulk(InputIt first, std::size_t count) noexcept(
      std::is_nothrow_constructible_v<T, decltype(*first)>) {
    if (count == 0U) {
      return 0U;
    }
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    const std::size_t cap = m + 1U;
    std::size_t pushed = 0U;
    std::uint64_t pos = tail_.load(std::memory_order_relaxed);

    while (pushed < count) {
      const std::size_t max_batch =
          std::min({count - pushed, cap, std::size_t{64}});
      std::size_t ready = 0U;
      std::int64_t first_diff = 0;
      for (; ready < max_batch; ++ready) {
        const std::uint64_t p = pos + ready;
        const std::size_t ring_slot = static_cast<std::size_t>(p) & m;
        const std::size_t phys = queue::detail::remap_slot_index(ring_slot, sh);
        const std::uint64_t seq =
            slots_.turn(phys).load(std::memory_order_acquire);
        const std::uint64_t expected = (p >> sh) << 1U;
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
        if (tail_.compare_exchange_weak(pos, pos + ready,
                                        std::memory_order_relaxed,
                                        std::memory_order_acquire)) [[likely]] {
          for (std::size_t i = 0; i < ready; ++i, ++first) {
            const std::uint64_t p = pos + i;
            const std::size_t ring_slot = static_cast<std::size_t>(p) & m;
            const std::size_t phys =
                queue::detail::remap_slot_index(ring_slot, sh);
            const std::uint64_t expected = (p >> sh) << 1U;
            slots_.storage(phys).construct(*first);
            slots_.turn(phys).store(expected + 1U, std::memory_order_release);
          }
          cons_park_.notify_if_waiters();
          pushed += ready;
          pos += ready;
          continue;
        }
        queue::detail::ArchBackend::stlf_micro_pause();
      } else if (first_diff < 0) {
        break;
      } else {
        queue::detail::ArchBackend::stlf_micro_pause();
        pos = tail_.load(std::memory_order_relaxed);
      }
    }
    return pushed;
  }

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  void emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    const std::uint64_t pos = tail_.fetch_add(1U, std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = queue::detail::remap_slot_index(ring_slot, sh);
    const bool multi_cpu = pf_gate_.should_prefetch();
    if (multi_cpu) {
      slots_.prefetch_write(phys);
    }
    const std::uint64_t expected = (pos >> sh) << 1U;
    if (slots_.turn(phys).load(std::memory_order_acquire) != expected)
        [[unlikely]] {
      prod_park_.wait_ticket(ring_slot, slots_.turn(phys), expected,
                             /*enable_work_conserving=*/false);
    }
    slots_.storage(phys).construct(std::forward<Args>(args)...);
    slots_.turn(phys).store(expected + 1U, std::memory_order_release);
    if (multi_cpu) {
      slots_.demote_handoff(phys);
    }
    cons_park_.notify_if_waiters();
  }

  void push(const T& val) noexcept(std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    emplace(val);
  }

  void push(T&& val) noexcept { emplace(std::move(val)); }

  std::optional<T> try_pop() noexcept {
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    const std::uint64_t pos = head_.load(std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = queue::detail::remap_slot_index(ring_slot, sh);
    const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
    if (slots_.turn(phys).load(std::memory_order_acquire) != expected) {
      return std::nullopt;
    }
    if ((pos & 63U) == 0U) [[unlikely]] {
      pf_gate_.note_touch();
    }
    head_.store(pos + 1U, std::memory_order_release);
    std::optional<T> out{slots_.storage(phys).move_and_destroy()};
    slots_.turn(phys).store(expected + 1U, std::memory_order_release);
    prod_park_.notify_ticket(ring_slot);
    return out;
  }

  bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    const std::uint64_t pos = head_.load(std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = queue::detail::remap_slot_index(ring_slot, sh);
    const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
    if (slots_.turn(phys).load(std::memory_order_acquire) != expected) {
      return false;
    }
    if ((pos & 63U) == 0U) [[unlikely]] {
      pf_gate_.note_touch();
    }
    head_.store(pos + 1U, std::memory_order_release);
    slots_.storage(phys).move_into_and_destroy(out);
    slots_.turn(phys).store(expected + 1U, std::memory_order_release);
    prod_park_.notify_ticket(ring_slot);
    return true;
  }

  template <typename OutputIt>
  std::size_t
  try_pop_bulk(OutputIt out, std::size_t max_count = SIZE_MAX) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    return drain(
        [&](T&& item) noexcept(std::is_nothrow_move_assignable_v<T>) {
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
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    const std::uint64_t start_pos = head_.load(std::memory_order_relaxed);
    std::size_t consumed = 0U;

    for (; consumed < max_count; ++consumed) {
      const std::uint64_t pos = start_pos + consumed;
      const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
      const std::size_t phys = queue::detail::remap_slot_index(ring_slot, sh);
      const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
      if (slots_.turn(phys).load(std::memory_order_acquire) != expected) {
        break;
      }
      T* p = slots_.storage(phys).ptr();
      const bool cont = queue::detail::invoke_drain_visitor(fn, std::move(*p));
      std::destroy_at(p);
      slots_.turn(phys).store(expected + 1U, std::memory_order_release);
      if (!cont) {
        ++consumed;
        break;
      }
    }
    if (consumed > 0U) {
      head_.store(start_pos + consumed, std::memory_order_release);
      prod_park_.notify_range(start_pos, consumed, m);
    }
    return consumed;
  }

  T pop() noexcept {
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    const std::uint64_t pos = head_.load(std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = queue::detail::remap_slot_index(ring_slot, sh);
    const std::uint64_t expected = ((pos >> sh) << 1U) + 1U;
    const std::atomic<std::uint64_t>* const turn_ptr = &slots_.turn(phys);
    if (turn_ptr->load(std::memory_order_acquire) != expected) [[unlikely]] {
      cons_park_.wait_until([turn_ptr, expected]() noexcept {
        return turn_ptr->load(std::memory_order_acquire) == expected;
      });
    }
    head_.store(pos + 1U, std::memory_order_release);
    T out{slots_.storage(phys).move_and_destroy()};
    slots_.turn(phys).store(expected + 1U, std::memory_order_release);
    prod_park_.notify_ticket(ring_slot);
    return out;
  }

  void pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    out = pop();
  }

  [[nodiscard]] std::size_t size() const noexcept {
    const std::uint64_t h = head_.load(std::memory_order_acquire);
    const std::uint64_t t = tail_.load(std::memory_order_acquire);
    if (t <= h) {
      return 0U;
    }
    const auto diff = static_cast<std::size_t>(t - h);
    const std::size_t c = capacity();
    return diff < c ? diff : c;
  }

  [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

  [[nodiscard]] std::size_t capacity() const noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return kStaticBufferSize;
    } else {
      return cap_;
    }
  }

 private:
  [[nodiscard]] THETA_FORCE_INLINE constexpr std::size_t buf_mask()
      const noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return kStaticBufferSize - 1U;
    } else {
      return mask_;
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE constexpr std::size_t buf_shift()
      const noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return static_cast<std::size_t>(std::countr_zero(kStaticBufferSize));
    } else {
      return shift_;
    }
  }

  const std::size_t cap_;
  const std::size_t mask_;
  const std::size_t shift_;
  queue::detail::TurnSlotArray<T> slots_;
  queue::detail::StripedParkLot<16> prod_park_;
  queue::detail::AsymmetricParkLot cons_park_;

  queue::detail::ContentionPrefetchGate pf_gate_;

  alignas(
      kHardwareDestructiveInterferenceSize) std::atomic<std::uint64_t> tail_{0};

  alignas(
      kHardwareDestructiveInterferenceSize) std::atomic<std::uint64_t> head_{0};
};

// Specialization for `QueueOrder::PerProducer`: 2-Tier `rseq` + 7-slot SIMD CAM
template <QueueElement T, std::size_t kStaticBufferSize>
class MPSCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>
    : public queue::detail::RseqLaneEngine<
          T, kStaticBufferSize, /*kMultiConsumer=*/false,
          MPSCQueue<T, kStaticBufferSize, QueueOrder::StrictFIFO>> {
  using Base = queue::detail::RseqLaneEngine<
      T, kStaticBufferSize, /*kMultiConsumer=*/false,
      MPSCQueue<T, kStaticBufferSize, QueueOrder::StrictFIFO>>;

 public:
  using Base::Base;
};

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using FastMPSCQueue = MPSCQueue<T, kStaticBufferSize, QueueOrder::PerProducer>;

}  // namespace theta
