// FILENAME: include/theta/queue/spsc_queue.hpp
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
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <theta/arch.hpp>
#include <theta/queue/detail/ring_common.hpp>
#include <theta/queue/queue_opts.hpp>
#include <type_traits>
#include <utility>

namespace theta {
namespace queue::detail {

struct EmptySpscCapMeta {};

struct DynamicSpscCapMeta {
  std::size_t cap;
  std::size_t mask;
};

// Bounded Single-Producer, Single-Consumer lock-free ring queue.
//
// - Full `N`-Element Usable Capacity (STL Convention vs Folly Note):
//   Unlike `folly::ProducerConsumerQueue<T>(N)`, which steals 1 sentinel slot
//   and can hold only `N - 1` elements, `SPSCQueue<T, N>` (and dynamic
//   `SPSCQueue<T>(QueueOpts{}.set_max_size(N))`) supports any capacity `N >= 1`
//   (both power-of-two and non-power-of-two) with `capacity() == N` and fits
//   all `N` elements before full using monotonic `head_`/`tail_` counters over
//   a power-of-two internal ring.
// - Linear slot layout for L1D write-combining, 128B-isolated producer/consumer
//   cache lines with local head/tail shadows, frameless 2-tier asymmetric
//   wakeup, and exception-safe `try_push_bulk` / `try_pop_bulk` / `drain`.
template <typename Policy, QueueElement T, std::size_t kStaticBufferSize = 0>
class BasicSPSCQueue {
  using Slot = RawSlotStorage<T>;
  using ParkLot = typename Policy::AsymmetricPark;

  static_assert(kStaticBufferSize == 0 ||
                    (kStaticBufferSize <= ((SIZE_MAX >> 1U) + 1U) &&
                     std::bit_ceil(std::max<std::size_t>(kStaticBufferSize,
                                                         2U)) <=
                         (SIZE_MAX / sizeof(Slot))),
                "kStaticBufferSize exceeds representable SPSC ring size");

  friend struct QueueTestPeer;

  static constexpr std::size_t kSlotAlign = std::max<std::size_t>(
      kHardwareDestructiveInterferenceSize, alignof(Slot));
  static constexpr std::size_t kStaticRingLen =
      (kStaticBufferSize != 0)
          ? std::bit_ceil(std::max<std::size_t>(kStaticBufferSize, 2U))
          : 0U;

  static DynamicSpscCapMeta resolve_dynamic_meta(const QueueOpts& opts) {
    const std::size_t cap = std::max<std::size_t>(opts.max_size(), 1U);
    const std::size_t ring_len = checked_pow2_cap(cap, 2U, sizeof(Slot));
    return {cap, ring_len - 1U};
  }

  explicit BasicSPSCQueue(DynamicSpscCapMeta dyn)
      : cap_meta_(dyn), slots_(aligned_alloc_uninit<Slot>(dyn.mask + 1U)) {}

 public:
  using value_type = T;

  BasicSPSCQueue()
    requires(kStaticBufferSize != 0)
      : cap_meta_{}, slots_(aligned_alloc_uninit<Slot>(kStaticRingLen)) {}

  BasicSPSCQueue()
    requires(kStaticBufferSize == 0)
      : BasicSPSCQueue(resolve_dynamic_meta(QueueOpts{})) {}

  explicit BasicSPSCQueue(const QueueOpts& opts)
    requires(kStaticBufferSize == 0)
      : BasicSPSCQueue(resolve_dynamic_meta(opts)) {}

  ~BasicSPSCQueue() {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      const std::size_t t = tail_.load(std::memory_order_relaxed);
      const std::size_t m = ring_mask();
      for (std::size_t h = head_.load(std::memory_order_relaxed); h != t; ++h) {
        slots_[h & m].destroy();
      }
    }
    destroy_spsc_core(slots_, kSlotAlign,
                      prod_park_.load(std::memory_order_acquire),
                      cons_park_.load(std::memory_order_acquire));
  }

  BasicSPSCQueue(const BasicSPSCQueue&) = delete;
  BasicSPSCQueue& operator=(const BasicSPSCQueue&) = delete;
  BasicSPSCQueue(BasicSPSCQueue&&) = delete;
  BasicSPSCQueue& operator=(BasicSPSCQueue&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  bool try_emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    const std::size_t cap = max_cap();
    const std::size_t t = tail_.load(std::memory_order_relaxed);
    if ((t - head_cache_) >= cap) [[unlikely]] {
      const std::size_t hc = head_.load(std::memory_order_acquire);
      head_cache_ = hc;
      if ((t - hc) >= cap) {
        return false;
      }
    }
    slots_[t & ring_mask()].construct(std::forward<Args>(args)...);
    tail_.store(t + 1U, std::memory_order_release);
    ParkLot::notify_slot(cons_park_);
    return true;
  }

  bool try_push(const T& val) noexcept(std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return try_emplace(val);
  }

  bool try_push(T&& val) noexcept { return try_emplace(std::move(val)); }

  std::size_t try_push_bulk(std::span<const T> items) noexcept(
      std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return try_push_bulk(items.data(), items.size());
  }

  template <typename InputIt>
  std::size_t try_push_bulk(InputIt first, std::size_t count) noexcept(
      std::is_nothrow_constructible_v<T, decltype(*first)> &&
      noexcept(*first) && noexcept(++first)) {
    if (count == 0U) {
      return 0U;
    }
    const std::size_t cap = max_cap();
    const std::size_t m = ring_mask();
    const std::size_t ring_len = m + 1U;
    const std::size_t t = tail_.load(std::memory_order_relaxed);
    std::size_t used = t - head_cache_;
    if (used >= cap || (cap - used) < count) {
      head_cache_ = head_.load(std::memory_order_acquire);
      used = t - head_cache_;
      if (used >= cap) {
        return 0U;
      }
    }
    const std::size_t n = std::min(count, cap - used);
    const std::size_t start_idx = t & m;
    const std::size_t first_span = std::min(n, ring_len - start_idx);
    const std::size_t second_span = n - first_span;

    if constexpr (std::is_trivially_copyable_v<T> &&
                  (std::same_as<InputIt, const T*> ||
                   std::same_as<InputIt, T*>)) {
      std::memcpy(slots_ + start_idx, first, first_span * sizeof(T));
      if (second_span > 0U) {
        std::memcpy(slots_, first + first_span, second_span * sizeof(T));
      }
      tail_.store(t + n, std::memory_order_release);
      ParkLot::notify_slot(cons_park_);
      return n;
    } else {
      std::size_t constructed = 0U;
      const struct PushCommitGuard {
        BasicSPSCQueue* self;
        std::size_t base_t;
        std::size_t* pushed_count;
        ~PushCommitGuard() noexcept {
          if (*pushed_count > 0U) {
            self->tail_.store(base_t + *pushed_count,
                              std::memory_order_release);
            ParkLot::notify_slot(self->cons_park_);
          }
        }
      } commit{this, t, &constructed};

      for (; constructed < n; ++first) {
        slots_[(t + constructed) & m].construct(*first);
        ++constructed;
      }
      return constructed;
    }
  }

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  void emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    const std::size_t cap = max_cap();
    const std::size_t t = tail_.load(std::memory_order_relaxed);
    if ((t - head_cache_) >= cap) [[unlikely]] {
      head_cache_ = head_.load(std::memory_order_acquire);
      if ((t - head_cache_) >= cap) {
        const std::atomic<std::size_t>* const head_ptr = &head_;
        ParkLot::wait_slot_until(prod_park_, [head_ptr, t, cap]() noexcept {
          return (t - head_ptr->load(std::memory_order_acquire)) < cap;
        });
        head_cache_ = head_.load(std::memory_order_acquire);
      }
    }
    slots_[t & ring_mask()].construct(std::forward<Args>(args)...);
    tail_.store(t + 1U, std::memory_order_release);
    ParkLot::notify_slot(cons_park_);
  }

  void push(const T& val) noexcept(std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    emplace(val);
  }

  void push(T&& val) noexcept { emplace(std::move(val)); }

  std::optional<T> try_pop() noexcept {
    const std::size_t h = head_.load(std::memory_order_relaxed);
    if (h == tail_cache_) {
      const std::size_t tc = tail_.load(std::memory_order_acquire);
      if (h == tc) {
        return std::nullopt;
      }
      tail_cache_ = tc;
    }
    std::optional<T> out{slots_[h & ring_mask()].move_and_destroy()};
    head_.store(h + 1U, std::memory_order_release);
    ParkLot::notify_slot(prod_park_);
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
    if constexpr (std::is_trivially_copyable_v<T> &&
                  std::same_as<OutputIt, T*>) {
      if (max_count == 0U) {
        return 0U;
      }
      const std::size_t m = ring_mask();
      const std::size_t ring_len = m + 1U;
      const std::size_t h = head_.load(std::memory_order_relaxed);
      std::size_t avail = tail_cache_ - h;
      if (avail == 0U) {
        tail_cache_ = tail_.load(std::memory_order_acquire);
        avail = tail_cache_ - h;
        if (avail == 0U) {
          return 0U;
        }
      }
      const std::size_t n = std::min(max_count, avail);
      const std::size_t start_idx = h & m;
      const std::size_t first_span = std::min(n, ring_len - start_idx);
      const std::size_t second_span = n - first_span;

      std::memcpy(out, slots_ + start_idx, first_span * sizeof(T));
      if (second_span > 0U) {
        std::memcpy(out + first_span, slots_, second_span * sizeof(T));
      }
      head_.store(h + n, std::memory_order_release);
      ParkLot::notify_slot(prod_park_);
      return n;
    } else {
      return drain(
          [&](T&& item) noexcept(
              noexcept(*out = std::move(item)) && noexcept(++out)) {
            *out = std::move(item);
            ++out;
          },
          max_count);
    }
  }

  template <typename Func>
  std::size_t drain(Func&& fn, std::size_t max_count = SIZE_MAX) noexcept(
      std::is_nothrow_invocable_v<Func&, T&&>) {
    if (max_count == 0U) {
      return 0U;
    }
    const std::size_t m = ring_mask();
    const std::size_t h = head_.load(std::memory_order_relaxed);
    std::size_t avail = tail_cache_ - h;
    if (avail == 0U) {
      tail_cache_ = tail_.load(std::memory_order_acquire);
      avail = tail_cache_ - h;
      if (avail == 0U) {
        return 0U;
      }
    }
    const std::size_t limit = std::min(max_count, avail);
    std::size_t consumed = 0U;

    const struct CommitGuard {
      BasicSPSCQueue* self;
      std::size_t start_h;
      std::size_t* count;
      ~CommitGuard() noexcept {
        if (*count > 0U) {
          self->head_.store(start_h + *count, std::memory_order_release);
          ParkLot::notify_slot(self->prod_park_);
        }
      }
    } commit{this, h, &consumed};

    while (consumed < limit) {
      Slot& slot = slots_[(h + consumed) & m];
      T item = slot.move_and_destroy();
      ++consumed;
      if (!invoke_drain_visitor(fn, std::move(item))) {
        break;
      }
    }
    return consumed;
  }

  T pop() noexcept {
    const std::size_t h = head_.load(std::memory_order_relaxed);
    if (h == tail_cache_) {
      tail_cache_ = tail_.load(std::memory_order_acquire);
      if (h == tail_cache_) {
        const std::atomic<std::size_t>* const tail_ptr = &tail_;
        ParkLot::wait_slot_until(cons_park_, [tail_ptr, h]() noexcept {
          return tail_ptr->load(std::memory_order_acquire) != h;
        });
        tail_cache_ = tail_.load(std::memory_order_acquire);
      }
    }
    T out{slots_[h & ring_mask()].move_and_destroy()};
    head_.store(h + 1U, std::memory_order_release);
    ParkLot::notify_slot(prod_park_);
    return out;
  }

  void pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    out = pop();
  }

  [[nodiscard]] std::size_t size() const noexcept {
    const std::size_t h = head_.load(std::memory_order_acquire);
    const std::size_t t = tail_.load(std::memory_order_acquire);
    const auto diff = static_cast<std::ptrdiff_t>(t - h);
    if (diff <= 0) {
      return 0U;
    }
    return std::min(static_cast<std::size_t>(diff), max_cap());
  }

  [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

  [[nodiscard]] std::size_t capacity() const noexcept { return max_cap(); }

  [[nodiscard]] std::size_t max_capacity() const noexcept { return max_cap(); }

 private:
  [[nodiscard]] THETA_FORCE_INLINE constexpr std::size_t max_cap()
      const noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return kStaticBufferSize;
    } else {
      return cap_meta_.cap;
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE constexpr std::size_t ring_mask()
      const noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return kStaticRingLen - 1U;
    } else {
      return cap_meta_.mask;
    }
  }

  [[no_unique_address]] std::conditional_t<
      kStaticBufferSize != 0, EmptySpscCapMeta, DynamicSpscCapMeta> cap_meta_;
  Slot* const slots_;
  std::atomic<AsymmetricParkState*> prod_park_{nullptr};
  std::atomic<AsymmetricParkState*> cons_park_{nullptr};

  alignas(kHardwareDestructiveInterferenceSize) std::atomic<std::size_t> tail_{
      0};
  std::size_t head_cache_{0};

  alignas(kHardwareDestructiveInterferenceSize) std::atomic<std::size_t> head_{
      0};
  std::size_t tail_cache_{0};
};

}  // namespace queue::detail

namespace arch::portable {

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using SPSCQueue = ::theta::queue::detail::BasicSPSCQueue<
    ::theta::queue::detail::PortablePolicy, T, kStaticBufferSize>;

}  // namespace arch::portable

#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
namespace arch::linux_rseq {

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using SPSCQueue = ::theta::queue::detail::BasicSPSCQueue<
    ::theta::queue::detail::LinuxRseqPolicy, T, kStaticBufferSize>;

}  // namespace arch::linux_rseq
#endif

template <QueueElement T, std::size_t kStaticBufferSize = 0>
using SPSCQueue = ::theta::queue::detail::BasicSPSCQueue<
    ::theta::queue::detail::DefaultQueuePolicy, T, kStaticBufferSize>;

}  // namespace theta
