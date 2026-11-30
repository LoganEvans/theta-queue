// FILENAME: include/theta/queue/unbounded_queue.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <theta/arch.hpp>
#include <theta/queue/detail/ring_common.hpp>
#include <theta/queue/queue_opts.hpp>
#include <type_traits>
#include <utility>

namespace theta {
namespace queue::detail {

// Elastic flat-slab unbounded concurrent queue (`BasicUnboundedQueue`)
// parameterized over backend policy (`LinuxRseqPolicy` / `PortablePolicy`).
template <typename Policy, QueueElement T, bool kSingleProducer = false,
          bool kSingleConsumer = false, std::size_t kLgSlab = 9>
class BasicUnboundedQueue;

// ============================================================================
// Specialization 1: Unbounded SPSC (`USPSCQueue`) — Circular-Then-Chained Slabs
// ============================================================================
template <typename Policy, QueueElement T, std::size_t kLgSlab>
class BasicUnboundedQueue<Policy, T, true, true, kLgSlab> {
  static_assert(kLgSlab >= 2 && kLgSlab <= 20,
                "kLgSlab must be in [2, 20] (4 .. 1,048,576 slots per slab)");

  static constexpr std::size_t kSlabCap = std::size_t{1} << kLgSlab;
  static constexpr std::size_t kMask = kSlabCap - 1U;
  friend struct QueueTestPeer;
  using Slot = RawSlotStorage<T>;
  using ParkLot = typename Policy::AsymmetricPark;

  struct alignas(kHardwareDestructiveInterferenceSize) Slab {
    alignas(kHardwareDestructiveInterferenceSize)
        std::atomic<std::uint64_t> write_pos{0};
    std::atomic<Slab*> next{nullptr};
    Slab* free_next{nullptr};
    alignas(
        kHardwareDestructiveInterferenceSize) std::array<Slot, kSlabCap> data;
  };

  static Slab* alloc_slab() {
    Slab* raw = aligned_alloc_uninit<Slab>(1U);
    std::construct_at(&raw->write_pos, std::uint64_t{0});
    std::construct_at(&raw->next, nullptr);
    raw->free_next = nullptr;
    return raw;
  }

  static void free_slab(Slab* s) noexcept { aligned_free_uninit(s); }

 public:
  using value_type = T;

  BasicUnboundedQueue() {
    Slab* initial = alloc_slab();
    prod_slab_ = initial;
    cons_slab_ = initial;
    latest_prod_slab_.store(initial, std::memory_order_relaxed);
    active_cons_slab_.store(initial, std::memory_order_relaxed);
  }

  ~BasicUnboundedQueue() {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      while (try_pop().has_value()) {
      }
    }
    Slab* cur = cons_slab_;
    while (cur != nullptr) {
      Slab* nxt = cur->next.load(std::memory_order_relaxed);
      free_slab(cur);
      cur = nxt;
    }
    Slab* f = free_head_.load(std::memory_order_relaxed);
    while (f != nullptr) {
      Slab* nxt = f->free_next;
      free_slab(f);
      f = nxt;
    }
  }

  BasicUnboundedQueue(const BasicUnboundedQueue&) = delete;
  BasicUnboundedQueue& operator=(const BasicUnboundedQueue&) = delete;
  BasicUnboundedQueue(BasicUnboundedQueue&&) = delete;
  BasicUnboundedQueue& operator=(BasicUnboundedQueue&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  void emplace(Args&&... args) {
    Slab* s = prod_slab_;
    const std::uint64_t w = prod_w_;
    if (w - prod_r_cache_ < kSlabCap) [[likely]] {
      s->data[static_cast<std::size_t>(w) & kMask].construct(
          std::forward<Args>(args)...);
      prod_w_ = w + 1U;
      s->write_pos.store(w + 1U, std::memory_order_release);
      cons_park_.notify_if_waiters();
      return;
    }
    emplace_slow(s, w, std::forward<Args>(args)...);
  }

  void push(const T& val)
    requires std::copy_constructible<T>
  {
    emplace(val);
  }

  void push(T&& val) { emplace(std::move(val)); }

  bool try_push(const T& val)
    requires std::copy_constructible<T>
  {
    emplace(val);
    return true;
  }

  bool try_push(T&& val) {
    emplace(std::move(val));
    return true;
  }

  std::size_t try_push_bulk(std::span<const T> items)
    requires std::copy_constructible<T>
  {
    return try_push_bulk<std::span<const T>&>(items);
  }

  template <std::ranges::input_range R>
    requires std::ranges::sized_range<R> &&
             std::constructible_from<T, std::ranges::range_reference_t<R>>
  std::size_t try_push_bulk(R&& items) {
    const auto range_size = std::ranges::size(items);
    if constexpr (sizeof(range_size) > sizeof(std::size_t)) {
      if (range_size > SIZE_MAX) [[unlikely]] {
        throw std::bad_alloc{};
      }
    }
    const auto count = static_cast<std::size_t>(range_size);
    using InputIt = std::ranges::iterator_t<R>;
    InputIt first = std::ranges::begin(items);
    if (count == 0U) {
      return 0U;
    }
    Slab* s = prod_slab_;
    const std::uint64_t w = prod_w_;
    if (count <= kSlabCap && (w - prod_r_cache_) <= (kSlabCap - count))
        [[likely]] {
      std::size_t constructed = 0U;
      const struct PushCommitGuard {
        BasicUnboundedQueue* self;
        Slab* slab;
        std::uint64_t base_w;
        std::size_t* pushed_count;
        ~PushCommitGuard() noexcept {
          if (*pushed_count > 0U) {
            const std::uint64_t new_w = base_w + *pushed_count;
            self->prod_w_ = new_w;
            slab->write_pos.store(new_w, std::memory_order_release);
            self->cons_park_.notify_if_waiters();
          }
        }
      } commit{this, s, w, &constructed};

      for (; constructed < count; ++first) {
        s->data[static_cast<std::size_t>(w + constructed) & kMask].construct(
            *first);
        ++constructed;
      }
      return constructed;
    }
    reserve_free_slabs_for(count);
    for (std::size_t i = 0; i < count; ++i, ++first) {
      emplace(*first);
    }
    return count;
  }

  std::optional<T> try_pop() noexcept {
    const std::uint64_t r = cons_r_;
    Slab* s = cons_slab_;
    if (r == cons_w_cache_) {
      const std::uint64_t w = s->write_pos.load(std::memory_order_acquire);
      if (r == w) {
        if (s->next.load(std::memory_order_acquire) == nullptr) [[likely]] {
          return std::nullopt;
        }
        return pop_advance_slab_slow(r);
      }
      cons_w_cache_ = w;
      cons_is_same_slab_ = (s->next.load(std::memory_order_relaxed) == nullptr);
    }
    std::optional<T> out{
        s->data[static_cast<std::size_t>(r) & kMask].move_and_destroy()};
    cons_r_ = r + 1U;
    if (cons_is_same_slab_) [[likely]] {
      active_read_pos_.store(r + 1U, std::memory_order_release);
    } else {
      total_popped_.store(r + 1U, std::memory_order_relaxed);
    }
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
    std::size_t total = 0U;
    while (total < max_count) {
      const std::uint64_t r = cons_r_;
      Slab* s = cons_slab_;
      if (r == cons_w_cache_) {
        const std::uint64_t w = s->write_pos.load(std::memory_order_acquire);
        if (r == w) {
          if (s->next.load(std::memory_order_acquire) == nullptr) [[likely]] {
            break;
          }
          std::optional<T> slow = pop_advance_slab_slow(r);
          if (!slow.has_value()) {
            break;
          }
          ++total;
          if (!invoke_drain_visitor(fn, std::move(*slow))) {
            break;
          }
          continue;
        }
        cons_w_cache_ = w;
        cons_is_same_slab_ =
            (s->next.load(std::memory_order_relaxed) == nullptr);
      }
      const auto avail = static_cast<std::size_t>(cons_w_cache_ - r);
      const std::size_t limit = std::min(max_count - total, avail);
      std::size_t consumed = 0U;
      bool stop = false;

      const struct DrainCommitGuard {
        BasicUnboundedQueue* self;
        std::uint64_t start_r;
        std::size_t* count;
        std::size_t* total_acc;
        ~DrainCommitGuard() noexcept {
          if (*count > 0U) {
            const std::uint64_t new_r = start_r + *count;
            self->cons_r_ = new_r;
            if (self->cons_is_same_slab_) [[likely]] {
              self->active_read_pos_.store(new_r, std::memory_order_release);
            } else {
              self->total_popped_.store(new_r, std::memory_order_relaxed);
            }
            *total_acc += *count;
          }
        }
      } guard{this, r, &consumed, &total};

      while (consumed < limit) {
        Slot& slot = s->data[static_cast<std::size_t>(r + consumed) & kMask];
        T item = slot.move_and_destroy();
        ++consumed;
        if (!invoke_drain_visitor(fn, std::move(item))) {
          stop = true;
          break;
        }
      }
      if (stop) {
        break;
      }
    }
    return total;
  }

  T pop() noexcept {
    if (std::optional<T> fast = try_pop(); fast.has_value()) [[likely]] {
      return std::move(*fast);
    }
    std::optional<T> res;
    cons_park_.wait_until([this, &res]() noexcept {
      if (!res.has_value()) {
        if (auto item = try_pop(); item.has_value()) {
          res.emplace(std::move(*item));
        }
      }
      return res.has_value();
    });
    if (!res.has_value()) {
      std::unreachable();
    }
    return std::move(*res);
  }

  void pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    out = pop();
  }

  [[nodiscard]] std::size_t size() const noexcept {
    const std::uint64_t r_same =
        active_read_pos_.load(std::memory_order_acquire);
    const std::uint64_t r_spill = total_popped_.load(std::memory_order_acquire);
    const std::uint64_t r = r_same > r_spill ? r_same : r_spill;
    const Slab* ps = latest_prod_slab_.load(std::memory_order_acquire);
    const std::uint64_t w = ps->write_pos.load(std::memory_order_acquire);
    return w > r ? static_cast<std::size_t>(w - r) : 0U;
  }

  [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

 private:
  THETA_ALIGNED_NOINLINE void reserve_free_slabs_for(std::size_t count) {
    if (prod_slab_ == active_cons_slab_.load(std::memory_order_acquire)) {
      prod_r_cache_ = active_read_pos_.load(std::memory_order_acquire);
    }
    const auto cur_used = static_cast<std::size_t>(prod_w_ - prod_r_cache_);
    const std::size_t cur_free =
        cur_used < kSlabCap ? (kSlabCap - cur_used) : 0U;
    if (count <= cur_free) {
      return;
    }
    const std::size_t rem = count - cur_free;
    const std::size_t need = (rem / kSlabCap) + ((rem & kMask) != 0U ? 1U : 0U);
    Slab* held = nullptr;
    const struct ReturnHeldGuard {
      BasicUnboundedQueue* self;
      Slab** list;
      ~ReturnHeldGuard() noexcept {
        Slab* cur = *list;
        while (cur != nullptr) {
          Slab* nxt = cur->free_next;
          self->push_free_slab(cur);
          cur = nxt;
        }
      }
    } guard{this, &held};

    for (std::size_t i = 0; i < need; ++i) {
      Slab* s = pop_free_slab();
      s->free_next = held;
      held = s;
    }
  }

  template <typename... Args>
  THETA_ALIGNED_NOINLINE void emplace_slow(Slab* s, std::uint64_t w,
                                           Args&&... args) {
    if (s == active_cons_slab_.load(std::memory_order_acquire)) {
      prod_r_cache_ = active_read_pos_.load(std::memory_order_acquire);
      if (w - prod_r_cache_ < kSlabCap) [[likely]] {
        s->data[static_cast<std::size_t>(w) & kMask].construct(
            std::forward<Args>(args)...);
        prod_w_ = w + 1U;
        s->write_pos.store(w + 1U, std::memory_order_release);
        cons_park_.notify_if_waiters();
        return;
      }
    }
    Slab* ns = pop_free_slab();
    struct SlabRecycleOnThrow {
      BasicUnboundedQueue* self;
      Slab* pending;
      ~SlabRecycleOnThrow() noexcept {
        if (pending != nullptr) {
          self->push_free_slab(pending);
        }
      }
    } slab_guard{this, ns};

    ns->next.store(nullptr, std::memory_order_relaxed);
    ns->data[static_cast<std::size_t>(w) & kMask].construct(
        std::forward<Args>(args)...);
    slab_guard.pending = nullptr;

    ns->write_pos.store(w + 1U, std::memory_order_release);
    prod_slab_ = ns;
    prod_w_ = w + 1U;
    prod_r_cache_ = w;
    latest_prod_slab_.store(ns, std::memory_order_release);
    s->next.store(ns, std::memory_order_release);
    cons_park_.notify_if_waiters();
  }

  THETA_ALIGNED_NOINLINE std::optional<T> pop_advance_slab_slow(
      std::uint64_t r) noexcept {
    Slab* s = cons_slab_;
    Slab* nxt = s->next.load(std::memory_order_acquire);
    if (nxt == nullptr) {
      return std::nullopt;
    }
    const std::uint64_t w = s->write_pos.load(std::memory_order_acquire);
    if (r != w) {
      cons_w_cache_ = w;
      cons_is_same_slab_ = false;
      std::optional<T> out{
          s->data[static_cast<std::size_t>(r) & kMask].move_and_destroy()};
      cons_r_ = r + 1U;
      total_popped_.store(r + 1U, std::memory_order_relaxed);
      return out;
    }
    cons_slab_ = nxt;
    active_read_pos_.store(r, std::memory_order_release);
    total_popped_.store(r, std::memory_order_relaxed);
    active_cons_slab_.store(nxt, std::memory_order_release);
    push_free_slab(s);

    cons_w_cache_ = nxt->write_pos.load(std::memory_order_acquire);
    cons_is_same_slab_ = (nxt->next.load(std::memory_order_relaxed) == nullptr);
    std::optional<T> out{
        nxt->data[static_cast<std::size_t>(r) & kMask].move_and_destroy()};
    cons_r_ = r + 1U;
    if (cons_is_same_slab_) {
      active_read_pos_.store(r + 1U, std::memory_order_release);
    } else {
      total_popped_.store(r + 1U, std::memory_order_relaxed);
    }
    return out;
  }

  Slab* pop_free_slab() {
    Slab* head = free_head_.load(std::memory_order_acquire);
    while (head != nullptr) {
      if (free_head_.compare_exchange_weak(head, head->free_next,
                                           std::memory_order_acquire,
                                           std::memory_order_acquire)) {
        return head;
      }
    }
    return alloc_slab();
  }

  void push_free_slab(Slab* s) noexcept {
    Slab* head = free_head_.load(std::memory_order_relaxed);
    do {
      s->free_next = head;
    } while (!free_head_.compare_exchange_weak(
        head, s, std::memory_order_release, std::memory_order_relaxed));
  }

  alignas(kHardwareDestructiveInterferenceSize) ParkLot cons_park_;

  alignas(kHardwareDestructiveInterferenceSize) Slab* prod_slab_{nullptr};
  std::uint64_t prod_w_{0};
  std::uint64_t prod_r_cache_{0};
  std::atomic<Slab*> latest_prod_slab_{nullptr};

  alignas(kHardwareDestructiveInterferenceSize) Slab* cons_slab_{nullptr};
  std::uint64_t cons_r_{0};
  std::uint64_t cons_w_cache_{0};
  bool cons_is_same_slab_{true};
  std::atomic<std::uint64_t> total_popped_{0};

  alignas(kHardwareDestructiveInterferenceSize)
      std::atomic<std::uint64_t> active_read_pos_{0};
  std::atomic<Slab*> active_cons_slab_{nullptr};
  alignas(kHardwareDestructiveInterferenceSize) std::atomic<Slab*> free_head_{
      nullptr};
};

// ============================================================================
// Specialization 2: Multi-Producer Unbounded (`UMPSCQueue` & `UMPMCQueue`)
// ============================================================================
template <typename Policy, QueueElement T, bool kSingleProducer,
          bool kSingleConsumer, std::size_t kLgSlab>
class BasicUnboundedQueue {
  static_assert(
      !kSingleProducer || !kSingleConsumer,
      "SPSC should match the <Policy, T, true, true, kLgSlab> specialization");
  static_assert(kLgSlab >= 2 && kLgSlab <= 20,
                "kLgSlab must be in [2, 20] (4 .. 1,048,576 slots per slab)");

  static constexpr std::size_t kSlabCap = std::size_t{1} << kLgSlab;
  static constexpr std::size_t kMask = kSlabCap - 1U;
  static constexpr std::uint32_t kFlagAllConsumed = 1U;
  static constexpr std::uint32_t kFlagIsHead = 2U;
  static constexpr std::uint32_t kFlagReadyToRecycle =
      kFlagAllConsumed | kFlagIsHead;
  static constexpr std::uint32_t kFlagRetired = 4U;

  friend struct QueueTestPeer;
  using Backend = typename Policy::Backend;
  using ParkLot = typename Policy::AsymmetricPark;

  struct Slab {
    std::atomic<std::uint64_t> slab_id{0};
    std::atomic<Slab*> next{nullptr};
    std::atomic<std::size_t> consumed{0};
    std::atomic<std::uint32_t> retire_state{0};
    Slab* pool_next{nullptr};
    Slab* all_next{nullptr};
    TurnSlotArray<T, Backend> slots;

    explicit Slab(std::uint64_t id) : slab_id(id), slots(kSlabCap) {}
  };

 public:
  using value_type = T;

  BasicUnboundedQueue() {
    Slab* s = alloc_fresh_slab(0U);
    s->retire_state.store(kFlagIsHead, std::memory_order_relaxed);
    head_slab_.store(s, std::memory_order_relaxed);
    tail_slab_.store(s, std::memory_order_relaxed);
    latest_tail_id_.store(0U, std::memory_order_relaxed);
    alloc_limit_.store(kSlabCap, std::memory_order_relaxed);
  }

  ~BasicUnboundedQueue() {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      while (try_pop().has_value()) {
      }
    }
    const Slab* cur = all_slabs_.load(std::memory_order_relaxed);
    while (cur != nullptr) {
      const Slab* nxt = cur->all_next;
      delete cur;
      cur = nxt;
    }
  }

  BasicUnboundedQueue(const BasicUnboundedQueue&) = delete;
  BasicUnboundedQueue& operator=(const BasicUnboundedQueue&) = delete;
  BasicUnboundedQueue(BasicUnboundedQueue&&) = delete;
  BasicUnboundedQueue& operator=(BasicUnboundedQueue&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  void emplace(Args&&... args) {
    if constexpr (!std::is_nothrow_constructible_v<T, Args...>) {
      T staged(std::forward<Args>(args)...);
      emplace_staged(std::move(staged));
    } else {
      emplace_staged(std::forward<Args>(args)...);
    }
  }

  void push(const T& val)
    requires std::copy_constructible<T>
  {
    emplace(val);
  }

  void push(T&& val) { emplace(std::move(val)); }

  bool try_push(const T& val)
    requires std::copy_constructible<T>
  {
    emplace(val);
    return true;
  }

  bool try_push(T&& val) {
    emplace(std::move(val));
    return true;
  }

  std::size_t try_push_bulk(std::span<const T> items)
    requires std::copy_constructible<T>
  {
    return push_bulk_counted(items.data(), items.size());
  }

  template <std::ranges::input_range R>
    requires std::ranges::sized_range<R> &&
             std::constructible_from<T, std::ranges::range_reference_t<R>>
  std::size_t try_push_bulk(R&& items) {
    const auto count = std::ranges::size(items);
    if constexpr (sizeof(count) > sizeof(std::size_t)) {
      if (count > SIZE_MAX) [[unlikely]] {
        throw std::bad_alloc{};
      }
    }
    return push_bulk_counted(std::ranges::begin(items),
                             static_cast<std::size_t>(count));
  }

 private:
  template <typename InputIt>
  std::size_t push_bulk_counted(InputIt first, std::size_t count) {
    if (count == 0U) {
      return 0U;
    }
    if constexpr (!std::is_nothrow_constructible_v<T, decltype(*first)> ||
                  !noexcept(*first) || !noexcept(++first)) {
      const std::uint64_t hint_t = tail_.load(std::memory_order_relaxed);
      if (count > (UINT64_MAX - hint_t)) [[unlikely]] {
        throw std::bad_alloc{};
      }
      if ((hint_t + count) > alloc_limit_.load(std::memory_order_acquire))
          [[unlikely]] {
        ensure_slab_allocated((hint_t + count - 1U) >> kLgSlab);
      }
      for (std::size_t i = 0; i < count; ++i, ++first) {
        emplace(*first);
      }
      return count;
    } else {
      std::uint64_t base = tail_.load(std::memory_order_relaxed);
      for (;;) {
        if (count > (UINT64_MAX - base)) [[unlikely]] {
          throw std::bad_alloc{};
        }
        const std::uint64_t end_t = base + count;
        const std::uint64_t limit =
            alloc_limit_.load(std::memory_order_acquire);
        if (end_t <= limit) [[likely]] {
          if constexpr (kSingleProducer) {
            tail_.store(end_t, std::memory_order_release);
            break;
          } else {
            if (tail_.compare_exchange_weak(
                    base, end_t, std::memory_order_relaxed,
                    std::memory_order_relaxed)) [[likely]] {
              break;
            }
            continue;
          }
        }
        ensure_slab_allocated((end_t - 1U) >> kLgSlab);
        base = tail_.load(std::memory_order_relaxed);
      }
      Slab* s = tail_slab_.load(std::memory_order_acquire);
      const bool do_pf = pf_gate_.should_prefetch();

      for (std::size_t i = 0; i < count; ++i, ++first) {
        const std::uint64_t t = base + i;
        const std::uint64_t want_id = t >> kLgSlab;
        if (s->slab_id.load(std::memory_order_acquire) != want_id)
            [[unlikely]] {
          s = find_existing_slab<true>(want_id);
        }
        const std::size_t phys =
            remap_slot_index(static_cast<std::size_t>(t) & kMask, kLgSlab);
        if (do_pf) {
          s->slots.prefetch_write(phys);
        }
        s->slots.storage(phys).construct(*first);
        s->slots.turn(phys).store(t + 1U, std::memory_order_release);
      }
      cons_park_.notify_if_waiters();
      const std::uint64_t end_t = base + count;
      if ((end_t & kMask) == 0U) [[unlikely]] {
        try_advance_tail_slab_nothrow(end_t >> kLgSlab);
      }
      return count;
    }
  }

 public:
  std::optional<T> try_pop() noexcept {
    if constexpr (kSingleConsumer) {
      return try_pop_sc();
    } else {
      return try_pop_mc();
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
  }

  T pop() noexcept {
    if (std::optional<T> fast = try_pop(); fast.has_value()) [[likely]] {
      return std::move(*fast);
    }
    std::optional<T> res;
    cons_park_.wait_until([this, &res]() noexcept {
      if (!res.has_value()) {
        if (auto item = try_pop(); item.has_value()) {
          res.emplace(std::move(*item));
        }
      }
      return res.has_value();
    });
    if (!res.has_value()) {
      std::unreachable();
    }
    return std::move(*res);
  }

  void pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    out = pop();
  }

  [[nodiscard]] std::size_t size() const noexcept {
    const std::uint64_t h = head_.load(std::memory_order_acquire);
    const std::uint64_t t = tail_.load(std::memory_order_acquire);
    return t > h ? static_cast<std::size_t>(t - h) : 0U;
  }

  [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

 private:
  template <typename... NothrowArgs>
  THETA_FORCE_INLINE void emplace_staged(NothrowArgs&&... args) {
    std::uint64_t t = tail_.load(std::memory_order_relaxed);
    for (;;) {
      if (t == UINT64_MAX) [[unlikely]] {
        throw std::bad_alloc{};
      }
      const std::uint64_t limit = alloc_limit_.load(std::memory_order_acquire);
      if (t < limit) [[likely]] {
        if constexpr (kSingleProducer) {
          tail_.store(t + 1U, std::memory_order_release);
          break;
        } else {
          if (tail_.compare_exchange_weak(t, t + 1U, std::memory_order_relaxed,
                                          std::memory_order_relaxed))
              [[likely]] {
            break;
          }
          continue;
        }
      }
      ensure_slab_allocated(t >> kLgSlab);
      t = tail_.load(std::memory_order_relaxed);
    }
    const std::uint64_t want_id = t >> kLgSlab;
    Slab* s = tail_slab_.load(std::memory_order_acquire);
    if (s->slab_id.load(std::memory_order_acquire) != want_id) [[unlikely]] {
      s = find_existing_slab<true>(want_id);
    }
    const std::size_t phys =
        remap_slot_index(static_cast<std::size_t>(t) & kMask, kLgSlab);
    if (pf_gate_.should_prefetch()) {
      s->slots.prefetch_write(phys);
    }
    s->slots.storage(phys).construct(std::forward<NothrowArgs>(args)...);
    s->slots.turn(phys).store(t + 1U, std::memory_order_release);
    cons_park_.notify_if_waiters();
    if (((t + 1U) & kMask) == 0U) [[unlikely]] {
      try_advance_tail_slab_nothrow(want_id + 1U);
    }
  }

  std::optional<T> try_pop_sc() noexcept {
    const std::uint64_t c = head_.load(std::memory_order_relaxed);
    const std::uint64_t want_id = c >> kLgSlab;
    Slab* s = head_slab_.load(std::memory_order_acquire);
    if (s->slab_id.load(std::memory_order_acquire) != want_id) [[unlikely]] {
      s = find_existing_slab(want_id);
      if (s == nullptr) {
        return std::nullopt;
      }
    }
    const std::size_t phys =
        remap_slot_index(static_cast<std::size_t>(c) & kMask, kLgSlab);
    if (s->slots.turn(phys).load(std::memory_order_acquire) != c + 1U) {
      return std::nullopt;
    }
    head_.store(c + 1U, std::memory_order_release);
    std::optional<T> out{s->slots.storage(phys).move_and_destroy()};
    if (((c + 1U) & kMask) == 0U) [[unlikely]] {
      retire_full_slab(s, want_id);
    }
    return out;
  }

  std::optional<T> try_pop_mc() noexcept {
    std::uint64_t c = head_.load(std::memory_order_relaxed);
    Slab* s = head_slab_.load(std::memory_order_acquire);
    for (;;) {
      const std::uint64_t want_id = c >> kLgSlab;
      if (s->slab_id.load(std::memory_order_acquire) != want_id) [[unlikely]] {
        s = find_existing_slab(want_id);
        if (s == nullptr) {
          if (c >= tail_.load(std::memory_order_acquire)) {
            return std::nullopt;
          }
          const std::uint64_t fresh_c = head_.load(std::memory_order_relaxed);
          if (fresh_c == c) {
            return std::nullopt;
          }
          c = fresh_c;
          s = head_slab_.load(std::memory_order_acquire);
          continue;
        }
      }
      const std::size_t phys =
          remap_slot_index(static_cast<std::size_t>(c) & kMask, kLgSlab);
      const std::uint64_t ready_tag =
          s->slots.turn(phys).load(std::memory_order_acquire);
      if (ready_tag == c + 1U) [[likely]] {
        if (head_.compare_exchange_weak(c, c + 1U, std::memory_order_relaxed))
            [[likely]] {
          std::optional<T> out{s->slots.storage(phys).move_and_destroy()};
          if (s->consumed.fetch_add(1U, std::memory_order_acq_rel) + 1U ==
              kSlabCap) [[unlikely]] {
            retire_full_slab(s, want_id);
          }
          return out;
        }
      } else {
        const std::uint64_t cur_tail = tail_.load(std::memory_order_acquire);
        if (c >= cur_tail) {
          return std::nullopt;
        }
        const std::uint64_t fresh_c = head_.load(std::memory_order_relaxed);
        if (fresh_c == c) {
          return std::nullopt;
        }
        c = fresh_c;
      }
    }
  }

  THETA_ALIGNED_NOINLINE void ensure_slab_allocated(std::uint64_t want_id) {
    if (want_id >= ((UINT64_MAX >> kLgSlab) - 1U)) [[unlikely]] {
      throw std::bad_alloc{};
    }
    const std::uint64_t need_limit = (want_id + 1U) << kLgSlab;
    if (alloc_limit_.load(std::memory_order_acquire) >= need_limit) {
      return;
    }
    const ColdSpinGuard g(grow_lock_);
    std::uint64_t cur_id = latest_tail_id_.load(std::memory_order_relaxed);
    Slab* s = tail_slab_.load(std::memory_order_relaxed);
    while (cur_id < want_id) {
      const std::uint64_t next_id = cur_id + 1U;
      Slab* cand = pop_or_alloc_slab(next_id);
      tail_slab_.store(cand, std::memory_order_release);
      latest_tail_id_.store(next_id, std::memory_order_release);
      s->next.store(cand, std::memory_order_seq_cst);
      alloc_limit_.store((next_id + 1U) << kLgSlab, std::memory_order_release);
      if (s->retire_state.load(std::memory_order_seq_cst) ==
          kFlagReadyToRecycle) {
        try_retire_chain(s, cur_id);
      }
      s = cand;
      cur_id = next_id;
    }
  }

  THETA_ALIGNED_NOINLINE void try_advance_tail_slab_nothrow(
      std::uint64_t next_id) noexcept {
    if (next_id >= ((UINT64_MAX >> kLgSlab) - 1U)) [[unlikely]] {
      return;
    }
    const std::uint64_t need_limit = (next_id + 1U) << kLgSlab;
    if (alloc_limit_.load(std::memory_order_acquire) >= need_limit) {
      return;
    }
    if (!grow_lock_.try_lock()) {
      return;
    }
    const std::uint64_t cur_id =
        latest_tail_id_.load(std::memory_order_relaxed);
    if (cur_id + 1U == next_id) {
      Slab* s = tail_slab_.load(std::memory_order_relaxed);
      Slab* cand = pop_or_alloc_slab_nothrow(next_id);
      if (cand != nullptr) {
        tail_slab_.store(cand, std::memory_order_release);
        latest_tail_id_.store(next_id, std::memory_order_release);
        s->next.store(cand, std::memory_order_seq_cst);
        alloc_limit_.store(need_limit, std::memory_order_release);
        if (s->retire_state.load(std::memory_order_seq_cst) ==
            kFlagReadyToRecycle) {
          try_retire_chain(s, cur_id);
        }
      }
    }
    grow_lock_.unlock();
  }

  // Slab IDs come from 64-bit tickets shifted right by at least two bits.
  static constexpr std::uint64_t kRetiringSlabBit = std::uint64_t{1} << 63U;
  static constexpr std::uint64_t kRetiredSlabId = UINT64_MAX;

  template <bool kReservedTicket = false, typename OnScan = std::nullptr_t>
  [[nodiscard]] THETA_ALIGNED_NOINLINE Slab* find_existing_slab(
      std::uint64_t want_id, OnScan on_scan = nullptr) const noexcept {
    Slab* s = head_slab_.load(std::memory_order_acquire);
    for (;;) {
      if constexpr (!std::is_same_v<OnScan, std::nullptr_t>) {
        on_scan();
      }
      const std::uint64_t state = s->slab_id.load(std::memory_order_seq_cst);
      if (state != kRetiredSlabId) {
        const std::uint64_t id = state & ~kRetiringSlabBit;
        if (id == want_id) {
          return s;
        }
        if (id < want_id) {
          Slab* nxt = s->next.load(std::memory_order_seq_cst);
          if (s->slab_id.load(std::memory_order_seq_cst) == state) {
            if (nxt != nullptr) {
              s = nxt;
              continue;
            }
            if constexpr (!kReservedTicket) {
              return nullptr;
            }
          }
        }
      }
      // An unpublished reservation keeps its slab live. Consumers can
      // abandon an old ticket once the consumer cursor passes its slab.
      if constexpr (!kReservedTicket) {
        if ((head_.load(std::memory_order_acquire) >> kLgSlab) > want_id) {
          return nullptr;
        }
      }
      s = head_slab_.load(std::memory_order_acquire);
    }
  }

  THETA_ALIGNED_NOINLINE void retire_full_slab(Slab* s,
                                               std::uint64_t id) noexcept {
    const std::uint32_t prev =
        s->retire_state.fetch_or(kFlagAllConsumed, std::memory_order_seq_cst);
    if ((prev | kFlagAllConsumed) == kFlagReadyToRecycle) {
      try_retire_chain(s, id);
    }
  }

  [[nodiscard]] bool try_advance_retired_head(Slab* s, Slab* nxt,
                                             std::uint64_t id) noexcept {
    if (nxt == nullptr ||
        s->retire_state.load(std::memory_order_seq_cst) != kFlagReadyToRecycle) {
      return false;
    }
    // The ready flags can recur after reuse. Claim the generation that
    // supplied nxt and keep its link traversable until publishing the head.
    const std::uint64_t retiring = id | kRetiringSlabBit;
    if (!s->slab_id.compare_exchange_strong(id, retiring,
                                           std::memory_order_seq_cst)) {
      return false;
    }
    head_slab_.store(nxt, std::memory_order_release);
    s->retire_state.store(kFlagReadyToRecycle | kFlagRetired,
                          std::memory_order_seq_cst);
    s->slab_id.store(kRetiredSlabId, std::memory_order_seq_cst);
    return true;
  }

  THETA_ALIGNED_NOINLINE void try_retire_chain(Slab* s,
                                               std::uint64_t id) noexcept {
    Slab* retired = nullptr;
    Slab* oldest = s;
    for (;;) {
      Slab* nxt = s->next.load(std::memory_order_seq_cst);
      if (!try_advance_retired_head(s, nxt, id)) {
        break;
      }

      s->pool_next = retired;
      retired = s;
      const std::uint32_t np =
          nxt->retire_state.fetch_or(kFlagIsHead, std::memory_order_seq_cst);
      if ((np | kFlagIsHead) != kFlagReadyToRecycle) {
        break;
      }
      s = nxt;
      ++id;
    }
    // Make every ready successor eligible before publishing the retired batch.
    if (retired != nullptr) {
      push_pool(retired, oldest);
    }
  }

  Slab* alloc_fresh_slab(std::uint64_t id) {
    auto* s = new Slab(id);
    Slab* head = all_slabs_.load(std::memory_order_relaxed);
    do {
      s->all_next = head;
    } while (!all_slabs_.compare_exchange_weak(
        head, s, std::memory_order_release, std::memory_order_relaxed));
    return s;
  }

  [[nodiscard]] Slab* alloc_fresh_slab_nothrow(std::uint64_t id) noexcept {
    try {
      return alloc_fresh_slab(id);
    } catch (...) {
      return nullptr;
    }
  }

  [[nodiscard]] Slab* try_pop_pool_slab(std::uint64_t new_id,
                                        std::size_t min_pool_count) noexcept {
    const ColdSpinGuard g(pool_lock_);
    Slab* pending = pending_pool_.exchange(nullptr, std::memory_order_acquire);
    if (pending != nullptr) {
      Slab* const last = pending;
      Slab* first = nullptr;
      // Detach the whole stack and reverse it to preserve FIFO reuse.
      do {
        Slab* next = pending->pool_next;
        pending->pool_next = first;
        first = pending;
        pending = next;
        ++pool_count_;
      } while (pending != nullptr);
      if (pool_tail_ != nullptr) {
        pool_tail_->pool_next = first;
      } else {
        pool_head_ = first;
      }
      pool_tail_ = last;
    }
    if (pool_count_ > min_pool_count && pool_head_ != nullptr) {
      Slab* s = pool_head_;
      pool_head_ = s->pool_next;
      if (pool_head_ == nullptr) {
        pool_tail_ = nullptr;
      }
      --pool_count_;
      s->consumed.store(0U, std::memory_order_relaxed);
      s->retire_state.store(0U, std::memory_order_relaxed);
      s->next.store(nullptr, std::memory_order_seq_cst);
      s->slab_id.store(new_id, std::memory_order_seq_cst);
      return s;
    }
    return nullptr;
  }

  Slab* pop_or_alloc_slab(std::uint64_t new_id) {
    if (Slab* pooled = try_pop_pool_slab(new_id, 2U); pooled != nullptr) {
      return pooled;
    }
    try {
      return alloc_fresh_slab(new_id);
    } catch (...) {
      if (Slab* fallback = try_pop_pool_slab(new_id, 0U); fallback != nullptr) {
        return fallback;
      }
      throw;
    }
  }

  [[nodiscard]] Slab* pop_or_alloc_slab_nothrow(std::uint64_t new_id) noexcept {
    if (Slab* pooled = try_pop_pool_slab(new_id, 2U); pooled != nullptr) {
      return pooled;
    }
    if (Slab* fresh = alloc_fresh_slab_nothrow(new_id); fresh != nullptr) {
      return fresh;
    }
    return try_pop_pool_slab(new_id, 0U);
  }

  void push_pool(Slab* first, Slab* last) noexcept {
    Slab* pending = pending_pool_.load(std::memory_order_relaxed);
    // Only the producer-side exchange removes entries. Publishers link to the
    // current stack address without reading any links in the published stack.
    do {
      last->pool_next = pending;
    } while (!pending_pool_.compare_exchange_weak(
        pending, first, std::memory_order_release, std::memory_order_relaxed));
  }

  ContentionPrefetchGate<Backend> pf_gate_;

  alignas(kHardwareDestructiveInterferenceSize) std::atomic<Slab*> head_slab_{
      nullptr};
  std::atomic<std::uint64_t> head_{0};

  alignas(kHardwareDestructiveInterferenceSize) std::atomic<Slab*> tail_slab_{
      nullptr};
  std::atomic<std::uint64_t> tail_{0};
  std::atomic<std::uint64_t> latest_tail_id_{0};
  std::atomic<std::uint64_t> alloc_limit_{kSlabCap};

  alignas(kHardwareDestructiveInterferenceSize) ColdSpinLock grow_lock_;
  std::atomic<Slab*> pending_pool_{nullptr};
  ColdSpinLock pool_lock_;
  Slab* pool_head_ THETA_QUEUE_GUARDED_BY(pool_lock_){nullptr};
  Slab* pool_tail_ THETA_QUEUE_GUARDED_BY(pool_lock_){nullptr};
  std::size_t pool_count_ THETA_QUEUE_GUARDED_BY(pool_lock_){0};
  std::atomic<Slab*> all_slabs_{nullptr};

  alignas(kHardwareDestructiveInterferenceSize) ParkLot cons_park_;
};

}  // namespace queue::detail

namespace arch::portable {

template <QueueElement T, bool kSingleProducer = false,
          bool kSingleConsumer = false, std::size_t kLgSlab = 9>
using UnboundedQueue = ::theta::queue::detail::BasicUnboundedQueue<
    ::theta::queue::detail::PortablePolicy, T, kSingleProducer, kSingleConsumer,
    kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using USPSCQueue = UnboundedQueue<T, true, true, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using UMPSCQueue = UnboundedQueue<T, false, true, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using UMPMCQueue = UnboundedQueue<T, false, false, kLgSlab>;

}  // namespace arch::portable

#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
namespace arch::linux_rseq {

template <QueueElement T, bool kSingleProducer = false,
          bool kSingleConsumer = false, std::size_t kLgSlab = 9>
using UnboundedQueue = ::theta::queue::detail::BasicUnboundedQueue<
    ::theta::queue::detail::LinuxRseqPolicy, T, kSingleProducer,
    kSingleConsumer, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using USPSCQueue = UnboundedQueue<T, true, true, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using UMPSCQueue = UnboundedQueue<T, false, true, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using UMPMCQueue = UnboundedQueue<T, false, false, kLgSlab>;

}  // namespace arch::linux_rseq
#endif

template <QueueElement T, bool kSingleProducer = false,
          bool kSingleConsumer = false, std::size_t kLgSlab = 9>
using UnboundedQueue = ::theta::queue::detail::BasicUnboundedQueue<
    ::theta::queue::detail::DefaultQueuePolicy, T, kSingleProducer,
    kSingleConsumer, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using USPSCQueue = UnboundedQueue<T, true, true, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using UMPSCQueue = UnboundedQueue<T, false, true, kLgSlab>;

template <QueueElement T, std::size_t kLgSlab = 9>
using UMPMCQueue = UnboundedQueue<T, false, false, kLgSlab>;

}  // namespace theta
