// FILENAME: include/theta/portable/queue/detail/lane_engine.hpp
// Copyright (c) 2026 Logan Evans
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
#include <theta/portable/queue/detail/ring_common.hpp>
#include <theta/portable/queue/queue_opts.hpp>
#include <type_traits>
#include <utility>

namespace theta::portable::detail::queue {

struct PortableEmptyRichPool {};

struct alignas(64) PortableRichTurnLine {
  std::atomic<std::uint64_t> turn{0};
};
static_assert(sizeof(PortableRichTurnLine) == 64);

template <typename T, bool kFuse = (sizeof(T) <= 56U && alignof(T) <= 32U)>
class PortableRichLanePool;

template <typename T>
class PortableRichLanePool<T, true> {
  struct alignas(64) FusedRichSlot {
    std::atomic<std::uint64_t> turn{0};
    RawSlotStorage<T> val;
  };
  static_assert(sizeof(FusedRichSlot) == 64);
  static_assert(offsetof(FusedRichSlot, turn) == 0);

 public:
  void init(std::size_t total_slots) {
    slots_ = aligned_alloc_uninit<FusedRichSlot>(total_slots);
    for (std::size_t i = 0; i < total_slots; ++i) {
      std::construct_at(&slots_[i].turn, std::uint64_t{0});
    }
  }

  void destroy() noexcept {
    aligned_free_uninit(slots_);
    slots_ = nullptr;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic<std::uint64_t>*
  base_turn_ptr() noexcept {
    return &slots_[0].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic<std::uint64_t>& turn(
      std::size_t flat) noexcept {
    return slots_[flat].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t flat) noexcept {
    return slots_[flat].val;
  }

 private:
  FusedRichSlot* slots_{nullptr};
};

template <typename T>
class PortableRichLanePool<T, false> {
 public:
  void init(std::size_t total_slots) {
    turns_ = aligned_alloc_uninit<PortableRichTurnLine>(total_slots);
    vals_ = aligned_alloc_uninit<RawSlotStorage<T>>(total_slots);
    for (std::size_t i = 0; i < total_slots; ++i) {
      std::construct_at(&turns_[i].turn, std::uint64_t{0});
    }
  }

  void destroy() noexcept {
    aligned_free_uninit(turns_);
    aligned_free_uninit(vals_);
    turns_ = nullptr;
    vals_ = nullptr;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic<std::uint64_t>*
  base_turn_ptr() noexcept {
    return &turns_[0].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic<std::uint64_t>& turn(
      std::size_t flat) noexcept {
    return turns_[flat].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t flat) noexcept {
    return vals_[flat];
  }

 private:
  PortableRichTurnLine* turns_{nullptr};
  RawSlotStorage<T>* vals_{nullptr};
};

// ============================================================================
// Pure C++23 Thread-Owned Multi-Lane Queue Engine (`theta::portable::Fast*`):
// - Replaces Linux `rseq` + `SYS_membarrier` CPU lanes with 15 generation-
//   tagged thread-token SPSC producer lanes (`0` `rseq`, `0` fences, `0` RMWs
//   on `try_push`, automatic dead-thread lane reclamation).
// - `FastMPSCQueue`: Deficit Round-Robin consumer (`0` RMWs, `0` fences).
// - `FastMPMCQueue`: L1D-Modified home-lane `CAS` + lock-free stealing (`0`
//   `SYS_membarrier` IPIs).
// ============================================================================
template <QueueElement T, std::size_t kStaticBufferSize, bool kMultiConsumer,
          typename FallbackQueue>
class PortableLaneEngine {
  friend struct PortableQueueTestPeer;
  static constexpr bool kWord8Trivial = std::is_trivially_copyable_v<T> &&
                                        std::is_trivially_destructible_v<T> &&
                                        (sizeof(T) <= 8U) && (alignof(T) <= 8U);

  static constexpr std::size_t resolve_lane_cap(
      const QueueOpts& opts) noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return kStaticBufferSize;
    } else {
      constexpr std::size_t kMinSize = 2;
      return std::bit_ceil(std::max(opts.max_size(), kMinSize));
    }
  }

  [[nodiscard]] static THETA_FORCE_INLINE std::uint64_t pack_word(
      const T& val) noexcept {
    std::uint64_t w = 0;
    std::memcpy(&w, static_cast<const void*>(std::addressof(val)), sizeof(T));
    return w;
  }

  [[nodiscard]] static THETA_FORCE_INLINE T
  unpack_word(std::uint64_t w) noexcept {
    T out;
    std::memcpy(static_cast<void*>(std::addressof(out)), &w, sizeof(T));
    return out;
  }

 public:
  using value_type = T;

  explicit PortableLaneEngine(const QueueOpts& opts = QueueOpts{})
      : fallback_(opts) {
    const std::size_t cap = resolve_lane_cap(opts);
    core_.lane_cap = cap;
    if constexpr (kWord8Trivial) {
      core_.init(cap, kMultiConsumer);
    } else {
      rich_.init(kMaxPortableLanes * cap);
      core_.init_rich_turns(cap, kMultiConsumer, rich_.base_turn_ptr());
    }
  }

  ~PortableLaneEngine() {
    if constexpr (kWord8Trivial) {
      core_.destroy();
    } else {
      if constexpr (!std::is_trivially_destructible_v<T>) {
        const std::uint32_t hw =
            core_.high_water_prod.load(std::memory_order_relaxed);
        for (std::uint32_t i = 0; i < hw; ++i) {
          const std::uint64_t h =
              core_.meta[i].head.load(std::memory_order_relaxed);
          const std::uint64_t t =
              core_.meta[i].tail.load(std::memory_order_relaxed);
          for (std::uint64_t p = h; p < t; ++p) {
            const std::size_t flat = rich_flat_index(i, p);
            if (rich_.turn(flat).load(std::memory_order_relaxed) ==
                (p * 2ULL) + 1ULL) {
              rich_.storage(flat).destroy();
            }
          }
        }
      }
      rich_.destroy();
      core_.destroy();
    }
  }

  PortableLaneEngine(const PortableLaneEngine&) = delete;
  PortableLaneEngine& operator=(const PortableLaneEngine&) = delete;
  PortableLaneEngine(PortableLaneEngine&&) = delete;
  PortableLaneEngine& operator=(PortableLaneEngine&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  THETA_FORCE_INLINE bool try_emplace(
      std::size_t* num_items,
      Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
    if constexpr (kWord8Trivial) {
      const T val(std::forward<Args>(args)...);
      const bool ok = try_push_word_fast(pack_word(val));
      if (num_items != nullptr) {
        *num_items = ok ? std::max<std::size_t>(1U, size()) : capacity();
      }
      return ok;
    } else {
      const bool ok = try_emplace_rich(std::forward<Args>(args)...);
      if (num_items != nullptr) {
        *num_items = ok ? std::max<std::size_t>(1U, size()) : capacity();
      }
      return ok;
    }
  }

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  THETA_FORCE_INLINE bool try_emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    return try_emplace(nullptr, std::forward<Args>(args)...);
  }

  THETA_FORCE_INLINE bool try_push(const T& val) noexcept(
      std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    if constexpr (kWord8Trivial) {
      return try_push_word_fast(pack_word(val));
    } else {
      return try_emplace_rich(val);
    }
  }

  THETA_FORCE_INLINE bool try_push(T&& val) noexcept {
    if constexpr (kWord8Trivial) {
      return try_push_word_fast(pack_word(val));
    } else {
      return try_emplace_rich(std::move(val));
    }
  }

  THETA_FORCE_INLINE bool try_push(
      const T& val,
      std::size_t* num_items) noexcept(std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return try_emplace(num_items, val);
  }

  THETA_FORCE_INLINE bool try_push(T&& val, std::size_t* num_items) noexcept {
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
    std::size_t pushed = 0U;
    if constexpr (kWord8Trivial) {
      for (; pushed < count; ++pushed, ++first) {
        const T item(*first);
        if (!try_push_word_fast(pack_word(item))) {
          break;
        }
      }
    } else {
      for (; pushed < count; ++pushed, ++first) {
        if (!try_emplace_rich(*first)) {
          break;
        }
      }
    }
    return pushed;
  }

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  THETA_FORCE_INLINE void emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    if constexpr (kWord8Trivial) {
      const std::uint64_t w = pack_word(T(std::forward<Args>(args)...));
      if (try_push_word_fast(w)) [[likely]] {
        return;
      }
      push_word_blocking_slow(w);
    } else {
      if (try_emplace_rich(std::forward<Args>(args)...)) [[likely]] {
        return;
      }
      T pending(std::forward<Args>(args)...);
      push_rich_blocking_slow(pending);
    }
  }

  THETA_FORCE_INLINE void push(const T& val) noexcept(
      std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    emplace(val);
  }

  THETA_FORCE_INLINE void push(T&& val) noexcept { emplace(std::move(val)); }

  THETA_FORCE_INLINE std::optional<T> try_pop() noexcept {
    if constexpr (kWord8Trivial) {
      const WordPopResult res = try_pop_word_fast();
      if (!res.ok) {
        return std::nullopt;
      }
      return unpack_word(res.val);
    } else {
      return try_pop_rich_opt();
    }
  }

  THETA_FORCE_INLINE bool try_pop(T& out) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    if constexpr (kWord8Trivial) {
      const WordPopResult res = try_pop_word_fast();
      if (!res.ok) {
        return false;
      }
      out = unpack_word(res.val);
      return true;
    } else {
      return try_pop_rich_into(out);
    }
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
    if constexpr (kWord8Trivial) {
      if constexpr (!kMultiConsumer) {
        return drain_sc(fn, max_count);
      } else {
        std::size_t count = 0U;
        while (count < max_count) {
          const WordPopResult res = try_pop_word_fast();
          if (!res.ok) {
            break;
          }
          ++count;
          if (!invoke_drain_visitor(fn, unpack_word(res.val))) {
            break;
          }
        }
        return count;
      }
    } else {
      if constexpr (!kMultiConsumer) {
        return drain_rich_sc(fn, max_count);
      } else {
        return drain_rich_mc(fn, max_count);
      }
    }
  }

  THETA_FORCE_INLINE T pop() noexcept {
    if constexpr (kWord8Trivial) {
      const WordPopResult res = try_pop_word_fast();
      if (res.ok) [[likely]] {
        return unpack_word(res.val);
      }
      return unpack_word(pop_word_blocking_slow());
    } else {
      if (auto item = try_pop_rich_opt(); item.has_value()) [[likely]] {
        return std::move(*item);
      }
      return pop_rich_blocking_slow();
    }
  }

  THETA_FORCE_INLINE void pop(T& out) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    if constexpr (!kWord8Trivial) {
      if (try_pop_rich_into(out)) [[likely]] {
        return;
      }
      out = pop_rich_blocking_slow();
    } else {
      out = pop();
    }
  }

  [[nodiscard]] std::size_t size() const noexcept {
    return fallback_.size() + core_.approx_size();
  }

  [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

  [[nodiscard]] std::size_t capacity() const noexcept {
    return lane_cap_fast();
  }

 private:
  [[nodiscard]] THETA_FORCE_INLINE std::size_t lane_cap_fast() const noexcept {
    if constexpr (kStaticBufferSize != 0) {
      return kStaticBufferSize;
    } else {
      return core_.lane_cap;
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE std::size_t rich_flat_index(
      std::uint32_t lane, std::uint64_t ticket) const noexcept {
    const std::size_t cap = lane_cap_fast();
    return (static_cast<std::size_t>(lane) * cap) +
           (static_cast<std::size_t>(ticket) & (cap - 1U));
  }

  // ==========================================================================
  // Word Mode (`<= 8B` Trivially Copyable)
  // ==========================================================================
  THETA_FORCE_INLINE bool try_push_word_on_lane(std::uint32_t sm1,
                                                std::uint64_t val) noexcept {
    PortableLaneMeta& m = core_.meta[sm1];
    const std::uint64_t cur_t = m.tail.load(std::memory_order_relaxed);
    std::uint64_t hc = m.head_cache;
    if (cur_t - hc >= m.cap_prod) [[unlikely]] {
      hc = m.head.load(std::memory_order_acquire);
      m.head_cache = hc;
      if (cur_t - hc >= m.cap_prod) {
        return false;
      }
    }
    m.data_prod[cur_t & m.mask_prod].store(val, std::memory_order_relaxed);
    m.tail.store(cur_t + 1U, std::memory_order_release);
    cons_park_.notify_if_waiters();
    return true;
  }

  THETA_FORCE_INLINE bool try_push_word_fast(std::uint64_t val) noexcept {
    const std::uint32_t fast = g_portable_queue_tls.fast;
    const auto tok = static_cast<std::uint16_t>(fast);
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 = (fast >> 16U) & 0xFFU;
      if (core_.prod_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        return try_push_word_on_lane(sm1, val);
      }
    }
    return try_push_word_slow(val);
  }

  THETA_ALIGNED_NOINLINE bool try_push_word_slow(std::uint64_t val) noexcept {
    const int resolved = core_.resolve_or_assign_prod_slot_slow();
    if (resolved >= 0) {
      return try_push_word_on_lane(static_cast<std::uint32_t>(resolved), val);
    }
    core_.overflow_ops.fetch_add(1U, std::memory_order_release);
    const bool ok = fallback_.try_push(unpack_word(val));
    if (ok) {
      cons_park_.notify_if_waiters();
    }
    return ok;
  }

  [[nodiscard]] THETA_FORCE_INLINE WordPopResult try_pop_word_fast() noexcept {
    if constexpr (!kMultiConsumer) {
      return try_pop_word_sc();
    } else {
      return try_pop_word_mc_fast();
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE WordPopResult try_pop_word_sc() noexcept {
    const std::uint32_t cur_idx = core_.sc_cursor;
    PortableLaneMeta& m = core_.meta[cur_idx];
    const std::uint64_t h = m.head.load(std::memory_order_relaxed);
    if (core_.sc_quantum != 0U) [[likely]] {
      std::uint64_t tc = m.tail_cache.load(std::memory_order_relaxed);
      if (h == tc) {
        tc = m.tail.load(std::memory_order_acquire);
        if (h == tc) {
          if (cur_idx == 0U &&
              core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
              core_.overflow_ops.load(std::memory_order_acquire) == 0U)
              [[likely]] {
            return {0U, false};
          }
          return try_pop_word_sc_slow();
        }
        m.tail_cache.store(tc, std::memory_order_relaxed);
      }
      --core_.sc_quantum;
      const std::uint64_t val =
          m.data_cons[h & m.mask_cons].load(std::memory_order_relaxed);
      m.head.store(h + 1U, std::memory_order_release);
      prod_park_.notify_if_waiters();
      return {val, true};
    }
    return try_pop_word_sc_slow();
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE WordPopResult
  try_pop_word_sc_slow() noexcept {
    const bool quantum_expired = (core_.sc_quantum == 0U);
    const bool has_overflow =
        (core_.overflow_ops.load(std::memory_order_acquire) != 0U);
    if (quantum_expired && has_overflow) [[unlikely]] {
      T fb_item;
      if (fallback_.try_pop(fb_item)) {
        core_.sc_quantum = kPortableScQuantum - 1U;
        prod_park_.notify_if_waiters();
        return {pack_word(fb_item), true};
      }
    }

    const std::uint32_t hw =
        core_.high_water_prod.load(std::memory_order_acquire);
    std::uint32_t idx =
        quantum_expired ? step_lane_index(core_.sc_cursor, hw)
                        : wrap_lane_index(core_.sc_cursor, hw);
    for (std::uint32_t step = 0U; step < hw;
         ++step, idx = step_lane_index(idx, hw)) {
      PortableLaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head.load(std::memory_order_relaxed);
      const std::uint64_t t = m.tail.load(std::memory_order_acquire);
      if (h != t) {
        m.tail_cache.store(t, std::memory_order_relaxed);
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kPortableScQuantum - 1U;
        const std::uint64_t val =
            m.data_cons[h & m.mask_cons].load(std::memory_order_relaxed);
        m.head.store(h + 1U, std::memory_order_release);
        prod_park_.notify_if_waiters();
        return {val, true};
      }
    }
    if (has_overflow) {
      T fb_item;
      if (fallback_.try_pop(fb_item)) {
        core_.sc_quantum = kPortableScQuantum - 1U;
        prod_park_.notify_if_waiters();
        return {pack_word(fb_item), true};
      }
    }
    return {0U, false};
  }

  [[nodiscard]] THETA_FORCE_INLINE WordPopResult
  try_pop_word_mc_on_lane(std::uint32_t sm1) noexcept {
    PortableLaneMeta& m = core_.meta[sm1];
    if (m.cons_exclusive.load(std::memory_order_relaxed) != 0U) [[likely]] {
      PortableThreadSlot* const slot = g_portable_queue_tls.slot_ptr;
      if (slot != nullptr &&
          PortableBackend::try_enter_exclusive_cons_lane(slot,
                                                         m.cons_exclusive))
          [[likely]] {
        const std::uint64_t h = m.head.load(std::memory_order_relaxed);
        std::uint64_t tc = m.tail_cache.load(std::memory_order_relaxed);
        if (h == tc) {
          tc = m.tail.load(std::memory_order_acquire);
          if (h == tc) {
            PortableBackend::exit_exclusive_cons_lane(slot);
            if (sm1 == 0U &&
                core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
                core_.overflow_ops.load(std::memory_order_acquire) == 0U)
                [[likely]] {
              return {0U, false};
            }
            return try_pop_word_mc_steal_slow();
          }
          m.tail_cache.store(tc, std::memory_order_relaxed);
        }
        const std::uint64_t val =
            m.data_cons[h & m.mask_cons].load(std::memory_order_relaxed);
        m.head.store(h + 1U, std::memory_order_release);
        PortableBackend::exit_exclusive_cons_lane(slot);
        prod_park_.notify_if_waiters();
        return {val, true};
      }
    }
    if (m.cons_steal_ready.load(std::memory_order_acquire) == 0U) [[unlikely]] {
      return try_pop_word_mc_steal_slow();
    }
    std::uint64_t h = m.head.load(std::memory_order_acquire);
    std::uint64_t tc = m.tail_cache.load(std::memory_order_acquire);
    if (h >= tc) {
      tc = m.tail.load(std::memory_order_acquire);
      if (h >= tc) {
        if (sm1 == 0U &&
            core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
            core_.overflow_ops.load(std::memory_order_acquire) == 0U)
            [[likely]] {
          return {0U, false};
        }
        return try_pop_word_mc_steal_slow();
      }
      m.tail_cache.store(tc, std::memory_order_release);
    }
    const std::uint64_t val =
        m.data_cons[h & m.mask_cons].load(std::memory_order_relaxed);
    if (m.head.compare_exchange_weak(h, h + 1U, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) [[likely]] {
      prod_park_.notify_if_waiters();
      return {val, true};
    }
    return try_pop_word_mc_steal_slow();
  }

  [[nodiscard]] THETA_FORCE_INLINE WordPopResult
  try_pop_word_mc_fast() noexcept {
    const std::uint32_t fast = g_portable_queue_tls.fast;
    const auto tok = static_cast<std::uint16_t>(fast);
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 = fast >> 24U;
      if (core_.cons_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        return try_pop_word_mc_on_lane(sm1);
      }
    }
    return try_pop_word_mc_miss_or_steal_slow();
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE WordPopResult
  try_pop_word_mc_miss_or_steal_slow() noexcept {
    const int resolved = core_.resolve_or_assign_cons_slot_slow();
    if (resolved >= 0) {
      return try_pop_word_mc_on_lane(static_cast<std::uint32_t>(resolved));
    }
    return try_pop_word_mc_steal_slow();
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE WordPopResult
  try_pop_word_mc_steal_slow() noexcept {
    for (;;) {
      if (core_.overflow_ops.load(std::memory_order_acquire) != 0U)
          [[unlikely]] {
        T fb_item;
        if (fallback_.try_pop(fb_item)) {
          prod_park_.notify_if_waiters();
          return {pack_word(fb_item), true};
        }
      }
      const WordStealResult st = core_.try_steal_lane_word_slow();
      if (st.status > 0) {
        prod_park_.notify_if_waiters();
        return {st.val, true};
      }
      if (st.status == 0) {
        return {0U, false};
      }
      const std::uint32_t fast = g_portable_queue_tls.fast;
      const auto tok = static_cast<std::uint16_t>(fast);
      if (tok != 0U) {
        const std::uint32_t sm1 = fast >> 24U;
        if (core_.cons_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok) {
          PortableLaneMeta& m = core_.meta[sm1];
          if (m.cons_exclusive.load(std::memory_order_relaxed) != 0U) {
            PortableThreadSlot* const slot = g_portable_queue_tls.slot_ptr;
            if (slot != nullptr &&
                PortableBackend::try_enter_exclusive_cons_lane(
                    slot, m.cons_exclusive)) {
              const std::uint64_t h = m.head.load(std::memory_order_relaxed);
              const std::uint64_t t = m.tail.load(std::memory_order_acquire);
              if (h != t) {
                m.tail_cache.store(t, std::memory_order_relaxed);
                const std::uint64_t val = m.data_cons[h & m.mask_cons].load(
                    std::memory_order_relaxed);
                m.head.store(h + 1U, std::memory_order_release);
                PortableBackend::exit_exclusive_cons_lane(slot);
                prod_park_.notify_if_waiters();
                return {val, true};
              }
              PortableBackend::exit_exclusive_cons_lane(slot);
            }
          }
        }
      }
    }
  }

  // ==========================================================================
  // Rich Mode (`> 8B`, Move-Only, or Non-Trivial Payloads)
  // ==========================================================================
  [[nodiscard]] THETA_FORCE_INLINE RichSlotClaim
  try_reserve_rich_on_lane(std::uint32_t sm1) noexcept {
    PortableLaneMeta& m = core_.meta[sm1];
    const std::uint64_t cur_t = m.tail.load(std::memory_order_relaxed);
    const std::size_t flat = rich_flat_index(sm1, cur_t);
    if (rich_.turn(flat).load(std::memory_order_acquire) != (cur_t * 2ULL))
        [[unlikely]] {
      return {0U, -1};
    }
    m.tail.store(cur_t + 1U, std::memory_order_release);
    return {cur_t, static_cast<std::int32_t>(sm1)};
  }

  template <typename... Args>
  THETA_FORCE_INLINE bool try_emplace_rich(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    if constexpr (!std::is_nothrow_constructible_v<T, Args...>) {
      T staged(std::forward<Args>(args)...);
      return try_emplace_rich_nothrow(std::move(staged));
    } else {
      return try_emplace_rich_nothrow(std::forward<Args>(args)...);
    }
  }

  template <typename... Args>
  THETA_FORCE_INLINE bool try_emplace_rich_nothrow(Args&&... args) noexcept {
    RichSlotClaim claim{0U, -2};
    const std::uint32_t fast = g_portable_queue_tls.fast;
    const auto tok = static_cast<std::uint16_t>(fast);
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 = (fast >> 16U) & 0xFFU;
      if (core_.prod_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        claim = try_reserve_rich_on_lane(sm1);
      } else {
        claim = try_reserve_rich_miss_slow();
      }
    } else {
      claim = try_reserve_rich_miss_slow();
    }
    if (claim.lane >= 0) [[likely]] {
      const std::size_t flat =
          rich_flat_index(static_cast<std::uint32_t>(claim.lane), claim.ticket);
      rich_.storage(flat).construct(std::forward<Args>(args)...);
      rich_.turn(flat).store((claim.ticket * 2ULL) + 1ULL,
                             std::memory_order_release);
      cons_park_.notify_if_waiters();
      return true;
    }
    if (claim.lane == -1) {
      return false;
    }
    return push_rich_overflow_fallback_slow(std::forward<Args>(args)...);
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE RichSlotClaim
  try_reserve_rich_miss_slow() noexcept {
    const int resolved = core_.resolve_or_assign_prod_slot_slow();
    if (resolved >= 0) {
      return try_reserve_rich_on_lane(static_cast<std::uint32_t>(resolved));
    }
    return {0U, -2};
  }

  template <typename... Args>
  THETA_ALIGNED_NOINLINE bool push_rich_overflow_fallback_slow(
      Args&&... args) noexcept {
    core_.overflow_ops.fetch_add(1U, std::memory_order_release);
    const bool ok = fallback_.try_emplace(std::forward<Args>(args)...);
    if (ok) {
      cons_park_.notify_if_waiters();
    }
    return ok;
  }

  THETA_FORCE_INLINE T finish_rich_pop(std::uint32_t lane,
                                       std::uint64_t ticket) noexcept {
    const std::size_t cap = lane_cap_fast();
    const std::size_t flat = rich_flat_index(lane, ticket);
    T out = rich_.storage(flat).move_and_destroy();
    rich_.turn(flat).store((ticket + cap) * 2ULL, std::memory_order_release);
    prod_park_.notify_if_waiters();
    return out;
  }

  THETA_FORCE_INLINE void finish_rich_pop_into(
      std::uint32_t lane, std::uint64_t ticket,
      T& dst) noexcept(std::is_nothrow_move_assignable_v<T>) {
    const std::size_t cap = lane_cap_fast();
    const std::size_t flat = rich_flat_index(lane, ticket);
    rich_.storage(flat).move_into_and_destroy(dst);
    rich_.turn(flat).store((ticket + cap) * 2ULL, std::memory_order_release);
    prod_park_.notify_if_waiters();
  }

  [[nodiscard]] THETA_FORCE_INLINE RichSlotClaim
  try_claim_rich_mc_on_lane(std::uint32_t sm1) noexcept {
    PortableLaneMeta& m = core_.meta[sm1];
    if (m.cons_exclusive.load(std::memory_order_relaxed) != 0U) [[likely]] {
      PortableThreadSlot* const slot = g_portable_queue_tls.slot_ptr;
      if (slot != nullptr &&
          PortableBackend::try_enter_exclusive_cons_lane(slot,
                                                         m.cons_exclusive))
          [[likely]] {
        const std::uint64_t h = m.head.load(std::memory_order_relaxed);
        const std::size_t flat = rich_flat_index(sm1, h);
        if (rich_.turn(flat).load(std::memory_order_acquire) !=
            (h * 2ULL) + 1ULL) {
          PortableBackend::exit_exclusive_cons_lane(slot);
          if (sm1 == 0U &&
              core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
              core_.overflow_ops.load(std::memory_order_acquire) == 0U)
              [[likely]] {
            return {0U, -1};
          }
          return {0U, -3};
        }
        m.head.store(h + 1U, std::memory_order_release);
        PortableBackend::exit_exclusive_cons_lane(slot);
        return {h, static_cast<std::int32_t>(sm1)};
      }
    }
    if (m.cons_steal_ready.load(std::memory_order_acquire) == 0U) [[unlikely]] {
      return {0U, -3};
    }
    std::uint64_t h = m.head.load(std::memory_order_acquire);
    const std::size_t flat = rich_flat_index(sm1, h);
    if (rich_.turn(flat).load(std::memory_order_acquire) != (h * 2ULL) + 1ULL) {
      if (sm1 == 0U &&
          core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
          core_.overflow_ops.load(std::memory_order_acquire) == 0U) [[likely]] {
        return {0U, -1};
      }
      return {0U, -3};
    }
    if (m.head.compare_exchange_weak(h, h + 1U, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) [[likely]] {
      return {h, static_cast<std::int32_t>(sm1)};
    }
    return {0U, -3};
  }

  [[nodiscard]] THETA_FORCE_INLINE RichSlotClaim
  try_claim_rich_mc_fast() noexcept {
    const std::uint32_t fast = g_portable_queue_tls.fast;
    const auto tok = static_cast<std::uint16_t>(fast);
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 = fast >> 24U;
      if (core_.cons_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        return try_claim_rich_mc_on_lane(sm1);
      }
    }
    return try_claim_rich_mc_miss_slow();
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE RichSlotClaim
  try_claim_rich_mc_miss_slow() noexcept {
    const int resolved = core_.resolve_or_assign_cons_slot_slow();
    if (resolved >= 0) {
      return try_claim_rich_mc_on_lane(static_cast<std::uint32_t>(resolved));
    }
    return {0U, -3};
  }

  THETA_FORCE_INLINE std::optional<T> try_pop_rich_opt() noexcept {
    if constexpr (!kMultiConsumer) {
      const std::uint32_t cur_idx = core_.sc_cursor;
      PortableLaneMeta& m = core_.meta[cur_idx];
      const std::uint64_t h = m.head.load(std::memory_order_relaxed);
      if (core_.sc_quantum != 0U) [[likely]] {
        const std::size_t flat = rich_flat_index(cur_idx, h);
        if (rich_.turn(flat).load(std::memory_order_acquire) ==
            (h * 2ULL) + 1ULL) [[likely]] {
          --core_.sc_quantum;
          m.head.store(h + 1U, std::memory_order_release);
          return std::optional<T>{finish_rich_pop(cur_idx, h)};
        }
        if (cur_idx == 0U &&
            core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
            core_.overflow_ops.load(std::memory_order_acquire) == 0U)
            [[likely]] {
          return std::nullopt;
        }
      }
      const RichSlotClaim claim = try_claim_rich_sc_slow();
      if (claim.lane >= 0) {
        return std::optional<T>{finish_rich_pop(
            static_cast<std::uint32_t>(claim.lane), claim.ticket)};
      }
      if (claim.lane == -2) [[unlikely]] {
        return try_pop_rich_fallback_opt_slow();
      }
      return std::nullopt;
    } else {
      const RichSlotClaim claim = try_claim_rich_mc_fast();
      if (claim.lane >= 0) [[likely]] {
        return std::optional<T>{finish_rich_pop(
            static_cast<std::uint32_t>(claim.lane), claim.ticket)};
      }
      if (claim.lane == -1) {
        return std::nullopt;
      }
      return try_pop_rich_mc_steal_opt_slow();
    }
  }

  THETA_FORCE_INLINE bool try_pop_rich_into(T& dst) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    if constexpr (!kMultiConsumer) {
      const std::uint32_t cur_idx = core_.sc_cursor;
      PortableLaneMeta& m = core_.meta[cur_idx];
      const std::uint64_t h = m.head.load(std::memory_order_relaxed);
      if (core_.sc_quantum != 0U) [[likely]] {
        const std::size_t flat = rich_flat_index(cur_idx, h);
        if (rich_.turn(flat).load(std::memory_order_acquire) ==
            (h * 2ULL) + 1ULL) [[likely]] {
          --core_.sc_quantum;
          m.head.store(h + 1U, std::memory_order_release);
          finish_rich_pop_into(cur_idx, h, dst);
          return true;
        }
        if (cur_idx == 0U &&
            core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
            core_.overflow_ops.load(std::memory_order_acquire) == 0U)
            [[likely]] {
          return false;
        }
      }
      const RichSlotClaim claim = try_claim_rich_sc_slow();
      if (claim.lane >= 0) {
        finish_rich_pop_into(static_cast<std::uint32_t>(claim.lane),
                             claim.ticket, dst);
        return true;
      }
      if (claim.lane == -2) [[unlikely]] {
        return try_pop_rich_fallback_into_slow(dst);
      }
      return false;
    } else {
      const RichSlotClaim claim = try_claim_rich_mc_fast();
      if (claim.lane >= 0) [[likely]] {
        finish_rich_pop_into(static_cast<std::uint32_t>(claim.lane),
                             claim.ticket, dst);
        return true;
      }
      if (claim.lane == -1) {
        return false;
      }
      return try_pop_rich_mc_steal_into_slow(dst);
    }
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE RichSlotClaim
  try_claim_rich_sc_slow() noexcept {
    const bool quantum_expired = (core_.sc_quantum == 0U);
    const bool has_overflow =
        (core_.overflow_ops.load(std::memory_order_acquire) != 0U);
    if (quantum_expired && has_overflow) [[unlikely]] {
      if (!fallback_.empty()) {
        return {0U, -2};
      }
    }
    const std::uint32_t hw =
        core_.high_water_prod.load(std::memory_order_acquire);
    std::uint32_t idx =
        quantum_expired ? step_lane_index(core_.sc_cursor, hw)
                        : wrap_lane_index(core_.sc_cursor, hw);
    for (std::uint32_t step = 0U; step < hw;
         ++step, idx = step_lane_index(idx, hw)) {
      PortableLaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head.load(std::memory_order_relaxed);
      const std::size_t flat = rich_flat_index(idx, h);
      if (rich_.turn(flat).load(std::memory_order_acquire) ==
          (h * 2ULL) + 1ULL) {
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kPortableScQuantum - 1U;
        m.head.store(h + 1U, std::memory_order_release);
        return {h, static_cast<std::int32_t>(idx)};
      }
    }
    return {0U, has_overflow ? -2 : -1};
  }

  THETA_ALIGNED_NOINLINE std::optional<T>
  try_pop_rich_fallback_opt_slow() noexcept {
    if (auto fb = fallback_.try_pop(); fb.has_value()) {
      core_.sc_quantum = kPortableScQuantum - 1U;
      prod_park_.notify_if_waiters();
      return fb;
    }
    return std::nullopt;
  }

  THETA_ALIGNED_NOINLINE bool try_pop_rich_fallback_into_slow(T& dst) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    if (fallback_.try_pop(dst)) {
      core_.sc_quantum = kPortableScQuantum - 1U;
      prod_park_.notify_if_waiters();
      return true;
    }
    return false;
  }

  THETA_ALIGNED_NOINLINE std::optional<T>
  try_pop_rich_mc_steal_opt_slow() noexcept {
    for (;;) {
      if (core_.overflow_ops.load(std::memory_order_acquire) != 0U)
          [[unlikely]] {
        if (auto fb = fallback_.try_pop(); fb.has_value()) {
          prod_park_.notify_if_waiters();
          return fb;
        }
      }
      const RichSlotClaim st = core_.try_steal_rich_slot_slow();
      if (st.lane >= 0) {
        return std::optional<T>{
            finish_rich_pop(static_cast<std::uint32_t>(st.lane), st.ticket)};
      }
      if (st.lane == -1) {
        return std::nullopt;
      }
      const RichSlotClaim own = try_claim_rich_mc_fast();
      if (own.lane >= 0) {
        return std::optional<T>{
            finish_rich_pop(static_cast<std::uint32_t>(own.lane), own.ticket)};
      }
    }
  }

  THETA_ALIGNED_NOINLINE bool try_pop_rich_mc_steal_into_slow(T& dst) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    for (;;) {
      if (core_.overflow_ops.load(std::memory_order_acquire) != 0U)
          [[unlikely]] {
        if (fallback_.try_pop(dst)) {
          prod_park_.notify_if_waiters();
          return true;
        }
      }
      const RichSlotClaim st = core_.try_steal_rich_slot_slow();
      if (st.lane >= 0) {
        finish_rich_pop_into(static_cast<std::uint32_t>(st.lane), st.ticket,
                             dst);
        return true;
      }
      if (st.lane == -1) {
        return false;
      }
      const RichSlotClaim own = try_claim_rich_mc_fast();
      if (own.lane >= 0) {
        finish_rich_pop_into(static_cast<std::uint32_t>(own.lane), own.ticket,
                             dst);
        return true;
      }
    }
  }

  template <typename Func>
  std::size_t drain_sc(Func& fn, std::size_t max_count) noexcept(
      std::is_nothrow_invocable_v<Func&, T&&>) {
    if (max_count == 0U) {
      return 0U;
    }
    const std::uint32_t hw =
        core_.high_water_prod.load(std::memory_order_acquire);
    std::uint32_t idx = wrap_lane_index(core_.sc_cursor, hw);
    std::size_t total = 0U;
    bool keep_going = true;
    for (std::uint32_t step = 0U;
         step < hw && keep_going && total < max_count;
         ++step, idx = step_lane_index(idx, hw)) {
      PortableLaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head.load(std::memory_order_relaxed);
      std::uint64_t t = m.tail_cache.load(std::memory_order_relaxed);
      if (h == t) {
        t = m.tail.load(std::memory_order_acquire);
        m.tail_cache.store(t, std::memory_order_relaxed);
        if (h == t) {
          continue;
        }
      }
      core_.sc_cursor = static_cast<std::uint8_t>(idx);
      const auto avail = static_cast<std::size_t>(t - h);
      const std::size_t limit = std::min(max_count - total, avail);
      std::size_t consumed = 0U;
      for (; consumed < limit; ++consumed) {
        const std::uint64_t w = m.data_cons[(h + consumed) & m.mask_cons].load(
            std::memory_order_relaxed);
        if (!invoke_drain_visitor(fn, unpack_word(w))) {
          ++consumed;
          keep_going = false;
          break;
        }
      }
      m.head.store(h + consumed, std::memory_order_release);
      prod_park_.notify_if_waiters();
      total += consumed;
    }
    if (keep_going && total < max_count &&
        core_.overflow_ops.load(std::memory_order_acquire) != 0U) {
      const std::size_t fb_n = fallback_.drain(
          [&](T&& item) noexcept(std::is_nothrow_invocable_v<Func&, T&&>) {
            return invoke_drain_visitor(fn, std::move(item));
          },
          max_count - total);
      if (fb_n > 0U) {
        prod_park_.notify_if_waiters();
      }
      total += fb_n;
    }
    return total;
  }

  template <typename Func>
  std::size_t drain_rich_sc(Func& fn, std::size_t max_count) noexcept(
      std::is_nothrow_invocable_v<Func&, T&&>) {
    if (max_count == 0U) {
      return 0U;
    }
    const std::size_t cap = lane_cap_fast();
    const std::uint32_t hw =
        core_.high_water_prod.load(std::memory_order_acquire);
    std::uint32_t idx = wrap_lane_index(core_.sc_cursor, hw);
    std::size_t total = 0U;
    bool keep_going = true;
    for (std::uint32_t step = 0U;
         step < hw && keep_going && total < max_count;
         ++step, idx = step_lane_index(idx, hw)) {
      PortableLaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head.load(std::memory_order_relaxed);
      const std::size_t max_lane = max_count - total;
      std::size_t consumed = 0U;
      const struct LaneCommitGuard {
        PortableLaneEngine* self;
        PortableLaneMeta* meta;
        std::uint64_t start_h;
        std::size_t* count;
        ~LaneCommitGuard() noexcept {
          if (*count > 0U) {
            meta->head.store(start_h + *count, std::memory_order_release);
            self->prod_park_.notify_if_waiters();
          }
        }
      } lane_guard{this, &m, h, &consumed};

      while (consumed < max_lane) {
        const std::uint64_t p_idx = h + consumed;
        const std::size_t flat = rich_flat_index(idx, p_idx);
        if (rich_.turn(flat).load(std::memory_order_acquire) !=
            (p_idx * 2ULL) + 1ULL) {
          break;
        }
        ++consumed;
        const struct RichSlotCleanup {
          T* ptr;
          std::atomic<std::uint64_t>* turn_p;
          std::uint64_t next_turn;
          ~RichSlotCleanup() noexcept {
            std::destroy_at(ptr);
            turn_p->store(next_turn, std::memory_order_release);
          }
        } slot_cleanup{rich_.storage(flat).ptr(), &rich_.turn(flat),
                       (p_idx + cap) * 2ULL};
        if (!invoke_drain_visitor(fn, std::move(*slot_cleanup.ptr))) {
          keep_going = false;
          break;
        }
      }
      if (consumed > 0U) {
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        total += consumed;
      }
    }
    if (keep_going && total < max_count &&
        core_.overflow_ops.load(std::memory_order_acquire) != 0U) {
      const std::size_t fb_n = fallback_.drain(
          [&](T&& item) noexcept(std::is_nothrow_invocable_v<Func&, T&&>) {
            return invoke_drain_visitor(fn, std::move(item));
          },
          max_count - total);
      if (fb_n > 0U) {
        prod_park_.notify_if_waiters();
      }
      total += fb_n;
    }
    return total;
  }

  template <typename Func>
  std::size_t drain_rich_mc(Func& fn, std::size_t max_count) noexcept(
      std::is_nothrow_invocable_v<Func&, T&&>) {
    std::size_t count = 0U;
    const std::size_t cap = lane_cap_fast();
    while (count < max_count) {
      RichSlotClaim claim = try_claim_rich_mc_fast();
      if (claim.lane < 0) {
        if (claim.lane == -1) {
          break;
        }
        if (core_.overflow_ops.load(std::memory_order_acquire) != 0U)
            [[unlikely]] {
          if (auto fb = fallback_.try_pop(); fb.has_value()) {
            prod_park_.notify_if_waiters();
            ++count;
            if (!invoke_drain_visitor(fn, std::move(*fb))) {
              break;
            }
            continue;
          }
        }
        claim = core_.try_steal_rich_slot_slow();
        if (claim.lane == -4) {
          continue;
        }
        if (claim.lane < 0) {
          break;
        }
      }
      ++count;
      const std::size_t flat =
          rich_flat_index(static_cast<std::uint32_t>(claim.lane), claim.ticket);
      const struct RichSlotCleanup {
        PortableLaneEngine* self;
        T* ptr;
        std::atomic<std::uint64_t>* turn_p;
        std::uint64_t next_turn;
        ~RichSlotCleanup() noexcept {
          std::destroy_at(ptr);
          turn_p->store(next_turn, std::memory_order_release);
          self->prod_park_.notify_if_waiters();
        }
      } slot_cleanup{this, rich_.storage(flat).ptr(), &rich_.turn(flat),
                     (claim.ticket + cap) * 2ULL};
      if (!invoke_drain_visitor(fn, std::move(*slot_cleanup.ptr))) {
        break;
      }
    }
    return count;
  }

  THETA_ALIGNED_NOINLINE void push_word_blocking_slow(
      std::uint64_t val) noexcept {
    bool pushed = false;
    prod_park_.wait_until([this, val, &pushed]() noexcept {
      if (!pushed) {
        pushed = try_push_word_fast(val);
      }
      return pushed;
    });
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE std::uint64_t
  pop_word_blocking_slow() noexcept {
    std::uint64_t out = 0;
    bool got = false;
    cons_park_.wait_until([this, &out, &got]() noexcept {
      if (!got) {
        const WordPopResult res = try_pop_word_fast();
        if (res.ok) {
          out = res.val;
          got = true;
        }
      }
      return got;
    });
    return out;
  }

  THETA_ALIGNED_NOINLINE void push_rich_blocking_slow(T& pending) noexcept {
    bool pushed = false;
    prod_park_.wait_until([this, &pending, &pushed]() noexcept {
      if (!pushed) {
        pushed = try_emplace_rich_nothrow(std::move(pending));
      }
      return pushed;
    });
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE T pop_rich_blocking_slow() noexcept {
    std::optional<T> out;
    cons_park_.wait_until([this, &out]() noexcept {
      if (!out.has_value()) {
        out = try_pop_rich_opt();
      }
      return out.has_value();
    });
    return std::move(*out);
  }

  PortableLaneCore core_{};
  [[no_unique_address]]
  std::conditional_t<!kWord8Trivial, PortableRichLanePool<T>,
                     PortableEmptyRichPool> rich_{};
  FallbackQueue fallback_;
  alignas(kHardwareDestructiveInterferenceSize)
      PortableAsymmetricParkLot prod_park_;
  PortableAsymmetricParkLot cons_park_;
};

}  // namespace theta::portable::detail::queue
