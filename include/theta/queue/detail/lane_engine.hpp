// FILENAME: include/theta/queue/detail/lane_engine.hpp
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

namespace theta::queue::detail {

struct EmptyRichLanePool {};

// Per-lane storage for `> 8B` or non-trivial/move-only payloads
// (`!kWord8Trivial`):
// - Fuses `{uint64_t turn, RawSlotStorage<T>}` into a single 64B cache line
//   when `sizeof(T) <= 56 && alignof(T) <= 32` (`MoveOnly32`, `std::string`).
// - Separates 64B-strided `RichTurnLine[]` and `RawSlotStorage<T>[]` for larger
//   or `>= 64B`-aligned payloads (`Payload64`, `Payload256`, `AlignedSimd64`).
template <typename T, bool kFuse = (sizeof(T) <= 56U && alignof(T) <= 32U)>
class RichLanePool;

template <typename T>
class RichLanePool<T, true> {
  struct alignas(64) FusedRichSlot {
    std::uint64_t turn;
    RawSlotStorage<T> val;
  };
  static_assert(sizeof(FusedRichSlot) == 64);
  static_assert(offsetof(FusedRichSlot, turn) == 0);

 public:
  static constexpr std::size_t kAllocElemBytes = sizeof(FusedRichSlot);

  void init(std::size_t total_slots) {
    AlignedArrayPtr<FusedRichSlot> s_buf(total_slots);
    for (std::size_t i = 0; i < total_slots; ++i) {
      std::construct_at(&s_buf[i].turn, std::uint64_t{0});
    }
    slots_ = std::move(s_buf);
  }

  void destroy() noexcept { slots_.reset(); }

  [[nodiscard]] THETA_FORCE_INLINE std::uint64_t* base_turn_ptr() noexcept {
    return &slots_[0].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic_ref<std::uint64_t> turn(
      std::size_t flat) noexcept {
    return std::atomic_ref<std::uint64_t>(slots_[flat].turn);
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t flat) noexcept {
    return slots_[flat].val;
  }

 private:
  AlignedArrayPtr<FusedRichSlot> slots_;
};

template <typename T>
class RichLanePool<T, false> {
 public:
  static constexpr std::size_t kAllocElemBytes =
      std::max(sizeof(RichTurnLine), sizeof(RawSlotStorage<T>));

  void init(std::size_t total_slots) {
    AlignedArrayPtr<RichTurnLine> t_buf(total_slots);
    AlignedArrayPtr<RawSlotStorage<T>> v_buf(total_slots);
    for (std::size_t i = 0; i < total_slots; ++i) {
      std::construct_at(&t_buf[i].turn, std::uint64_t{0});
    }
    turns_ = std::move(t_buf);
    vals_ = std::move(v_buf);
  }

  void destroy() noexcept {
    turns_.reset();
    vals_.reset();
  }

  [[nodiscard]] THETA_FORCE_INLINE std::uint64_t* base_turn_ptr() noexcept {
    return &turns_[0].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::atomic_ref<std::uint64_t> turn(
      std::size_t flat) noexcept {
    return std::atomic_ref<std::uint64_t>(turns_[flat].turn);
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t flat) noexcept {
    return vals_[flat];
  }

 private:
  AlignedArrayPtr<RichTurnLine> turns_;
  AlignedArrayPtr<RawSlotStorage<T>> vals_;
};

// ============================================================================
// Unified Multi-Lane Queue Engine (`QueueOrder::PerProducer` for both
// `theta::arch::linux_rseq` and `theta::arch::portable`):
//
// - Capacity & Sizing Contract:
//   * `capacity()` / `per_lane_capacity()` returns the per-producer FIFO lane
//     capacity `N` (a single producer is guaranteed `N` non-blocking pushes
//     before full backpressure).
//   * `max_capacity()` returns the total multi-lane capacity (`16 * N` across
//     15 SPSC lanes + 1 `StrictFIFO` overflow fallback ring, or `N` when lanes
//     are disabled), so `0 <= size() <= max_capacity()` always holds.
//   * `try_push(val, &num_items)` / `try_emplace(&num_items, ...)` reports
//     `1 <= *num_items <= max_capacity()` on push success, and
//     `max(capacity(), size()) <= *num_items <= max_capacity()` when full.
// ============================================================================
template <typename Policy, QueueElement T, std::size_t kStaticBufferSize,
          bool kMultiConsumer, typename FallbackQueue>
class LaneEngine {
  friend struct QueueTestPeer;
  using Backend = typename Policy::Backend;
  using ParkLot = typename Policy::AsymmetricPark;
  using LaneCore = typename Policy::LaneCore;

  static constexpr bool kWord8Trivial = std::is_trivially_copyable_v<T> &&
                                        std::is_trivially_destructible_v<T> &&
                                        (sizeof(T) <= 8U) && (alignof(T) <= 8U);
  static constexpr bool kUseLanes = Backend::kHasLanes;
  static constexpr bool kUseWordLanes = kUseLanes && kWord8Trivial;
  static constexpr bool kUseRichLanes = kUseLanes && !kWord8Trivial;
  static constexpr bool kUseRseqLanes =
      Policy::kLinuxFutex && Backend::kHasLanes;
  static constexpr std::size_t kSlotAllocBytes =
      kWord8Trivial ? sizeof(std::uint64_t) : RichLanePool<T>::kAllocElemBytes;

  static_assert(
      kStaticBufferSize == 0 ||
          (std::has_single_bit(kStaticBufferSize) &&
           is_valid_pow2_cap(kStaticBufferSize, 1U, kSlotAllocBytes,
                             kUseLanes ? kMaxLaneCount : 1U) &&
           is_valid_pow2_cap(kStaticBufferSize, 1U,
                             TurnSlotArray<T, Backend>::kAllocElemBytes)),
      "kStaticBufferSize must be 0 (dynamic) or a representable power of 2");

  static std::size_t resolve_lane_cap(const QueueOpts& opts) {
    if constexpr (kStaticBufferSize != 0) {
      return checked_pow2_cap(kStaticBufferSize, 1U, kSlotAllocBytes,
                              kUseLanes ? kMaxLaneCount : 1U);
    } else {
      return checked_pow2_cap(opts.max_size(), 1U, kSlotAllocBytes,
                              kUseLanes ? kMaxLaneCount : 1U);
    }
  }

  void init_lanes(std::size_t cap) {
    core_.lane_cap = cap;
    if constexpr (kUseWordLanes) {
      core_.init(cap, kMultiConsumer);
    } else if constexpr (kUseRichLanes) {
      rich_.init(kMaxLaneCount * cap);
      core_.init_rich_turns(cap, kMultiConsumer, rich_.base_turn_ptr());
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
    if constexpr (sizeof(T) == sizeof(std::uint64_t)) {
      return std::bit_cast<T>(w);
    } else {
      struct RawBytes {
        std::array<std::byte, sizeof(T)> bytes;
      } raw{};
      std::memcpy(raw.bytes.data(), &w, sizeof(T));
      return std::bit_cast<T>(raw);
    }
  }

  LaneEngine(const QueueOpts& opts, std::size_t cap) : fallback_(opts) {
    init_lanes(cap);
  }

 public:
  using value_type = T;

  LaneEngine() : fallback_() { init_lanes(fallback_.capacity()); }

  explicit LaneEngine(const QueueOpts& opts)
    requires(kStaticBufferSize == 0)
      : LaneEngine(opts, resolve_lane_cap(opts)) {}

  ~LaneEngine() {
    if constexpr (kUseWordLanes) {
      core_.destroy();
    } else if constexpr (kUseRichLanes) {
      if constexpr (!std::is_trivially_destructible_v<T>) {
        const std::uint32_t hw =
            core_.high_water_prod.load(std::memory_order_relaxed);
        for (std::uint32_t i = 0; i < hw; ++i) {
          const std::uint64_t h =
              std::atomic_ref<std::uint64_t>(core_.meta[i].head)
                  .load(std::memory_order_relaxed);
          const std::uint64_t t =
              std::atomic_ref<std::uint64_t>(core_.meta[i].tail)
                  .load(std::memory_order_relaxed);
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

  LaneEngine(const LaneEngine&) = delete;
  LaneEngine& operator=(const LaneEngine&) = delete;
  LaneEngine(LaneEngine&&) = delete;
  LaneEngine& operator=(LaneEngine&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  THETA_FORCE_INLINE bool try_emplace(
      std::size_t* num_items,
      Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
    if constexpr (!kUseLanes) {
      const bool ok = fallback_.try_emplace(std::forward<Args>(args)...);
      if (num_items != nullptr) {
        report_num_items(num_items, ok);
      }
      return ok;
    } else if constexpr (kUseWordLanes) {
      const T val(std::forward<Args>(args)...);
      const bool ok = try_push_word_fast(pack_word(val));
      if (num_items != nullptr) {
        report_num_items(num_items, ok);
      }
      return ok;
    } else {
      const bool ok = try_emplace_rich(std::forward<Args>(args)...);
      if (num_items != nullptr) {
        report_num_items(num_items, ok);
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
    if constexpr (kUseWordLanes) {
      return try_push_word_fast(pack_word(val));
    } else if constexpr (kUseRichLanes) {
      return try_emplace_rich(val);
    } else {
      return fallback_.try_push(val);
    }
  }

  THETA_FORCE_INLINE bool try_push(T&& val) noexcept {
    if constexpr (kUseWordLanes) {
      return try_push_word_fast(pack_word(val));
    } else if constexpr (kUseRichLanes) {
      return try_emplace_rich(std::move(val));
    } else {
      return fallback_.try_push(std::move(val));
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
      std::is_nothrow_constructible_v<T, decltype(*first)> &&
      noexcept(*first) && noexcept(++first)) {
    if constexpr (!kUseLanes) {
      return fallback_.try_push_bulk(first, count);
    } else if constexpr (kUseWordLanes) {
      std::size_t pushed = 0U;
      for (; pushed < count; ++pushed, ++first) {
        const T item(*first);
        if (!try_push_word_fast(pack_word(item))) {
          break;
        }
      }
      return pushed;
    } else {
      std::size_t pushed = 0U;
      for (; pushed < count; ++pushed, ++first) {
        if (!try_emplace_rich(*first)) {
          break;
        }
      }
      return pushed;
    }
  }

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  THETA_FORCE_INLINE void emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    if constexpr (!kUseLanes) {
      fallback_.emplace(std::forward<Args>(args)...);
    } else if constexpr (kUseWordLanes) {
      const T staged(std::forward<Args>(args)...);
      const std::uint64_t w = pack_word(staged);
      if (try_push_word_fast(w)) [[likely]] {
        return;
      }
      push_word_blocking_slow(w);
    } else if constexpr (!std::is_nothrow_constructible_v<T, Args...>) {
      T pending(std::forward<Args>(args)...);
      if (try_emplace_rich_nothrow(std::move(pending))) [[likely]] {
        return;
      }
      push_rich_blocking_slow(pending);
    } else {
      if (try_emplace_rich_nothrow(std::forward<Args>(args)...)) [[likely]] {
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
    if constexpr (!kUseLanes) {
      return fallback_.try_pop();
    } else if constexpr (kUseWordLanes) {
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
    if constexpr (kUseWordLanes) {
      const WordPopResult res = try_pop_word_fast();
      if (!res.ok) {
        return false;
      }
      out = unpack_word(res.val);
      return true;
    } else {
      std::optional<T> res = try_pop();
      if (!res.has_value()) {
        return false;
      }
      out = std::move(*res);
      return true;
    }
  }

  template <typename OutputIt>
  std::size_t
  try_pop_bulk(OutputIt out, std::size_t max_count = SIZE_MAX) noexcept(
      noexcept(*out = std::declval<T&&>()) && noexcept(++out)) {
    if constexpr (!kUseLanes) {
      return fallback_.try_pop_bulk(out, max_count);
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
    if constexpr (!kUseLanes) {
      return fallback_.drain(std::forward<Func>(fn), max_count);
    } else if constexpr (kUseWordLanes) {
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
    if constexpr (!kUseLanes) {
      return fallback_.pop();
    } else if constexpr (kUseWordLanes) {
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
    out = pop();
  }

  [[nodiscard]] std::size_t size() const noexcept {
    std::size_t total = fallback_.size();
    if constexpr (kUseLanes) {
      total += core_.approx_size();
    }
    return std::min(total, max_capacity());
  }

  [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

  [[nodiscard]] std::size_t capacity() const noexcept {
    return lane_cap_fast();
  }

  [[nodiscard]] std::size_t per_lane_capacity() const noexcept {
    return lane_cap_fast();
  }

  [[nodiscard]] std::size_t max_capacity() const noexcept {
    if constexpr (kUseLanes) {
      return static_cast<std::size_t>(kMaxLaneCount + 1U) * lane_cap_fast();
    } else {
      return lane_cap_fast();
    }
  }

 private:
  THETA_FORCE_INLINE void report_num_items(std::size_t* num_items,
                                           bool ok) const noexcept {
    const std::size_t approx = size();
    const std::size_t floor_v = ok ? std::size_t{1} : lane_cap_fast();
    *num_items = std::min(max_capacity(), std::max(floor_v, approx));
  }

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
    const RichSlotClaim claim = Policy::try_reserve_lane_rich(core_);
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

  THETA_FORCE_INLINE T finish_rich_pop(std::uint32_t lane,
                                       std::uint64_t ticket) noexcept {
    const std::size_t cap = lane_cap_fast();
    const std::size_t flat = rich_flat_index(lane, ticket);
    T out = rich_.storage(flat).move_and_destroy();
    rich_.turn(flat).store((ticket + cap) * 2ULL, std::memory_order_release);
    prod_park_.notify_if_waiters();
    return out;
  }

  THETA_FORCE_INLINE std::optional<T> try_pop_rich_opt() noexcept {
    if constexpr (!kMultiConsumer) {
      const std::uint32_t cur_idx = core_.sc_cursor;
      LaneMeta& m = core_.meta[cur_idx];
      const std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
          std::memory_order_relaxed);
      if (core_.sc_quantum != 0U) [[likely]] {
        const std::size_t flat = rich_flat_index(cur_idx, h);
        if (rich_.turn(flat).load(std::memory_order_acquire) ==
            (h * 2ULL) + 1ULL) [[likely]] {
          --core_.sc_quantum;
          std::atomic_ref<std::uint64_t>(m.head).store(
              h + 1U, std::memory_order_release);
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
      const RichSlotClaim claim = Policy::try_claim_lane_rich_mc(core_);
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

  THETA_ALIGNED_NOINLINE RichSlotClaim try_claim_rich_sc_slow() noexcept {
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
    std::uint32_t idx = quantum_expired ? step_lane_index(core_.sc_cursor, hw)
                                        : wrap_lane_index(core_.sc_cursor, hw);
    for (std::uint32_t step = 0U; step < hw;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
          std::memory_order_relaxed);
      const std::size_t flat = rich_flat_index(idx, h);
      if (rich_.turn(flat).load(std::memory_order_acquire) ==
          (h * 2ULL) + 1ULL) {
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kLaneScQuantum - 1U;
        std::atomic_ref<std::uint64_t>(m.head).store(h + 1U,
                                                     std::memory_order_release);
        return {h, static_cast<std::int32_t>(idx)};
      }
    }
    return {0U, has_overflow ? -2 : -1};
  }

  THETA_ALIGNED_NOINLINE std::optional<T>
  try_pop_rich_fallback_opt_slow() noexcept {
    if (auto fb = fallback_.try_pop(); fb.has_value()) {
      core_.sc_quantum = kLaneScQuantum - 1U;
      prod_park_.notify_if_waiters();
      return fb;
    }
    const std::uint32_t hw =
        core_.high_water_prod.load(std::memory_order_acquire);
    std::uint32_t idx = step_lane_index(core_.sc_cursor, hw);
    for (std::uint32_t step = 0U; step < hw;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
          std::memory_order_relaxed);
      const std::size_t flat = rich_flat_index(idx, h);
      if (rich_.turn(flat).load(std::memory_order_acquire) ==
          (h * 2ULL) + 1ULL) {
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kLaneScQuantum - 1U;
        std::atomic_ref<std::uint64_t>(m.head).store(h + 1U,
                                                     std::memory_order_release);
        return std::optional<T>{finish_rich_pop(idx, h)};
      }
    }
    return std::nullopt;
  }

  template <typename... Args>
  THETA_ALIGNED_NOINLINE bool push_rich_overflow_fallback_slow(
      Args&&... args) noexcept {
    const std::uint32_t ov =
        core_.overflow_ops.fetch_add(1U, std::memory_order_release) + 1U;
    if ((ov & 4095U) == 0U) [[unlikely]] {
      core_.maybe_recycle_prod_cam();
    }
    const bool ok = fallback_.try_emplace(std::forward<Args>(args)...);
    if (ok) {
      cons_park_.notify_if_waiters();
    }
    return ok;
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
      std::uint32_t lane = 0;
      std::uint64_t ticket = 0;
      const int st = core_.try_steal_rich_slot_slow(lane, ticket);
      if (st > 0) {
        return std::optional<T>{finish_rich_pop(lane, ticket)};
      }
      if (st == 0) {
        return std::nullopt;
      }
      const RichSlotClaim own = Policy::try_claim_lane_rich_mc(core_);
      if (own.lane >= 0) {
        return std::optional<T>{
            finish_rich_pop(static_cast<std::uint32_t>(own.lane), own.ticket)};
      }
    }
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
    if (!out.has_value()) {
      std::unreachable();
    }
    return std::move(*out);
  }

  THETA_FORCE_INLINE bool try_push_word_fast(std::uint64_t val) noexcept {
    const RseqPushResult res =
        Policy::try_push_lane_word(core_, cons_park_, val);
    if (res == RseqPushResult::Pushed) [[likely]] {
      return true;
    }
    if (res == RseqPushResult::Full) {
      return false;
    }
    return push_overflow_fallback_slow(val);
  }

  [[nodiscard]] THETA_FORCE_INLINE WordPopResult try_pop_word_fast() noexcept {
    if constexpr (!kMultiConsumer) {
      return try_pop_word_sc();
    } else {
      const WordHomePopResult fast =
          Policy::try_pop_lane_word_mc(core_, prod_park_);
      if (fast.status > 0) [[likely]] {
        return {fast.val, true};
      }
      if (fast.status == 0) {
        return {0U, false};
      }
      return try_pop_word_mc_steal_slow();
    }
  }

  [[nodiscard]] THETA_FORCE_INLINE WordPopResult try_pop_word_sc() noexcept {
    const std::uint32_t cur_idx = core_.sc_cursor;
    LaneMeta& m = core_.meta[cur_idx];
    const std::uint64_t h =
        std::atomic_ref<std::uint64_t>(m.head).load(std::memory_order_relaxed);
    if (core_.sc_quantum != 0U) [[likely]] {
      std::uint64_t tc = std::atomic_ref<std::uint64_t>(m.tail_cache)
                             .load(std::memory_order_relaxed);
      if (h == tc) {
        tc = std::atomic_ref<std::uint64_t>(m.tail).load(
            std::memory_order_acquire);
        if (h == tc) {
          if (cur_idx == 0U &&
              core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
              core_.overflow_ops.load(std::memory_order_acquire) == 0U)
              [[likely]] {
            return {0U, false};
          }
          return try_pop_word_sc_slow();
        }
        std::atomic_ref<std::uint64_t>(m.tail_cache)
            .store(tc, std::memory_order_relaxed);
      }
      --core_.sc_quantum;
      const std::uint64_t val =
          std::atomic_ref<std::uint64_t>(m.data_cons[h & m.mask_cons])
              .load(std::memory_order_relaxed);
      std::atomic_ref<std::uint64_t>(m.head).store(h + 1U,
                                                   std::memory_order_release);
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
      if (std::optional<T> fb_item = fallback_.try_pop(); fb_item.has_value()) {
        core_.sc_quantum = kLaneScQuantum - 1U;
        prod_park_.notify_if_waiters();
        return {pack_word(*fb_item), true};
      }
    }

    const std::uint32_t hw =
        core_.high_water_prod.load(std::memory_order_acquire);
    std::uint32_t idx = quantum_expired ? step_lane_index(core_.sc_cursor, hw)
                                        : wrap_lane_index(core_.sc_cursor, hw);
    for (std::uint32_t step = 0U; step < hw;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
          std::memory_order_relaxed);
      const std::uint64_t t = std::atomic_ref<std::uint64_t>(m.tail).load(
          std::memory_order_acquire);
      if (h != t) {
        std::atomic_ref<std::uint64_t>(m.tail_cache)
            .store(t, std::memory_order_relaxed);
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kLaneScQuantum - 1U;
        const std::uint64_t val =
            std::atomic_ref<std::uint64_t>(m.data_cons[h & m.mask_cons])
                .load(std::memory_order_relaxed);
        std::atomic_ref<std::uint64_t>(m.head).store(h + 1U,
                                                     std::memory_order_release);
        prod_park_.notify_if_waiters();
        return {val, true};
      }
    }
    if (has_overflow) {
      if (std::optional<T> fb_item = fallback_.try_pop(); fb_item.has_value()) {
        core_.sc_quantum = kLaneScQuantum - 1U;
        prod_park_.notify_if_waiters();
        return {pack_word(*fb_item), true};
      }
    }
    return {0U, false};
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
    for (std::uint32_t step = 0U; step < hw && keep_going && total < max_count;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
          std::memory_order_relaxed);
      std::uint64_t t = std::atomic_ref<std::uint64_t>(m.tail_cache)
                            .load(std::memory_order_relaxed);
      if (h == t) {
        t = std::atomic_ref<std::uint64_t>(m.tail).load(
            std::memory_order_acquire);
        std::atomic_ref<std::uint64_t>(m.tail_cache)
            .store(t, std::memory_order_relaxed);
        if (h == t) {
          continue;
        }
      }
      core_.sc_cursor = static_cast<std::uint8_t>(idx);
      const auto avail = static_cast<std::size_t>(t - h);
      const std::size_t limit = std::min(max_count - total, avail);
      std::size_t consumed = 0U;
      const struct WordLaneCommitGuard {
        LaneEngine* self;
        LaneMeta* meta;
        std::uint64_t start_h;
        std::size_t* count;
        ~WordLaneCommitGuard() noexcept {
          if (*count > 0U) {
            std::atomic_ref<std::uint64_t>(meta->head)
                .store(start_h + *count, std::memory_order_release);
            self->prod_park_.notify_if_waiters();
          }
        }
      } lane_guard{this, &m, h, &consumed};

      while (consumed < limit) {
        const std::uint64_t w = std::atomic_ref<std::uint64_t>(
                                    m.data_cons[(h + consumed) & m.mask_cons])
                                    .load(std::memory_order_relaxed);
        ++consumed;
        if (!invoke_drain_visitor(fn, unpack_word(w))) {
          keep_going = false;
          break;
        }
      }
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
    for (std::uint32_t step = 0U; step < hw && keep_going && total < max_count;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
          std::memory_order_relaxed);
      const std::size_t max_lane = max_count - total;
      std::size_t consumed = 0U;
      const struct LaneCommitGuard {
        LaneEngine* self;
        LaneMeta* meta;
        std::uint64_t start_h;
        std::size_t* count;
        ~LaneCommitGuard() noexcept {
          if (*count > 0U) {
            std::atomic_ref<std::uint64_t>(meta->head)
                .store(start_h + *count, std::memory_order_release);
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
        T item = rich_.storage(flat).move_and_destroy();
        rich_.turn(flat).store((p_idx + cap) * 2ULL, std::memory_order_release);
        if (!invoke_drain_visitor(fn, std::move(item))) {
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
    while (count < max_count) {
      RichSlotClaim claim = Policy::try_claim_lane_rich_mc(core_);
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
        std::uint32_t st_lane = 0;
        std::uint64_t st_ticket = 0;
        const int st = core_.try_steal_rich_slot_slow(st_lane, st_ticket);
        if (st > 0) {
          claim = {st_ticket, static_cast<std::int32_t>(st_lane)};
        } else if (st < 0) {
          continue;
        } else {
          break;
        }
      }
      ++count;
      T item =
          finish_rich_pop(static_cast<std::uint32_t>(claim.lane), claim.ticket);
      if (!invoke_drain_visitor(fn, std::move(item))) {
        break;
      }
    }
    return count;
  }

  THETA_ALIGNED_NOINLINE bool push_overflow_fallback_slow(
      std::uint64_t val) noexcept {
    const std::uint32_t ov =
        core_.overflow_ops.fetch_add(1U, std::memory_order_release) + 1U;
    if ((ov & 4095U) == 0U) [[unlikely]] {
      core_.maybe_recycle_prod_cam();
    }
    const bool ok = fallback_.try_push(unpack_word(val));
    if (ok) {
      cons_park_.notify_if_waiters();
    }
    return ok;
  }

  [[nodiscard]] THETA_ALIGNED_NOINLINE WordPopResult
  try_pop_word_mc_steal_slow() noexcept {
    for (;;) {
      if (core_.overflow_ops.load(std::memory_order_acquire) != 0U)
          [[unlikely]] {
        if (std::optional<T> fb_item = fallback_.try_pop();
            fb_item.has_value()) {
          prod_park_.notify_if_waiters();
          return {pack_word(*fb_item), true};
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
      const WordHomePopResult own =
          Policy::try_pop_lane_word_mc(core_, prod_park_);
      if (own.status > 0) {
        return {own.val, true};
      }
    }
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

  LaneCore core_{};
  [[no_unique_address]]
  std::conditional_t<kUseRichLanes, RichLanePool<T>, EmptyRichLanePool> rich_{};
  FallbackQueue fallback_;
  alignas(kHardwareDestructiveInterferenceSize) ParkLot prod_park_;
  ParkLot cons_park_;
};

}  // namespace theta::queue::detail
