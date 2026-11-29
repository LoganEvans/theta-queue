// FILENAME: include/theta/queue/detail/rseq_lane_engine.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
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
//   when `sizeof(T) <= 56 && alignof(T) <= 32` (e.g. `MoveOnly32`), so turn
//   acquisition pulls `T` into L1D in a single coherence transfer.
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
  void init(std::size_t total_slots) {
    slots_ = aligned_alloc_uninit<FusedRichSlot>(total_slots);
  }

  void destroy() noexcept {
    aligned_free_uninit(slots_);
    slots_ = nullptr;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::uint64_t* base_turn_ptr() noexcept {
    return &slots_[0].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::uint64_t* turn_ptr(
      std::size_t flat) noexcept {
    return &slots_[flat].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t flat) noexcept {
    return slots_[flat].val;
  }

 private:
  FusedRichSlot* slots_{nullptr};
};

template <typename T>
class RichLanePool<T, false> {
 public:
  void init(std::size_t total_slots) {
    turns_ = aligned_alloc_uninit<RichTurnLine>(total_slots);
    vals_ = aligned_alloc_uninit<RawSlotStorage<T>>(total_slots);
  }

  void destroy() noexcept {
    aligned_free_uninit(turns_);
    aligned_free_uninit(vals_);
    turns_ = nullptr;
    vals_ = nullptr;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::uint64_t* base_turn_ptr() noexcept {
    return &turns_[0].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE std::uint64_t* turn_ptr(
      std::size_t flat) noexcept {
    return &turns_[flat].turn;
  }

  [[nodiscard]] THETA_FORCE_INLINE RawSlotStorage<T>& storage(
      std::size_t flat) noexcept {
    return vals_[flat];
  }

 private:
  RichTurnLine* turns_{nullptr};
  RawSlotStorage<T>* vals_{nullptr};
};

// ============================================================================
// Hint-First Linux `rseq` + 15-Slot GPR-SWAR CPU CAM Multi-Lane Queue Engine
// (`QueueOrder::PerProducer` backend for `FastMPSCQueue` & `FastMPMCQueue`).
//
// - Word Mode (`<= 8B` trivially copyable/destructible): single-instruction
//   inline register store/load inside `rseq` with by-value register returns
//   (`0` address-taken stack spills).
// - Rich Mode (`> 8B`, move-only, or non-trivial payloads): `rseq` reserves
//   only `(lane, ticket)` against a 64B-strided turn word; `T` construction,
//   move-extraction, destruction, and turn release execute 100% outside `rseq`.
// - Overflow & Migration (`> 15` CPUs): Extra CPUs push to `fallback_`
//   (`StrictFIFO` ring); cold CAM slot resolution/assignment, `MEMBARRIER_RSEQ`
//   recycling, and work-stealing state transitions live in `src/queue.cpp`.
// ============================================================================
template <QueueElement T, std::size_t kStaticBufferSize, bool kMultiConsumer,
          typename FallbackQueue>
class RseqLaneEngine {
  friend struct QueueTestPeer;
  static constexpr bool kWord8Trivial = std::is_trivially_copyable_v<T> &&
                                        std::is_trivially_destructible_v<T> &&
                                        (sizeof(T) <= 8U) && (alignof(T) <= 8U);
  static constexpr bool kUseWordLanes =
      ArchBackend::kHasRseqLanes && kWord8Trivial;
  static constexpr bool kUseRichLanes =
      ArchBackend::kHasRseqLanes && !kWord8Trivial;
  static constexpr bool kUseAnyRseqLanes = ArchBackend::kHasRseqLanes;
  static constexpr bool kUseRseqLanes = kUseAnyRseqLanes;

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

  explicit RseqLaneEngine(const QueueOpts& opts = QueueOpts{})
      : fallback_(opts) {
    const std::size_t cap = resolve_lane_cap(opts);
    core_.lane_cap = cap;
    if constexpr (kUseWordLanes) {
      core_.init(cap, kMultiConsumer);
    } else if constexpr (kUseRichLanes) {
      rich_.init(kMaxRseqPreferred * cap);
      core_.init_rich_turns(cap, kMultiConsumer, rich_.base_turn_ptr());
    }
  }

  ~RseqLaneEngine() {
    if constexpr (kUseWordLanes) {
      core_.destroy();
    } else if constexpr (kUseRichLanes) {
      if constexpr (!std::is_trivially_destructible_v<T>) {
        const std::uint32_t hw =
            core_.high_water_prod.load(std::memory_order_relaxed);
        for (std::uint32_t i = 0; i < hw; ++i) {
          const std::uint64_t h = core_.meta[i].head;
          const std::uint64_t t = core_.meta[i].tail;
          for (std::uint64_t p = h; p < t; ++p) {
            const std::size_t flat = rich_flat_index(i, p);
            if (*rich_.turn_ptr(flat) == (p * 2ULL) + 1ULL) {
              rich_.storage(flat).destroy();
            }
          }
        }
      }
      rich_.destroy();
      core_.destroy();
    }
  }

  RseqLaneEngine(const RseqLaneEngine&) = delete;
  RseqLaneEngine& operator=(const RseqLaneEngine&) = delete;
  RseqLaneEngine(RseqLaneEngine&&) = delete;
  RseqLaneEngine& operator=(RseqLaneEngine&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  THETA_FORCE_INLINE bool try_emplace(
      std::size_t* num_items,
      Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
    if constexpr (!kUseAnyRseqLanes) {
      if (num_items != nullptr) {
        const bool ok = fallback_.try_emplace(std::forward<Args>(args)...);
        *num_items = ok ? size() : capacity();
        return ok;
      }
      return fallback_.try_emplace(std::forward<Args>(args)...);
    } else if constexpr (kUseWordLanes) {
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
      std::is_nothrow_constructible_v<T, decltype(*first)>) {
    if constexpr (!kUseAnyRseqLanes) {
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
    if constexpr (!kUseAnyRseqLanes) {
      fallback_.emplace(std::forward<Args>(args)...);
    } else if constexpr (kUseWordLanes) {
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
    if constexpr (!kUseAnyRseqLanes) {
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
    if constexpr (!kUseAnyRseqLanes) {
      return fallback_.try_pop(out);
    } else if constexpr (kUseWordLanes) {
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
    if constexpr (!kUseAnyRseqLanes) {
      return fallback_.try_pop_bulk(out, max_count);
    } else {
      return drain(
          [&](T&& item) noexcept(std::is_nothrow_move_assignable_v<T>) {
            *out = std::move(item);
            ++out;
          },
          max_count);
    }
  }

  template <typename Func>
  std::size_t drain(Func&& fn, std::size_t max_count = SIZE_MAX) noexcept(
      std::is_nothrow_invocable_v<Func&, T&&>) {
    if constexpr (!kUseAnyRseqLanes) {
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
    if constexpr (!kUseAnyRseqLanes) {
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
    if constexpr (kUseRichLanes) {
      if (try_pop_rich_into(out)) [[likely]] {
        return;
      }
      out = pop_rich_blocking_slow();
    } else {
      out = pop();
    }
  }

  [[nodiscard]] std::size_t size() const noexcept {
    std::size_t total = fallback_.size();
    if constexpr (kUseAnyRseqLanes) {
      total += core_.approx_size();
    }
    return total;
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
    const RichSlotClaim claim = ArchBackend::try_reserve_rich_slot_rseq(core_);
    if (claim.lane >= 0) [[likely]] {
      const std::size_t flat =
          rich_flat_index(static_cast<std::uint32_t>(claim.lane), claim.ticket);
      rich_.storage(flat).construct(std::forward<Args>(args)...);
      __atomic_store_n(rich_.turn_ptr(flat), (claim.ticket * 2ULL) + 1ULL,
                       __ATOMIC_RELEASE);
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
    __atomic_store_n(rich_.turn_ptr(flat), (ticket + cap) * 2ULL,
                     __ATOMIC_RELEASE);
    prod_park_.notify_if_waiters();
    return out;
  }

  THETA_FORCE_INLINE void finish_rich_pop_into(
      std::uint32_t lane, std::uint64_t ticket,
      T& dst) noexcept(std::is_nothrow_move_assignable_v<T>) {
    const std::size_t cap = lane_cap_fast();
    const std::size_t flat = rich_flat_index(lane, ticket);
    rich_.storage(flat).move_into_and_destroy(dst);
    __atomic_store_n(rich_.turn_ptr(flat), (ticket + cap) * 2ULL,
                     __ATOMIC_RELEASE);
    prod_park_.notify_if_waiters();
  }

  THETA_FORCE_INLINE std::optional<T> try_pop_rich_opt() noexcept {
    if constexpr (!kMultiConsumer) {
      const std::uint32_t cur_idx = core_.sc_cursor;
      LaneMeta& m = core_.meta[cur_idx];
      const std::uint64_t h = m.head;
      if (core_.sc_quantum != 0U) [[likely]] {
        const std::size_t flat = rich_flat_index(cur_idx, h);
        if (__atomic_load_n(rich_.turn_ptr(flat), __ATOMIC_ACQUIRE) ==
            (h * 2ULL) + 1ULL) [[likely]] {
          --core_.sc_quantum;
          __atomic_store_n(&m.head, h + 1U, __ATOMIC_RELEASE);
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
      const RichSlotClaim claim =
          ArchBackend::try_claim_rich_pop_mc_home_rseq(core_);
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
      LaneMeta& m = core_.meta[cur_idx];
      const std::uint64_t h = m.head;
      if (core_.sc_quantum != 0U) [[likely]] {
        const std::size_t flat = rich_flat_index(cur_idx, h);
        if (__atomic_load_n(rich_.turn_ptr(flat), __ATOMIC_ACQUIRE) ==
            (h * 2ULL) + 1ULL) [[likely]] {
          --core_.sc_quantum;
          __atomic_store_n(&m.head, h + 1U, __ATOMIC_RELEASE);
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
      const RichSlotClaim claim =
          ArchBackend::try_claim_rich_pop_mc_home_rseq(core_);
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

  // Returns trivial `{ticket, lane}` in 2 GPRs (`0` Itanium ABI `sret` spill):
  //   `lane >= 0`: claimed `(lane, ticket)` with `m.head` advanced
  //   `lane == -1`: all active lanes empty (`overflow_ops == 0`)
  //   `lane == -2`: check `fallback_` (`overflow_ops != 0`)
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
    std::uint32_t idx =
        quantum_expired ? step_lane_index(core_.sc_cursor, hw)
                        : wrap_lane_index(core_.sc_cursor, hw);
    for (std::uint32_t step = 0U; step < hw;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head;
      const std::size_t flat = rich_flat_index(idx, h);
      if (__atomic_load_n(rich_.turn_ptr(flat), __ATOMIC_ACQUIRE) ==
          (h * 2ULL) + 1ULL) {
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kRseqScQuantum - 1U;
        __atomic_store_n(&m.head, h + 1U, __ATOMIC_RELEASE);
        return {h, static_cast<std::int32_t>(idx)};
      }
    }
    return {0U, has_overflow ? -2 : -1};
  }

  THETA_ALIGNED_NOINLINE std::optional<T>
  try_pop_rich_fallback_opt_slow() noexcept {
    if (auto fb = fallback_.try_pop(); fb.has_value()) {
      core_.sc_quantum = kRseqScQuantum - 1U;
      prod_park_.notify_if_waiters();
      return fb;
    }
    const RichSlotClaim claim = try_claim_rich_sc_After_fallback_miss();
    if (claim.lane >= 0) {
      return std::optional<T>{finish_rich_pop(
          static_cast<std::uint32_t>(claim.lane), claim.ticket)};
    }
    return std::nullopt;
  }

  THETA_ALIGNED_NOINLINE bool try_pop_rich_fallback_into_slow(T& dst) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    if (fallback_.try_pop(dst)) {
      core_.sc_quantum = kRseqScQuantum - 1U;
      prod_park_.notify_if_waiters();
      return true;
    }
    const RichSlotClaim claim = try_claim_rich_sc_After_fallback_miss();
    if (claim.lane >= 0) {
      finish_rich_pop_into(static_cast<std::uint32_t>(claim.lane), claim.ticket,
                           dst);
      return true;
    }
    return false;
  }

  THETA_FORCE_INLINE RichSlotClaim
  try_claim_rich_sc_After_fallback_miss() noexcept {
    const std::uint32_t hw =
        core_.high_water_prod.load(std::memory_order_acquire);
    std::uint32_t idx = step_lane_index(core_.sc_cursor, hw);
    for (std::uint32_t step = 0U; step < hw;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head;
      const std::size_t flat = rich_flat_index(idx, h);
      if (__atomic_load_n(rich_.turn_ptr(flat), __ATOMIC_ACQUIRE) ==
          (h * 2ULL) + 1ULL) {
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kRseqScQuantum - 1U;
        __atomic_store_n(&m.head, h + 1U, __ATOMIC_RELEASE);
        return {h, static_cast<std::int32_t>(idx)};
      }
    }
    return {0U, -1};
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
      if (core_.overflow_ops.load(std::memory_order_relaxed) != 0U)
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
      const RichSlotClaim own =
          ArchBackend::try_claim_rich_pop_mc_home_rseq(core_);
      if (own.lane >= 0) {
        return std::optional<T>{
            finish_rich_pop(static_cast<std::uint32_t>(own.lane), own.ticket)};
      }
    }
  }

  THETA_ALIGNED_NOINLINE bool try_pop_rich_mc_steal_into_slow(T& dst) noexcept(
      std::is_nothrow_move_assignable_v<T>) {
    for (;;) {
      if (core_.overflow_ops.load(std::memory_order_relaxed) != 0U)
          [[unlikely]] {
        if (fallback_.try_pop(dst)) {
          prod_park_.notify_if_waiters();
          return true;
        }
      }
      std::uint32_t lane = 0;
      std::uint64_t ticket = 0;
      const int st = core_.try_steal_rich_slot_slow(lane, ticket);
      if (st > 0) {
        finish_rich_pop_into(lane, ticket, dst);
        return true;
      }
      if (st == 0) {
        return false;
      }
      const RichSlotClaim own =
          ArchBackend::try_claim_rich_pop_mc_home_rseq(core_);
      if (own.lane >= 0) {
        finish_rich_pop_into(static_cast<std::uint32_t>(own.lane), own.ticket,
                             dst);
        return true;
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
    return std::move(*out);
  }

  THETA_FORCE_INLINE bool try_push_word_fast(std::uint64_t val) noexcept {
    const RseqPushResult res =
        ArchBackend::try_push_word_rseq(core_, cons_park_, val);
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
          ArchBackend::try_pop_word_mc_home_rseq(core_, prod_park_);
      if (fast.status > 0) [[likely]] {
        return {fast.val, true};
      }
      if (fast.status == 0) {
        return {0U, false};
      }
      return try_pop_word_mc_steal_slow();
    }
  }

  // Single-consumer MPSC fast path: Deficit Round-Robin (`kRseqScQuantum = 64`)
  // across active lanes — amortizes local `tail_cache` buffering by 64x while
  // guaranteeing strict O(15 * 64) starvation freedom under infinite flood,
  // returning `WordPopResult` in 2 GPRs (`0` address-taken stack spills).
  [[nodiscard]] THETA_FORCE_INLINE WordPopResult try_pop_word_sc() noexcept {
    const std::uint32_t cur_idx = core_.sc_cursor;
    LaneMeta& m = core_.meta[cur_idx];
    const std::uint64_t h = m.head;
    if (core_.sc_quantum != 0U) [[likely]] {
      if (h == m.tail_cache) {
        const std::uint64_t tc = __atomic_load_n(&m.tail, __ATOMIC_ACQUIRE);
        if (h == tc) {
          if (cur_idx == 0U &&
              core_.high_water_prod.load(std::memory_order_acquire) <= 1U &&
              core_.overflow_ops.load(std::memory_order_acquire) == 0U)
              [[likely]] {
            return {0U, false};
          }
          return try_pop_word_sc_slow();
        }
        m.tail_cache = tc;
      }
      --core_.sc_quantum;
      const std::uint64_t val = m.data_cons[h & m.mask_cons];
      __atomic_store_n(&m.head, h + 1U, __ATOMIC_RELEASE);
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
        core_.sc_quantum = kRseqScQuantum - 1U;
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
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head;
      const std::uint64_t t = __atomic_load_n(&m.tail, __ATOMIC_ACQUIRE);
      if (h != t) {
        m.tail_cache = t;
        core_.sc_cursor = static_cast<std::uint8_t>(idx);
        core_.sc_quantum = kRseqScQuantum - 1U;
        const std::uint64_t val = m.data_cons[h & m.mask_cons];
        __atomic_store_n(&m.head, h + 1U, __ATOMIC_RELEASE);
        prod_park_.notify_if_waiters();
        return {val, true};
      }
    }
    if (has_overflow) {
      T fb_item;
      if (fallback_.try_pop(fb_item)) {
        core_.sc_quantum = kRseqScQuantum - 1U;
        prod_park_.notify_if_waiters();
        return {pack_word(fb_item), true};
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
    for (std::uint32_t step = 0U;
         step < hw && keep_going && total < max_count;
         ++step, idx = step_lane_index(idx, hw)) {
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head;
      std::uint64_t t = m.tail_cache;
      if (h == t) {
        t = __atomic_load_n(&m.tail, __ATOMIC_ACQUIRE);
        m.tail_cache = t;
        if (h == t) {
          continue;
        }
      }
      core_.sc_cursor = static_cast<std::uint8_t>(idx);
      const auto avail = static_cast<std::size_t>(t - h);
      const std::size_t limit = std::min(max_count - total, avail);
      std::size_t consumed = 0U;
      for (; consumed < limit; ++consumed) {
        const std::uint64_t w = m.data_cons[(h + consumed) & m.mask_cons];
        if (!invoke_drain_visitor(fn, unpack_word(w))) {
          ++consumed;
          keep_going = false;
          break;
        }
      }
      __atomic_store_n(&m.head, h + consumed, __ATOMIC_RELEASE);
      prod_park_.notify_if_waiters();
      total += consumed;
    }
    if (keep_going && total < max_count &&
        core_.overflow_ops.load(std::memory_order_relaxed) != 0U) {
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
      LaneMeta& m = core_.meta[idx];
      const std::uint64_t h = m.head;
      const std::size_t max_lane = max_count - total;
      std::size_t consumed = 0U;
      const struct LaneCommitGuard {
        RseqLaneEngine* self;
        LaneMeta* meta;
        std::uint64_t start_h;
        std::size_t* count;
        ~LaneCommitGuard() noexcept {
          if (*count > 0U) {
            __atomic_store_n(&meta->head, start_h + *count, __ATOMIC_RELEASE);
            self->prod_park_.notify_if_waiters();
          }
        }
      } lane_guard{this, &m, h, &consumed};

      while (consumed < max_lane) {
        const std::uint64_t p_idx = h + consumed;
        const std::size_t flat = rich_flat_index(idx, p_idx);
        if (__atomic_load_n(rich_.turn_ptr(flat), __ATOMIC_ACQUIRE) !=
            (p_idx * 2ULL) + 1ULL) {
          break;
        }
        ++consumed;
        const struct RichSlotCleanup {
          T* ptr;
          std::uint64_t* turn_p;
          std::uint64_t next_turn;
          ~RichSlotCleanup() noexcept {
            std::destroy_at(ptr);
            __atomic_store_n(turn_p, next_turn, __ATOMIC_RELEASE);
          }
        } slot_cleanup{rich_.storage(flat).ptr(), rich_.turn_ptr(flat),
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
        core_.overflow_ops.load(std::memory_order_relaxed) != 0U) {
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
      RichSlotClaim claim = ArchBackend::try_claim_rich_pop_mc_home_rseq(core_);
      if (claim.lane < 0) {
        if (claim.lane == -1) {
          break;
        }
        if (core_.overflow_ops.load(std::memory_order_relaxed) != 0U)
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
      const std::size_t flat =
          rich_flat_index(static_cast<std::uint32_t>(claim.lane), claim.ticket);
      const struct RichSlotCleanup {
        RseqLaneEngine* self;
        T* ptr;
        std::uint64_t* turn_p;
        std::uint64_t next_turn;
        ~RichSlotCleanup() noexcept {
          std::destroy_at(ptr);
          __atomic_store_n(turn_p, next_turn, __ATOMIC_RELEASE);
          self->prod_park_.notify_if_waiters();
        }
      } slot_cleanup{this, rich_.storage(flat).ptr(), rich_.turn_ptr(flat),
                     (claim.ticket + cap) * 2ULL};
      if (!invoke_drain_visitor(fn, std::move(*slot_cleanup.ptr))) {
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
      if (core_.overflow_ops.load(std::memory_order_relaxed) != 0U)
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
      const WordHomePopResult own =
          ArchBackend::try_pop_word_mc_home_rseq(core_, prod_park_);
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

  RseqLaneCore core_{};
  [[no_unique_address]]
  std::conditional_t<kUseRichLanes, RichLanePool<T>, EmptyRichLanePool> rich_{};
  FallbackQueue fallback_;
  alignas(kHardwareDestructiveInterferenceSize) AsymmetricParkLot prod_park_;
  AsymmetricParkLot cons_park_;
};

}  // namespace theta::queue::detail
