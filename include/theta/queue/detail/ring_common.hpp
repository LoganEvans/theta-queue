// FILENAME: include/theta/queue/detail/ring_common.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <theta/arch.hpp>
#include <theta/queue/detail/common.hpp>
#include <theta/queue/queue_opts.hpp>
#include <type_traits>
#include <utility>

#if THETA_ARCH_X86_64
#include <theta/queue/detail/backend_x86_64.hpp>
#elif THETA_ARCH_AARCH64
#include <theta/queue/detail/backend_aarch64.hpp>
#else
#include <theta/queue/detail/backend_fallback.hpp>
#endif

namespace theta::queue::detail {

// Shared inline `rseq` dispatchers built once atop `ArchAsmBackend`'s 4 inline
// `asm` `try_*_once` blocks; all non-template slow paths live in
// `src/queue.cpp`.
struct ArchBackend : ArchAsmBackend {
  static constexpr bool kHasLanes = ArchAsmBackend::kHasRseqLanes;

  [[nodiscard]] static THETA_FORCE_INLINE std::int32_t
  current_worker_id() noexcept {
    return ArchAsmBackend::current_cpu();
  }

#if THETA_HAS_LINUX_RSEQ && (THETA_ARCH_X86_64 || THETA_ARCH_AARCH64) && \
    !THETA_QUEUE_SANITIZED
  static THETA_FORCE_INLINE RseqPushResult
  try_push_word_rseq(RseqLaneCore& core, AsymmetricParkLot& cons_park,
                     std::uint64_t val) noexcept {
    const int rc =
        try_push_word_once(core, get_rseq_prod_slot_m1(core.tls_slot), val);
    if (rc > 0) [[likely]] {
      cons_park.notify_if_waiters();
      return RseqPushResult::Pushed;
    }
    return try_push_word_rseq_slow(core, cons_park, val, rc);
  }

  static THETA_FORCE_INLINE WordHomePopResult try_pop_word_mc_home_rseq(
      RseqLaneCore& core, AsymmetricParkLot& prod_park) noexcept {
    const std::uint32_t sm1 = get_rseq_cons_slot_m1(core.tls_slot);
    std::uint64_t val = 0;
    const int rc = try_pop_word_mc_once(core, sm1, val);
    if (rc > 0) [[likely]] {
      prod_park.notify_if_waiters();
      return {val, 1};
    }
    if (rc == 0) {
      if (sm1 == 0U &&
          core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
          core.overflow_ops.load(std::memory_order_acquire) == 0U) [[likely]] {
        return {0U, 0};
      }
      return {0U, -1};
    }
    if (rc == -2) {
      return try_pop_word_mc_shared_lane(core, sm1, prod_park);
    }
    return try_pop_word_mc_miss_slow(core, prod_park);
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_reserve_rich_slot_rseq(RseqLaneCore& core) noexcept {
    const RichSlotClaim claim =
        try_reserve_rich_once(core, get_rseq_prod_slot_m1(core.tls_slot));
    if (claim.lane >= 0) [[likely]] {
      return claim;
    }
    if (claim.lane == -1) {
      return claim;
    }
    return try_reserve_rich_slot_rseq_slow(core);
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_claim_rich_pop_mc_home_rseq(RseqLaneCore& core) noexcept {
    const std::uint32_t sm1 = get_rseq_cons_slot_m1(core.tls_slot);
    const RichSlotClaim claim = try_claim_rich_pop_mc_once(core, sm1);
    if (claim.lane >= 0) [[likely]] {
      return claim;
    }
    if (claim.lane == -1) {
      if (sm1 == 0U &&
          core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
          core.overflow_ops.load(std::memory_order_acquire) == 0U) [[likely]] {
        return {0U, -1};
      }
      return {0U, -3};
    }
    if (claim.lane == -3) {
      return try_claim_rich_mc_shared_lane(core, sm1);
    }
    return try_claim_rich_pop_mc_miss_slow(core);
  }
#else
  static RseqPushResult try_push_word_rseq(RseqLaneCore& /*core*/,
                                           AsymmetricParkLot& /*cons_park*/,
                                           std::uint64_t /*val*/) noexcept {
    return RseqPushResult::Overflow;
  }

  static WordHomePopResult try_pop_word_mc_home_rseq(
      RseqLaneCore& /*core*/, AsymmetricParkLot& /*prod_park*/) noexcept {
    return {0U, -1};
  }

  static RichSlotClaim try_reserve_rich_slot_rseq(
      RseqLaneCore& /*core*/) noexcept {
    return {0U, -2};
  }

  static RichSlotClaim try_claim_rich_pop_mc_home_rseq(
      RseqLaneCore& /*core*/) noexcept {
    return {0U, -3};
  }
#endif
};

// Suppresses `PREFETCHW` on single-worker `1T` L1-hot workloads (saving 2 AGU
// ops) and latches `multi_worker_ = 1` once a second worker touches the queue.
template <typename Backend>
class alignas(kHardwareDestructiveInterferenceSize) ContentionPrefetchGate {
 public:
  [[nodiscard]] THETA_FORCE_INLINE bool should_prefetch() noexcept {
    if (multi_worker_.load(std::memory_order_relaxed) != 0U) [[likely]] {
      return true;
    }
    const std::int32_t id = Backend::current_worker_id();
    const std::int32_t prev = first_worker_.load(std::memory_order_relaxed);
    if (prev == -2) [[unlikely]] {
      first_worker_.store(id, std::memory_order_relaxed);
      return false;
    }
    if (prev != id) [[unlikely]] {
      multi_worker_.store(1U, std::memory_order_relaxed);
      return true;
    }
    return false;
  }

 private:
  std::atomic<std::int32_t> first_worker_{-2};
  std::atomic<std::uint8_t> multi_worker_{0};
};

template <bool kLinuxFutex>
template <typename StopPred>
THETA_ALIGNED_NOINLINE void
BasicAsymmetricParkLot<kLinuxFutex>::wait_slot_until_val(
    std::atomic<AsymmetricParkState*>& slot, StopPred pred) noexcept {
  wait_slot_until_ref(slot, pred);
}

template <bool kLinuxFutex>
template <typename StopPred>
THETA_ALIGNED_NOINLINE void
BasicAsymmetricParkLot<kLinuxFutex>::wait_slot_until_ref(
    std::atomic<AsymmetricParkState*>& slot, StopPred& pred) noexcept {
  using SpinBackend =
      std::conditional_t<kLinuxFutex, ArchBackend, PortableBackend>;
  AsymmetricParkState* s = slot.load(std::memory_order_acquire);
  if (s == nullptr) {
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kFastSpinIters; ++spin) {
      if (pred()) {
        return;
      }
      SpinBackend::stlf_micro_pause();
    }
    constexpr int kInitRelax = park_relax_budget(kMaxParkSpinShift);
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kInitRelax; ++spin) {
      if (pred()) {
        return;
      }
      SpinBackend::polite_relax();
    }
  } else if (s->sleep_state.load(std::memory_order_relaxed) < kParkOneSleeper) {
    THETA_DISABLE_UNROLL
    for (int spin = 0; spin < kFastSpinIters; ++spin) {
      if (pred()) {
        if (s->spin_shift.load(std::memory_order_relaxed) != kMaxParkSpinShift)
            [[unlikely]] {
          s->spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
        }
        AsymmetricParkLotBase::on_spin_catch(s);
        return;
      }
      SpinBackend::stlf_micro_pause();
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
        AsymmetricParkLotBase::on_spin_catch(s);
        return;
      }
      SpinBackend::polite_relax();
    }
  }
  if (pred()) {
    if (s != nullptr) [[unlikely]] {
      AsymmetricParkLotBase::on_spin_catch(s);
    }
    return;
  }
  std::uint8_t mode = 0U;
  if (s == nullptr) [[unlikely]] {
    s = AsymmetricParkLotBase::get_or_activate_state_slow(slot, kLinuxFutex);
    if (s == nullptr) [[unlikely]] {
      while (!pred()) {
        SpinBackend::polite_relax();
      }
      return;
    }
    mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
  } else {
    mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
    if (mode < 2U) [[unlikely]] {
      s = AsymmetricParkLotBase::get_or_activate_state_slow(slot, kLinuxFutex);
      mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
    }
  }
  if (s->spin_catches.load(std::memory_order_relaxed) != 0U) [[unlikely]] {
    s->spin_catches.store(0U, std::memory_order_relaxed);
  }
  const std::uint32_t prev_ss =
      s->sleep_state.fetch_add(kParkOneSleeper, std::memory_order_acq_rel);
  if ((prev_ss & kParkFenceReadyBit) == 0U) [[unlikely]] {
    mode = AsymmetricParkLotBase::arm_fence_slow(s, kLinuxFutex);
  }
  do {
    const std::uint32_t ep = s->epoch.load(std::memory_order_acquire);
    (void)s->needs_wake.exchange(1U, std::memory_order_seq_cst);
    park_store_load_fence<kLinuxFutex>();
    if (pred()) {
      break;
    }
    AsymmetricParkLotBase::park_epoch(s, ep, mode);
  } while (!pred());
  s->sleep_state.fetch_sub(kParkOneSleeper, std::memory_order_release);
}

// Returns `true` if `try_claim()` claimed an item, or `false` if flood
// promotion cleared `work_conserving` to `0` so the caller can fall through to
// fair ticket-based `head_.fetch_add(1U)` without starving in `wait_unclaimed`.
template <bool kLinuxFutex>
template <typename TryClaimFn, typename HasReadyFn>
THETA_ALIGNED_NOINLINE bool BasicStripedParkLot<kLinuxFutex>::wait_unclaimed(
    TryClaimFn&& try_claim, HasReadyFn&& has_ready) noexcept {
  using SpinBackend =
      std::conditional_t<kLinuxFutex, ArchBackend, PortableBackend>;
  std::uint8_t mode = 0U;
  StripedParkState* s = state_.load(std::memory_order_acquire);
  if (s == nullptr) [[unlikely]] {
    return false;
  }
  mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
  if (mode < 2U) [[unlikely]] {
    s = StripedParkLotBase::get_or_activate_state_slow(state_, kLinuxFutex);
    mode = static_cast<std::uint8_t>(s->mode.load(std::memory_order_acquire));
  }

  for (;;) {
    if (try_claim()) {
      return true;
    }
    if (s->work_conserving.load(std::memory_order_acquire) == 0U) {
      return false;
    }

    // 1. Single Designated Lead Spinner: spins read-only on `has_ready()` and
    //    clears `unclaimed_spinner` (`seq_cst`) BEFORE advancing `head_` in
    //    `try_claim()`, closing any gap between `unclaimed_spinner == 1` and
    //    `pos != head_` on concurrent producer pushes.
    if (s->unclaimed_spinner.load(std::memory_order_relaxed) == 0U &&
        s->unclaimed_spinner.exchange(1U, std::memory_order_acquire) == 0U) {
      bool ready = false;
      THETA_DISABLE_UNROLL
      for (int spin = 0; spin < kFastSpinIters; ++spin) {
        if (has_ready()) {
          ready = true;
          break;
        }
        SpinBackend::stlf_micro_pause();
      }
      if (!ready) {
        const int relax_budget = park_relax_budget(static_cast<std::uint8_t>(
            s->spin_shift.load(std::memory_order_relaxed)));
        THETA_DISABLE_UNROLL
        for (int spin = 0; spin < relax_budget; ++spin) {
          if (has_ready() ||
              s->work_conserving.load(std::memory_order_relaxed) == 0U) {
            ready = has_ready();
            break;
          }
          SpinBackend::polite_relax();
        }
      }
      (void)s->unclaimed_spinner.exchange(0U, std::memory_order_seq_cst);
      park_store_load_fence<kLinuxFutex>();
      if (ready) {
        if (s->spin_shift.load(std::memory_order_relaxed) != kMaxParkSpinShift)
            [[unlikely]] {
          s->spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
        }
        StripedParkLotBase::on_spin_catch(s);
      }
      if (try_claim()) {
        if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U &&
            has_ready()) [[unlikely]] {
          StripedParkLotBase::wake_unclaimed_one_slow(s);
        }
        return true;
      }
      if (s->work_conserving.load(std::memory_order_acquire) == 0U) {
        return false;
      }
      if (ready) {
        continue;
      }
    }

    // 2. Unclaimed Sleeper: checks `work_conserving` after `seq_cst` StoreLoad
    //    registration so `promote_to_flood_mode()` can never miss or strand a
    //    sleeper in `unclaimed_waiters`.
    if (s->spin_catches.load(std::memory_order_relaxed) != 0U) [[unlikely]] {
      s->spin_catches.store(0U, std::memory_order_relaxed);
    }
    s->unclaimed_waiters.fetch_add(1U, std::memory_order_seq_cst);
    park_store_load_fence<kLinuxFutex>();
    if (s->fence_state.load(std::memory_order_acquire) != kParkFenceBothBits)
        [[unlikely]] {
      mode = StripedParkLotBase::arm_fence_slow(s, kLinuxFutex);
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
      if (s->work_conserving.load(std::memory_order_acquire) == 0U) {
        break;
      }
      StripedParkLotBase::park_unclaimed_epoch(s, ep, mode);
      if (try_claim()) {
        claimed = true;
        break;
      }
    } while (s->unclaimed_spinner.load(std::memory_order_acquire) != 0U &&
             s->work_conserving.load(std::memory_order_acquire) != 0U);

    const std::uint32_t rem =
        s->unclaimed_waiters.fetch_sub(1U, std::memory_order_acq_rel) - 1U;
    if (claimed) {
      if (rem != 0U && has_ready()) [[unlikely]] {
        StripedParkLotBase::wake_unclaimed_one_slow(s);
      }
      return true;
    }
    if (s->work_conserving.load(std::memory_order_acquire) == 0U) {
      return false;
    }
  }
}

// Hybrid turn-sequenced slot storage:
// - Fuses `{atomic<uint64_t> turn, T}` into a single cache-local struct when
//   `sizeof(T) <= 56 && alignof(T) <= 32`.
// - Separates `turns[]` and `vals[]` when `T` is larger or >= 64B-aligned.
template <typename T, typename Backend,
          bool kUseFused = (sizeof(T) <= 56 && alignof(T) <= 32)>
class TurnSlotArray;

template <typename T, typename Backend>
class TurnSlotArray<T, Backend, true> {
  static constexpr std::size_t kSlotAlign =
      (sizeof(T) <= 8 && alignof(T) <= 8) ? 16U : 64U;

  struct alignas(kSlotAlign) FusedSlot {
    std::atomic<std::uint64_t> turn{0};
    RawSlotStorage<T> val;
  };

 public:
  static constexpr std::size_t kAllocElemBytes = sizeof(FusedSlot);

  explicit TurnSlotArray(std::size_t cap) : slots_(cap) {
    for (std::size_t i = 0; i < cap; ++i) {
      std::construct_at(&slots_[i].turn, std::uint64_t{0});
    }
  }

  ~TurnSlotArray() = default;

  TurnSlotArray(const TurnSlotArray&) = delete;
  TurnSlotArray& operator=(const TurnSlotArray&) = delete;

  THETA_FORCE_INLINE void prefetch_write(std::size_t phys) noexcept {
    Backend::prefetch_for_write(&slots_[phys]);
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
  AlignedArrayPtr<FusedSlot> slots_;
};

template <typename T, typename Backend>
class TurnSlotArray<T, Backend, false> {
 public:
  static constexpr std::size_t kAllocElemBytes =
      std::max(sizeof(std::atomic<std::uint64_t>), sizeof(RawSlotStorage<T>));

  explicit TurnSlotArray(std::size_t cap) : turns_(cap), vals_(cap) {
    for (std::size_t i = 0; i < cap; ++i) {
      std::construct_at(&turns_[i], std::uint64_t{0});
    }
  }

  ~TurnSlotArray() = default;

  TurnSlotArray(const TurnSlotArray&) = delete;
  TurnSlotArray& operator=(const TurnSlotArray&) = delete;

  THETA_FORCE_INLINE void prefetch_write(std::size_t phys) noexcept {
    Backend::prefetch_for_write(&turns_[phys]);
    Backend::prefetch_for_write(&vals_[phys]);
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
  AlignedArrayPtr<std::atomic<std::uint64_t>> turns_;
  AlignedArrayPtr<RawSlotStorage<T>> vals_;
};

// ============================================================================
// Backend Policy Definitions (`LinuxRseqPolicy` & `PortablePolicy`)
// ============================================================================
#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
struct LinuxRseqPolicy {
  static constexpr bool kLinuxFutex = true;
  using Backend = ArchBackend;
  using AsymmetricPark = AsymmetricParkLot;
  using StripedPark = StripedParkLot;
  using LaneCore = RseqLaneCore;

  static THETA_FORCE_INLINE RseqPushResult
  try_push_lane_word(RseqLaneCore& core, AsymmetricParkLot& cons_park,
                     std::uint64_t val) noexcept {
    return ArchBackend::try_push_word_rseq(core, cons_park, val);
  }

  static THETA_FORCE_INLINE WordHomePopResult try_pop_lane_word_mc(
      RseqLaneCore& core, AsymmetricParkLot& prod_park) noexcept {
    return ArchBackend::try_pop_word_mc_home_rseq(core, prod_park);
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_reserve_lane_rich(RseqLaneCore& core) noexcept {
    return ArchBackend::try_reserve_rich_slot_rseq(core);
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_claim_lane_rich_mc(RseqLaneCore& core) noexcept {
    return ArchBackend::try_claim_rich_pop_mc_home_rseq(core);
  }
};
#endif

struct PortablePolicy {
  static constexpr bool kLinuxFutex = false;
  using Backend = PortableBackend;
  using AsymmetricPark = PortableAsymmetricParkLot;
  using StripedPark = PortableStripedParkLot;
  using LaneCore = PortableLaneCore;

  static THETA_FORCE_INLINE RseqPushResult try_push_lane_word(
      PortableLaneCore& core, PortableAsymmetricParkLot& cons_park,
      std::uint64_t val) noexcept {
    const std::uint64_t tok = g_portable_queue_tls.token;
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 =
          g_portable_queue_tls.prod_sm1[core.tls_slot & kQueueTlsHintMask];
      if (core.prod_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        LaneMeta& m = core.meta[sm1];
        const std::uint64_t cur_t = std::atomic_ref<std::uint64_t>(m.tail).load(
            std::memory_order_relaxed);
        std::uint64_t hc = std::atomic_ref<std::uint64_t>(m.head_cache)
                               .load(std::memory_order_relaxed);
        if (cur_t - hc >= m.cap_prod) [[unlikely]] {
          hc = std::atomic_ref<std::uint64_t>(m.head).load(
              std::memory_order_acquire);
          std::atomic_ref<std::uint64_t>(m.head_cache)
              .store(hc, std::memory_order_relaxed);
          if (cur_t - hc >= m.cap_prod) {
            return RseqPushResult::Full;
          }
        }
        std::atomic_ref<std::uint64_t>(m.data_prod[cur_t & m.mask_prod])
            .store(val, std::memory_order_relaxed);
        std::atomic_ref<std::uint64_t>(m.tail).store(cur_t + 1U,
                                                     std::memory_order_release);
        cons_park.notify_if_waiters();
        return RseqPushResult::Pushed;
      }
    }
    return try_push_word_portable_slow(core, cons_park, val);
  }

  static THETA_FORCE_INLINE WordHomePopResult try_pop_lane_word_mc(
      PortableLaneCore& core, PortableAsymmetricParkLot& prod_park) noexcept {
    const std::uint64_t tok = g_portable_queue_tls.token;
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 =
          g_portable_queue_tls.cons_sm1[core.tls_slot & kQueueTlsHintMask];
      if (core.cons_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        LaneMeta& m = core.meta[sm1];
        std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
            std::memory_order_acquire);
        std::uint64_t tc = std::atomic_ref<std::uint64_t>(m.tail_cache)
                               .load(std::memory_order_acquire);
        if (h >= tc) {
          tc = std::atomic_ref<std::uint64_t>(m.tail).load(
              std::memory_order_acquire);
          if (h >= tc) {
            if (sm1 == 0U &&
                core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
                core.overflow_ops.load(std::memory_order_acquire) == 0U)
                [[likely]] {
              return {0U, 0};
            }
            return {0U, -1};
          }
          std::atomic_ref<std::uint64_t>(m.tail_cache)
              .store(tc, std::memory_order_release);
        }
        const std::uint64_t val =
            std::atomic_ref<std::uint64_t>(m.data_cons[h & m.mask_cons])
                .load(std::memory_order_relaxed);
        if (std::atomic_ref<std::uint64_t>(m.head).compare_exchange_weak(
                h, h + 1U, std::memory_order_acq_rel,
                std::memory_order_acquire)) [[likely]] {
          prod_park.notify_if_waiters();
          return {val, 1};
        }
      }
    }
    return try_pop_word_mc_portable_miss_slow(core, prod_park);
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_reserve_lane_rich(PortableLaneCore& core) noexcept {
    const std::uint64_t tok = g_portable_queue_tls.token;
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 =
          g_portable_queue_tls.prod_sm1[core.tls_slot & kQueueTlsHintMask];
      if (core.prod_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
        LaneMeta& m = core.meta[sm1];
        const std::uint64_t cur_t = std::atomic_ref<std::uint64_t>(m.tail).load(
            std::memory_order_relaxed);
        const std::size_t off =
            static_cast<std::size_t>(cur_t & m.mask_prod) * kU64PerTurnLine;
        if (std::atomic_ref<std::uint64_t>(m.data_prod[off])
                .load(std::memory_order_acquire) != (cur_t * 2ULL))
            [[unlikely]] {
          return {0U, -1};
        }
        std::atomic_ref<std::uint64_t>(m.tail).store(cur_t + 1U,
                                                     std::memory_order_release);
        return {cur_t, static_cast<std::int32_t>(sm1)};
      }
    }
    return try_reserve_rich_slot_portable_slow(core);
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_claim_lane_rich_mc(PortableLaneCore& core) noexcept {
    const std::uint64_t tok = g_portable_queue_tls.token;
    if (tok != 0U) [[likely]] {
      const std::uint32_t sm1 =
          g_portable_queue_tls.cons_sm1[core.tls_slot & kQueueTlsHintMask];
      if (core.cons_cam[sm1 + 1U].load(std::memory_order_relaxed) == tok)
          [[likely]] {
        constexpr std::size_t kU64PerTurnLine = 64U / sizeof(std::uint64_t);
        LaneMeta& m = core.meta[sm1];
        std::uint64_t h = std::atomic_ref<std::uint64_t>(m.head).load(
            std::memory_order_acquire);
        const std::size_t off =
            static_cast<std::size_t>(h & m.mask_cons) * kU64PerTurnLine;
        if (std::atomic_ref<std::uint64_t>(m.data_cons[off])
                .load(std::memory_order_acquire) != (h * 2ULL) + 1ULL) {
          if (sm1 == 0U &&
              core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
              core.overflow_ops.load(std::memory_order_acquire) == 0U)
              [[likely]] {
            return {0U, -1};
          }
          return {0U, -3};
        }
        if (std::atomic_ref<std::uint64_t>(m.head).compare_exchange_weak(
                h, h + 1U, std::memory_order_acq_rel,
                std::memory_order_acquire)) [[likely]] {
          return {h, static_cast<std::int32_t>(sm1)};
        }
      }
    }
    return try_claim_rich_pop_mc_portable_miss_slow(core);
  }
};

#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
using DefaultQueuePolicy = LinuxRseqPolicy;
#else
using DefaultQueuePolicy = PortablePolicy;
#endif

// ============================================================================
// Shared Producer Ticket Ring Base for `StrictFIFO` `MPSCQueue` & `MPMCQueue`
// - Stages throwing constructors *before* ticket reservation (`tail_` never
//   advances prior to a throwing copy/constructor or iterator dereference).
// - Preserves zero-overhead direct in-place construction for `nothrow` types
//   and leaves rvalue arguments unconsumed when `try_push(T&&)` fails on full.
// ============================================================================
template <typename Policy, QueueElement T, std::size_t kStaticBufferSize,
          bool kConsumerStriped>
class StrictFifoRingBase {
  static_assert(
      kStaticBufferSize == 0 ||
          (std::has_single_bit(kStaticBufferSize) &&
           is_valid_pow2_cap(
               kStaticBufferSize, 1U,
               TurnSlotArray<T, typename Policy::Backend>::kAllocElemBytes)),
      "kStaticBufferSize must be 0 (dynamic) or a representable power of 2");

 protected:
  using Backend = typename Policy::Backend;
  using Slots = TurnSlotArray<T, Backend>;
  using ProdPark = typename Policy::StripedPark;
  using ConsPark =
      std::conditional_t<kConsumerStriped, typename Policy::StripedPark,
                         typename Policy::AsymmetricPark>;

  static std::size_t resolve_cap(const QueueOpts& opts) {
    if constexpr (kStaticBufferSize != 0) {
      return checked_pow2_cap(kStaticBufferSize, 1U, Slots::kAllocElemBytes);
    } else {
      return checked_pow2_cap(opts.max_size(), 1U, Slots::kAllocElemBytes);
    }
  }

  StrictFifoRingBase()
      : cap_(kStaticBufferSize != 0
                 ? checked_pow2_cap(kStaticBufferSize, 1U,
                                    Slots::kAllocElemBytes)
                 : checked_pow2_cap(QueueOpts{}.max_size(), 1U,
                                    Slots::kAllocElemBytes)),
        mask_(cap_ - 1U),
        shift_(static_cast<std::size_t>(std::countr_zero(cap_))),
        slots_(cap_) {}

  explicit StrictFifoRingBase(const QueueOpts& opts)
    requires(kStaticBufferSize == 0)
      : cap_(resolve_cap(opts)),
        mask_(cap_ - 1U),
        shift_(static_cast<std::size_t>(std::countr_zero(cap_))),
        slots_(cap_) {}

 public:
  using value_type = T;

  StrictFifoRingBase(const StrictFifoRingBase&) = delete;
  StrictFifoRingBase& operator=(const StrictFifoRingBase&) = delete;
  StrictFifoRingBase(StrictFifoRingBase&&) = delete;
  StrictFifoRingBase& operator=(StrictFifoRingBase&&) = delete;

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  void emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    if constexpr (!std::is_nothrow_constructible_v<T, Args...>) {
      T staged(std::forward<Args>(args)...);
      emplace_nothrow(std::move(staged));
    } else {
      emplace_nothrow(std::forward<Args>(args)...);
    }
  }

  void push(const T& val) noexcept(std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    emplace(val);
  }

  void push(T&& val) noexcept { emplace(std::move(val)); }

  template <typename... Args>
    requires std::constructible_from<T, Args...>
  bool try_emplace(Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    return try_emplace_impl(nullptr, std::forward<Args>(args)...);
  }

  bool try_push(const T& val) noexcept(std::is_nothrow_copy_constructible_v<T>)
    requires std::copy_constructible<T>
  {
    return try_emplace_impl(nullptr, val);
  }

  bool try_push(T&& val) noexcept {
    return try_emplace_impl(nullptr, std::move(val));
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
    if (count == 0U) {
      return 0U;
    }
    if constexpr (!std::is_nothrow_constructible_v<T, decltype(*first)> ||
                  !noexcept(*first) || !noexcept(++first)) {
      std::size_t pushed = 0U;
      for (; pushed < count; ++pushed, ++first) {
        if (!try_emplace_impl(nullptr, *first)) {
          break;
        }
      }
      return pushed;
    } else {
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
          const std::size_t phys = remap_slot_index(ring_slot, sh);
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
          if (tail_.compare_exchange_weak(
                  pos, pos + ready, std::memory_order_relaxed,
                  std::memory_order_acquire)) [[likely]] {
            for (std::size_t i = 0; i < ready; ++i, ++first) {
              const std::uint64_t p = pos + i;
              const std::size_t ring_slot = static_cast<std::size_t>(p) & m;
              const std::size_t phys = remap_slot_index(ring_slot, sh);
              const std::uint64_t expected = (p >> sh) << 1U;
              slots_.storage(phys).construct(*first);
              slots_.turn(phys).store(expected + 1U, std::memory_order_release);
            }
            notify_consumer_bulk(pos, ready, m);
            pushed += ready;
            pos += ready;
            continue;
          }
          Backend::stlf_micro_pause();
        } else if (first_diff < 0) {
          break;
        } else {
          Backend::stlf_micro_pause();
          pos = tail_.load(std::memory_order_relaxed);
        }
      }
      return pushed;
    }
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

  [[nodiscard]] std::size_t max_capacity() const noexcept { return capacity(); }

 protected:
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

  THETA_FORCE_INLINE void notify_consumer_single(std::size_t ring_slot,
                                                 std::uint64_t pos) noexcept {
    if constexpr (kConsumerStriped) {
      cons_park_.notify_consumer_ticket(ring_slot, pos, head_);
    } else {
      (void)ring_slot;
      (void)pos;
      cons_park_.notify_if_waiters();
    }
  }

  THETA_FORCE_INLINE void notify_consumer_bulk(std::uint64_t base_pos,
                                               std::size_t count,
                                               std::size_t m) noexcept {
    if constexpr (kConsumerStriped) {
      cons_park_.notify_range(base_pos, count, m, &head_);
    } else {
      (void)base_pos;
      (void)count;
      (void)m;
      cons_park_.notify_if_waiters();
    }
  }

  template <typename... Args>
  THETA_FORCE_INLINE void emplace_nothrow(Args&&... args) noexcept {
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    const std::uint64_t pos = tail_.fetch_add(1U, std::memory_order_relaxed);
    const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
    const std::size_t phys = remap_slot_index(ring_slot, sh);
    if (pf_gate_.should_prefetch()) {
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
    notify_consumer_single(ring_slot, pos);
  }

  template <typename... Args>
  bool try_emplace_impl(std::size_t* num_items, Args&&... args) noexcept(
      std::is_nothrow_constructible_v<T, Args...>) {
    const std::size_t m = buf_mask();
    const std::size_t sh = buf_shift();
    std::optional<T> staged;
    std::uint64_t pos = tail_.load(std::memory_order_relaxed);
    for (;;) {
      const std::size_t ring_slot = static_cast<std::size_t>(pos) & m;
      const std::size_t phys = remap_slot_index(ring_slot, sh);
      const std::uint64_t seq =
          slots_.turn(phys).load(std::memory_order_acquire);
      const std::uint64_t expected = (pos >> sh) << 1U;
      const auto diff =
          static_cast<std::int64_t>(seq) - static_cast<std::int64_t>(expected);
      if (diff == 0) [[likely]] {
        if constexpr (!std::is_nothrow_constructible_v<T, Args...>) {
          if (!staged.has_value()) {
            staged.emplace(std::forward<Args>(args)...);
          }
        }
        if (tail_.compare_exchange_weak(pos, pos + 1U,
                                        std::memory_order_relaxed,
                                        std::memory_order_acquire)) [[likely]] {
          if constexpr (!std::is_nothrow_constructible_v<T, Args...>) {
            slots_.storage(phys).construct(std::move(*staged));
          } else {
            slots_.storage(phys).construct(std::forward<Args>(args)...);
          }
          slots_.turn(phys).store(expected + 1U, std::memory_order_release);
          notify_consumer_single(ring_slot, pos);
          if (num_items != nullptr) {
            const std::uint64_t h = head_.load(std::memory_order_acquire);
            const std::size_t approx =
                (pos + 1U > h) ? static_cast<std::size_t>((pos + 1U) - h) : 1U;
            *num_items = std::min(capacity(), approx);
          }
          return true;
        }
        Backend::stlf_micro_pause();
      } else if (diff < 0) {
        if (num_items != nullptr) {
          *num_items = capacity();
        }
        return false;
      } else {
        Backend::stlf_micro_pause();
        pos = tail_.load(std::memory_order_relaxed);
      }
    }
  }

  const std::size_t cap_;
  const std::size_t mask_;
  const std::size_t shift_;
  Slots slots_;
  ProdPark prod_park_;
  ConsPark cons_park_;
  ContentionPrefetchGate<Backend> pf_gate_;

  alignas(
      kHardwareDestructiveInterferenceSize) std::atomic<std::uint64_t> head_{0};

  alignas(
      kHardwareDestructiveInterferenceSize) std::atomic<std::uint64_t> tail_{0};
};

}  // namespace theta::queue::detail
