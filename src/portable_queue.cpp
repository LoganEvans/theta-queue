// FILENAME: src/portable_queue.cpp
// Copyright (c) 2026 Logan Evans
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <theta/arch.hpp>
#include <theta/portable/queue/detail/common.hpp>
#include <theta/portable/queue/detail/ring_common.hpp>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define THETA_PORTABLE_QUEUE_HAS_PTHREAD_KEY 1
#else
#define THETA_PORTABLE_QUEUE_HAS_PTHREAD_KEY 0
#endif

namespace theta::portable::detail::queue {

#if THETA_OS_LINUX
[[gnu::visibility("hidden")]] __thread PortableQueueTls g_portable_queue_tls
    __attribute__((tls_model("initial-exec"))) = {};
#else
thread_local PortableQueueTls g_portable_queue_tls = {};
#endif

namespace {

constinit std::array<PortableThreadSlot, kMaxPortableThreads>
    g_portable_threads{};
constinit std::atomic<std::uint32_t> g_next_slot_hint{0U};
alignas(kHardwareDestructiveInterferenceSize) constinit std::atomic<
    std::uint64_t> g_portable_thread_exits{1U};

void release_portable_thread_slot(std::uint32_t slot_idx) noexcept {
  g_portable_queue_tls.fast = 0U;
  g_portable_queue_tls.slot_ptr = nullptr;
  g_portable_queue_tls.flags |= kPortableTlsThreadExitedBit;
  if (slot_idx < kMaxPortableThreads) {
    PortableThreadSlot& slot = g_portable_threads[slot_idx];
    const ColdSpinGuard guard(slot.lifecycle_lock);
    slot.owner_busy.store(0U, std::memory_order_release);
    slot.hazard_ptr.store(nullptr, std::memory_order_release);
    slot.generation = (slot.generation % 63U) + 1U;
    slot.token.store(0U, std::memory_order_release);
    slot.in_use.store(0U, std::memory_order_release);
    g_portable_thread_exits.fetch_add(1U, std::memory_order_release);
  }
}

#if THETA_PORTABLE_QUEUE_HAS_PTHREAD_KEY
pthread_key_t g_portable_exit_key{};
constinit std::atomic<std::uint32_t> g_portable_exit_key_state{0U};
constinit ColdSpinLock g_portable_exit_key_lock{};

void on_portable_pthread_exit(void* arg) noexcept {
  const auto packed = reinterpret_cast<std::uintptr_t>(arg);
  if (packed > 0U) {
    release_portable_thread_slot(static_cast<std::uint32_t>(packed - 1U));
  }
}

THETA_FORCE_INLINE void register_thread_exit_cleanup(
    std::uint32_t slot_idx) noexcept {
  std::uint32_t st = g_portable_exit_key_state.load(std::memory_order_acquire);
  if (st == 0U) [[unlikely]] {
    const ColdSpinGuard guard(g_portable_exit_key_lock);
    st = g_portable_exit_key_state.load(std::memory_order_relaxed);
    if (st == 0U) {
      const bool ok =
          (::pthread_key_create(&g_portable_exit_key,
                                &on_portable_pthread_exit) == 0);
      st = ok ? 1U : 2U;
      g_portable_exit_key_state.store(st, std::memory_order_release);
    }
  }
  if (st == 1U) [[likely]] {
    (void)::pthread_setspecific(
        g_portable_exit_key,
        reinterpret_cast<void*>(static_cast<std::uintptr_t>(slot_idx + 1U)));
  }
}
#else
struct PortableThreadExitCleaner {
  std::uint32_t slot_idx{0U};
  bool armed{false};

  ~PortableThreadExitCleaner() noexcept {
    if (armed) {
      release_portable_thread_slot(slot_idx);
      armed = false;
    }
  }
};

thread_local PortableThreadExitCleaner g_portable_exit_cleaner{};

THETA_FORCE_INLINE void register_thread_exit_cleanup(
    std::uint32_t slot_idx) noexcept {
  g_portable_exit_cleaner.slot_idx = slot_idx;
  g_portable_exit_cleaner.armed = true;
}
#endif

[[nodiscard]] THETA_FORCE_INLINE std::uint64_t mono_now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

THETA_FORCE_INLINE void portable_park_adaptive_u32(
    std::atomic<std::uint32_t>& addr, std::uint32_t expected,
    std::atomic<std::uint32_t>& spin_shift) noexcept {
  const std::uint32_t cur_sh = spin_shift.load(std::memory_order_relaxed);
  const std::uint64_t t0 = mono_now_ns();
  addr.wait(expected, std::memory_order_acquire);
  const std::uint64_t slept_ns = mono_now_ns() - t0;
  const std::uint64_t est_spin_ns =
      750ULL << (cur_sh <= kMaxParkSpinShift ? cur_sh : kMaxParkSpinShift);
  if (est_spin_ns + slept_ns < 11'000ULL) {
    if (cur_sh != kMaxParkSpinShift) {
      spin_shift.store(kMaxParkSpinShift, std::memory_order_relaxed);
    }
  } else if (cur_sh > 0U) {
    spin_shift.store(cur_sh - 1U, std::memory_order_relaxed);
  }
}

// Race-free C++20 atomic CAM lookup across active slots `cam[1..count]`.
[[nodiscard]] THETA_FORCE_INLINE std::uint32_t find_cam15_slot_atomic(
    const std::array<std::atomic<std::uint16_t>, 16>& cam, std::uint32_t count,
    std::uint16_t target) noexcept {
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= count; ++s) {
    if (cam[s].load(std::memory_order_acquire) == target) {
      return s;
    }
  }
  return 0U;
}

[[nodiscard]] THETA_FORCE_INLINE bool is_token_permanently_exited(
    std::uint16_t old_tok) noexcept {
  if (old_tok == 0U) {
    return true;
  }
  const std::uint32_t idx = static_cast<std::uint32_t>(old_tok) & 511U;
  PortableThreadSlot& slot = g_portable_threads[idx];
  if (slot.in_use.load(std::memory_order_acquire) != 0U &&
      slot.token.load(std::memory_order_acquire) == old_tok) {
    return false;
  }
  const ColdSpinGuard guard(slot.lifecycle_lock);
  return slot.in_use.load(std::memory_order_relaxed) == 0U ||
         slot.token.load(std::memory_order_relaxed) != old_tok;
}

}  // namespace

[[gnu::noinline, gnu::aligned(64)]] std::uint16_t
ensure_portable_thread_token_slow() noexcept {
  if ((g_portable_queue_tls.flags & kPortableTlsThreadExitedBit) != 0U)
      [[unlikely]] {
    return 0U;
  }
  const auto existing_tok =
      static_cast<std::uint16_t>(g_portable_queue_tls.fast);
  if (existing_tok != 0U) {
    return existing_tok;
  }
  if ((g_portable_queue_tls.flags & kPortableTlsInitAttemptedBit) != 0U)
      [[unlikely]] {
    return 0U;
  }
  g_portable_queue_tls.flags |= kPortableTlsInitAttemptedBit;
  const std::uint32_t start =
       g_next_slot_hint.fetch_add(1U, std::memory_order_relaxed);
  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < kMaxPortableThreads; ++step) {
    const std::uint32_t idx = (start + step) & (kMaxPortableThreads - 1U);
    PortableThreadSlot& slot = g_portable_threads[idx];
    if (slot.in_use.load(std::memory_order_relaxed) != 0U) {
      continue;
    }
    const ColdSpinGuard guard(slot.lifecycle_lock);
    if (slot.in_use.load(std::memory_order_relaxed) != 0U) {
      continue;
    }
    slot.owner_busy.store(0U, std::memory_order_relaxed);
    slot.generation = (slot.generation % 63U) + 1U;
    const std::uint32_t tok = (slot.generation << 9U) | idx;
    slot.token.store(tok, std::memory_order_release);
    slot.in_use.store(1U, std::memory_order_release);
    g_portable_queue_tls.slot_ptr = &slot;
    g_portable_queue_tls.fast =
        pack_portable_tls_fast(static_cast<std::uint16_t>(tok), 0U, 0U);
    g_portable_queue_tls.steal_cursor = idx & 15U;
    register_thread_exit_cleanup(idx);
    return static_cast<std::uint16_t>(tok);
  }
  return 0U;
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableAsymmetricParkLot::wake_active_slow(
    PortableAsymmetricParkState* s) noexcept {
  if (s->needs_wake.exchange(0U, std::memory_order_acq_rel) != 0U) {
    s->epoch.fetch_add(1U, std::memory_order_acq_rel);
    s->epoch.notify_all();
  }
}

[[gnu::noinline, gnu::aligned(64)]] PortableAsymmetricParkState*
PortableAsymmetricParkLot::get_or_activate_state_slow(
    std::atomic<PortableAsymmetricParkState*>& slot) noexcept {
  PortableAsymmetricParkState* s = slot.load(std::memory_order_acquire);
  if (s == nullptr) {
    auto* fresh = aligned_alloc_uninit<PortableAsymmetricParkState>(1U);
    std::construct_at(fresh);
    if (slot.compare_exchange_strong(s, fresh, std::memory_order_seq_cst,
                                     std::memory_order_acquire)) {
      s = fresh;
    } else {
      std::destroy_at(fresh);
      aligned_free_uninit(fresh);
    }
  }
  if (s->mode.load(std::memory_order_acquire) < 2U) {
    const ColdSpinGuard guard(s->activate_lock);
    if (s->mode.load(std::memory_order_relaxed) < 2U) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      std::this_thread::sleep_for(std::chrono::microseconds(20));
      s->mode.store(2U, std::memory_order_release);
    }
  }
  return s;
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableAsymmetricParkLot::arm_fence_slow(
    PortableAsymmetricParkState* s) noexcept {
  const ColdSpinGuard guard(s->activate_lock);
  if ((s->sleep_state.load(std::memory_order_relaxed) & kParkFenceReadyBit) ==
      0U) {
    s->sleep_state.fetch_or(kParkFenceArmedBit, std::memory_order_seq_cst);
    std::this_thread::sleep_for(std::chrono::microseconds(20));
    s->sleep_state.fetch_or(kParkFenceReadyBit, std::memory_order_release);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void PortableAsymmetricParkLot::park_epoch(
    PortableAsymmetricParkState* s, std::uint32_t ep) noexcept {
  portable_park_adaptive_u32(s->epoch, ep, s->spin_shift);
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableAsymmetricParkLot::destroy_state_slow(
    PortableAsymmetricParkState* s) noexcept {
  std::destroy_at(s);
  aligned_free_uninit(s);
}

[[gnu::noinline, gnu::aligned(64)]] void destroy_portable_spsc_core(
    void* slots, std::size_t align, PortableAsymmetricParkState* prod,
    PortableAsymmetricParkState* cons) noexcept {
  ::operator delete[](slots, std::align_val_t{align});
  if (prod != nullptr) [[unlikely]] {
    std::destroy_at(prod);
    aligned_free_uninit(prod);
  }
  if (cons != nullptr) [[unlikely]] {
    std::destroy_at(cons);
    aligned_free_uninit(cons);
  }
}

[[gnu::noinline, gnu::aligned(64)]] PortableStripedParkState*
PortableStripedParkLotBase::get_or_activate_state_slow(
    std::atomic<PortableStripedParkState*>& slot) noexcept {
  PortableStripedParkState* s = slot.load(std::memory_order_acquire);
  if (s == nullptr) {
    auto* fresh = aligned_alloc_uninit<PortableStripedParkState>(1U);
    std::construct_at(fresh);
    if (slot.compare_exchange_strong(s, fresh, std::memory_order_seq_cst,
                                     std::memory_order_acquire)) {
      s = fresh;
    } else {
      std::destroy_at(fresh);
      aligned_free_uninit(fresh);
    }
  }
  if (s->mode.load(std::memory_order_acquire) < 2U) {
    const ColdSpinGuard guard(s->activate_lock);
    if (s->mode.load(std::memory_order_relaxed) < 2U) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      std::this_thread::sleep_for(std::chrono::microseconds(20));
      s->mode.store(2U, std::memory_order_release);
    }
  }
  return s;
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::arm_fence_slow(
    PortableStripedParkState* s) noexcept {
  const ColdSpinGuard guard(s->activate_lock);
  if ((s->fence_state.load(std::memory_order_relaxed) & kParkFenceReadyBit) ==
      0U) {
    s->fence_state.store(kParkFenceArmedBit, std::memory_order_seq_cst);
    std::this_thread::sleep_for(std::chrono::microseconds(20));
    s->fence_state.store(kParkFenceBothBits, std::memory_order_release);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::try_disarm_fence_slow(
    PortableStripedParkState* s) noexcept {
  s->spin_catches.store(0U, std::memory_order_relaxed);
  const ColdSpinGuard guard(s->activate_lock);
  if (s->mode.load(std::memory_order_relaxed) != 2U ||
      s->fence_state.load(std::memory_order_relaxed) != kParkFenceBothBits ||
      s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    return;
  }
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < PortableStripedParkState::kMaxStripes; ++i) {
    if (s->stripes[i].waiters.load(std::memory_order_acquire) != 0U) {
      return;
    }
  }
  s->fence_state.store(0U, std::memory_order_seq_cst);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  bool raced = (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U);
  if (!raced) {
    THETA_SCALAR_LOOP
    for (std::size_t i = 0; i < PortableStripedParkState::kMaxStripes; ++i) {
      if (s->stripes[i].waiters.load(std::memory_order_acquire) != 0U) {
        raced = true;
        break;
      }
    }
  }
  if (raced) [[unlikely]] {
    s->fence_state.store(kParkFenceArmedBit, std::memory_order_seq_cst);
    std::this_thread::sleep_for(std::chrono::microseconds(20));
    s->fence_state.store(kParkFenceBothBits, std::memory_order_release);
    if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
      s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
      s->unclaimed_epoch.notify_all();
    }
    THETA_SCALAR_LOOP
    for (std::size_t i = 0; i < PortableStripedParkState::kMaxStripes; ++i) {
      if (s->stripes[i].waiters.load(std::memory_order_acquire) != 0U) {
        (void)s->stripes[i].needs_wake.exchange(0U, std::memory_order_acq_rel);
        s->stripes[i].epoch.fetch_add(1U, std::memory_order_acq_rel);
        s->stripes[i].epoch.notify_all();
      }
    }
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::wake_stripe_slow(ParkStripe& stripe) noexcept {
  if (stripe.needs_wake.exchange(0U, std::memory_order_acq_rel) != 0U) {
    stripe.epoch.fetch_add(1U, std::memory_order_acq_rel);
    stripe.epoch.notify_all();
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::wake_unclaimed_one_slow(
    PortableStripedParkState* s) noexcept {
  if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    s->unclaimed_epoch.notify_one();
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::wake_unclaimed_all_slow(
    PortableStripedParkState* s) noexcept {
  if (s->unclaimed_waiters.load(std::memory_order_acquire) != 0U) {
    s->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    s->unclaimed_epoch.notify_all();
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::notify_range_active_slow(
    PortableStripedParkState* state, std::size_t ring_mask,
    std::size_t stripe_mask, std::uint64_t base_ticket,
    std::size_t count) noexcept {
  PortableBackend::store_load_fence();
  if (state->unclaimed_waiters.load(kParkFastLoadOrder) != 0U &&
      (count > 1U || state->unclaimed_spinner.load(kParkFastLoadOrder) == 0U))
      [[unlikely]] {
    state->unclaimed_epoch.fetch_add(1U, std::memory_order_acq_rel);
    if (count <= 1U) {
      state->unclaimed_epoch.notify_one();
    } else {
      state->unclaimed_epoch.notify_all();
    }
  }
  ParkStripe* stripes = state->stripes.data();
  const std::size_t max_unique = std::min(ring_mask + 1U, stripe_mask + 1U);
  const std::size_t n = std::min(count, max_unique);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t idx =
        (static_cast<std::size_t>(base_ticket + i) & ring_mask) & stripe_mask;
    if (stripes[idx].needs_wake.load(kParkFastLoadOrder) != 0U) [[unlikely]] {
      if (stripes[idx].needs_wake.exchange(0U, std::memory_order_acq_rel) !=
          0U) {
        stripes[idx].epoch.fetch_add(1U, std::memory_order_acq_rel);
        stripes[idx].epoch.notify_all();
      }
    }
  }
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::park_stripe_epoch(ParkStripe& stripe,
                                              std::uint32_t ep) noexcept {
  stripe.epoch.wait(ep, std::memory_order_acquire);
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::park_unclaimed_epoch(PortableStripedParkState* s,
                                                 std::uint32_t ep) noexcept {
  portable_park_adaptive_u32(s->unclaimed_epoch, ep, s->spin_shift);
}

[[gnu::noinline, gnu::aligned(64)]] void
PortableStripedParkLotBase::destroy_state_slow(
    PortableStripedParkState* s) noexcept {
  std::destroy_at(s);
  aligned_free_uninit(s);
}

[[gnu::noinline, gnu::aligned(64)]] void PortableLaneCore::init(
    std::size_t cap, bool multi_consumer) {
  lane_cap = cap;
  const std::size_t total = kMaxPortableLanes * cap;
  lane_buf = aligned_alloc_uninit<std::atomic<std::uint64_t>>(total);
  for (std::size_t i = 0; i < total; ++i) {
    std::construct_at(&lane_buf[i], std::uint64_t{0});
  }
  rich_turn_base = nullptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 0U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxPortableLanes; ++i) {
    meta[i].data_prod = lane_buf + (i * cap);
    meta[i].cap_prod = cap;
    meta[i].mask_prod = m;
    meta[i].data_cons = lane_buf + (i * cap);
    meta[i].mask_cons = m;
    meta[i].cons_exclusive.store(multi_consumer ? 1U : 0U,
                                 std::memory_order_relaxed);
    meta[i].cons_steal_ready.store(multi_consumer ? 0U : 1U,
                                   std::memory_order_relaxed);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void PortableLaneCore::init_rich_turns(
    std::size_t cap, bool multi_consumer,
    std::atomic<std::uint64_t>* base_turn_ptr) noexcept {
  lane_cap = cap;
  lane_buf = nullptr;
  rich_turn_base = base_turn_ptr;
  {
    const ColdSpinGuard guard(cam_lock);
    rich_lane_init_mask = 1U;
  }
  high_water_prod.store(1U, std::memory_order_relaxed);
  const std::uint64_t m = cap - 1U;
  constexpr std::size_t kAtomsPerTurnLine =
      64U / sizeof(std::atomic<std::uint64_t>);
  THETA_SCALAR_LOOP
  for (std::size_t j = 0; j < cap; ++j) {
    base_turn_ptr[j * kAtomsPerTurnLine].store(
        static_cast<std::uint64_t>(j) * 2ULL, std::memory_order_relaxed);
  }
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < kMaxPortableLanes; ++i) {
    std::atomic<std::uint64_t>* const lt =
        base_turn_ptr + (i * cap * kAtomsPerTurnLine);
    meta[i].data_prod = lt;
    meta[i].cap_prod = cap;
    meta[i].mask_prod = m;
    meta[i].data_cons = lt;
    meta[i].mask_cons = m;
    meta[i].cons_exclusive.store(multi_consumer ? 1U : 0U,
                                 std::memory_order_relaxed);
    meta[i].cons_steal_ready.store(multi_consumer ? 0U : 1U,
                                   std::memory_order_relaxed);
  }
}

[[gnu::noinline, gnu::aligned(64)]] void PortableLaneCore::destroy() noexcept {
  aligned_free_uninit(lane_buf);
  lane_buf = nullptr;
  rich_turn_base = nullptr;
  lane_cap = 0U;
}

[[gnu::noinline, gnu::aligned(64)]] std::size_t PortableLaneCore::approx_size()
    const noexcept {
  std::size_t total = 0U;
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  THETA_SCALAR_LOOP
  for (std::size_t i = 0; i < hw; ++i) {
    const std::uint64_t h = meta[i].head.load(std::memory_order_acquire);
    const std::uint64_t t = meta[i].tail.load(std::memory_order_acquire);
    if (t > h) {
      const auto d = static_cast<std::size_t>(t - h);
      total += (d < lane_cap ? d : lane_cap);
    }
  }
  return total;
}

[[gnu::noinline, gnu::aligned(64)]] int
PortableLaneCore::resolve_or_assign_prod_slot_slow() noexcept {
  const std::uint16_t tok = current_portable_token();
  if (tok == 0U) [[unlikely]] {
    return -1;
  }
  const std::uint32_t n_fast = num_prod.load(std::memory_order_acquire);
  const std::uint32_t existing = find_cam15_slot_atomic(prod_cam, n_fast, tok);
  if (existing != 0U) {
    set_portable_prod_slot_m1(existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (n_fast >= kMaxPortableLanes &&
      prod_full_exit_epoch.load(std::memory_order_acquire) ==
          g_portable_thread_exits.load(std::memory_order_acquire)) {
    return -1;
  }

  const ColdSpinGuard guard(cam_lock);
  const std::uint64_t exit_ep =
      g_portable_thread_exits.load(std::memory_order_acquire);
  const std::uint32_t n = num_prod.load(std::memory_order_relaxed);
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (prod_cam[s].load(std::memory_order_relaxed) == tok) {
      set_portable_prod_slot_m1(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  // Reclaim any lane whose prior owner thread has permanently exited!
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (is_token_permanently_exited(
            prod_cam[s].load(std::memory_order_relaxed))) {
      prod_cam[s].store(tok, std::memory_order_release);
      set_portable_prod_slot_m1(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  if (n >= kMaxPortableLanes) {
    prod_full_exit_epoch.store(exit_ep, std::memory_order_release);
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    constexpr std::size_t kAtomsPerTurnLine =
        64U / sizeof(std::atomic<std::uint64_t>);
    std::atomic<std::uint64_t>* const lt =
        rich_turn_base +
        (static_cast<std::size_t>(idx) * lane_cap * kAtomsPerTurnLine);
    THETA_SCALAR_LOOP
    for (std::size_t j = 0; j < lane_cap; ++j) {
      lt[j * kAtomsPerTurnLine].store(static_cast<std::uint64_t>(j) * 2ULL,
                                      std::memory_order_relaxed);
    }
    rich_lane_init_mask |= bit;
  }
  if (s > high_water_prod.load(std::memory_order_relaxed)) {
    high_water_prod.store(s, std::memory_order_release);
  }
  prod_cam[s].store(tok, std::memory_order_release);
  num_prod.store(s, std::memory_order_release);
  set_portable_prod_slot_m1(idx);
  return static_cast<int>(idx);
}

[[gnu::noinline, gnu::aligned(64)]] int
PortableLaneCore::resolve_or_assign_cons_slot_slow() noexcept {
  const std::uint16_t tok = current_portable_token();
  if (tok == 0U) [[unlikely]] {
    return -1;
  }
  const std::uint32_t n_fast = num_cons.load(std::memory_order_acquire);
  const std::uint32_t existing = find_cam15_slot_atomic(cons_cam, n_fast, tok);
  if (existing != 0U) {
    set_portable_cons_slot_m1(existing - 1U);
    return static_cast<int>(existing - 1U);
  }
  if (n_fast >= kMaxPortableLanes &&
      cons_full_exit_epoch.load(std::memory_order_acquire) ==
          g_portable_thread_exits.load(std::memory_order_acquire)) {
    return -1;
  }

  const ColdSpinGuard guard(cam_lock);
  const std::uint64_t exit_ep =
      g_portable_thread_exits.load(std::memory_order_acquire);
  const std::uint32_t n = num_cons.load(std::memory_order_relaxed);
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (cons_cam[s].load(std::memory_order_relaxed) == tok) {
      set_portable_cons_slot_m1(s - 1U);
      return static_cast<int>(s - 1U);
    }
  }
  THETA_SCALAR_LOOP
  for (std::uint32_t s = 1U; s <= n; ++s) {
    if (is_token_permanently_exited(
            cons_cam[s].load(std::memory_order_relaxed))) {
      const std::uint32_t idx = s - 1U;
      if (meta[idx].cons_exclusive.load(std::memory_order_relaxed) == 0U) {
        meta[idx].cons_steal_ready.store(1U, std::memory_order_release);
      }
      cons_cam[s].store(tok, std::memory_order_release);
      set_portable_cons_slot_m1(idx);
      g_portable_queue_tls.steal_cursor = idx + 1U;
      return static_cast<int>(idx);
    }
  }
  if (n >= kMaxPortableLanes) {
    cons_full_exit_epoch.store(exit_ep, std::memory_order_release);
    return -1;
  }
  const std::uint32_t s = n + 1U;
  const std::uint32_t idx = s - 1U;
  const std::uint32_t bit = std::uint32_t{1} << idx;
  if (rich_turn_base != nullptr && (rich_lane_init_mask & bit) == 0U) {
    constexpr std::size_t kAtomsPerTurnLine =
        64U / sizeof(std::atomic<std::uint64_t>);
    std::atomic<std::uint64_t>* const lt =
        rich_turn_base +
        (static_cast<std::size_t>(idx) * lane_cap * kAtomsPerTurnLine);
    THETA_SCALAR_LOOP
    for (std::size_t j = 0; j < lane_cap; ++j) {
      lt[j * kAtomsPerTurnLine].store(static_cast<std::uint64_t>(j) * 2ULL,
                                      std::memory_order_relaxed);
    }
    rich_lane_init_mask |= bit;
  }
  cons_cam[s].store(tok, std::memory_order_release);
  num_cons.store(s, std::memory_order_release);
  set_portable_cons_slot_m1(idx);
  g_portable_queue_tls.steal_cursor = idx + 1U;
  return static_cast<int>(idx);
}

namespace {

[[nodiscard]] THETA_FORCE_INLINE bool retire_exclusive_cons_lane_locked(
    PortableLaneMeta& m, std::uint16_t owner_tok) noexcept {
  if (m.cons_steal_ready.load(std::memory_order_relaxed) != 0U) {
    return true;
  }
  m.cons_exclusive.store(0U, std::memory_order_seq_cst);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  bool quiescent = (owner_tok == 0U);
  if (!quiescent) {
    PortableThreadSlot& owner_slot =
        g_portable_threads[static_cast<std::uint32_t>(owner_tok) & 511U];
    if (owner_slot.in_use.load(std::memory_order_acquire) == 0U ||
        owner_slot.token.load(std::memory_order_acquire) != owner_tok ||
        owner_slot.owner_busy.load(std::memory_order_acquire) == 0U) {
      quiescent = true;
    } else {
      THETA_DISABLE_UNROLL
      for (int sp = 0; sp < 64; ++sp) {
        PortableBackend::stlf_micro_pause();
        if (owner_slot.owner_busy.load(std::memory_order_acquire) == 0U ||
            owner_slot.in_use.load(std::memory_order_acquire) == 0U ||
            owner_slot.token.load(std::memory_order_acquire) != owner_tok) {
          quiescent = true;
          break;
        }
      }
    }
  }
  if (quiescent) {
    m.cons_steal_ready.store(1U, std::memory_order_release);
  }
  return quiescent;
}

}  // namespace

[[gnu::noinline, gnu::aligned(64)]] WordStealResult
PortableLaneCore::try_steal_lane_word_slow() noexcept {
  const std::uint16_t self_tok = get_portable_token_fast();
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  std::uint32_t idx = wrap_lane_index(g_portable_queue_tls.steal_cursor, hw);
  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < hw;
       ++step, idx = step_lane_index(idx, hw)) {
    PortableLaneMeta& m = meta[idx];
    std::uint64_t h = m.head.load(std::memory_order_acquire);
    std::uint64_t t = m.tail.load(std::memory_order_acquire);
    if (h >= t) {
      continue;
    }
    if (m.cons_steal_ready.load(std::memory_order_acquire) == 0U) {
      if (self_tok != 0U &&
          m.cons_exclusive.load(std::memory_order_acquire) != 0U &&
          cons_cam[idx + 1U].load(std::memory_order_acquire) == self_tok) {
        set_portable_cons_slot_m1(idx);
        return {0U, -1};
      }
      const ColdSpinGuard guard(cam_lock);
      if (!retire_exclusive_cons_lane_locked(
              m, cons_cam[idx + 1U].load(std::memory_order_acquire))) {
        continue;
      }
    }
    h = m.head.load(std::memory_order_acquire);
    for (;;) {
      t = m.tail.load(std::memory_order_acquire);
      if (h >= t) {
        break;
      }
      const std::uint64_t val =
          m.data_cons[h & m.mask_cons].load(std::memory_order_relaxed);
      if (m.head.compare_exchange_weak(h, h + 1U, std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
        g_portable_queue_tls.steal_cursor = idx;
        return {val, 1};
      }
    }
  }
  return {0U, 0};
}

[[gnu::noinline, gnu::aligned(64)]] RichSlotClaim
PortableLaneCore::try_steal_rich_slot_slow() noexcept {
  constexpr std::size_t kAtomsPerTurnLine =
      64U / sizeof(std::atomic<std::uint64_t>);
  const std::uint16_t self_tok = get_portable_token_fast();
  const std::uint32_t hw = high_water_prod.load(std::memory_order_acquire);
  std::uint32_t idx = wrap_lane_index(g_portable_queue_tls.steal_cursor, hw);
  THETA_SCALAR_LOOP
  for (std::uint32_t step = 0U; step < hw;
       ++step, idx = step_lane_index(idx, hw)) {
    PortableLaneMeta& m = meta[idx];
    std::uint64_t h = m.head.load(std::memory_order_acquire);
    const std::size_t off0 =
        static_cast<std::size_t>(h & m.mask_cons) * kAtomsPerTurnLine;
    if (m.data_cons[off0].load(std::memory_order_acquire) !=
        (h * 2ULL) + 1ULL) {
      continue;
    }
    if (m.cons_steal_ready.load(std::memory_order_acquire) == 0U) {
      if (self_tok != 0U &&
          m.cons_exclusive.load(std::memory_order_acquire) != 0U &&
          cons_cam[idx + 1U].load(std::memory_order_acquire) == self_tok) {
        set_portable_cons_slot_m1(idx);
        return {0U, -4};
      }
      const ColdSpinGuard guard(cam_lock);
      if (!retire_exclusive_cons_lane_locked(
              m, cons_cam[idx + 1U].load(std::memory_order_acquire))) {
        continue;
      }
    }
    h = m.head.load(std::memory_order_acquire);
    for (;;) {
      const std::size_t off =
          static_cast<std::size_t>(h & m.mask_cons) * kAtomsPerTurnLine;
      if (m.data_cons[off].load(std::memory_order_acquire) !=
          (h * 2ULL) + 1ULL) {
        break;
      }
      if (m.head.compare_exchange_weak(h, h + 1U, std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
        g_portable_queue_tls.steal_cursor = idx;
        return {h, static_cast<std::int32_t>(idx)};
      }
    }
  }
  return {0U, -1};
}

}  // namespace theta::portable::detail::queue
