// FILENAME: include/theta/queue/detail/backend_aarch64.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <theta/queue/detail/common.hpp>

#if THETA_ARCH_AARCH64

#if THETA_HAS_LINUX_RSEQ
#include <sys/rseq.h>
#endif

#if THETA_ARM_HAS_RCPC
#define THETA_QUEUE_AARCH64_LDAPR "ldapr"
#else
#define THETA_QUEUE_AARCH64_LDAPR "ldar"
#endif

namespace theta::queue::detail {

#if THETA_HAS_LINUX_RSEQ
static_assert(offsetof(struct rseq, cpu_id) == 4,
              "Linux struct rseq::cpu_id must reside at byte offset 4.");
static_assert(offsetof(struct rseq, rseq_cs) == 8,
              "Linux struct rseq::rseq_cs must reside at byte offset 8.");
#ifdef RSEQ_SIG
static_assert(
    RSEQ_SIG == 0xd428bc00U,
    "AArch64 RSEQ_SIG must match 0xd428bc00 in inline assembly abort pad.");
#endif
#endif

struct ArchBackend {
#if THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
  static constexpr bool kHasRseqLanes = true;
#else
  static constexpr bool kHasRseqLanes = false;
#endif

  static THETA_FORCE_INLINE void cpu_relax() noexcept {
    ::theta::arch::cpu_relax();
  }

  static THETA_FORCE_INLINE void stlf_micro_pause() noexcept { cpu_relax(); }

  // Paces Stage-2 user-space spin loops on AArch64 (`yield` is a 1-cycle NOP on
  // Neoverse-N1/V2, expiring 1024 iterations in ~340 ns). `isb` flushes the
  // pipeline frontend cleanly in ~20-30 cycles (~8-10 ns) without `wfe` EL2
  // hypervisor VMEXIT traps (`HCR_EL2.TWE`) or exclusive-monitor contention.
  static THETA_FORCE_INLINE void polite_relax() noexcept {
#if defined(__clang__)
    __builtin_arm_isb(15);
#else
    // WHY ASM: (b) ISA instruction (`isb`) unavailable via header-free GCC
    // builtin, pacing Stage-2 AArch64 spin loops (~8-10 ns vs 1-cycle `yield`).
    asm volatile("isb" ::: "memory");
#endif
  }

  static THETA_FORCE_INLINE void prefetch_for_write(const void* addr) noexcept {
    __builtin_prefetch(addr, 1, 3);
  }

  static THETA_FORCE_INLINE void demote_cacheline(const void* addr) noexcept {
    (void)addr;
  }

  [[nodiscard]] static THETA_FORCE_INLINE std::int32_t current_cpu() noexcept {
#if THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
    const auto* tp = static_cast<const char*>(__builtin_thread_pointer());
    const auto* cpu_ptr =
        reinterpret_cast<const std::int32_t*>(tp + __rseq_offset + 4);
    return __atomic_load_n(cpu_ptr, __ATOMIC_RELAXED);
#else
    return current_cpu_os_fallback();
#endif
  }

#if THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
  [[nodiscard]] static THETA_FORCE_INLINE int try_push_word_once(
      RseqLaneCore& core, std::uint32_t sm1, std::uint64_t val) noexcept {
    const auto* tp = static_cast<const char*>(__builtin_thread_pointer());
    const char* const rseq_base = tp + __rseq_offset;
    const std::uint16_t* const cam_slot = &core.prod_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_t = 0;
    std::uint64_t next_t = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Hint-First producer enqueue
    // inside a restartable `[2f, 3f)` AArch64 `rseq` critical section with
    // `RSEQ_SIG` (`0xd428bc00`) preceding abort pad `4f` and `stlr` tail
    // commit.
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "adrp %[tmp], 1b\n\t"
        "add %[tmp], %[tmp], :lo12:1b\n\t"
        "str %[tmp], [%[rseq], #8]\n\t"
        "2:\n\t"
        "ldr %w[tmp], [%[rseq], #4]\n\t"
        "ldrh %w[chk], [%[cam_slot]]\n\t"
        "add %w[tmp], %w[tmp], #1\n\t"
        "cmp %w[tmp], %w[chk]\n\t"
        "b.ne %l[miss_push]\n\t"
        "ldp %[cur_t], %[tmp], [%[lp]]\n\t"
        "sub %[next_t], %[cur_t], %[tmp]\n\t"
        "ldr %[tmp], [%[lp], #24]\n\t"
        "cmp %[next_t], %[tmp]\n\t"
        "b.hs %l[refresh_push]\n\t"
        "add %[next_t], %[cur_t], #1\n\t"
        "ldr %[tmp], [%[lp], #32]\n\t"
        "and %[cur_t], %[cur_t], %[tmp]\n\t"
        "ldr %[tmp], [%[lp], #16]\n\t"
        "str %[val], [%[tmp], %[cur_t], lsl #3]\n\t"
        "stlr %[next_t], [%[lp]]\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".inst 0xd428bc00\n\t"
        "4:\n\t"
        "b 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_t] "=&r"(cur_t),
          [next_t] "=&r"(next_t)
        : [rseq] "r"(rseq_base), [cam_slot] "r"(cam_slot), [lp] "r"(lp),
          [val] "r"(val)
        : "memory", "cc"
        : miss_push, refresh_push);
    return 1;
  refresh_push:
    return 0;
  miss_push:
    return -1;
  }

  static THETA_ALIGNED_NOINLINE RseqPushResult
  try_push_word_rseq_slow(RseqLaneCore& core, AsymmetricParkLot& cons_park,
                          std::uint64_t val, int initial_rc) noexcept {
    if (initial_rc == 0) {
      const std::uint32_t sm1 = get_rseq_prod_slot_m1();
      const int st = core.refresh_push_state_slow(sm1);
      if (st == 0) {
        return RseqPushResult::Full;
      }
      if (st > 0) {
        const int rc = try_push_word_once(core, sm1, val);
        if (rc > 0) {
          cons_park.notify_if_waiters();
          return RseqPushResult::Pushed;
        }
        if (rc == 0) {
          return RseqPushResult::Full;
        }
      }
    }
    for (int tries = 0; tries < 4; ++tries) {
      const int resolved = core.resolve_or_assign_prod_slot_slow();
      if (resolved < 0) {
        return RseqPushResult::Overflow;
      }
      const auto sm1 = static_cast<std::uint32_t>(resolved);
      int rc = try_push_word_once(core, sm1, val);
      if (rc > 0) {
        cons_park.notify_if_waiters();
        return RseqPushResult::Pushed;
      }
      if (rc == 0) {
        const int st = core.refresh_push_state_slow(sm1);
        if (st == 0) {
          return RseqPushResult::Full;
        }
        if (st > 0) {
          rc = try_push_word_once(core, sm1, val);
          if (rc > 0) {
            cons_park.notify_if_waiters();
            return RseqPushResult::Pushed;
          }
          if (rc == 0) {
            return RseqPushResult::Full;
          }
        }
      }
    }
    return RseqPushResult::Overflow;
  }

  static THETA_FORCE_INLINE RseqPushResult
  try_push_word_rseq(RseqLaneCore& core, AsymmetricParkLot& cons_park,
                     std::uint64_t val) noexcept {
    const int rc = try_push_word_once(core, get_rseq_prod_slot_m1(), val);
    if (rc > 0) [[likely]] {
      cons_park.notify_if_waiters();
      return RseqPushResult::Pushed;
    }
    return try_push_word_rseq_slow(core, cons_park, val, rc);
  }

  [[nodiscard]] static THETA_FORCE_INLINE int try_pop_word_mc_once(
      RseqLaneCore& core, std::uint32_t sm1, std::uint64_t& val_out) noexcept {
    const auto* tp = static_cast<const char*>(__builtin_thread_pointer());
    const char* const rseq_base = tp + __rseq_offset;
    const std::uint16_t* const cam_slot = &core.cons_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t* const head_ptr = &lp->head;
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_h = 0;
    std::uint64_t next_h = 0;
    std::uint64_t v_out = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Hint-First consumer `rseq`
    // dequeue with `ldapr` `tail_cache` refresh and `stlr` head commit inside
    // `[2f, 3f)`.
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "adrp %[tmp], 1b\n\t"
        "add %[tmp], %[tmp], :lo12:1b\n\t"
        "str %[tmp], [%[rseq], #8]\n\t"
        "2:\n\t"
        "ldr %w[tmp], [%[rseq], #4]\n\t"
        "ldrh %w[chk], [%[cam_slot]]\n\t"
        "add %w[tmp], %w[tmp], #1\n\t"
        "cmp %w[tmp], %w[chk]\n\t"
        "b.ne %l[miss_pop]\n\t"
        "ldrb %w[tmp], [%[head], #32]\n\t"
        "cbz %w[tmp], %l[shared_pop]\n\t"
        "ldp %[cur_h], %[tmp], [%[head]]\n\t"
        "cmp %[cur_h], %[tmp]\n\t"
        "b.ne 7f\n\t" THETA_QUEUE_AARCH64_LDAPR
        " %[tmp], [%[lp]]\n\t"
        "cmp %[cur_h], %[tmp]\n\t"
        "b.eq %l[empty_pop]\n\t"
        "str %[tmp], [%[head], #8]\n\t"
        "7:\n\t"
        "add %[next_h], %[cur_h], #1\n\t"
        "ldp %[tmp], %[chk], [%[head], #16]\n\t"
        "and %[cur_h], %[cur_h], %[chk]\n\t"
        "ldr %[v_out], [%[tmp], %[cur_h], lsl #3]\n\t"
        "stlr %[next_h], [%[head]]\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".inst 0xd428bc00\n\t"
        "4:\n\t"
        "b 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_h] "=&r"(cur_h),
          [next_h] "=&r"(next_h), [v_out] "=&r"(v_out)
        : [rseq] "r"(rseq_base), [cam_slot] "r"(cam_slot), [lp] "r"(lp),
          [head] "r"(head_ptr)
        : "memory", "cc"
        : empty_pop, shared_pop, miss_pop);
    val_out = v_out;
    return 1;
  empty_pop:
    return 0;
  miss_pop:
    return -1;
  shared_pop:
    return -2;
  }

  static THETA_ALIGNED_NOINLINE WordHomePopResult try_pop_word_mc_miss_slow(
      RseqLaneCore& core, AsymmetricParkLot& prod_park) noexcept {
    for (int tries = 0; tries < 3; ++tries) {
      const int resolved = core.resolve_or_assign_cons_slot_slow();
      if (resolved < 0) {
        return {0U, -1};
      }
      const auto sm1 = static_cast<std::uint32_t>(resolved);
      std::uint64_t val = 0;
      const int rc = try_pop_word_mc_once(core, sm1, val);
      if (rc > 0) {
        prod_park.notify_if_waiters();
        return {val, 1};
      }
      if (rc == 0) {
        if (sm1 == 0U &&
            core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
            core.overflow_ops.load(std::memory_order_acquire) == 0U) {
          return {0U, 0};
        }
        return {0U, -1};
      }
      if (rc == -2) {
        return try_pop_word_mc_shared_lane(core, sm1, prod_park);
      }
    }
    return {0U, -1};
  }

  static THETA_FORCE_INLINE WordHomePopResult try_pop_word_mc_home_rseq(
      RseqLaneCore& core, AsymmetricParkLot& prod_park) noexcept {
    const std::uint32_t sm1 = get_rseq_cons_slot_m1();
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

  [[nodiscard]] static THETA_FORCE_INLINE RichSlotClaim
  try_reserve_rich_once(RseqLaneCore& core, std::uint32_t sm1) noexcept {
    const auto* tp = static_cast<const char*>(__builtin_thread_pointer());
    const char* const rseq_base = tp + __rseq_offset;
    const std::uint16_t* const cam_slot = &core.prod_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_t = 0;
    std::uint64_t next_t = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Hint-First AArch64 `rseq`
    // slot-index reservation with `ldapr` turn acquire and `stlr` tail commit
    // (`[2f, 3f)`, payload constructed outside `rseq`).
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "adrp %[tmp], 1b\n\t"
        "add %[tmp], %[tmp], :lo12:1b\n\t"
        "str %[tmp], [%[rseq], #8]\n\t"
        "2:\n\t"
        "ldr %w[tmp], [%[rseq], #4]\n\t"
        "ldrh %w[chk], [%[cam_slot]]\n\t"
        "add %w[tmp], %w[tmp], #1\n\t"
        "cmp %w[tmp], %w[chk]\n\t"
        "b.ne %l[miss_rich_push]\n\t"
        "ldr %[cur_t], [%[lp]]\n\t"
        "ldr %[tmp], [%[lp], #32]\n\t"
        "and %[next_t], %[cur_t], %[tmp]\n\t"
        "ldr %[tmp], [%[lp], #16]\n\t"
        "add %[tmp], %[tmp], %[next_t], lsl #6\n\t" THETA_QUEUE_AARCH64_LDAPR
        " %[tmp], [%[tmp]]\n\t"
        "cmp %[tmp], %[cur_t], lsl #1\n\t"
        "b.ne %l[full_rich_push]\n\t"
        "add %[next_t], %[cur_t], #1\n\t"
        "stlr %[next_t], [%[lp]]\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".inst 0xd428bc00\n\t"
        "4:\n\t"
        "b 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_t] "=&r"(cur_t),
          [next_t] "=&r"(next_t)
        : [rseq] "r"(rseq_base), [cam_slot] "r"(cam_slot), [lp] "r"(lp)
        : "memory", "cc"
        : full_rich_push, miss_rich_push);
    return {cur_t, static_cast<std::int32_t>(sm1)};
  full_rich_push:
    return {0U, -1};
  miss_rich_push:
    return {0U, -3};
  }

  static THETA_ALIGNED_NOINLINE RichSlotClaim
  try_reserve_rich_slot_rseq_slow(RseqLaneCore& core) noexcept {
    for (int tries = 0; tries < 4; ++tries) {
      const int resolved = core.resolve_or_assign_prod_slot_slow();
      if (resolved < 0) {
        return {0U, -2};
      }
      const RichSlotClaim claim =
          try_reserve_rich_once(core, static_cast<std::uint32_t>(resolved));
      if (claim.lane >= -1) {
        return claim;
      }
    }
    return {0U, -2};
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_reserve_rich_slot_rseq(RseqLaneCore& core) noexcept {
    const RichSlotClaim claim =
        try_reserve_rich_once(core, get_rseq_prod_slot_m1());
    if (claim.lane >= 0) [[likely]] {
      return claim;
    }
    if (claim.lane == -1) {
      return claim;
    }
    return try_reserve_rich_slot_rseq_slow(core);
  }

  [[nodiscard]] static THETA_FORCE_INLINE RichSlotClaim
  try_claim_rich_pop_mc_once(RseqLaneCore& core, std::uint32_t sm1) noexcept {
    const auto* tp = static_cast<const char*>(__builtin_thread_pointer());
    const char* const rseq_base = tp + __rseq_offset;
    const std::uint16_t* const cam_slot = &core.cons_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t* const head_ptr = &lp->head;
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_h = 0;
    std::uint64_t next_h = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Hint-First consumer AArch64
    // `rseq` slot-index claim with `ldapr` turn acquire and `stlr` head commit
    // (`[2f, 3f)`).
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "adrp %[tmp], 1b\n\t"
        "add %[tmp], %[tmp], :lo12:1b\n\t"
        "str %[tmp], [%[rseq], #8]\n\t"
        "2:\n\t"
        "ldr %w[tmp], [%[rseq], #4]\n\t"
        "ldrh %w[chk], [%[cam_slot]]\n\t"
        "add %w[tmp], %w[tmp], #1\n\t"
        "cmp %w[tmp], %w[chk]\n\t"
        "b.ne %l[miss_rich_pop]\n\t"
        "ldrb %w[tmp], [%[head], #32]\n\t"
        "cbz %w[tmp], %l[shared_rich_pop]\n\t"
        "ldr %[cur_h], [%[head]]\n\t"
        "ldp %[tmp], %[chk], [%[head], #16]\n\t"
        "and %[next_h], %[cur_h], %[chk]\n\t"
        "add %[tmp], %[tmp], %[next_h], lsl #6\n\t" THETA_QUEUE_AARCH64_LDAPR
        " %[tmp], [%[tmp]]\n\t"
        "lsl %[next_h], %[cur_h], #1\n\t"
        "orr %[next_h], %[next_h], #1\n\t"
        "cmp %[tmp], %[next_h]\n\t"
        "b.ne %l[empty_rich_pop]\n\t"
        "add %[next_h], %[cur_h], #1\n\t"
        "stlr %[next_h], [%[head]]\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".inst 0xd428bc00\n\t"
        "4:\n\t"
        "b 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_h] "=&r"(cur_h),
          [next_h] "=&r"(next_h)
        : [rseq] "r"(rseq_base), [cam_slot] "r"(cam_slot), [head] "r"(head_ptr)
        : "memory", "cc"
        : empty_rich_pop, shared_rich_pop, miss_rich_pop);
    return {cur_h, static_cast<std::int32_t>(sm1)};
  empty_rich_pop:
    return {0U, -1};
  miss_rich_pop:
    return {0U, -2};
  shared_rich_pop:
    return {0U, -3};
  }

  static THETA_ALIGNED_NOINLINE RichSlotClaim
  try_claim_rich_pop_mc_miss_slow(RseqLaneCore& core) noexcept {
    for (int tries = 0; tries < 3; ++tries) {
      const int resolved = core.resolve_or_assign_cons_slot_slow();
      if (resolved < 0) {
        return {0U, -3};
      }
      const auto sm1 = static_cast<std::uint32_t>(resolved);
      const RichSlotClaim claim = try_claim_rich_pop_mc_once(core, sm1);
      if (claim.lane >= 0) {
        return claim;
      }
      if (claim.lane == -1) {
        if (sm1 == 0U &&
            core.high_water_prod.load(std::memory_order_acquire) <= 1U &&
            core.overflow_ops.load(std::memory_order_acquire) == 0U) {
          return {0U, -1};
        }
        return {0U, -3};
      }
      if (claim.lane == -3) {
        return try_claim_rich_mc_shared_lane(core, sm1);
      }
    }
    return {0U, -3};
  }

  static THETA_FORCE_INLINE RichSlotClaim
  try_claim_rich_pop_mc_home_rseq(RseqLaneCore& core) noexcept {
    const std::uint32_t sm1 = get_rseq_cons_slot_m1();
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

}  // namespace theta::queue::detail

#undef THETA_QUEUE_AARCH64_LDAPR

#endif  // THETA_ARCH_AARCH64
