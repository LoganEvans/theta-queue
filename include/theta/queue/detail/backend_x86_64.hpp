// FILENAME: include/theta/queue/detail/backend_x86_64.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <theta/queue/detail/common.hpp>

#if THETA_ARCH_X86_64

#if THETA_HAS_LINUX_RSEQ
#include <sys/rseq.h>
#endif

namespace theta::queue::detail {

#if THETA_HAS_LINUX_RSEQ
static_assert(offsetof(struct rseq, cpu_id) == 4,
              "Linux struct rseq::cpu_id must reside at byte offset 4.");
static_assert(offsetof(struct rseq, rseq_cs) == 8,
              "Linux struct rseq::rseq_cs must reside at byte offset 8.");
#ifdef RSEQ_SIG
static_assert(
    RSEQ_SIG == 0x53053053,
    "x86-64 RSEQ_SIG must match 0x53053053 in inline assembly abort pad.");
#endif
#endif

struct ArchBackend {
  static constexpr bool kHasRseqLanes =
      (THETA_HAS_LINUX_RSEQ != 0) && (THETA_QUEUE_SANITIZED == 0);

  static THETA_FORCE_INLINE void cpu_relax() noexcept {
    ::theta::arch::cpu_relax();
  }

  static THETA_FORCE_INLINE void polite_relax() noexcept { cpu_relax(); }

  static THETA_FORCE_INLINE void stlf_micro_pause() noexcept {
#if !defined(_WIN32)
    if constexpr (::theta::arch::kHasRedZoneStlfPause) {
      std::uint64_t dep = 0;
      // WHY ASM: (b) Missing ISA/C++ construct — deliberate misaligned partial
      // Store-Buffer forwarding reject (`-6(%rsp)` -> `-8(%rsp)`) inside the
      // x86-64 System V 128B red-zone (~15-18 cycles vs ~140-cycle Skylake /
      // Golden Cove `pause`). Pure C++ would DCE or legalize the overlap.
      asm volatile(
          "movw %w[dep], -6(%%rsp)\n\t"
          "movq -8(%%rsp), %[dep]\n\t"
          : [dep] "+r"(dep)
          :
          : "memory");
    } else {
      cpu_relax();
    }
#else
    cpu_relax();
#endif
  }

  static THETA_FORCE_INLINE void prefetch_for_write(const void* addr) noexcept {
    // WHY ASM: (b) Broken builtin lowering — without `-mprfchw` on consumer
    // TUs, Clang lowers `__builtin_prefetch(addr, 1, 3)` to Shared `prefetcht0`
    // (`I -> S -> M` double coherence upgrade, `-39%` MPMC regression) instead
    // of exclusive RFO `prefetchw` (`0f 0d /1`, architectural NOP on legacy).
    asm volatile("prefetchw (%0)" : : "r"(addr) : "memory");
  }

  static THETA_FORCE_INLINE void demote_cacheline(const void* addr) noexcept {
    // WHY ASM: (b) Missing baseline ISA construct — `cldemote` (`0f 1c /0`)
    // hints Sapphire/Emerald/Granite Rapids to push a Modified cache line from
    // private L1/L2 out to shared L3 LLC before a remote consumer's acquire
    // load arrives (converting cross-core RFO/HitM into an L3 hit; decodes as
    // a safe architectural HINT NOP `0f 1c /0` on older Intel and AMD Zen).
    asm volatile("cldemote (%0)" : : "r"(addr) : "memory");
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
    const std::ptrdiff_t rseq_off = __rseq_offset;
    const std::uint16_t* const cam_slot = &core.prod_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_t = 0;
    std::uint64_t next_t = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Linux `rseq` requires an
    // exact `[2f, 3f)` instruction window registered in `__rseq_cs` with
    // `RSEQ_SIG` (`0x53053053`) immediately preceding abort pad `4f`.
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "leaq 1b(%%rip), %[tmp]\n\t"
        "movq %[tmp], %%fs:8(%[rseq_off])\n\t"
        "2:\n\t"
        "movl %%fs:4(%[rseq_off]), %k[tmp]\n\t"
        "movzwl (%[cam_slot]), %k[chk]\n\t"
        "incl %k[tmp]\n\t"
        "cmpl %k[chk], %k[tmp]\n\t"
        "jne %l[miss_push]\n\t"
        "movq (%[lp]), %[cur_t]\n\t"
        "movq %[cur_t], %[next_t]\n\t"
        "subq 8(%[lp]), %[next_t]\n\t"
        "cmpq 24(%[lp]), %[next_t]\n\t"
        "jae %l[refresh_push]\n\t"
        "leaq 1(%[cur_t]), %[next_t]\n\t"
        "andq 32(%[lp]), %[cur_t]\n\t"
        "movq 16(%[lp]), %[tmp]\n\t"
        "movq %[val], (%[tmp], %[cur_t], 8)\n\t"
        "movq %[next_t], (%[lp])\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".long 0x53053053\n\t"
        "4:\n\t"
        "jmp 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_t] "=&r"(cur_t),
          [next_t] "=&r"(next_t)
        : [rseq_off] "r"(rseq_off), [cam_slot] "r"(cam_slot), [lp] "r"(lp),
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
    const std::ptrdiff_t rseq_off = __rseq_offset;
    const std::uint16_t* const cam_slot = &core.cons_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_h = 0;
    std::uint64_t next_h = 0;
    std::uint64_t v_out = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Hint-First consumer `rseq`
    // dequeue (`cons_exclusive` check + inline `tail_cache` refresh + single
    // `head` commit inside `[2f, 3f)`).
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "leaq 1b(%%rip), %[tmp]\n\t"
        "movq %[tmp], %%fs:8(%[rseq_off])\n\t"
        "2:\n\t"
        "movl %%fs:4(%[rseq_off]), %k[tmp]\n\t"
        "movzwl (%[cam_slot]), %k[chk]\n\t"
        "incl %k[tmp]\n\t"
        "cmpl %k[chk], %k[tmp]\n\t"
        "jne %l[miss_pop]\n\t"
        "cmpb $0, 160(%[lp])\n\t"
        "je %l[shared_pop]\n\t"
        "movq 128(%[lp]), %[cur_h]\n\t"
        "cmpq 136(%[lp]), %[cur_h]\n\t"
        "jne 7f\n\t"
        "movq (%[lp]), %[tmp]\n\t"
        "cmpq %[tmp], %[cur_h]\n\t"
        "je %l[empty_pop]\n\t"
        "movq %[tmp], 136(%[lp])\n\t"
        "7:\n\t"
        "leaq 1(%[cur_h]), %[next_h]\n\t"
        "andq 152(%[lp]), %[cur_h]\n\t"
        "movq 144(%[lp]), %[tmp]\n\t"
        "movq (%[tmp], %[cur_h], 8), %[v_out]\n\t"
        "movq %[next_h], 128(%[lp])\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".long 0x53053053\n\t"
        "4:\n\t"
        "jmp 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_h] "=&r"(cur_h),
          [next_h] "=&r"(next_h), [v_out] "=&r"(v_out)
        : [rseq_off] "r"(rseq_off), [cam_slot] "r"(cam_slot), [lp] "r"(lp)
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
    const std::ptrdiff_t rseq_off = __rseq_offset;
    const std::uint16_t* const cam_slot = &core.prod_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_t = 0;
    std::uint64_t next_t = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Hint-First `rseq` slot-index
    // reservation (64B-strided turn check + tail commit; payload constructed
    // outside `[2f, 3f)`).
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "leaq 1b(%%rip), %[tmp]\n\t"
        "movq %[tmp], %%fs:8(%[rseq_off])\n\t"
        "2:\n\t"
        "movl %%fs:4(%[rseq_off]), %k[tmp]\n\t"
        "movzwl (%[cam_slot]), %k[chk]\n\t"
        "incl %k[tmp]\n\t"
        "cmpl %k[chk], %k[tmp]\n\t"
        "jne %l[miss_rich_push]\n\t"
        "movq (%[lp]), %[cur_t]\n\t"
        "leaq (%[cur_t], %[cur_t]), %[next_t]\n\t"
        "movq %[cur_t], %[tmp]\n\t"
        "andq 32(%[lp]), %[tmp]\n\t"
        "shlq $6, %[tmp]\n\t"
        "addq 16(%[lp]), %[tmp]\n\t"
        "cmpq %[next_t], (%[tmp])\n\t"
        "jne %l[full_rich_push]\n\t"
        "leaq 1(%[cur_t]), %[next_t]\n\t"
        "movq %[next_t], (%[lp])\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".long 0x53053053\n\t"
        "4:\n\t"
        "jmp 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_t] "=&r"(cur_t),
          [next_t] "=&r"(next_t)
        : [rseq_off] "r"(rseq_off), [cam_slot] "r"(cam_slot), [lp] "r"(lp)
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
    const std::ptrdiff_t rseq_off = __rseq_offset;
    const std::uint16_t* const cam_slot = &core.cons_cam[sm1 + 1U];
    LaneMeta* const lp = &core.meta[sm1];
    std::uint64_t tmp = 0;
    std::uint64_t chk = 0;
    std::uint64_t cur_h = 0;
    std::uint64_t next_h = 0;
    // WHY ASM: (a) OS/ABI control-flow contract — Hint-First consumer `rseq`
    // slot-index claim inside `[2f, 3f)` (payload moved outside `rseq`).
    asm volatile goto(
        ".pushsection __rseq_cs, \"aw?\"\n\t"
        ".balign 32\n\t"
        "1:\n\t"
        ".long 0, 0\n\t"
        ".quad 2f, (3f - 2f), 4f\n\t"
        ".popsection\n\t"
        "6:\n\t"
        "leaq 1b(%%rip), %[tmp]\n\t"
        "movq %[tmp], %%fs:8(%[rseq_off])\n\t"
        "2:\n\t"
        "movl %%fs:4(%[rseq_off]), %k[tmp]\n\t"
        "movzwl (%[cam_slot]), %k[chk]\n\t"
        "incl %k[tmp]\n\t"
        "cmpl %k[chk], %k[tmp]\n\t"
        "jne %l[miss_rich_pop]\n\t"
        "cmpb $0, 160(%[lp])\n\t"
        "je %l[shared_rich_pop]\n\t"
        "movq 128(%[lp]), %[cur_h]\n\t"
        "leaq 1(%[cur_h], %[cur_h]), %[next_h]\n\t"
        "movq %[cur_h], %[tmp]\n\t"
        "andq 152(%[lp]), %[tmp]\n\t"
        "shlq $6, %[tmp]\n\t"
        "addq 144(%[lp]), %[tmp]\n\t"
        "cmpq %[next_h], (%[tmp])\n\t"
        "jne %l[empty_rich_pop]\n\t"
        "leaq 1(%[cur_h]), %[next_h]\n\t"
        "movq %[next_h], 128(%[lp])\n\t"
        "3:\n\t"
        ".pushsection .text.unlikely, \"ax?\"\n\t"
        ".long 0x53053053\n\t"
        "4:\n\t"
        "jmp 6b\n\t"
        ".popsection\n\t"
        : [tmp] "=&r"(tmp), [chk] "=&r"(chk), [cur_h] "=&r"(cur_h),
          [next_h] "=&r"(next_h)
        : [rseq_off] "r"(rseq_off), [cam_slot] "r"(cam_slot), [lp] "r"(lp)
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

#endif  // THETA_ARCH_X86_64
