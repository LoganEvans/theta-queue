// FILENAME: include/theta/queue/detail/backend_fallback.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <theta/queue/detail/common.hpp>

#if !THETA_ARCH_X86_64 && !THETA_ARCH_AARCH64

namespace theta::queue::detail {

struct ArchAsmBackend {
  static constexpr bool kHasRseqLanes = false;

  static THETA_FORCE_INLINE void cpu_relax() noexcept {
    ::theta::arch::cpu_relax();
  }

  static THETA_FORCE_INLINE void stlf_micro_pause() noexcept { cpu_relax(); }

  static THETA_FORCE_INLINE void polite_relax() noexcept { cpu_relax(); }

  static THETA_FORCE_INLINE void prefetch_for_write(const void* addr) noexcept {
    __builtin_prefetch(addr, 1, 3);
  }

  [[nodiscard]] static THETA_FORCE_INLINE std::int32_t current_cpu() noexcept {
    return current_cpu_os_fallback();
  }
};

}  // namespace theta::queue::detail

#endif  // !THETA_ARCH_X86_64 && !THETA_ARCH_AARCH64
