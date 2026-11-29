// FILENAME: include/theta/queue/queue_opts.hpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <theta/queue/detail/common.hpp>
#include <type_traits>

namespace theta {

// Ordering policy for multi-producer bounded queues (`MPSCQueue`, `MPMCQueue`):
// - `StrictFIFO`: Global linearizable ticket FIFO (`TurnSlotArray` ring).
// - `PerProducer`: Per-producer FIFO using 15-slot GPR SWAR CAM lanes (Linux
//   `rseq` + `MEMBARRIER_RSEQ` on `theta::arch::linux_rseq`, or 64-bit
//   thread-token SPSC lanes on `theta::arch::portable`) with `StrictFIFO`
//   overflow fallback.
enum class QueueOrder : std::uint8_t {
  StrictFIFO = 0,
  PerProducer = 1,
};

class QueueOpts {
 public:
  [[nodiscard]] constexpr std::size_t max_size() const noexcept {
    return max_size_;
  }

  constexpr QueueOpts& set_max_size(std::size_t val) noexcept {
    max_size_ = val;
    return *this;
  }

 private:
  std::size_t max_size_{kHardwareDestructiveInterferenceSize};
};

// General queue element concept supporting pointers, scalars, small/large
// trivially copyable structs, over-aligned SIMD types, and move-only objects
// (e.g., `std::unique_ptr`, `std::string`, `std::vector`).
template <typename T>
concept QueueElement = (!std::is_reference_v<T>) && (!std::is_const_v<T>) &&
                       (!std::is_volatile_v<T>) && std::move_constructible<T> &&
                       std::is_nothrow_move_constructible_v<T> &&
                       std::is_nothrow_destructible_v<T>;

}  // namespace theta
