<!-- FILENAME: README.md -->

# theta-queue

High-performance C++23 bounded and unbounded lock-free concurrent queues in `namespace theta` (`include/theta/queue.hpp` + `include/theta/queue/*.hpp`, with cold OS `futex`/`membarrier`, `rseq`, and portable thread-lane helpers compiled into `libtheta-queue.a`).

## Backend Groupings

All queue templates are parameterized over a single unified implementation and exposed under:
- **`theta::arch::linux_rseq::*`**: Linux `rseq` + `SYS_membarrier` + `SYS_futex` backend (available on Linux x86-64 and AArch64).
- **`theta::arch::portable::*`**: Pure standard ISO C++23 scalar/`std::atomic` backend (`0` inline `asm`, `0` OS syscalls; always available across all platforms and sanitizers).
- **`theta::*`**: Automatically aliases `theta::arch::linux_rseq::*` when supported, or `theta::arch::portable::*` elsewhere.

## Queue Variants

Include `<theta/queue.hpp>` (or individual headers under `<theta/queue/*.hpp>`):

### Bounded Queues
- **`theta::SPSCQueue<T, kStaticBufferSize = 0>`** (`<theta/queue/spsc_queue.hpp>`):
  Supports any static or dynamic capacity `N >= 1` (both power-of-two and non-power-of-two) with full **`capacity() == N`** usable elements via monotonic indices over a power-of-two internal ring, linear slot layout for L1D write-combining, 128B-isolated producer/consumer cache lines with local head/tail shadows, frameless 2-tier asymmetric wakeup, and bulk `try_push_bulk` / `try_pop_bulk` / zero-copy `drain`.
  > **Migration Note for `folly::ProducerConsumerQueue` Users**: `folly::ProducerConsumerQueue<T>(N)` reserves 1 sentinel slot internally and can hold only `N - 1` elements (requiring `N >= 2`). `theta::SPSCQueue<T, N>` (and `QueueOpts{}.set_max_size(N)`) follows standard STL container conventions: `capacity()` equals `N` and all `N` elements fit before full.
- **`theta::MPSCQueue<T, kStaticBufferSize = 0, kOrder = QueueOrder::StrictFIFO>`** (`<theta/queue/mpsc_queue.hpp>`):
  - `QueueOrder::StrictFIFO`: Wait-free `LOCK XADD` blocking `push()`, strictly lock-free Vyukov `CAS` `try_push()` (with up to 64-slot single-`CAS` batching in `try_push_bulk()`), 128B page-local slot bouncing, contention-gated `PREFETCHW`, and zero-RMW consumer `head_`.
  - **`theta::FastMPSCQueue<T, kStaticBufferSize = 0>`** (`QueueOrder::PerProducer`): 15-slot GPR SWAR CAM lanes (2-Tier Linux `rseq` CPU lanes on `linux_rseq`, or 64-bit monotonic thread-token SPSC lanes on `portable`), inline word commits for `<= 8B` scalars and turn-committed `RichLanePool<T>` for arbitrary/move-only payloads, deficit round-robin (`kLaneScQuantum = 64`) single-consumer draining, and `StrictFIFO` overflow fallback. `capacity()` / `per_lane_capacity()` returns the per-lane capacity `N`, while `max_capacity()` returns total multi-lane capacity (`16 * N`).
- **`theta::MPMCQueue<T, kStaticBufferSize = 0, kOrder = QueueOrder::StrictFIFO>`** (`<theta/queue/mpmc_queue.hpp>`):
  - `QueueOrder::StrictFIFO`: Wait-free `LOCK XADD` blocking `push()`/`pop()`, strictly lock-free Vyukov `CAS` `try_push()`/`try_pop()` (plus up to 64-slot single-`CAS` batching in `try_push_bulk()`/`try_pop_bulk()`), hybrid fused/separated `{turn, T}` storage, 128B page-local slot bouncing, `stlf_micro_pause` SMT-friendly backoff, and 16-way ticket-striped + work-conserving `StripedParkLot`.
  - **`theta::FastMPMCQueue<T, kStaticBufferSize = 0>`** (`QueueOrder::PerProducer`): Dual 15-slot GPR SWAR CAM lanes across both scalar and arbitrary/move-only payloads (`RichLanePool<T>`), with consumer work-stealing promotion (`capacity() == N`, `max_capacity() == 16 * N`).

### Unbounded Queues (`ElasticSlab`)
- **`theta::UnboundedQueue<T, kSingleProducer = false, kSingleConsumer = false, kLgSlab = 9>`** (`<theta/queue/unbounded_queue.hpp>`) and aliases:
  - **`theta::USPSCQueue<T, kLgSlab = 9>`**: Circular in-place 128B-isolated single-slab fast path when `depth < 2^kLgSlab`, seamlessly chaining and recycling flat slabs lock-free on deep bursts.
  - **`theta::UMPSCQueue<T, kLgSlab = 9>`**: Multi-producer `fetch_add` tickets over bounced flat slabs with a zero-RMW single-consumer reader and type-stable slab pool.
  - **`theta::UMPMCQueue<T, kLgSlab = 9>`**: Multi-producer, multi-consumer elastic slabs with type-stable pooled slab recycling (zero per-operation Hazard Pointers).

All queues support first-class batch APIs (`try_push_bulk`, `try_pop_bulk`, and zero-copy `drain`) and accept any `theta::QueueElement` type—including pointers, scalars, large or over-aligned SIMD structs, throwing copy/multi-argument constructors, and move-only objects (`std::unique_ptr`, `std::string`, non-default-constructible tasks).

## Build & Verification

```bash
nix develop
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```
