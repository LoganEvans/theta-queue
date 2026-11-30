// FILENAME: tests/queue_test.cpp
// Copyright (c) 2023-2026 Logan Evans
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <sched.h>
#include <sys/time.h>
#if defined(__linux__)
#include <linux/membarrier.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <theta/queue.hpp>
#include <thread>
#include <utility>
#include <vector>

#include "queue_odr_helper.hpp"
#include "queue_test_peer.hpp"

namespace theta {
namespace {

// ============================================================================
// Compile-time concept & constructor constraint checks
// ============================================================================
struct TooLarge {
  uint64_t a{0};
  uint64_t b{0};
};

struct Payload256 {
  std::array<uint64_t, 32> words{};
};

struct alignas(64) AlignedSimd64 {
  std::array<uint64_t, 8> lanes{};
};

// Non-default-constructible, move-only type that tracks live instances.
class TrackedMoveOnly {
 public:
  explicit TrackedMoveOnly(std::atomic<int64_t>* live, uint64_t val) noexcept
      : live_(live), val_(val) {
    if (live_ != nullptr) {
      live_->fetch_add(1, std::memory_order_relaxed);
    }
  }

  TrackedMoveOnly(TrackedMoveOnly&& other) noexcept
      : live_(std::exchange(other.live_, nullptr)),
        val_(std::exchange(other.val_, 0U)) {}

  TrackedMoveOnly& operator=(TrackedMoveOnly&& other) noexcept {
    if (this != &other) {
      if (live_ != nullptr) {
        live_->fetch_sub(1, std::memory_order_relaxed);
      }
      live_ = std::exchange(other.live_, nullptr);
      val_ = std::exchange(other.val_, 0U);
    }
    return *this;
  }

  TrackedMoveOnly(const TrackedMoveOnly&) = delete;
  TrackedMoveOnly& operator=(const TrackedMoveOnly&) = delete;

  ~TrackedMoveOnly() noexcept {
    if (live_ != nullptr) {
      live_->fetch_sub(1, std::memory_order_relaxed);
    }
  }

  [[nodiscard]] uint64_t value() const noexcept { return val_; }

 private:
  std::atomic<int64_t>* live_;
  uint64_t val_;
};

static_assert(QueueElement<uint64_t>);
static_assert(QueueElement<TooLarge>);
static_assert(QueueElement<Payload256>);
static_assert(QueueElement<AlignedSimd64>);
static_assert(QueueElement<std::unique_ptr<uint64_t>>);
static_assert(QueueElement<std::string>);
static_assert(QueueElement<TrackedMoveOnly>);
static_assert(!QueueElement<const uint64_t>);
static_assert(!QueueElement<uint64_t&>);

// Static-capacity bounded queues must reject `QueueOpts` at compile time.
static_assert(std::constructible_from<SPSCQueue<uint64_t>, QueueOpts>);
static_assert(!std::constructible_from<SPSCQueue<uint64_t, 16>, QueueOpts>);
static_assert(std::constructible_from<MPSCQueue<uint64_t>, QueueOpts>);
static_assert(!std::constructible_from<MPSCQueue<uint64_t, 16>, QueueOpts>);
static_assert(std::constructible_from<FastMPSCQueue<uint64_t>, QueueOpts>);
static_assert(!std::constructible_from<FastMPSCQueue<uint64_t, 16>, QueueOpts>);
static_assert(std::constructible_from<MPMCQueue<uint64_t>, QueueOpts>);
static_assert(!std::constructible_from<MPMCQueue<uint64_t, 16>, QueueOpts>);
static_assert(std::constructible_from<FastMPMCQueue<uint64_t>, QueueOpts>);
static_assert(!std::constructible_from<FastMPMCQueue<uint64_t, 16>, QueueOpts>);
static_assert(!std::constructible_from<arch::portable::SPSCQueue<uint64_t, 5>,
                                       QueueOpts>);
static_assert(!std::constructible_from<
              arch::portable::FastMPMCQueue<uint64_t, 16>, QueueOpts>);

// ============================================================================
// Typed Single-Threaded FIFO + Wraparound Tests Across All Bounded Queues
// ============================================================================
template <typename Q>
class BoundedFifoTests : public ::testing::Test {
 public:
  static Q make_uut(QueueOpts opts = QueueOpts{}) {
    if constexpr (std::constructible_from<Q, QueueOpts>) {
      return Q{opts};
    } else {
      (void)opts;
      return Q{};
    }
  }
};

using AllBoundedQueueTypes =
    ::testing::Types<SPSCQueue<uint64_t*>, SPSCQueue<uint64_t*, 32>,
                     MPSCQueue<uint64_t*>, MPSCQueue<uint64_t*, 32>,
                     MPSCQueue<uint64_t*, 512>, FastMPSCQueue<uint64_t*>,
                     FastMPSCQueue<uint64_t*, 32>, MPMCQueue<uint64_t*>,
                     MPMCQueue<uint64_t*, 32>, MPMCQueue<uint64_t*, 512>,
                     FastMPMCQueue<uint64_t*>, FastMPMCQueue<uint64_t*, 32>>;
TYPED_TEST_SUITE(BoundedFifoTests, AllBoundedQueueTypes);

TYPED_TEST(BoundedFifoTests, TryPushPopFifo) {
  constexpr std::size_t kSize = 10;
  std::array<uint64_t, kSize> storage{};
  auto queue = this->make_uut();

  for (std::size_t i = 0; i < kSize; ++i) {
    storage[i] = 100 + i;
    EXPECT_EQ(queue.size(), i);
    ASSERT_TRUE(queue.try_push(&storage[i]));
  }

  uint64_t expected = 100;
  std::size_t expected_size = kSize;
  while (queue.size() > 0) {
    EXPECT_EQ(queue.size(), expected_size--);
    const auto v = queue.try_pop();
    if (!v.has_value()) {
      FAIL() << "Expected item in queue";
    }
    EXPECT_EQ(**v, expected++);
  }
  EXPECT_EQ(expected, 110U);
  EXPECT_FALSE(queue.try_pop().has_value());
}

TYPED_TEST(BoundedFifoTests, TryPushFullAndWraparound) {
  constexpr std::size_t kRequestedSize = 32;
  auto queue = this->make_uut(QueueOpts{}.set_max_size(kRequestedSize));
  const std::size_t cap = queue.capacity();
  ASSERT_GE(cap, 31U);
  std::vector<uint64_t> storage(cap, 0);
  uint64_t extra = 1000;
  uint64_t single = 2000;

  for (int rev = 0; rev < 32; ++rev) {
    for (std::size_t i = 0; i < cap; ++i) {
      storage[i] = 100 + i;
      EXPECT_EQ(queue.size(), i);
      ASSERT_TRUE(queue.try_push(&storage[i]));
    }

    EXPECT_EQ(queue.size(), cap);
    EXPECT_FALSE(queue.try_push(&extra));

    uint64_t expected = 100;
    std::size_t expected_size = cap;
    while (true) {
      const auto v = queue.try_pop();
      if (!v.has_value()) {
        break;
      }
      EXPECT_EQ(queue.size(), --expected_size);
      EXPECT_EQ(**v, expected++);
    }

    EXPECT_EQ(expected_size, 0U);
    EXPECT_EQ(queue.size(), 0U);

    ASSERT_TRUE(queue.try_push(&single));
    const auto popped = queue.try_pop();
    if (!popped.has_value()) {
      FAIL() << "Expected single item";
    }
    EXPECT_EQ(**popped, 2000U);
    EXPECT_FALSE(queue.try_pop().has_value());
  }
}

// ============================================================================
// Multi-Producer / Multi-Consumer Stress Tests
// ============================================================================
template <typename Q>
class MpmcTryStressTests : public ::testing::Test {
 public:
  static Q make_uut(QueueOpts opts = QueueOpts{}) {
    if constexpr (std::constructible_from<Q, QueueOpts>) {
      return Q{opts};
    } else {
      (void)opts;
      return Q{};
    }
  }
};

using MpmcQueueTypes =
    ::testing::Types<MPMCQueue<uint64_t*>, MPMCQueue<uint64_t*, 32>,
                     MPMCQueue<uint64_t*, 512>, FastMPMCQueue<uint64_t*>,
                     FastMPMCQueue<uint64_t*, 32>>;
TYPED_TEST_SUITE(MpmcTryStressTests, MpmcQueueTypes);

TYPED_TEST(MpmcTryStressTests, MultithreadedTryStress) {
  constexpr uint64_t kPushesPerThread = arch::kTsanEnabled ? 10'000 : 50'000;
  constexpr std::size_t kNumThreads = 4;
  std::array<std::thread, kNumThreads> threads;
  std::array<std::atomic<uint64_t>, kNumThreads> sums{};

  auto queue = this->make_uut(QueueOpts{}.set_max_size(32));

  for (std::size_t tx = 0; tx < kNumThreads; ++tx) {
    threads[tx] = std::thread([&, tx]() {
      std::mt19937_64 gen(tx + 1);
      std::uniform_real_distribution<double> unif(0.0, 1.0);

      uint64_t sum = 0;
      uint64_t num_pushes = 0;

      while (num_pushes < kPushesPerThread) {
        if (unif(gen) < 0.5) {
          if (auto v = queue.try_pop(); v.has_value()) {
            sum += **v;
            delete *v;
          }
        } else {
          auto* v = new uint64_t{num_pushes++};
          while (!queue.try_push(v)) {
            if (auto other = queue.try_pop(); other.has_value()) {
              sum += **other;
              delete *other;
            }
          }
        }
      }

      sums[tx].store(sum, std::memory_order_relaxed);
    });
  }

  uint64_t total_sum = 0;
  for (std::size_t tx = 0; tx < kNumThreads; ++tx) {
    threads[tx].join();
    total_sum += sums[tx].load(std::memory_order_relaxed);
  }

  while (auto v = queue.try_pop()) {
    total_sum += **v;
    delete *v;
  }

  EXPECT_EQ(total_sum,
            kNumThreads * kPushesPerThread * (kPushesPerThread - 1) / 2);
}

TEST(SPSCQueueTest, MultithreadedExactFifoAndBlocking) {
  constexpr uint64_t kCount = arch::kTsanEnabled ? 40'000 : 200'000;
  SPSCQueue<uint64_t, 64> queue{};
  EXPECT_EQ(queue.capacity(), 64U);

  std::thread prod([&]() {
    for (uint64_t i = 0; i < kCount; ++i) {
      queue.push(i);
    }
  });

  std::thread cons([&]() {
    for (uint64_t expected = 0; expected < kCount; ++expected) {
      const uint64_t got = queue.pop();
      ASSERT_EQ(got, expected);
    }
  });

  prod.join();
  cons.join();
  EXPECT_TRUE(queue.empty());
}

TEST(MPMCQueueTest, BlockingPushPopAndSizeUnderWaiters) {
  MPMCQueue<uint64_t> queue{QueueOpts{}.set_max_size(4)};
  EXPECT_EQ(queue.capacity(), 4U);

  std::atomic<bool> consumer_entered{false};
  uint64_t popped_value = 999;

  std::thread consumer([&]() {
    consumer_entered.store(true, std::memory_order_release);
    popped_value = queue.pop();
  });

  while (!consumer_entered.load(std::memory_order::acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  EXPECT_EQ(queue.size(), 0U);
  EXPECT_FALSE(queue.try_pop().has_value());

  queue.push(0U);
  consumer.join();
  EXPECT_EQ(popped_value, 0U);

  for (uint64_t i = 1; i <= 4; ++i) {
    ASSERT_TRUE(queue.try_push(i));
  }
  EXPECT_FALSE(queue.try_push(5U));

  std::atomic<bool> producer_finished{false};
  std::thread producer([&]() {
    queue.push(5U);
    producer_finished.store(true, std::memory_order_release);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  EXPECT_FALSE(producer_finished.load(std::memory_order::acquire));

  EXPECT_EQ(queue.pop(), 1U);
  producer.join();
  EXPECT_TRUE(producer_finished.load(std::memory_order::acquire));

  EXPECT_EQ(queue.pop(), 2U);
  EXPECT_EQ(queue.pop(), 3U);
  EXPECT_EQ(queue.pop(), 4U);
  EXPECT_EQ(queue.pop(), 5U);
  EXPECT_EQ(queue.size(), 0U);
}

TEST(MPMCQueueTest, BlockingMultithreadedExactConservation) {
  constexpr std::size_t kProducers = 4;
  constexpr std::size_t kConsumers = 4;
  constexpr std::size_t kItemsPerProducer = 12000;
  constexpr std::size_t kTotalItems = kProducers * kItemsPerProducer;

  MPMCQueue<uint32_t, 16> queue{};
  std::vector<std::atomic<uint32_t>> seen(kTotalItems);
  for (auto& s : seen) {
    s.store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> consumers;
  consumers.reserve(kConsumers);
  for (std::size_t c = 0; c < kConsumers; ++c) {
    consumers.emplace_back([&]() {
      for (std::size_t i = 0; i < kItemsPerProducer; ++i) {
        const uint32_t id = queue.pop();
        ASSERT_LT(id, kTotalItems);
        seen[id].fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (std::size_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      const auto base = static_cast<uint32_t>(p * kItemsPerProducer);
      for (uint32_t i = 0; i < kItemsPerProducer; ++i) {
        queue.push(base + i);
      }
    });
  }

  for (auto& t : producers) {
    t.join();
  }
  for (auto& t : consumers) {
    t.join();
  }

  for (std::size_t i = 0; i < kTotalItems; ++i) {
    ASSERT_EQ(seen[i].load(std::memory_order_relaxed), 1U)
        << "Item " << i << " was lost or duplicated";
  }
}

TEST(MPSCQueueTest, MultiProducerSingleConsumerCountReporting) {
  constexpr std::size_t kProducers = 4;
  constexpr uint64_t kItemsPerProducer = 8000;
  constexpr uint64_t kTotalItems = kProducers * kItemsPerProducer;

  MPSCQueue<uint64_t> queue{QueueOpts{}.set_max_size(64)};
  EXPECT_EQ(queue.capacity(), 64U);

  // Zero values are now supported cleanly in MPSCQueue too.
  std::size_t reported_size = 0;
  ASSERT_TRUE(queue.try_push(0U, &reported_size));
  EXPECT_EQ(reported_size, 1U);
  ASSERT_EQ(queue.try_pop(), std::optional<uint64_t>{0U});

  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (std::size_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      const uint64_t base = p * kItemsPerProducer;
      for (uint64_t i = 0; i < kItemsPerProducer; ++i) {
        while (!queue.try_push(base + i)) {
          std::this_thread::yield();
        }
      }
    });
  }

  std::vector<uint8_t> seen(kTotalItems, 0);
  uint64_t popped_count = 0;
  while (popped_count < kTotalItems) {
    if (auto item = queue.try_pop(); item.has_value()) {
      ASSERT_LT(*item, kTotalItems);
      ++seen[*item];
      ++popped_count;
    } else {
      std::this_thread::yield();
    }
  }

  for (auto& t : producers) {
    t.join();
  }

  for (uint64_t id = 0; id < kTotalItems; ++id) {
    ASSERT_EQ(seen[id], 1U);
  }
}

// ============================================================================
// Unbounded Queue Suite (`USPSCQueue`, `UMPSCQueue`, `UMPMCQueue`)
// ============================================================================
template <typename Q>
class UnboundedBasicTests : public ::testing::Test {};

// Use small `kLgSlab = 4` (16 items/slab) to exercise circular wrap, slab
// chaining, and slab pool recycling heavily.
using AllUnboundedTypes =
    ::testing::Types<USPSCQueue<uint64_t, 4>, UMPSCQueue<uint64_t, 4>,
                     UMPMCQueue<uint64_t, 4>, UnboundedQueue<uint64_t>>;
TYPED_TEST_SUITE(UnboundedBasicTests, AllUnboundedTypes);

TYPED_TEST(UnboundedBasicTests, ShallowAndDeepBurstFifo) {
  TypeParam q;
  EXPECT_TRUE(q.empty());
  EXPECT_EQ(q.size(), 0U);

  uint64_t next_in = 0;
  uint64_t next_out = 0;

  for (const std::size_t burst : {5UZ, 16UZ, 17UZ, 4096UZ, 9UZ, 500UZ}) {
    for (std::size_t i = 0; i < burst; ++i) {
      q.push(next_in++);
    }
    EXPECT_FALSE(q.empty());

    for (std::size_t i = 0; i < burst / 2U; ++i) {
      const auto v = q.try_pop();
      if (!v.has_value()) {
        FAIL() << "Expected item during partial drain";
      }
      ASSERT_EQ(*v, next_out++);
    }
  }

  while (const auto v = q.try_pop()) {
    ASSERT_EQ(*v, next_out++);
  }
  EXPECT_EQ(next_out, next_in);
  EXPECT_TRUE(q.empty());
  EXPECT_EQ(q.size(), 0U);
}

template <typename Q>
concept HasRawUnboundedBulkPush =
    requires(Q& q, const std::uint64_t* first, std::size_t count) {
      q.try_push_bulk(first, count);
    };

static_assert(!HasRawUnboundedBulkPush<USPSCQueue<std::uint64_t>>);
static_assert(!HasRawUnboundedBulkPush<UMPSCQueue<std::uint64_t>>);
static_assert(!HasRawUnboundedBulkPush<UMPMCQueue<std::uint64_t>>);
static_assert(
    !HasRawUnboundedBulkPush<UnboundedQueue<std::uint64_t, true, false>>);

TEST(UnboundedQueueTest, BoundedBulkInputsCrossSlabs) {
  auto verify = []<typename Q>() {
    Q q;
    const std::array<std::uint64_t, 3> first{0U, 1U, 2U};
    ASSERT_EQ(q.try_push_bulk(std::span<const std::uint64_t>{first}), 3U);
    ASSERT_EQ(q.try_push_bulk(std::views::iota(std::uint64_t{3},
                                              std::uint64_t{13})),
              10U);
    for (std::uint64_t i = 0; i < 13U; ++i) {
      ASSERT_EQ(q.try_pop(), std::optional<std::uint64_t>{i});
    }
    EXPECT_FALSE(q.try_pop().has_value());
  };
  verify.template operator()<USPSCQueue<std::uint64_t, 2>>();
  verify.template operator()<UMPSCQueue<std::uint64_t, 2>>();
  verify.template operator()<UnboundedQueue<std::uint64_t, true, false, 2>>();
  verify.template operator()<UMPMCQueue<std::uint64_t, 2>>();
}

TEST(UnboundedQueueTest, StaleRetirementCannotAdvanceReusedSlab) {
  using Peer = queue::detail::QueueTestPeer;
  UMPMCQueue<std::uint64_t, 2> q;
  for (std::uint64_t i = 0; i < 13U; ++i) {
    q.push(i);
  }
  auto* const old_head = Peer::unbounded_head_slab(q);
  auto* const old_next = old_head->next.load(std::memory_order_acquire);
  const std::uint64_t old_id = old_head->slab_id.load(std::memory_order_acquire);
  ASSERT_NE(old_next, nullptr);

  for (std::uint64_t i = 0; i < 12U; ++i) {
    ASSERT_EQ(q.try_pop(), std::optional<std::uint64_t>{i});
  }
  for (std::uint64_t i = 13U; i < 19U; ++i) {
    q.push(i);
  }
  {
    // Leave the recycled slab without a linked successor after its last push.
    const queue::detail::ColdSpinGuard guard(Peer::unbounded_grow_lock(q));
    q.push(19U);
  }
  for (std::uint64_t i = 12U; i < 20U; ++i) {
    ASSERT_EQ(q.try_pop(), std::optional<std::uint64_t>{i});
  }

  ASSERT_EQ(Peer::unbounded_head_slab(q), old_head);
  ASSERT_EQ(old_head->slab_id.load(std::memory_order_acquire), 4U);
  ASSERT_TRUE(Peer::unbounded_retirement_ready(q));

  // Resume a helper after its old link read. The ready flags now match
  // again, so the generation claim must reject the saved successor.
  EXPECT_FALSE(Peer::unbounded_try_advance_head(q, old_head, old_next, old_id));
  ASSERT_EQ(Peer::unbounded_head_slab(q), old_head);
  ASSERT_EQ(old_head->slab_id.load(std::memory_order_acquire), 4U);

  q.push(20U);
  EXPECT_EQ(q.try_pop(), std::optional<std::uint64_t>{20U});
  EXPECT_NE(Peer::unbounded_head_slab(q), old_head);
}

TEST(UnboundedQueueTest, ReservedTicketLookupRetriesConsecutiveRetiredHeads) {
  using Peer = queue::detail::QueueTestPeer;
  constexpr std::uint64_t kSlabSize = 4U;
  constexpr std::uint64_t kReservedTicket = 3U * kSlabSize;
  UMPMCQueue<std::uint64_t, 2> q;
  for (std::uint64_t i = 0; i < kReservedTicket; ++i) {
    q.push(i);
  }

  std::uint64_t consumed = 0;
  const bool published = Peer::unbounded_publish_reserved(
      q, kReservedTicket, [&]() noexcept {
        if (consumed < kReservedTicket) {
          auto* const observed = Peer::unbounded_head_slab(q);
          // Retire the observed head before lookup reads its generation.
          for (std::uint64_t i = 0; i < kSlabSize; ++i) {
            EXPECT_EQ(q.try_pop(), std::optional<std::uint64_t>{consumed});
            ++consumed;
          }
          EXPECT_NE(Peer::unbounded_head_slab(q), observed);
        }
      });
  ASSERT_TRUE(published);
  EXPECT_EQ(consumed, kReservedTicket);
  EXPECT_EQ(q.try_pop(), std::optional<std::uint64_t>{kReservedTicket});
  EXPECT_FALSE(q.try_pop().has_value());
}

TEST(UnboundedQueueTest, ConsumersRetireSuccessorsWhilePoolIsLocked) {
  using Peer = queue::detail::QueueTestPeer;
  UMPMCQueue<std::uint64_t, 2> q;
  for (std::uint64_t i = 0; i < 9U; ++i) {
    q.push(i);
  }

  std::promise<void> done;
  auto finished = done.get_future();
  std::thread consumer;
  {
    const queue::detail::ColdSpinGuard guard(Peer::unbounded_pool_lock(q));
    consumer = std::thread([&] {
      for (std::uint64_t i = 0; i < 8U; ++i) {
        EXPECT_EQ(q.try_pop(), std::optional<std::uint64_t>{i});
      }
      EXPECT_EQ(Peer::unbounded_head_slab(q)->slab_id.load(
                    std::memory_order_acquire),
                2U);
      done.set_value();
    });
    EXPECT_EQ(finished.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
  }
  consumer.join();
  EXPECT_EQ(q.try_pop(), std::optional<std::uint64_t>{8U});
}

struct UnboundedMoveOnlyWord {
  std::uint64_t value;

  explicit UnboundedMoveOnlyWord(std::uint64_t v) noexcept : value(v) {}
  UnboundedMoveOnlyWord() = delete;
  UnboundedMoveOnlyWord(const UnboundedMoveOnlyWord&) = delete;
  UnboundedMoveOnlyWord(UnboundedMoveOnlyWord&&) noexcept = default;
  UnboundedMoveOnlyWord& operator=(const UnboundedMoveOnlyWord&) = delete;
  UnboundedMoveOnlyWord& operator=(UnboundedMoveOnlyWord&&) = delete;
};

static_assert(QueueElement<UnboundedMoveOnlyWord>);
static_assert(sizeof(UnboundedMoveOnlyWord) == 8U);

TEST(UnboundedQueueTest, BlockingPopConstructsNonAssignableWord) {
  using Peer = queue::detail::QueueTestPeer;
  auto verify = []<typename Q>() {
    Q q;
    std::uint64_t value = 0;
    std::thread consumer([&] { value = q.pop().value; });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (Peer::unbounded_blocking_mode(q) == 0U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    EXPECT_NE(Peer::unbounded_blocking_mode(q), 0U);
    q.emplace(std::uint64_t{42});
    consumer.join();
    EXPECT_EQ(value, 42U);
  };
  verify.template operator()<USPSCQueue<UnboundedMoveOnlyWord, 2>>();
  verify.template operator()<UMPSCQueue<UnboundedMoveOnlyWord, 2>>();
  verify.template operator()<
      UnboundedQueue<UnboundedMoveOnlyWord, true, false, 2>>();
  verify.template operator()<UMPMCQueue<UnboundedMoveOnlyWord, 2>>();
}

TEST(UnboundedQueueTest, USPSC_CrossThreadExactOrderAndBlocking) {
  constexpr uint64_t kTotal = arch::kTsanEnabled ? 40'000 : 250'000;
  USPSCQueue<uint64_t, 5> q;  // 32-item slabs

  std::thread cons([&]() {
    for (uint64_t expected = 0; expected < kTotal; ++expected) {
      ASSERT_EQ(q.pop(), expected);
    }
  });

  std::thread prod([&]() {
    for (uint64_t i = 0; i < kTotal; ++i) {
      q.push(i);
    }
  });

  prod.join();
  cons.join();
  EXPECT_TRUE(q.empty());
}

TEST(UnboundedQueueTest, UMPSC_MultiProducerSingleConsumerConservation) {
  constexpr std::size_t kProducers = 4;
  constexpr uint64_t kPerProducer = arch::kTsanEnabled ? 8'000 : 30'000;
  constexpr uint64_t kTotal = kProducers * kPerProducer;

  UMPSCQueue<uint64_t, 5> q;
  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (std::size_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      const uint64_t base = p * kPerProducer;
      for (uint64_t i = 0; i < kPerProducer; ++i) {
        q.push(base + i);
      }
    });
  }

  std::vector<uint8_t> seen(kTotal, 0);
  for (uint64_t i = 0; i < kTotal; ++i) {
    const uint64_t id = q.pop();
    ASSERT_LT(id, kTotal);
    ++seen[id];
  }

  for (auto& t : producers) {
    t.join();
  }
  for (uint64_t i = 0; i < kTotal; ++i) {
    ASSERT_EQ(seen[i], 1U);
  }
  EXPECT_TRUE(q.empty());
}

TEST(UnboundedQueueTest, UMPMC_MultithreadedExactConservation) {
  constexpr std::size_t kProducers = 4;
  constexpr std::size_t kConsumers = 4;
  constexpr uint64_t kPerThread = arch::kTsanEnabled ? 8'000 : 25'000;
  constexpr uint64_t kTotal = kProducers * kPerThread;

  UMPMCQueue<uint64_t, 5> q;  // 32-slot slabs force rapid slab recycling
  std::vector<std::atomic<uint32_t>> seen(kTotal);
  for (auto& s : seen) {
    s.store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> consumers;
  consumers.reserve(kConsumers);
  for (std::size_t c = 0; c < kConsumers; ++c) {
    consumers.emplace_back([&]() {
      for (uint64_t i = 0; i < kPerThread; ++i) {
        const uint64_t id = q.pop();
        ASSERT_LT(id, kTotal);
        seen[id].fetch_add(1U, std::memory_order_relaxed);
      }
    });
  }

  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (std::size_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      const uint64_t base = p * kPerThread;
      for (uint64_t i = 0; i < kPerThread; ++i) {
        q.push(base + i);
      }
    });
  }

  for (auto& t : producers) {
    t.join();
  }
  for (auto& t : consumers) {
    t.join();
  }

  for (uint64_t i = 0; i < kTotal; ++i) {
    ASSERT_EQ(seen[i].load(std::memory_order_relaxed), 1U);
  }
  EXPECT_TRUE(q.empty());
}

// ============================================================================
// Rich Payload Tests: Move-Only Lifetime Tracking, 256B Structs & 64B Alignment
// ============================================================================
template <typename Q>
void verify_move_only_lifetime() {
  std::atomic<int64_t> live{0};
  {
    Q q;
    for (uint64_t i = 1; i <= 20; ++i) {
      q.emplace(&live, i);
    }
    EXPECT_EQ(live.load(), 20);

    for (uint64_t i = 1; i <= 12; ++i) {
      const auto popped = q.try_pop();
      if (!popped.has_value()) {
        FAIL() << "Expected TrackedMoveOnly item";
      }
      EXPECT_EQ(popped->value(), i);
    }
    EXPECT_EQ(live.load(), 8);
  }
  EXPECT_EQ(live.load(), 0);
}

TEST(RichPayloadTest, MoveOnlyNoDefaultAndDestructorCleanupOnDestroy) {
  verify_move_only_lifetime<SPSCQueue<TrackedMoveOnly, 32>>();
  verify_move_only_lifetime<MPSCQueue<TrackedMoveOnly, 32>>();
  verify_move_only_lifetime<FastMPSCQueue<TrackedMoveOnly, 32>>();
  verify_move_only_lifetime<MPMCQueue<TrackedMoveOnly, 32>>();
  verify_move_only_lifetime<FastMPMCQueue<TrackedMoveOnly, 32>>();
  verify_move_only_lifetime<USPSCQueue<TrackedMoveOnly, 3>>();
  verify_move_only_lifetime<UMPSCQueue<TrackedMoveOnly, 3>>();
  verify_move_only_lifetime<UMPMCQueue<TrackedMoveOnly, 3>>();
}

TEST(RichPayloadTest, LargeAndOverAlignedPayloads) {
  MPMCQueue<Payload256, 16> large_mpmc;
  FastMPSCQueue<Payload256, 16> large_fmpsc;
  FastMPMCQueue<Payload256, 16> large_fmpmc;
  UMPMCQueue<Payload256, 4> large_umpmc;
  SPSCQueue<AlignedSimd64, 16> simd_spsc;
  MPMCQueue<AlignedSimd64, 16> simd_mpmc;
  FastMPMCQueue<AlignedSimd64, 16> simd_fmpmc;
  UMPMCQueue<AlignedSimd64, 4> simd_umpmc;

  for (uint64_t i = 1; i <= 12; ++i) {
    Payload256 p{};
    p.words[0] = i;
    p.words[31] = i * 100U;
    ASSERT_TRUE(large_mpmc.try_push(p));
    ASSERT_TRUE(large_fmpsc.try_push(p));
    ASSERT_TRUE(large_fmpmc.try_push(p));
    large_umpmc.push(p);

    AlignedSimd64 a{};
    a.lanes[0] = i;
    a.lanes[7] = i * 7U;
    ASSERT_TRUE(simd_spsc.try_push(a));
    ASSERT_TRUE(simd_mpmc.try_push(a));
    ASSERT_TRUE(simd_fmpmc.try_push(a));
    simd_umpmc.push(a);
  }

  for (uint64_t i = 1; i <= 12; ++i) {
    const auto p1 = large_mpmc.pop();
    const auto pf1 = large_fmpsc.pop();
    const auto pf2 = large_fmpmc.pop();
    const auto p2 = large_umpmc.pop();
    EXPECT_EQ(p1.words[0], i);
    EXPECT_EQ(p1.words[31], i * 100U);
    EXPECT_EQ(pf1.words[0], i);
    EXPECT_EQ(pf1.words[31], i * 100U);
    EXPECT_EQ(pf2.words[0], i);
    EXPECT_EQ(pf2.words[31], i * 100U);
    EXPECT_EQ(p2.words[0], i);
    EXPECT_EQ(p2.words[31], i * 100U);

    const auto a1 = simd_spsc.pop();
    const auto a2 = simd_mpmc.pop();
    const auto af = simd_fmpmc.pop();
    const auto a3 = simd_umpmc.pop();
    EXPECT_EQ(a1.lanes[7], i * 7U);
    EXPECT_EQ(a2.lanes[7], i * 7U);
    EXPECT_EQ(af.lanes[7], i * 7U);
    EXPECT_EQ(a3.lanes[7], i * 7U);
  }

  // Verify failed `try_push(std::move(item))` preserves `item` unconsumed and
  // oversubscribed 10P + 4C `TrackedMoveOnly` maintains exact live count = 0.
  std::atomic<int64_t> live{0};
  {
    FastMPMCQueue<TrackedMoveOnly, 4> small_q;
    for (uint64_t i = 1; i <= 4; ++i) {
      ASSERT_TRUE(small_q.try_push(TrackedMoveOnly{&live, i}));
    }
    TrackedMoveOnly extra{&live, 999U};
    EXPECT_FALSE(small_q.try_push(std::move(extra)));
    EXPECT_EQ(extra.value(), 999U);
    EXPECT_EQ(live.load(), 5);
  }
  EXPECT_EQ(live.load(), 0);

  {
    constexpr std::size_t kProd = 10;
    constexpr std::size_t kCons = 4;
    constexpr uint64_t kPerProd = arch::kTsanEnabled ? 500 : 2'000;
    constexpr uint64_t kTotal = kProd * kPerProd;
    FastMPMCQueue<TrackedMoveOnly, 64> rich_q;
    std::atomic<uint64_t> popped_sum{0};

    std::vector<std::thread> consumers;
    consumers.reserve(kCons);
    for (std::size_t c = 0; c < kCons; ++c) {
      consumers.emplace_back([&, c]() {
        const uint64_t quota =
            (kTotal / kCons) + (c == 0 ? (kTotal % kCons) : 0U);
        uint64_t s = 0;
        for (uint64_t i = 0; i < quota; ++i) {
          const auto item = rich_q.pop();
          s += item.value();
        }
        popped_sum.fetch_add(s, std::memory_order_relaxed);
      });
    }

    std::vector<std::thread> producers;
    producers.reserve(kProd);
    for (std::size_t p = 0; p < kProd; ++p) {
      producers.emplace_back([&, p]() {
        const uint64_t base = p * kPerProd + 1U;
        for (uint64_t i = 0; i < kPerProd; ++i) {
          rich_q.emplace(&live, base + i);
        }
      });
    }

    for (auto& t : producers) {
      t.join();
    }
    for (auto& t : consumers) {
      t.join();
    }
    EXPECT_EQ(popped_sum.load(), (kTotal * (kTotal + 1U)) / 2U);
    EXPECT_TRUE(rich_q.empty());
  }
  EXPECT_EQ(live.load(), 0);
}

// ============================================================================
// 2 kHz SIGPROF Preemption Storm Across Bounded & Unbounded MPMC
// ============================================================================
void sigprof_preempt_handler(int /*signo*/) {
  const int saved_errno = errno;
  sched_yield();
  errno = saved_errno;
}

TEST(MPMCQueueTest, PreemptionStormStress) {
  struct sigaction sa{};
  struct sigaction old_sa{};
  sa.sa_handler = sigprof_preempt_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART;
  ASSERT_EQ(sigaction(SIGPROF, &sa, &old_sa), 0);

  itimerval timer{};
  timer.it_interval.tv_sec = 0;
  timer.it_interval.tv_usec = 500;  // 2 kHz preemption storm
  timer.it_value = timer.it_interval;
  ASSERT_EQ(setitimer(ITIMER_PROF, &timer, nullptr), 0);

  constexpr std::size_t kPairs = 4;
  constexpr uint64_t kOpsPerThread = 5000;
  MPMCQueue<uint64_t, 8> bounded_q{};
  MPMCQueue<uint64_t, 512> hybrid_q{};
  FastMPMCQueue<uint64_t, 64> rseq_q{};
  UMPMCQueue<uint64_t, 3> unbounded_q{};
  std::atomic<uint64_t> sum_pushed{0};
  std::atomic<uint64_t> sum_popped_b{0};
  std::atomic<uint64_t> sum_popped_h{0};
  std::atomic<uint64_t> sum_popped_r{0};
  std::atomic<uint64_t> sum_popped_u{0};

  std::vector<std::thread> threads;
  threads.reserve(kPairs * 2);
  for (std::size_t i = 0; i < kPairs; ++i) {
    threads.emplace_back([&, i]() {
      uint64_t local_sum = 0;
      const uint64_t base = i * kOpsPerThread + 1;
      for (uint64_t k = 0; k < kOpsPerThread; ++k) {
        const uint64_t v = base + k;
        bounded_q.push(v);
        hybrid_q.push(v);
        rseq_q.push(v);
        unbounded_q.push(v);
        local_sum += v;
      }
      sum_pushed.fetch_add(local_sum, std::memory_order_relaxed);
    });
    threads.emplace_back([&]() {
      uint64_t local_b = 0;
      uint64_t local_h = 0;
      uint64_t local_r = 0;
      uint64_t local_u = 0;
      for (uint64_t k = 0; k < kOpsPerThread; ++k) {
        local_b += bounded_q.pop();
        local_h += hybrid_q.pop();
        local_r += rseq_q.pop();
        local_u += unbounded_q.pop();
      }
      sum_popped_b.fetch_add(local_b, std::memory_order_relaxed);
      sum_popped_h.fetch_add(local_h, std::memory_order_relaxed);
      sum_popped_r.fetch_add(local_r, std::memory_order_relaxed);
      sum_popped_u.fetch_add(local_u, std::memory_order_relaxed);
    });
  }

  for (auto& t : threads) {
    t.join();
  }

  const itimerval stop_timer{};
  EXPECT_EQ(setitimer(ITIMER_PROF, &stop_timer, nullptr), 0);
  EXPECT_EQ(sigaction(SIGPROF, &old_sa, nullptr), 0);

  EXPECT_EQ(sum_pushed.load(), sum_popped_b.load());
  EXPECT_EQ(sum_pushed.load(), sum_popped_h.load());
  EXPECT_EQ(sum_pushed.load(), sum_popped_r.load());
  EXPECT_EQ(sum_pushed.load(), sum_popped_u.load());
  EXPECT_EQ(bounded_q.size(), 0U);
  EXPECT_EQ(hybrid_q.size(), 0U);
  EXPECT_EQ(rseq_q.size(), 0U);
  EXPECT_EQ(unbounded_q.size(), 0U);
}

// ============================================================================
// 2-Tier `rseq` + 15-Slot GPR SWAR CAM Overflow & Phase Migration Tests
// ============================================================================
TEST(FastRseqQueueTest, Overflow10ProducersAndPhaseMigration) {
  constexpr std::size_t kProducers = 10;
  constexpr uint64_t kPerProducer = arch::kTsanEnabled ? 3'000 : 12'000;
  constexpr uint64_t kTotal = kProducers * kPerProducer;

  FastMPSCQueue<uint64_t, 256> mpsc{};
  FastMPMCQueue<uint64_t, 256> mpmc{};
  std::atomic<uint64_t> mpsc_sum{0};
  std::atomic<uint64_t> mpmc_sum{0};

  std::thread mpsc_cons([&]() {
    uint64_t local = 0;
    uint64_t count = 0;
    while (count < kTotal) {
      local += mpsc.pop();
      ++count;
    }
    mpsc_sum.store(local, std::memory_order_relaxed);
  });

  constexpr std::size_t kMpmcCons = 4;
  std::vector<std::thread> mpmc_consumers;
  mpmc_consumers.reserve(kMpmcCons);
  for (std::size_t c = 0; c < kMpmcCons; ++c) {
    mpmc_consumers.emplace_back([&, c]() {
      const uint64_t quota =
          (kTotal / kMpmcCons) + (c == 0 ? (kTotal % kMpmcCons) : 0U);
      uint64_t local = 0;
      for (uint64_t i = 0; i < quota; ++i) {
        local += mpmc.pop();
      }
      mpmc_sum.fetch_add(local, std::memory_order_relaxed);
    });
  }

  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (std::size_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      const uint64_t base = p * kPerProducer + 1U;
      for (uint64_t i = 0; i < kPerProducer; ++i) {
        mpsc.push(base + i);
        mpmc.push(base + i);
      }
    });
  }

  for (auto& t : producers) {
    t.join();
  }
  mpsc_cons.join();
  for (auto& t : mpmc_consumers) {
    t.join();
  }

  const uint64_t expected_sum = (kTotal * (kTotal + 1U)) / 2U;
  EXPECT_EQ(mpsc_sum.load(), expected_sum);
  EXPECT_EQ(mpmc_sum.load(), expected_sum);
  EXPECT_TRUE(mpsc.empty());
  EXPECT_TRUE(mpmc.empty());
}

// ============================================================================
// First-Class Batch (`try_push_bulk` / `try_pop_bulk`) & Zero-Copy `drain`
// ============================================================================
template <typename Q>
void verify_bulk_and_drain(Q& q, bool exact_cap) {
  std::vector<uint64_t> src(64);
  for (std::size_t i = 0; i < src.size(); ++i) {
    src[i] = 1000U + i;
  }

  const std::size_t pushed = q.try_push_bulk(std::span<const uint64_t>{src});
  if (exact_cap) {
    ASSERT_EQ(pushed, src.size());
  } else {
    ASSERT_GT(pushed, 0U);
  }

  // Drain first 20 items via early-stopping `bool(uint64_t)` callback
  std::vector<uint64_t> seen;
  const std::size_t first_drain = q.drain([&](uint64_t v) {
    seen.push_back(v);
    return seen.size() < 20U;
  });
  EXPECT_EQ(first_drain, std::min<std::size_t>(20U, pushed));

  // Pop next 16 items via `try_pop_bulk`
  std::array<uint64_t, 16> batch_out{};
  const std::size_t popped_bulk = q.try_pop_bulk(batch_out.data(), 16U);
  for (std::size_t i = 0; i < popped_bulk; ++i) {
    seen.push_back(batch_out[i]);
  }

  // Drain remainder via `void(uint64_t)` callback
  const std::size_t rem_drain = q.drain([&](uint64_t v) { seen.push_back(v); });
  EXPECT_EQ(first_drain + popped_bulk + rem_drain, pushed);
  ASSERT_EQ(seen.size(), pushed);
  for (std::size_t i = 0; i < pushed; ++i) {
    EXPECT_EQ(seen[i], 1000U + i);
  }
  EXPECT_TRUE(q.empty());
}

TEST(BulkAndDrainTest, AllBoundedAndUnboundedVariants) {
  SPSCQueue<uint64_t, 128> spsc;
  MPSCQueue<uint64_t, 512> mpsc;
  FastMPSCQueue<uint64_t, 128> fast_mpsc;
  MPMCQueue<uint64_t, 512> mpmc;
  FastMPMCQueue<uint64_t, 128> fast_mpmc;
  USPSCQueue<uint64_t, 5> uspsc;
  UMPSCQueue<uint64_t, 5> umpsc;
  UMPMCQueue<uint64_t, 5> umpmc;

  verify_bulk_and_drain(spsc, true);
  verify_bulk_and_drain(mpsc, true);
  verify_bulk_and_drain(fast_mpsc, true);
  verify_bulk_and_drain(mpmc, true);
  verify_bulk_and_drain(fast_mpmc, true);
  verify_bulk_and_drain(uspsc, true);
  verify_bulk_and_drain(umpsc, true);
  verify_bulk_and_drain(umpmc, true);
}

TEST(BulkAndDrainTest, SPSC_CrossThreadBulkStreamingAndMoveOnlyDrain) {
  std::atomic<int64_t> live{0};
  {
    SPSCQueue<TrackedMoveOnly, 64> move_q;
    for (uint64_t i = 1; i <= 40; ++i) {
      ASSERT_TRUE(move_q.try_emplace(&live, i));
    }
    EXPECT_EQ(live.load(), 40);

    uint64_t acc = 0;
    const std::size_t n = move_q.drain(
        [&](TrackedMoveOnly&& item) noexcept { acc += item.value(); }, 25U);
    EXPECT_EQ(n, 25U);
    EXPECT_EQ(acc, (25U * 26U) / 2U);
    EXPECT_EQ(live.load(), 15);
  }
  EXPECT_EQ(live.load(), 0);

  // Verify zero-copy `drain` and early-stopping visitor on `FastMPSCQueue` and
  // `FastMPMCQueue` out-of-`rseq` `RichLanePool<TrackedMoveOnly>`.
  auto verify_rich_rseq_drain = [&](auto& rq) {
    for (uint64_t i = 1; i <= 40; ++i) {
      ASSERT_TRUE(rq.try_emplace(&live, i));
    }
    EXPECT_EQ(live.load(), 40);

    uint64_t acc = 0;
    std::size_t seen = 0;
    const std::size_t n1 = rq.drain([&](TrackedMoveOnly&& item) noexcept {
      acc += item.value();
      ++seen;
      return seen < 15U;
    });
    EXPECT_EQ(n1, 15U);
    EXPECT_EQ(live.load(), 25);

    const std::size_t n2 = rq.drain(
        [&](TrackedMoveOnly&& item) noexcept { acc += item.value(); }, 10U);
    EXPECT_EQ(n2, 10U);
    EXPECT_EQ(live.load(), 15);

    const std::size_t n3 =
        rq.drain([&](TrackedMoveOnly&& item) noexcept { acc += item.value(); });
    EXPECT_EQ(n3, 15U);
    EXPECT_EQ(acc, (40U * 41U) / 2U);
    EXPECT_EQ(live.load(), 0);
    EXPECT_TRUE(rq.empty());
  };

  FastMPSCQueue<TrackedMoveOnly, 64> fast_mpsc_move;
  FastMPMCQueue<TrackedMoveOnly, 64> fast_mpmc_move;
  verify_rich_rseq_drain(fast_mpsc_move);
  verify_rich_rseq_drain(fast_mpmc_move);
}

TEST(ConventionsAndPeerTest, MultiTuOdrAndTwoTierStateTransitions) {
  EXPECT_EQ(test_odr::exercise_queues_in_second_tu(100U), 136U);

  SPSCQueue<uint64_t, 16> spsc;
  EXPECT_EQ(queue::detail::QueueTestPeer::spsc_cons_blocking_mode(spsc), 0U);
  ASSERT_TRUE(spsc.try_push(7U));
  EXPECT_EQ(spsc.try_pop(), 7U);
  EXPECT_EQ(queue::detail::QueueTestPeer::spsc_cons_blocking_mode(spsc), 0U);

  std::thread delayed_prod([&]() {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (queue::detail::QueueTestPeer::spsc_cons_blocking_mode(spsc) < 2U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    spsc.push(42U);
  });
  EXPECT_EQ(spsc.pop(), 42U);
  delayed_prod.join();
  EXPECT_GE(queue::detail::QueueTestPeer::spsc_cons_blocking_mode(spsc), 2U);

  FastMPSCQueue<uint64_t, 64> fast_mpsc;
  ASSERT_TRUE(fast_mpsc.try_push(99U));
  if constexpr (queue::detail::QueueTestPeer::uses_rseq_lanes<
                    FastMPSCQueue<uint64_t, 64>>()) {
    EXPECT_EQ(queue::detail::QueueTestPeer::lane_num_prod(fast_mpsc), 1U);
    EXPECT_EQ(queue::detail::QueueTestPeer::lane_overflow_ops(fast_mpsc), 0U);
  }
  EXPECT_EQ(fast_mpsc.try_pop(), 99U);
}

TEST(FastRseqQueueTest, OversubscribedMultiRoundBarrierConservation) {
  constexpr std::ptrdiff_t kPairs = arch::kTsanEnabled ? 6 : 12;
  constexpr std::size_t kBatch = arch::kTsanEnabled ? 512U : 4096U;
  constexpr int kRounds = arch::kTsanEnabled ? 6 : 40;
  constexpr std::size_t kTotalPerRound =
      static_cast<std::size_t>(kPairs) * kBatch;
  constexpr uint64_t kExpectedRoundSum =
      (static_cast<uint64_t>(kTotalPerRound) * (kTotalPerRound + 1U)) / 2U;

  FastMPMCQueue<uint64_t, 1024> q;
  std::barrier start_batch(2 * kPairs);
  std::barrier end_batch(2 * kPairs);
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> round_sum{0};

  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>((2 * kPairs) - 1));

  for (std::ptrdiff_t p = 1; p < kPairs; ++p) {
    workers.emplace_back([&, p]() {
      while (true) {
        start_batch.arrive_and_wait();
        if (stop.load(std::memory_order_relaxed)) {
          return;
        }
        const std::size_t base = static_cast<std::size_t>(p) * kBatch;
        for (std::size_t i = 0; i < kBatch; ++i) {
          const uint64_t val = base + i + 1U;
          while (!q.try_push(val)) {
            arch::cpu_relax();
          }
        }
        end_batch.arrive_and_wait();
      }
    });
  }

  for (std::ptrdiff_t c = 0; c < kPairs; ++c) {
    workers.emplace_back([&]() {
      while (true) {
        start_batch.arrive_and_wait();
        if (stop.load(std::memory_order_relaxed)) {
          return;
        }
        uint64_t local_sum = 0;
        for (std::size_t i = 0; i < kBatch; ++i) {
          while (true) {
            if (auto v = q.try_pop(); v.has_value()) {
              local_sum += *v;
              break;
            }
            arch::cpu_relax();
          }
        }
        round_sum.fetch_add(local_sum, std::memory_order_relaxed);
        end_batch.arrive_and_wait();
      }
    });
  }

  for (int r = 0; r < kRounds; ++r) {
    round_sum.store(0U, std::memory_order_relaxed);
    start_batch.arrive_and_wait();
    for (std::size_t i = 0; i < kBatch; ++i) {
      const uint64_t val = i + 1U;
      while (!q.try_push(val)) {
        arch::cpu_relax();
      }
    }
    end_batch.arrive_and_wait();
    EXPECT_EQ(round_sum.load(std::memory_order_relaxed), kExpectedRoundSum);
  }

  stop.store(true, std::memory_order_relaxed);
  start_batch.arrive_and_wait();
  for (auto& w : workers) {
    w.join();
  }
  EXPECT_TRUE(q.empty());
}

TEST(BulkAndDrainTest, SmallRingWrapAroundStripedParkWakeup) {
  MPMCQueue<uint64_t, 4> q;
  // Advance head and tail to index 3 (`3 & 3 == 3`) so a 2-item batch wraps
  // across ring slots `3` and `0` (`cap < kStripes`).
  for (uint64_t i = 0; i < 3U; ++i) {
    ASSERT_TRUE(q.try_push(i));
    ASSERT_EQ(q.try_pop(), i);
  }
  std::atomic<uint64_t> sum{0};
  std::thread c0([&]() { sum.fetch_add(q.pop(), std::memory_order_relaxed); });
  std::thread c1([&]() { sum.fetch_add(q.pop(), std::memory_order_relaxed); });
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const std::array<uint64_t, 2> batch{10U, 20U};
  EXPECT_EQ(q.try_push_bulk(std::span<const uint64_t>{batch}), 2U);
  c0.join();
  c1.join();
  EXPECT_EQ(sum.load(), 30U);
}

TEST(ConventionsAndPeerTest,
     LazyParkConcurrentFirstActivationAndDepthOneDrain) {
  // 1. Concurrent multi-thread first-park race on both AsymmetricParkLot
  //    (`UMPSCQueue`) and StripedParkLot (`MPMCQueue`).
  {
    MPMCQueue<uint64_t, 32> mpmc;
    EXPECT_EQ(queue::detail::QueueTestPeer::mpmc_cons_blocking_mode(mpmc), 0U);
    constexpr std::ptrdiff_t kWaiters = 8;
    std::barrier ready(kWaiters + 1);
    std::atomic<uint64_t> sum{0};
    std::vector<std::thread> consumers;
    consumers.reserve(static_cast<std::size_t>(kWaiters));
    for (std::ptrdiff_t i = 0; i < kWaiters; ++i) {
      consumers.emplace_back([&]() {
        ready.arrive_and_wait();
        sum.fetch_add(mpmc.pop(), std::memory_order_relaxed);
      });
    }
    ready.arrive_and_wait();
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (queue::detail::QueueTestPeer::mpmc_cons_blocking_mode(mpmc) < 2U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    EXPECT_GE(static_cast<unsigned>(
                  queue::detail::QueueTestPeer::mpmc_cons_blocking_mode(mpmc)),
              2U);
    for (uint64_t v = 1U; v <= static_cast<uint64_t>(kWaiters); ++v) {
      mpmc.push(v);
    }
    for (auto& t : consumers) {
      t.join();
    }
    EXPECT_EQ(sum.load(),
              static_cast<uint64_t>(kWaiters * (kWaiters + 1)) / 2U);
  }

  // 2. Depth-1 push/pop/empty/drain transitions across SPSC, USPSC, FastMPSC.
  SPSCQueue<uint64_t, 16> spsc;
  USPSCQueue<uint64_t, 3> uspsc;
  FastMPSCQueue<uint64_t, 16> fmpsc;
  for (uint64_t i = 1U; i <= 64U; ++i) {
    ASSERT_TRUE(spsc.try_push(i));
    ASSERT_EQ(spsc.try_pop(), i);
    ASSERT_EQ(spsc.try_pop(), std::nullopt);
    ASSERT_EQ(spsc.drain([](uint64_t) {}), 0U);

    ASSERT_TRUE(uspsc.try_push(i));
    ASSERT_EQ(uspsc.try_pop(), i);
    ASSERT_EQ(uspsc.try_pop(), std::nullopt);
    ASSERT_EQ(uspsc.drain([](uint64_t) {}), 0U);

    ASSERT_TRUE(fmpsc.try_push(i));
    ASSERT_EQ(fmpsc.try_pop(), i);
    ASSERT_EQ(fmpsc.try_pop(), std::nullopt);
    ASSERT_EQ(fmpsc.drain([](uint64_t) {}), 0U);
  }
}

TEST(ConventionsAndPeerTest, FastMPMCOversubscribedBlockingConservation) {
  constexpr int kPairs = 6;
  constexpr std::size_t kItemsPerProd = 4096;
  constexpr int kRounds = 16;
  FastMPMCQueue<uint64_t, 512> q;
  std::barrier start_round(2 * kPairs);
  std::barrier end_round(2 * kPairs);
  std::atomic<uint64_t> round_sum{0};

  std::vector<std::thread> workers;
  workers.reserve(2 * kPairs);
  for (int p = 0; p < kPairs; ++p) {
    workers.emplace_back([&, p]() {
      for (int r = 0; r < kRounds; ++r) {
        start_round.arrive_and_wait();
        const uint64_t base = static_cast<uint64_t>(p) * kItemsPerProd + 1U;
        for (std::size_t i = 0; i < kItemsPerProd; ++i) {
          q.push(base + i);
        }
        end_round.arrive_and_wait();
      }
    });
  }
  for (int c = 0; c < kPairs; ++c) {
    workers.emplace_back([&, c]() {
      for (int r = 0; r < kRounds; ++r) {
        if (c == 0) {
          round_sum.store(0U, std::memory_order_relaxed);
        }
        start_round.arrive_and_wait();
        uint64_t local_sum = 0U;
        for (std::size_t i = 0; i < kItemsPerProd; ++i) {
          local_sum += q.pop();
        }
        round_sum.fetch_add(local_sum, std::memory_order_relaxed);
        end_round.arrive_and_wait();
        if (c == 0) {
          constexpr uint64_t kTotalItems =
              static_cast<uint64_t>(kPairs) * kItemsPerProd;
          constexpr uint64_t kExpected =
              (kTotalItems * (kTotalItems + 1U)) / 2U;
          EXPECT_EQ(round_sum.load(std::memory_order_relaxed), kExpected);
          EXPECT_TRUE(q.empty());
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
}

TEST(ConventionsAndPeerTest, BurstWakeCoalescingAndMultiSleeperConservation) {
  // 1. 8P + 1C burst wake coalescing across 80 epochs on FastMPSCQueue
  //    (consumer parks between epochs, then 8 producers burst 128 items each).
  {
    constexpr int kProds = 8;
    constexpr std::size_t kBurstPerProd = 128;
    constexpr int kEpochs = 80;
    FastMPSCQueue<TooLarge, 1024> q;
    std::atomic<int> cur_epoch{0};
    std::atomic<std::size_t> epoch_done{0};
    std::atomic<uint64_t> checksum{0};

    std::thread consumer([&]() {
      constexpr std::size_t kTotalItems =
          static_cast<std::size_t>(kProds) * kBurstPerProd * kEpochs;
      uint64_t local_sum = 0U;
      for (std::size_t i = 0; i < kTotalItems; ++i) {
        const TooLarge item = q.pop();
        local_sum += item.a ^ item.b;
        epoch_done.fetch_add(1U, std::memory_order_release);
      }
      checksum.store(local_sum, std::memory_order_release);
    });

    std::vector<std::thread> prods;
    prods.reserve(kProds);
    for (int p = 0; p < kProds; ++p) {
      prods.emplace_back([&, p]() {
        for (int e = 1; e <= kEpochs; ++e) {
          while (cur_epoch.load(std::memory_order_acquire) < e) {
            std::this_thread::yield();
          }
          for (std::size_t i = 0; i < kBurstPerProd; ++i) {
            const uint64_t v =
                static_cast<uint64_t>(e * 10000 + p * 200) + i + 1U;
            q.push(TooLarge{v, v * 3U});
          }
        }
      });
    }

    uint64_t expected_sum = 0U;
    for (int e = 1; e <= kEpochs; ++e) {
      // Allow consumer to park between bursts on early epochs.
      if (e <= 12) {
        std::this_thread::sleep_for(std::chrono::microseconds(250));
      }
      cur_epoch.store(e, std::memory_order_release);
      const std::size_t target =
          static_cast<std::size_t>(e) * kProds * kBurstPerProd;
      while (epoch_done.load(std::memory_order_acquire) < target) {
        std::this_thread::yield();
      }
      for (int p = 0; p < kProds; ++p) {
        for (std::size_t i = 0; i < kBurstPerProd; ++i) {
          const uint64_t v =
              static_cast<uint64_t>(e * 10000 + p * 200) + i + 1U;
          expected_sum += (v ^ (v * 3U));
        }
      }
    }

    for (auto& t : prods) {
      t.join();
    }
    consumer.join();
    EXPECT_EQ(checksum.load(std::memory_order_acquire), expected_sum);
  }

  // 2. Multi-sleeper wakeup under tight capacity (`cap = 4`, 6P + 6C) on both
  //    FastMPMCQueue (AsymmetricParkLot) and MPMCQueue (StripedParkLot).
  auto verify_tight_mpmc = [](auto& q) {
    constexpr int kThreads = 6;
    constexpr std::size_t kItems = 512;
    std::atomic<uint64_t> prod_sum{0};
    std::atomic<uint64_t> cons_sum{0};
    std::vector<std::thread> consumers;
    std::vector<std::thread> producers;
    consumers.reserve(kThreads);
    producers.reserve(kThreads);

    for (int c = 0; c < kThreads; ++c) {
      consumers.emplace_back([&]() {
        uint64_t acc = 0U;
        for (std::size_t i = 0; i < kItems; ++i) {
          acc += q.pop();
        }
        cons_sum.fetch_add(acc, std::memory_order_relaxed);
      });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    for (int p = 0; p < kThreads; ++p) {
      producers.emplace_back([&, p]() {
        uint64_t acc = 0U;
        for (std::size_t i = 0; i < kItems; ++i) {
          const uint64_t v = static_cast<uint64_t>(p * 1000) + i + 1U;
          q.push(v);
          acc += v;
        }
        prod_sum.fetch_add(acc, std::memory_order_relaxed);
      });
    }
    for (auto& t : producers) {
      t.join();
    }
    for (auto& t : consumers) {
      t.join();
    }
    EXPECT_EQ(cons_sum.load(), prod_sum.load());
    EXPECT_TRUE(q.empty());
  };

  FastMPMCQueue<uint64_t, 4> fast_q;
  verify_tight_mpmc(fast_q);
  MPMCQueue<uint64_t, 4> strict_q;
  verify_tight_mpmc(strict_q);
}

TEST(ConventionsAndPeerTest,
     WorkConservingMPMCBatonFloodTransitionAndSigprofResilience) {
  // 1. Adaptive spin_shift decay on > 25 us sleeps and promotion on fast wakes.
  {
    SPSCQueue<uint64_t, 16> spsc;
    for (uint64_t i = 1U; i <= 8U; ++i) {
      std::thread prod([&, i]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        spsc.push(i);
      });
      EXPECT_EQ(spsc.pop(), i);
      prod.join();
    }
    if constexpr (!arch::kTsanEnabled) {
      EXPECT_EQ(queue::detail::QueueTestPeer::spsc_cons_spin_shift(spsc), 0U);
    }
  }

  // 2. Work-conserving MPMCQueue consumer parking + flood-mode oscillation
  //    under active 4 kHz ITIMER_PROF (`SIGPROF` `-EINTR` interruptions).
  MPMCQueue<uint64_t, 256> q;
  EXPECT_FALSE(queue::detail::QueueTestPeer::mpmc_cons_work_conserving(q));

#if defined(__linux__) && !THETA_TSAN_ENABLED
  struct sigaction sa{};
  struct sigaction old_sa{};
  sa.sa_handler = [](int) {};
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART;
  const bool sig_installed = (sigaction(SIGPROF, &sa, &old_sa) == 0);
  itimerval prof_timer{};
  prof_timer.it_interval.tv_usec = 250;
  prof_timer.it_value.tv_usec = 250;
  if (sig_installed) {
    (void)setitimer(ITIMER_PROF, &prof_timer, nullptr);
  }
#endif

  constexpr int kConsumers = 4;
  constexpr int kProducers = 2;
  constexpr int kPhases = arch::kTsanEnabled ? 8 : 24;
  constexpr std::size_t kTricklePerProd = 16;
  constexpr std::size_t kFloodPerProd = 96;
  constexpr std::size_t kTotalItems =
      static_cast<std::size_t>(kPhases * kProducers) *
      (kTricklePerProd + kFloodPerProd);

  std::atomic<std::size_t> popped_count{0};
  std::atomic<uint64_t> cons_sum{0};
  std::atomic<uint64_t> prod_sum{0};

  std::vector<std::thread> consumers;
  consumers.reserve(kConsumers);
  for (int c = 0; c < kConsumers; ++c) {
    consumers.emplace_back([&, c]() {
      uint64_t local_sum = 0U;
      for (;;) {
        uint64_t v = 0U;
        if ((c & 1) == 0) {
          v = q.pop();
        } else {
          q.pop(v);
        }
        if (v == 0U) {
          break;
        }
        local_sum += v;
        popped_count.fetch_add(1U, std::memory_order_release);
      }
      cons_sum.fetch_add(local_sum, std::memory_order_relaxed);
    });
  }

  // Allow all 4 consumers to hit empty and transition `work_conserving -> 1`.
  const auto wc_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!queue::detail::QueueTestPeer::mpmc_cons_work_conserving(q) &&
         std::chrono::steady_clock::now() < wc_deadline) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  EXPECT_TRUE(queue::detail::QueueTestPeer::mpmc_cons_work_conserving(q));

  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      uint64_t local_sum = 0U;
      uint64_t seq = static_cast<uint64_t>(p + 1) * 1'000'000ULL;
      for (int ph = 0; ph < kPhases; ++ph) {
        // Trickle phase: open-loop spacing (~4 us) exercises 1-spinner +
        // unclaimed-sleeper `FUTEX_WAKE(1)` baton handoff without pre-claiming.
        for (std::size_t i = 0; i < kTricklePerProd; ++i) {
          const auto t_end =
              std::chrono::steady_clock::now() + std::chrono::microseconds(4);
          while (std::chrono::steady_clock::now() < t_end) {
            arch::cpu_relax();
          }
          const uint64_t v = ++seq;
          q.push(v);
          local_sum += v;
        }
        // Flood phase: pushes 96 items back-to-back (including `try_push_bulk`)
        // to exercise `work_conserving: 1 -> 0 -> 1` mode oscillation.
        std::array<uint64_t, 16> bulk_buf{};
        for (uint64_t& slot : bulk_buf) {
          slot = ++seq;
          local_sum += slot;
        }
        std::size_t pushed_bulk = 0U;
        while (pushed_bulk < bulk_buf.size()) {
          pushed_bulk += q.try_push_bulk(bulk_buf.data() + pushed_bulk,
                                         bulk_buf.size() - pushed_bulk);
        }
        for (std::size_t i = bulk_buf.size(); i < kFloodPerProd; ++i) {
          const uint64_t v = ++seq;
          q.push(v);
          local_sum += v;
        }
        if ((ph & 3) == 0) {
          std::this_thread::sleep_for(std::chrono::microseconds(150));
        }
      }
      prod_sum.fetch_add(local_sum, std::memory_order_relaxed);
    });
  }

  for (auto& t : producers) {
    t.join();
  }
  while (popped_count.load(std::memory_order_acquire) < kTotalItems) {
    std::this_thread::yield();
  }
  for (int c = 0; c < kConsumers; ++c) {
    q.push(0U);
  }
  for (auto& t : consumers) {
    t.join();
  }

#if defined(__linux__) && !THETA_TSAN_ENABLED
  if (sig_installed) {
    itimerval stop_timer{};
    (void)setitimer(ITIMER_PROF, &stop_timer, nullptr);
    (void)sigaction(SIGPROF, &old_sa, nullptr);
  }
#endif

  EXPECT_EQ(popped_count.load(), kTotalItems);
  EXPECT_EQ(cons_sum.load(), prod_sum.load());
  EXPECT_TRUE(q.empty());
}

TEST(ConventionsAndPeerTest, EagerMembarrierInitAndForkReRegistration) {
#if defined(__linux__) && !THETA_TSAN_ENABLED
  using queue::detail::QueueTestPeer;

  // 1. `.init_array.00101` must have already registered `PRIVATE_EXPEDITED`
  //    (and `PRIVATE_EXPEDITED_RSEQ`) while `nr_threads == 1`, so an expedited
  //    membarrier succeeds immediately without `-EPERM` or `synchronize_rcu()`.
  ASSERT_EQ(::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0),
            0);
#if THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
  ASSERT_EQ(
      ::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED_RSEQ, 0, 0),
      0);
#endif

  // 2. Across `fork()`, Linux `copy_mm()` clears `mm->membarrier_state` in the
  //    child; `pthread_atfork`'s child handler must re-register eagerly while
  //    `nr_threads == 1` in the child before any worker threads spawn.
  const pid_t pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    if (::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0) !=
        0) {
      ::_exit(1);
    }
#if THETA_HAS_LINUX_RSEQ && !THETA_QUEUE_SANITIZED
    if (::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED_RSEQ, 0,
                  0) != 0) {
      ::_exit(2);
    }
#endif
    MPMCQueue<uint64_t, 16> child_q{};
    uint64_t got = 0;
    std::thread cons([&]() { got = child_q.pop(); });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (QueueTestPeer::mpmc_cons_blocking_mode(child_q) < 2U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    child_q.push(42U);
    cons.join();
    if (got != 42U || QueueTestPeer::mpmc_cons_blocking_mode(child_q) != 2U) {
      ::_exit(3);
    }
    ::_exit(0);
  }

  int status = 0;
  ASSERT_EQ(::waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
#else
  GTEST_SKIP() << "Linux non-TSan SYS_membarrier test";
#endif
}

TEST(ConventionsAndPeerTest, ParkFenceDisarmHysteresisAndReArmConservation) {
  using queue::detail::QueueTestPeer;

  // 1. SPSCQueue (`AsymmetricParkLot`): initial sleep arms fence (`true`),
  //    active ping-pong spin catches disarm fence (`false` when `mode == 2`),
  //    and a subsequent > 1 ms idle sleep cleanly re-arms fence (`true`).
  {
    SPSCQueue<uint64_t, 64> q{};
    SPSCQueue<uint64_t, 64> ack{};
    EXPECT_FALSE(QueueTestPeer::spsc_cons_fence_armed(q));

    // Phase A: force initial park (> spin window).
    {
      uint64_t got = 0;
      std::thread cons([&]() { got = q.pop(); });
      while (QueueTestPeer::spsc_cons_blocking_mode(q) < 2U) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      EXPECT_TRUE(QueueTestPeer::spsc_cons_fence_armed(q));
      q.push(1U);
      cons.join();
      EXPECT_EQ(got, 1U);
    }

    // Phase B: tight blocking ping-pong (>= 64 uninterrupted slow-path spin
    // catches) disarms `sleep_state` when `SYS_membarrier` (`mode == 2`) is
    // active, resilient to mid-batch CFS preemptions under host load.
    {
      constexpr uint64_t kStop = UINT64_MAX;
      std::barrier ready(2);
      std::thread echo([&]() {
        ready.arrive_and_wait();
        for (;;) {
          const uint64_t v = q.pop();
          if (v == kStop) {
            break;
          }
          ack.push(v);
        }
      });
      ready.arrive_and_wait();
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(2);
      uint64_t seq = 0U;
      while (std::chrono::steady_clock::now() < deadline) {
        for (uint64_t b = 0U; b < 128U; ++b) {
          for (int k = 0; k < 16; ++k) {
            arch::cpu_relax();
          }
          ++seq;
          q.push(seq);
          EXPECT_EQ(ack.pop(), seq);
        }
        if (QueueTestPeer::spsc_cons_blocking_mode(q) != 2U ||
            !QueueTestPeer::spsc_cons_fence_armed(q)) {
          break;
        }
      }
      if (QueueTestPeer::spsc_cons_blocking_mode(q) == 2U) {
        EXPECT_FALSE(QueueTestPeer::spsc_cons_fence_armed(q));
      }
      q.push(kStop);
      echo.join();
    }

    // Phase C: subsequent genuine idle park cleanly re-arms via membarrier.
    {
      uint64_t got = 0;
      std::thread cons([&]() { got = q.pop(); });
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!QueueTestPeer::spsc_cons_fence_armed(q) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      EXPECT_TRUE(QueueTestPeer::spsc_cons_fence_armed(q));
      q.push(99U);
      cons.join();
      EXPECT_EQ(got, 99U);
    }
  }

  // 2. MPMCQueue (`StripedParkLot`): alternating tight spin-caught bursts and
  //    idle parks across multiple threads preserves 100% item conservation and
  //    disarm/re-arm transitions with zero lost wakeups.
  {
    MPMCQueue<uint64_t, 64> q{};
    MPMCQueue<uint64_t, 64> ack{};
    {
      uint64_t got = 0;
      std::thread cons([&]() { got = q.pop(); });
      while (QueueTestPeer::mpmc_cons_blocking_mode(q) < 2U) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      EXPECT_TRUE(QueueTestPeer::mpmc_cons_fence_armed(q));
      q.push(7U);
      cons.join();
      EXPECT_EQ(got, 7U);
    }

    constexpr int kEpochs = arch::kTsanEnabled ? 6 : 16;
    constexpr uint64_t kBurstTurns = 256U;
    for (int ep = 0; ep < kEpochs; ++ep) {
      std::barrier ready(2);
      std::thread echo([&]() {
        ready.arrive_and_wait();
        for (uint64_t i = 1U; i <= kBurstTurns; ++i) {
          ack.push(q.pop());
        }
      });
      ready.arrive_and_wait();
      for (uint64_t i = 1U; i <= kBurstTurns; ++i) {
        for (int k = 0; k < 16; ++k) {
          arch::cpu_relax();
        }
        q.push(i);
        ASSERT_EQ(ack.pop(), i);
      }
      echo.join();

      // Force a real park after disarming to exercise concurrent re-arming.
      std::atomic<uint64_t> sum{0};
      std::thread c0(
          [&]() { sum.fetch_add(q.pop(), std::memory_order_relaxed); });
      std::thread c1(
          [&]() { sum.fetch_add(q.pop(), std::memory_order_relaxed); });
      std::this_thread::sleep_for(std::chrono::microseconds(400));
      q.push(11U);
      q.push(29U);
      c0.join();
      c1.join();
      ASSERT_EQ(sum.load(), 40U);
      EXPECT_TRUE(QueueTestPeer::mpmc_cons_fence_armed(q));
    }
  }
}

// ============================================================================
// `theta::arch::portable::` Suite Parity, Rich Payloads, >512 Thread Churn
// ============================================================================
TEST(PortableQueueTest, FullSuiteParityBulkDrainAndRichPayloads) {
  arch::portable::SPSCQueue<uint64_t, 64> spsc{};
  arch::portable::MPSCQueue<uint64_t, 64> mpsc{};
  arch::portable::FastMPSCQueue<uint64_t, 64> fast_mpsc{};
  arch::portable::MPMCQueue<uint64_t, 64> mpmc{};
  arch::portable::FastMPMCQueue<uint64_t, 64> fast_mpmc{};
  arch::portable::USPSCQueue<uint64_t, 6> uspsc{};
  arch::portable::UMPSCQueue<uint64_t, 6> umpsc{};
  arch::portable::UMPMCQueue<uint64_t, 6> umpmc{};

  verify_bulk_and_drain(spsc, true);
  verify_bulk_and_drain(mpsc, true);
  verify_bulk_and_drain(fast_mpsc, true);
  verify_bulk_and_drain(mpmc, true);
  verify_bulk_and_drain(fast_mpmc, true);
  verify_bulk_and_drain(uspsc, true);
  verify_bulk_and_drain(umpsc, true);
  verify_bulk_and_drain(umpmc, true);

  std::atomic<int64_t> live{0};
  {
    arch::portable::FastMPSCQueue<TrackedMoveOnly, 32> rich_mpsc{};
    arch::portable::FastMPMCQueue<TrackedMoveOnly, 32> rich_mpmc{};
    for (uint64_t i = 1; i <= 20; ++i) {
      ASSERT_TRUE(rich_mpsc.try_emplace(&live, i));
      ASSERT_TRUE(rich_mpmc.try_emplace(&live, i * 10U));
    }
    EXPECT_EQ(live.load(), 40);
    for (uint64_t i = 1; i <= 10; ++i) {
      auto a = rich_mpsc.try_pop();
      auto b = rich_mpmc.try_pop();
      ASSERT_TRUE(a.has_value());
      ASSERT_TRUE(b.has_value());
      EXPECT_EQ(a->value(), i);
      EXPECT_EQ(b->value(), i * 10U);
    }
  }
  EXPECT_EQ(live.load(), 0);
}

TEST(PortableQueueTest, SequentialThreadChurnExceeding512SlotsReclaimsLane) {
  using Peer = queue::detail::QueueTestPeer;
  arch::portable::FastMPSCQueue<uint64_t, 64> mpsc{};
  arch::portable::FastMPMCQueue<uint64_t, 64> mpmc{};

  constexpr std::size_t kChurnThreads = arch::kTsanEnabled ? 160U : 600U;
  uint64_t expected_sum = 0U;
  uint64_t mpsc_sum = 0U;
  uint64_t mpmc_sum = 0U;

  for (std::size_t i = 1U; i <= kChurnThreads; ++i) {
    expected_sum += i;
    std::thread worker([&, i]() {
      mpsc.push(static_cast<uint64_t>(i));
      mpmc.push(static_cast<uint64_t>(i));
    });
    worker.join();
    mpsc_sum += mpsc.pop();
    mpmc_sum += mpmc.pop();
  }

  EXPECT_EQ(mpsc_sum, expected_sum);
  EXPECT_EQ(mpmc_sum, expected_sum);
  EXPECT_EQ(Peer::lane_high_water_prod(mpsc), 1U);
  EXPECT_EQ(Peer::lane_high_water_prod(mpmc), 1U);
  EXPECT_EQ(Peer::lane_overflow_ops(mpsc), 0U);
  EXPECT_EQ(Peer::lane_overflow_ops(mpmc), 0U);
}

TEST(PortableQueueTest, Concurrent20ProducersOverflowAndBlockingConservation) {
  constexpr std::size_t kProducers = arch::kTsanEnabled ? 10U : 20U;
  constexpr uint64_t kPerProd = arch::kTsanEnabled ? 1'500U : 6'000U;
  constexpr uint64_t kTotal = kProducers * kPerProd;
  constexpr uint64_t kExpectedSum = (kTotal * (kTotal + 1U)) / 2U;

  arch::portable::FastMPSCQueue<uint64_t, 128> fast_mpsc{};
  arch::portable::FastMPMCQueue<uint64_t, 128> fast_mpmc{};
  arch::portable::MPMCQueue<uint64_t, 128> strict_mpmc{};

  std::atomic<uint64_t> mpsc_sum{0};
  std::atomic<uint64_t> fast_mpmc_sum{0};
  std::atomic<uint64_t> strict_mpmc_sum{0};

  std::thread mpsc_cons([&]() {
    uint64_t acc = 0;
    for (uint64_t i = 0; i < kTotal; ++i) {
      acc += fast_mpsc.pop();
    }
    mpsc_sum.store(acc, std::memory_order_relaxed);
  });

  constexpr std::size_t kConsumers = 4U;
  std::vector<std::thread> mpmc_consumers;
  mpmc_consumers.reserve(kConsumers * 2U);
  for (std::size_t c = 0; c < kConsumers; ++c) {
    const uint64_t quota =
        (kTotal / kConsumers) + (c == 0U ? (kTotal % kConsumers) : 0U);
    mpmc_consumers.emplace_back([&, quota]() {
      uint64_t acc = 0;
      for (uint64_t i = 0; i < quota; ++i) {
        acc += fast_mpmc.pop();
      }
      fast_mpmc_sum.fetch_add(acc, std::memory_order_relaxed);
    });
    mpmc_consumers.emplace_back([&, quota]() {
      uint64_t acc = 0;
      for (uint64_t i = 0; i < quota; ++i) {
        acc += strict_mpmc.pop();
      }
      strict_mpmc_sum.fetch_add(acc, std::memory_order_relaxed);
    });
  }

  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (std::size_t p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      const uint64_t base = (p * kPerProd) + 1U;
      for (uint64_t i = 0; i < kPerProd; ++i) {
        fast_mpsc.push(base + i);
        fast_mpmc.push(base + i);
        strict_mpmc.push(base + i);
      }
    });
  }

  for (auto& t : producers) {
    t.join();
  }
  mpsc_cons.join();
  for (auto& t : mpmc_consumers) {
    t.join();
  }

  EXPECT_EQ(mpsc_sum.load(), kExpectedSum);
  EXPECT_EQ(fast_mpmc_sum.load(), kExpectedSum);
  EXPECT_EQ(strict_mpmc_sum.load(), kExpectedSum);
  EXPECT_TRUE(fast_mpsc.empty());
  EXPECT_TRUE(fast_mpmc.empty());
  EXPECT_TRUE(strict_mpmc.empty());
}

// ============================================================================
// Priority 1C: Exception Safety, Adversarial Capacities & Concurrency Matrix
// ============================================================================
struct ThrowingTracked {
  static inline std::atomic<int64_t> live{0};
  static inline int throw_after_copy{-1};
  static inline int throw_after_multi_ctor{-1};
  static inline int throw_after_move_assign{-1};

  uint64_t val{0};
  uint64_t tag{0};

  static void reset_faults() noexcept {
    throw_after_copy = -1;
    throw_after_multi_ctor = -1;
    throw_after_move_assign = -1;
  }

  explicit ThrowingTracked(uint64_t v = 0U) noexcept : val(v), tag(v ^ 0xA5U) {
    live.fetch_add(1, std::memory_order_relaxed);
  }

  ThrowingTracked(uint64_t v, bool allow) : val(v), tag(v ^ 0xA5U) {
    if (!allow ||
        (throw_after_multi_ctor >= 0 && throw_after_multi_ctor-- == 0)) {
      throw std::runtime_error("multi-arg ctor failed");
    }
    live.fetch_add(1, std::memory_order_relaxed);
  }

  ThrowingTracked(const ThrowingTracked& o) : val(o.val), tag(o.tag) {
    if (throw_after_copy >= 0 && throw_after_copy-- == 0) {
      throw std::runtime_error("copy failed");
    }
    live.fetch_add(1, std::memory_order_relaxed);
  }

  ThrowingTracked& operator=(const ThrowingTracked&) = delete;

  ThrowingTracked(ThrowingTracked&& o) noexcept
      : val(std::exchange(o.val, UINT64_MAX)),
        tag(std::exchange(o.tag, UINT64_MAX)) {
    live.fetch_add(1, std::memory_order_relaxed);
  }

  ThrowingTracked& operator=(ThrowingTracked&& o) {
    if (throw_after_move_assign >= 0 && throw_after_move_assign-- == 0) {
      throw std::runtime_error("move-assign failed");
    }
    val = std::exchange(o.val, UINT64_MAX);
    tag = std::exchange(o.tag, UINT64_MAX);
    return *this;
  }

  ~ThrowingTracked() noexcept { live.fetch_sub(1, std::memory_order_relaxed); }
};
static_assert(QueueElement<ThrowingTracked>);

template <typename Q>
void verify_exception_safety_on_queue() {
  ThrowingTracked::reset_faults();
  ThrowingTracked::live.store(0, std::memory_order_relaxed);

  {
    Q q;
    const ThrowingTracked src{42U};

    // 1. Throwing copy & throwing multi-arg emplace on empty queue.
    ThrowingTracked::throw_after_copy = 0;
    EXPECT_THROW((void)q.try_push(src), std::runtime_error);
    ThrowingTracked::reset_faults();
    EXPECT_THROW(q.emplace(77U, false), std::runtime_error);
    EXPECT_TRUE(q.empty());

    // 2. Subsequent pushes, wraparound, and throwing on non-empty/slab-edge.
    for (uint64_t r = 0; r < 6; ++r) {
      ASSERT_TRUE(q.try_push(ThrowingTracked{100U + r}));
      ASSERT_TRUE(q.try_push(ThrowingTracked{200U + r}));
      ThrowingTracked::throw_after_copy = 0;
      EXPECT_THROW(q.push(src), std::runtime_error);
      ThrowingTracked::reset_faults();

      const auto p1 = q.try_pop();
      const auto p2 = q.try_pop();
      ASSERT_TRUE(p1.has_value());
      ASSERT_TRUE(p2.has_value());
      EXPECT_EQ(p1->val, 100U + r);
      EXPECT_EQ(p2->val, 200U + r);
    }

    // 3. Throwing `try_push_bulk` at i == 0 and mid-batch (i == 2).
    const std::array<ThrowingTracked, 4> batch{
        ThrowingTracked{1U}, ThrowingTracked{2U}, ThrowingTracked{3U},
        ThrowingTracked{4U}};
    ThrowingTracked::throw_after_copy = 0;
    EXPECT_THROW((void)q.try_push_bulk(std::span<const ThrowingTracked>{batch}),
                 std::runtime_error);
    ThrowingTracked::reset_faults();
    EXPECT_TRUE(q.empty());

    ThrowingTracked::throw_after_copy = 2;
    EXPECT_THROW((void)q.try_push_bulk(std::span<const ThrowingTracked>{batch}),
                 std::runtime_error);
    ThrowingTracked::reset_faults();
    const auto b0 = q.try_pop();
    const auto b1 = q.try_pop();
    ASSERT_TRUE(b0.has_value());
    ASSERT_TRUE(b1.has_value());
    EXPECT_EQ(b0->val, 1U);
    EXPECT_EQ(b1->val, 2U);
    EXPECT_FALSE(q.try_pop().has_value());

    // 4. Throwing move-assignment in `try_pop(T&)`, `pop(T&)`, `try_pop_bulk`.
    ASSERT_TRUE(q.try_push(ThrowingTracked{11U}));
    ASSERT_TRUE(q.try_push(ThrowingTracked{22U}));
    ASSERT_TRUE(q.try_push(ThrowingTracked{33U}));
    ASSERT_TRUE(q.try_push(ThrowingTracked{44U}));

    ThrowingTracked dst{0U};
    ThrowingTracked::throw_after_move_assign = 0;
    EXPECT_THROW((void)q.try_pop(dst), std::runtime_error);
    ThrowingTracked::throw_after_move_assign = 0;
    EXPECT_THROW(q.pop(dst), std::runtime_error);
    std::array<ThrowingTracked, 2> out_arr{ThrowingTracked{0U},
                                           ThrowingTracked{0U}};
    ThrowingTracked::throw_after_move_assign = 1;
    EXPECT_THROW((void)q.try_pop_bulk(out_arr.data(), 2U), std::runtime_error);
    ThrowingTracked::reset_faults();
    EXPECT_EQ(out_arr[0].val, 33U);
    EXPECT_TRUE(q.empty());

    // 5. Throwing `drain()` visitors (`void` and `bool`) on first, middle,
    // last.
    for (const std::size_t fail_idx : {1UZ, 2UZ, 3UZ}) {
      q.push(ThrowingTracked{10U});
      q.push(ThrowingTracked{20U});
      q.push(ThrowingTracked{30U});
      std::size_t calls = 0U;
      EXPECT_THROW((void)q.drain([&](ThrowingTracked&&) {
        if (++calls == fail_idx) {
          throw std::runtime_error("void drain failed");
        }
      }),
                   std::runtime_error);
      for (std::size_t rem = fail_idx; rem < 3U; ++rem) {
        const auto v = q.try_pop();
        ASSERT_TRUE(v.has_value());
        EXPECT_EQ(v->val, (rem + 1U) * 10U);
      }
      EXPECT_TRUE(q.empty());
    }

    q.push(ThrowingTracked{50U});
    q.push(ThrowingTracked{60U});
    q.push(ThrowingTracked{70U});
    std::size_t bool_calls = 0U;
    EXPECT_THROW((void)q.drain([&](ThrowingTracked&&) -> bool {
      if (++bool_calls == 2U) {
        throw std::runtime_error("bool drain failed");
      }
      return true;
    }),
                 std::runtime_error);
    const auto rem_last = q.try_pop();
    ASSERT_TRUE(rem_last.has_value());
    EXPECT_EQ(rem_last->val, 70U);
    EXPECT_TRUE(q.empty());

    // Leave 2 items queued to verify destructor cleanup after prior exceptions.
    q.push(ThrowingTracked{901U});
    q.push(ThrowingTracked{902U});
  }

  ThrowingTracked::reset_faults();
  EXPECT_EQ(ThrowingTracked::live.load(std::memory_order_acquire), 0);
}

TEST(AuditReproducerTest, ThrowingCopyAndDrainExceptionSafetyMatrix) {
  // Exact Audit Reproducer #2 (`USPSCQueue<TrackedMoveOnly, 3>`):
  {
    std::atomic<int64_t> live{0};
    {
      USPSCQueue<TrackedMoveOnly, 3> q;
      q.emplace(&live, 10U);
      q.emplace(&live, 20U);
      q.emplace(&live, 30U);
      std::size_t calls = 0;
      EXPECT_THROW((void)q.drain([&](TrackedMoveOnly&&) {
        if (++calls == 2U) {
          throw std::runtime_error("visitor failed");
        }
      }),
                   std::runtime_error);
      const auto rem = q.try_pop();
      ASSERT_TRUE(rem.has_value());
      EXPECT_EQ(rem->value(), 30U);
    }
    EXPECT_EQ(live.load(), 0);
  }

  // Full matrix across `theta::*` / `theta::arch::linux_rseq::*`:
  verify_exception_safety_on_queue<SPSCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<MPSCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<FastMPSCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<MPMCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<FastMPMCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<USPSCQueue<ThrowingTracked, 2>>();
  verify_exception_safety_on_queue<UMPSCQueue<ThrowingTracked, 2>>();
  verify_exception_safety_on_queue<UMPMCQueue<ThrowingTracked, 2>>();

  // Full matrix across `theta::arch::portable::*`:
  verify_exception_safety_on_queue<
      arch::portable::SPSCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<
      arch::portable::MPSCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<
      arch::portable::FastMPSCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<
      arch::portable::MPMCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<
      arch::portable::FastMPMCQueue<ThrowingTracked, 8>>();
  verify_exception_safety_on_queue<
      arch::portable::USPSCQueue<ThrowingTracked, 2>>();
  verify_exception_safety_on_queue<
      arch::portable::UMPSCQueue<ThrowingTracked, 2>>();
  verify_exception_safety_on_queue<
      arch::portable::UMPMCQueue<ThrowingTracked, 2>>();

  // Word-mode (`<= 8B` trivial) throwing `drain()` & throwing `OutputIt` check:
  auto verify_word_drain_throw = [](auto& wq) {
    for (uint64_t i = 1; i <= 5; ++i) {
      ASSERT_TRUE(wq.try_push(i * 10U));
    }
    std::size_t seen = 0U;
    EXPECT_THROW((void)wq.drain([&](uint64_t) {
      if (++seen == 3U) {
        throw std::runtime_error("word visitor failed");
      }
    }),
                 std::runtime_error);
    EXPECT_EQ(wq.try_pop(), 40U);
    EXPECT_EQ(wq.try_pop(), 50U);
    EXPECT_EQ(wq.try_pop(), std::nullopt);
  };
  FastMPSCQueue<uint64_t, 8> w_fmpsc;
  FastMPMCQueue<uint64_t, 8> w_fmpmc;
  arch::portable::FastMPSCQueue<uint64_t, 8> pw_fmpsc;
  arch::portable::FastMPMCQueue<uint64_t, 8> pw_fmpmc;
  verify_word_drain_throw(w_fmpsc);
  verify_word_drain_throw(w_fmpmc);
  verify_word_drain_throw(pw_fmpsc);
  verify_word_drain_throw(pw_fmpmc);
}

TEST(AuditReproducerTest, SPSCExactCapacityAndMinimumCapacities) {
  auto verify_exact_spsc = [](auto&& q, std::size_t expected_cap) {
    ASSERT_EQ(q.capacity(), expected_cap);
    for (std::size_t lap = 0; lap < 8U; ++lap) {
      for (std::size_t i = 0; i < expected_cap; ++i) {
        ASSERT_TRUE(q.try_push(static_cast<uint64_t>(lap * 100U + i)));
      }
      EXPECT_EQ(q.size(), expected_cap);
      EXPECT_FALSE(q.try_push(9999U));
      for (std::size_t i = 0; i < expected_cap; ++i) {
        ASSERT_EQ(q.try_pop(), static_cast<uint64_t>(lap * 100U + i));
      }
      EXPECT_TRUE(q.empty());
    }
  };

  verify_exact_spsc(SPSCQueue<uint64_t, 1>{}, 1U);
  verify_exact_spsc(SPSCQueue<uint64_t, 2>{}, 2U);
  verify_exact_spsc(SPSCQueue<uint64_t, 5>{}, 5U);
  verify_exact_spsc(SPSCQueue<uint64_t, 64>{}, 64U);
  verify_exact_spsc(SPSCQueue<uint64_t>{QueueOpts{}.set_max_size(1)}, 1U);
  verify_exact_spsc(SPSCQueue<uint64_t>{QueueOpts{}.set_max_size(5)}, 5U);
  verify_exact_spsc(SPSCQueue<uint64_t>{QueueOpts{}.set_max_size(64)}, 64U);
  verify_exact_spsc(arch::portable::SPSCQueue<uint64_t, 1>{}, 1U);
  verify_exact_spsc(arch::portable::SPSCQueue<uint64_t, 5>{}, 5U);
  verify_exact_spsc(arch::portable::SPSCQueue<uint64_t, 64>{}, 64U);

  // Concurrent multithreaded wraparound & blocking park/wake at capacities 1, 2
  // and `kLgSlab = 2` across bounded & unbounded queues.
  auto verify_tiny_mpmc = [](auto&& q) {
    constexpr uint64_t kPerProd = arch::kTsanEnabled ? 300U : 1'500U;
    std::atomic<uint64_t> prod_sum{0};
    std::atomic<uint64_t> cons_sum{0};
    std::thread p0([&] {
      uint64_t s = 0;
      for (uint64_t i = 1; i <= kPerProd; ++i) {
        q.push(i);
        s += i;
      }
      prod_sum.fetch_add(s, std::memory_order_relaxed);
    });
    std::thread p1([&] {
      uint64_t s = 0;
      for (uint64_t i = 1; i <= kPerProd; ++i) {
        const uint64_t v = 10'000U + i;
        q.push(v);
        s += v;
      }
      prod_sum.fetch_add(s, std::memory_order_relaxed);
    });
    std::thread c0([&] {
      uint64_t s = 0;
      for (uint64_t i = 0; i < kPerProd; ++i) {
        s += q.pop();
      }
      cons_sum.fetch_add(s, std::memory_order_relaxed);
    });
    std::thread c1([&] {
      uint64_t s = 0;
      for (uint64_t i = 0; i < kPerProd; ++i) {
        s += q.pop();
      }
      cons_sum.fetch_add(s, std::memory_order_relaxed);
    });
    p0.join();
    p1.join();
    c0.join();
    c1.join();
    EXPECT_EQ(cons_sum.load(), prod_sum.load());
    EXPECT_TRUE(q.empty());
  };

  verify_tiny_mpmc(MPMCQueue<uint64_t, 1>{});
  verify_tiny_mpmc(MPMCQueue<uint64_t, 2>{});
  verify_tiny_mpmc(MPMCQueue<uint64_t>{QueueOpts{}.set_max_size(0)});
  verify_tiny_mpmc(MPMCQueue<uint64_t>{QueueOpts{}.set_max_size(1)});
  verify_tiny_mpmc(MPMCQueue<uint64_t>{QueueOpts{}.set_max_size(2)});
  verify_tiny_mpmc(FastMPMCQueue<uint64_t, 1>{});
  verify_tiny_mpmc(FastMPMCQueue<uint64_t, 2>{});
  verify_tiny_mpmc(UMPMCQueue<uint64_t, 2>{});
  verify_tiny_mpmc(arch::portable::MPMCQueue<uint64_t, 1>{});
  verify_tiny_mpmc(arch::portable::FastMPMCQueue<uint64_t, 1>{});
  verify_tiny_mpmc(arch::portable::UMPMCQueue<uint64_t, 2>{});
}

TEST(AuditReproducerTest, AllocOverflowMustThrowBadAllocNotZeroByteBuffer) {
  EXPECT_THROW(
      {
        SPSCQueue<Payload256> q(
            QueueOpts{}.set_max_size((std::size_t{1} << 56) - 1U));
        (void)q;
      },
      std::bad_alloc);
  EXPECT_THROW(
      {
        MPMCQueue<uint64_t> q(QueueOpts{}.set_max_size(SIZE_MAX));
        (void)q;
      },
      std::bad_alloc);
  EXPECT_THROW(
      {
        MPSCQueue<uint64_t> q(QueueOpts{}.set_max_size((SIZE_MAX >> 1U) + 2U));
        (void)q;
      },
      std::bad_alloc);
  EXPECT_THROW(
      {
        FastMPMCQueue<Payload256> q(
            QueueOpts{}.set_max_size((std::size_t{1} << 56) - 1U));
        (void)q;
      },
      std::bad_alloc);
#if !THETA_QUEUE_SANITIZED
  EXPECT_THROW(
      {
        FastMPMCQueue<Payload256> q(
            QueueOpts{}.set_max_size(std::size_t{1} << 53));
        (void)q;
      },
      std::bad_alloc);
#endif
  EXPECT_THROW(
      {
        arch::portable::FastMPSCQueue<Payload256> q(
            QueueOpts{}.set_max_size(std::size_t{1} << 53));
        (void)q;
      },
      std::bad_alloc);
  EXPECT_THROW((void)MPSCQueue<uint64_t>::next_pow_2(SIZE_MAX), std::bad_alloc);
}

template <typename Q>
void verify_flood_promotion_no_starvation() {
  using queue::detail::QueueTestPeer;
  Q q;

  {
    std::thread c1([&] { EXPECT_GE(q.pop(), 1U); });
    std::thread c2([&] { EXPECT_GE(q.pop(), 1U); });
    while (!QueueTestPeer::mpmc_cons_work_conserving(q)) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    q.push(1U);
    q.push(2U);
    c1.join();
    c2.join();
  }
  for (uint64_t i = 0; i < 6; ++i) {
    ASSERT_TRUE(q.try_push(i));
    ASSERT_TRUE(q.try_pop().has_value());
  }
  ASSERT_TRUE(QueueTestPeer::mpmc_cons_work_conserving(q));

  std::atomic<bool> victim_got{false};
  std::thread victim([&] {
    (void)q.pop();
    victim_got.store(true, std::memory_order_release);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  const std::array<uint64_t, 9> burst{1, 2, 3, 4, 5, 6, 7, 8, 9};
  ASSERT_EQ(q.try_push_bulk(std::span<const uint64_t>{burst}), 9U);
  (void)q.pop();  // Pops pos == 8 with pos + 8 == 16 ready -> work_conserving=0
  (void)q.drain([](uint64_t) {});

  ASSERT_FALSE(QueueTestPeer::mpmc_cons_work_conserving(q));

  std::atomic<bool> stop_greedy{false};
  std::atomic<uint64_t> greedy_popped{0};
  std::thread greedy([&] {
    while (!stop_greedy.load(std::memory_order_acquire)) {
      const uint64_t v = q.pop();
      if (v == UINT64_MAX) {
        break;
      }
      greedy_popped.fetch_add(1U, std::memory_order_relaxed);
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(1));

  for (uint64_t i = 0; i < 50; ++i) {
    q.push(100U + i);
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  const bool victim_unblocked = victim_got.load(std::memory_order_acquire);
  stop_greedy.store(true, std::memory_order_release);
  q.push(UINT64_MAX);
  q.push(UINT64_MAX);
  greedy.join();
  victim.join();
  while (q.try_pop().has_value()) {
  }

  EXPECT_TRUE(victim_unblocked)
      << "Victim consumer trapped in wait_unclaimed was starved while greedy "
         "popped "
      << greedy_popped.load();
}

TEST(AuditReproducerTest, WorkConservingFloodPromotionStarvesUnclaimedWaiter) {
  verify_flood_promotion_no_starvation<MPMCQueue<uint64_t, 32>>();
  verify_flood_promotion_no_starvation<
      arch::portable::MPMCQueue<uint64_t, 32>>();
#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
  verify_flood_promotion_no_starvation<
      arch::linux_rseq::MPMCQueue<uint64_t, 32>>();
#endif

  // Verify `try_push_bulk(..., 1)` wakes an unclaimed sleeper even when a prior
  // item sits at `head_` (`base_ticket != head_`).
  {
    using queue::detail::QueueTestPeer;
    MPMCQueue<uint64_t, 32> q;
    {
      std::thread c1([&] { (void)q.pop(); });
      std::thread c2([&] { (void)q.pop(); });
      while (!QueueTestPeer::mpmc_cons_work_conserving(q)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      q.push(1U);
      q.push(2U);
      c1.join();
      c2.join();
    }
    std::atomic<uint64_t> sum{0};
    std::thread s1([&] { sum.fetch_add(q.pop(), std::memory_order_relaxed); });
    std::thread s2([&] { sum.fetch_add(q.pop(), std::memory_order_relaxed); });
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    const std::array<uint64_t, 1> item1{10U};
    const std::array<uint64_t, 1> item2{20U};
    ASSERT_EQ(q.try_push_bulk(std::span<const uint64_t>{item1}), 1U);
    ASSERT_EQ(q.try_push_bulk(std::span<const uint64_t>{item2}), 1U);
    s1.join();
    s2.join();
    EXPECT_EQ(sum.load(), 30U);
  }
}

TEST(AuditReproducerTest,
     PerProducerCapacityInvariantsMultiQueueTlsAndTokenWrapStress) {
  using Peer = queue::detail::QueueTestPeer;

  // 1. `capacity()` vs `max_capacity()` vs `size()` vs `num_items` consistency.
  auto verify_per_producer_contract = [](auto& fq) {
    EXPECT_EQ(fq.capacity(), 8U);
    EXPECT_EQ(fq.per_lane_capacity(), 8U);
    EXPECT_GE(fq.max_capacity(), 8U);

    std::barrier lane_ready(2);
    std::barrier check_done(2);
    std::thread helper([&] {
      for (uint64_t i = 1; i <= 8U; ++i) {
        EXPECT_TRUE(fq.try_push(i));
      }
      lane_ready.arrive_and_wait();
      check_done.arrive_and_wait();
    });

    lane_ready.arrive_and_wait();
    std::size_t reported = 0U;
    for (uint64_t i = 101U; i <= 108U; ++i) {
      if (fq.try_push(i, &reported)) {
        EXPECT_GE(reported, 1U);
        EXPECT_LE(reported, fq.max_capacity());
      }
    }
    const std::size_t cur_sz = fq.size();
    EXPECT_LE(cur_sz, fq.max_capacity());
    EXPECT_FALSE(fq.try_push(999U, &reported));
    EXPECT_GE(reported, fq.capacity());
    EXPECT_GE(reported, cur_sz);
    EXPECT_LE(reported, fq.max_capacity());
    check_done.arrive_and_wait();
    helper.join();
    (void)fq.drain([](uint64_t) {});
    EXPECT_TRUE(fq.empty());
  };

  FastMPSCQueue<uint64_t, 8> fmpsc_c;
  arch::portable::FastMPSCQueue<uint64_t, 8> p_fmpsc_c;
  verify_per_producer_contract(fmpsc_c);
  verify_per_producer_contract(p_fmpsc_c);

  // 2. Same-thread alternating across `q1` and `q2` with inverted lane indices
  //    (`sm1 = 0` on `q1`, `sm1 = 1` on `q2`).
  auto verify_inverted_lane_interleaving = [](auto& q1, auto& q2) {
    // Seed `q2` lane 0 from a separate thread so the main thread gets lane 0 on
    // `q1` and lane 1 on `q2`.
    std::barrier seeded(2);
    std::barrier finish_seed(2);
    std::thread holder([&] {
      EXPECT_TRUE(q2.try_push(777U));
      (void)q2.try_pop();
      seeded.arrive_and_wait();
      finish_seed.arrive_and_wait();
    });
    seeded.arrive_and_wait();

    constexpr uint64_t kIters = arch::kTsanEnabled ? 2'000U : 20'000U;
    for (uint64_t i = 1U; i <= kIters; ++i) {
      ASSERT_TRUE(q1.try_push(i));
      ASSERT_TRUE(q2.try_push(i * 2U));
      ASSERT_EQ(q1.try_pop(), i);
      ASSERT_EQ(q2.try_pop(), i * 2U);
    }
    finish_seed.arrive_and_wait();
    holder.join();
    EXPECT_EQ(Peer::lane_overflow_ops(q1), 0U);
    EXPECT_EQ(Peer::lane_overflow_ops(q2), 0U);
  };

  FastMPSCQueue<uint64_t, 64> r_q1;
  FastMPSCQueue<uint64_t, 64> r_q2;
  FastMPMCQueue<uint64_t, 64> r_mq1;
  FastMPMCQueue<uint64_t, 64> r_mq2;
  arch::portable::FastMPSCQueue<uint64_t, 64> p_q1;
  arch::portable::FastMPSCQueue<uint64_t, 64> p_q2;
  arch::portable::FastMPMCQueue<uint64_t, 64> p_mq1;
  arch::portable::FastMPMCQueue<uint64_t, 64> p_mq2;
  verify_inverted_lane_interleaving(r_q1, r_q2);
  verify_inverted_lane_interleaving(r_mq1, r_mq2);
  verify_inverted_lane_interleaving(p_q1, p_q2);
  verify_inverted_lane_interleaving(p_mq1, p_mq2);

  // 3. Portable 63+ thread-lifecycle concurrent lane reclamation stress test:
  //    fill all 15 lanes, then concurrently spawn > 130 short-lived threads
  //    reclaiming lanes against active producers & consumers.
  {
    arch::portable::FastMPMCQueue<uint64_t, 64> pq;
    constexpr std::size_t kRounds = arch::kTsanEnabled ? 70U : 150U;
    std::atomic<bool> stop_cons{false};
    std::atomic<uint64_t> cons_sum{0};
    std::atomic<uint64_t> prod_sum{0};

    std::thread consumer([&] {
      uint64_t acc = 0U;
      while (!stop_cons.load(std::memory_order_acquire) || !pq.empty()) {
        if (auto v = pq.try_pop(); v.has_value()) {
          acc += *v;
        } else {
          std::this_thread::yield();
        }
      }
      cons_sum.store(acc, std::memory_order_release);
    });

    for (std::size_t r = 1U; r <= kRounds; ++r) {
      std::thread t1([&, r] {
        for (uint64_t k = 1U; k <= 16U; ++k) {
          const uint64_t v = r * 100U + k;
          pq.push(v);
          prod_sum.fetch_add(v, std::memory_order_relaxed);
        }
      });
      std::thread t2([&, r] {
        for (uint64_t k = 17U; k <= 32U; ++k) {
          const uint64_t v = r * 100U + k;
          pq.push(v);
          prod_sum.fetch_add(v, std::memory_order_relaxed);
        }
      });
      t1.join();
      t2.join();
    }

    stop_cons.store(true, std::memory_order_release);
    consumer.join();
    while (auto rem = pq.try_pop()) {
      cons_sum.fetch_add(*rem, std::memory_order_relaxed);
    }
    EXPECT_EQ(cons_sum.load(), prod_sum.load());
  }
}

// ============================================================================
// Round-2 Audit Regression & Invariant Tests (`AuditRound2Test`)
// ============================================================================

template <typename UQ>
consteval bool check_unbounded_noexcept_contract() {
  using T = typename UQ::value_type;
  using Range = std::ranges::iota_view<T, T>;
  return !HasRawUnboundedBulkPush<UQ> &&
         !noexcept(std::declval<UQ&>().emplace(std::declval<T&&>())) &&
         !noexcept(std::declval<UQ&>().push(std::declval<const T&>())) &&
         !noexcept(std::declval<UQ&>().push(std::declval<T&&>())) &&
         !noexcept(std::declval<UQ&>().try_push(std::declval<const T&>())) &&
         !noexcept(std::declval<UQ&>().try_push(std::declval<T&&>())) &&
         !noexcept(std::declval<UQ&>().try_push_bulk(std::span<const T>{})) &&
         !noexcept(std::declval<UQ&>().try_push_bulk(std::declval<Range&>())) &&
         noexcept(std::declval<UQ&>().try_pop()) &&
         noexcept(std::declval<UQ&>().pop()) &&
         noexcept(std::declval<const UQ&>().size()) &&
         noexcept(std::declval<const UQ&>().empty()) &&
         std::is_nothrow_destructible_v<UQ>;
}

static_assert(check_unbounded_noexcept_contract<USPSCQueue<uint64_t, 2>>());
static_assert(check_unbounded_noexcept_contract<UMPSCQueue<uint64_t, 2>>());
static_assert(check_unbounded_noexcept_contract<UMPMCQueue<uint64_t, 2>>());
static_assert(check_unbounded_noexcept_contract<
              arch::portable::USPSCQueue<uint64_t, 2>>());
static_assert(check_unbounded_noexcept_contract<
              arch::portable::UMPSCQueue<uint64_t, 2>>());
static_assert(check_unbounded_noexcept_contract<
              arch::portable::UMPMCQueue<uint64_t, 2>>());
#if THETA_QUEUE_HAS_LINUX_RSEQ_BACKEND
static_assert(check_unbounded_noexcept_contract<
              arch::linux_rseq::USPSCQueue<uint64_t, 2>>());
static_assert(check_unbounded_noexcept_contract<
              arch::linux_rseq::UMPSCQueue<uint64_t, 2>>());
static_assert(check_unbounded_noexcept_contract<
              arch::linux_rseq::UMPMCQueue<uint64_t, 2>>());
#endif

// Compile-time static-capacity bounds & `MPSCQueue::next_pow_2` consistency.
static_assert(MPSCQueue<uint64_t>::next_pow_2(0U) == 1U);
static_assert(MPSCQueue<uint64_t>::next_pow_2(1U) == 1U);
static_assert(MPSCQueue<uint64_t>::next_pow_2(2U) == 2U);
static_assert(MPSCQueue<uint64_t>::next_pow_2(3U) == 4U);
static_assert(queue::detail::is_valid_pow2_cap(64U, 1U, sizeof(Payload256)));
static_assert(!queue::detail::is_valid_pow2_cap(std::size_t{1} << 61U, 1U,
                                                sizeof(uint64_t)));
static_assert(!queue::detail::is_valid_pow2_cap((SIZE_MAX >> 1U) + 2U, 1U, 1U));
static_assert(!queue::detail::is_valid_pow2_cap(std::size_t{1} << 56U, 1U,
                                                sizeof(Payload256)));
static_assert(!queue::detail::is_valid_pow2_cap(std::size_t{1} << 53U, 1U,
                                                sizeof(Payload256), 15U));

template <typename UQ>
void verify_unbounded_slab_oom_safety() {
  using Peer = queue::detail::QueueTestPeer;
  struct ResetFaultGuard {
    ~ResetFaultGuard() noexcept { Peer::clear_alloc_fail_countdown(); }
  } guard;

  std::atomic<int64_t> live{0};
  {
    UQ q;  // `kLgSlab == 2` (`kSlabCap == 4`)
    for (uint64_t i = 0U; i < 3U; ++i) {
      q.emplace(&live, 10U + i);
    }

    // 1. Final slot of Slab 0 (`((t + 1) & kMask) == 0`): eager next-slab
    //    warming (`try_advance_tail_slab_nothrow`) MUST NOT throw after slot 3
    //    has already been committed!
    Peer::set_alloc_fail_countdown(1U);
    EXPECT_NO_THROW(q.push(TrackedMoveOnly{&live, 13U}));
    Peer::clear_alloc_fail_countdown();
    EXPECT_EQ(q.size(), 4U);

    // 2. Pushing element 4 (`Slab 1` boundary) when heap allocation fails MUST
    //    throw `std::bad_alloc` without orphaning a `tail_` ticket or leaking!
    Peer::set_alloc_fail_countdown(1U);
    EXPECT_THROW(q.push(TrackedMoveOnly{&live, 999U}), std::bad_alloc);
    Peer::clear_alloc_fail_countdown();
    EXPECT_EQ(q.size(), 4U);

    Peer::set_alloc_fail_countdown(1U);
    EXPECT_THROW((void)q.try_push(TrackedMoveOnly{&live, 998U}),
                 std::bad_alloc);
    Peer::clear_alloc_fail_countdown();
    EXPECT_EQ(q.size(), 4U);

    // 3. Consumer `try_pop()` across the slab boundary (`retire_full_slab` when
    //    `s->next == nullptr`) MUST succeed `noexcept` even if heap allocation
    //    would fail!
    Peer::set_alloc_fail_countdown(1U);
    for (uint64_t i = 0U; i < 4U; ++i) {
      const auto v = q.try_pop();
      ASSERT_TRUE(v.has_value());
      EXPECT_EQ(v->value(), 10U + i);
    }
    EXPECT_FALSE(q.try_pop().has_value());
    Peer::clear_alloc_fail_countdown();
    EXPECT_EQ(live.load(), 0);

    // 4. Subsequent pushes across multiple new slabs recover cleanly (`0`
    //    wedged tickets).
    for (uint64_t i = 0U; i < 12U; ++i) {
      q.emplace(&live, 100U + i);
    }
    for (uint64_t i = 0U; i < 12U; ++i) {
      const auto v = q.try_pop();
      ASSERT_TRUE(v.has_value());
      EXPECT_EQ(v->value(), 100U + i);
    }
    EXPECT_EQ(live.load(), 0);

    // 5. Queue destruction at a slab boundary with active OOM fault injection
    //    must never allocate or `std::terminate()`.
    for (uint64_t i = 0U; i < 4U; ++i) {
      q.emplace(&live, 200U + i);
    }
    Peer::set_alloc_fail_countdown(1U);
  }
  Peer::clear_alloc_fail_countdown();
  EXPECT_EQ(live.load(), 0);
}

template <typename UQ>
void verify_unbounded_bulk_oom_strong_guarantee() {
  using Peer = queue::detail::QueueTestPeer;
  struct ResetFaultGuard {
    ~ResetFaultGuard() noexcept { Peer::clear_alloc_fail_countdown(); }
  } guard;

  UQ q;  // `kLgSlab == 2` (`kSlabCap == 4`), 1 initial slab free (`0..3`)
  std::array<uint64_t, 10> batch{};
  for (std::size_t i = 0U; i < batch.size(); ++i) {
    batch[i] = 500U + i;
  }

  // `batch` of 10 requires 2 additional slabs (`Slab 1` for `4..7` and `Slab 2`
  // for `8..9`). Failing on the 2nd slab allocation must throw `std::bad_alloc`
  // with ZERO items committed and ZERO leaked slabs!
  Peer::set_alloc_fail_countdown(2U);
  EXPECT_THROW((void)q.try_push_bulk(std::span<const uint64_t>{batch}),
               std::bad_alloc);
  Peer::clear_alloc_fail_countdown();
  EXPECT_EQ(q.size(), 0U);
  EXPECT_FALSE(q.try_pop().has_value());

  ASSERT_EQ(q.try_push_bulk(std::span<const uint64_t>{batch}), batch.size());
  for (std::size_t i = 0U; i < batch.size(); ++i) {
    ASSERT_EQ(q.try_pop(), 500U + i);
  }
  EXPECT_TRUE(q.empty());
}

TEST(AuditRound2Test, UnboundedSlabOomExceptionSafetyAndZeroConsumerAlloc) {
  verify_unbounded_slab_oom_safety<USPSCQueue<TrackedMoveOnly, 2>>();
  verify_unbounded_slab_oom_safety<UMPSCQueue<TrackedMoveOnly, 2>>();
  verify_unbounded_slab_oom_safety<UMPMCQueue<TrackedMoveOnly, 2>>();
  verify_unbounded_slab_oom_safety<
      arch::portable::USPSCQueue<TrackedMoveOnly, 2>>();
  verify_unbounded_slab_oom_safety<
      arch::portable::UMPSCQueue<TrackedMoveOnly, 2>>();
  verify_unbounded_slab_oom_safety<
      arch::portable::UMPMCQueue<TrackedMoveOnly, 2>>();

  verify_unbounded_bulk_oom_strong_guarantee<USPSCQueue<uint64_t, 2>>();
  verify_unbounded_bulk_oom_strong_guarantee<UMPSCQueue<uint64_t, 2>>();
  verify_unbounded_bulk_oom_strong_guarantee<UMPMCQueue<uint64_t, 2>>();
  verify_unbounded_bulk_oom_strong_guarantee<
      arch::portable::USPSCQueue<uint64_t, 2>>();
  verify_unbounded_bulk_oom_strong_guarantee<
      arch::portable::UMPSCQueue<uint64_t, 2>>();
  verify_unbounded_bulk_oom_strong_guarantee<
      arch::portable::UMPMCQueue<uint64_t, 2>>();

  // Concurrent multi-producer `UMPMCQueue` slab growth under injected OOM +
  // lazy `ParkState` OOM fallback (`activate_park_state_common`).
  {
    using Peer = queue::detail::QueueTestPeer;
    UMPMCQueue<uint64_t, 2> mq;
    constexpr std::size_t kProds = 4U;
    constexpr std::size_t kPerProd = 60U;
    std::atomic<uint64_t> prod_sum{0};
    std::atomic<uint64_t> cons_sum{0};
    std::atomic<std::size_t> done_prods{0};

    std::vector<std::thread> prods;
    prods.reserve(kProds);
    for (std::size_t p = 0U; p < kProds; ++p) {
      prods.emplace_back([&, p] {
        for (std::size_t i = 1U; i <= kPerProd; ++i) {
          const uint64_t v = (p * 1000U) + i;
          if ((i % 7U) == 0U) {
            Peer::set_alloc_fail_countdown(1U);
          }
          for (;;) {
            try {
              mq.push(v);
              break;
            } catch (const std::bad_alloc&) {
              Peer::clear_alloc_fail_countdown();
            }
          }
          prod_sum.fetch_add(v, std::memory_order_relaxed);
        }
        done_prods.fetch_add(1U, std::memory_order_release);
      });
    }

    std::thread cons([&] {
      uint64_t acc = 0U;
      while (done_prods.load(std::memory_order_acquire) < kProds ||
             !mq.empty()) {
        if (auto v = mq.try_pop(); v.has_value()) {
          acc += *v;
        } else {
          std::this_thread::yield();
        }
      }
      cons_sum.store(acc, std::memory_order_release);
    });

    for (auto& t : prods) {
      t.join();
    }
    Peer::clear_alloc_fail_countdown();
    cons.join();
    while (auto rem = mq.try_pop()) {
      cons_sum.fetch_add(*rem, std::memory_order_relaxed);
    }
    EXPECT_EQ(cons_sum.load(), prod_sum.load());

    // Lazy `ParkState` OOM fallback: blocking `pop()` must politely spin and
    // succeed `noexcept` without `std::terminate()` if `ParkState` alloc fails.
    MPMCQueue<uint64_t, 4> bq;
    SPSCQueue<uint64_t, 4> sq;
    Peer::set_alloc_fail_countdown(1U);
    std::thread delayed_mpmc([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(8));
      bq.push(42U);
    });
    EXPECT_EQ(bq.pop(), 42U);
    delayed_mpmc.join();

    Peer::set_alloc_fail_countdown(1U);
    std::thread delayed_spsc([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(8));
      sq.push(84U);
    });
    EXPECT_EQ(sq.pop(), 84U);
    delayed_spsc.join();
    Peer::clear_alloc_fail_countdown();
  }
}

TEST(AuditRound2Test, LargePayloadPartialAllocFailureDoesNotLeakTurnsBuffer) {
  using Peer = queue::detail::QueueTestPeer;
  struct ResetFaultGuard {
    ~ResetFaultGuard() noexcept { Peer::clear_alloc_fail_countdown(); }
  } guard;

  // 1. Exact Round-2 `OneGiBSlot` reproducer (under ASan/TSan, `bspot` sets
  //    `allocator_may_return_null=0`, so `countdown(2U)` lets `turns_` allocate
  //    on the sanitizer heap and throws `std::bad_alloc` on the 256 GiB `vals_`
  //    allocation without triggering sanitizer `abort()`).
  struct alignas(64) OneGiBSlot {
    std::array<std::byte, (std::size_t{1} << 30)> bytes;
  };
#if THETA_QUEUE_SANITIZED
  Peer::set_alloc_fail_countdown(2U);
#endif
  EXPECT_THROW(
      {
        MPMCQueue<OneGiBSlot> q(QueueOpts{}.set_max_size(256));
        (void)q;
      },
      std::bad_alloc);
#if THETA_QUEUE_SANITIZED
  Peer::set_alloc_fail_countdown(2U);
#endif
  EXPECT_THROW(
      {
        FastMPMCQueue<OneGiBSlot> q(QueueOpts{}.set_max_size(256));
        (void)q;
      },
      std::bad_alloc);
#if THETA_QUEUE_SANITIZED
  Peer::set_alloc_fail_countdown(2U);
#endif
  EXPECT_THROW(
      {
        arch::portable::FastMPMCQueue<OneGiBSlot> q(
            QueueOpts{}.set_max_size(256));
        (void)q;
      },
      std::bad_alloc);
  Peer::clear_alloc_fail_countdown();

  // 2. Deterministic partial-allocation failure at every multi-buffer step
  //    (`step = 1..4`) across `MPMCQueue`, `MPSCQueue`, and `Fast*Queue`.
  for (std::uint32_t step = 1U; step <= 4U; ++step) {
    Peer::set_alloc_fail_countdown(step);
    try {
      MPMCQueue<Payload256> q(QueueOpts{}.set_max_size(16));
      (void)q;
    } catch (const std::bad_alloc&) {
    }
    Peer::set_alloc_fail_countdown(step);
    try {
      MPSCQueue<Payload256> q(QueueOpts{}.set_max_size(16));
      (void)q;
    } catch (const std::bad_alloc&) {
    }
    Peer::set_alloc_fail_countdown(step);
    try {
      FastMPMCQueue<Payload256> q(QueueOpts{}.set_max_size(16));
      (void)q;
    } catch (const std::bad_alloc&) {
    }
    Peer::set_alloc_fail_countdown(step);
    try {
      arch::portable::FastMPMCQueue<Payload256> q(QueueOpts{}.set_max_size(16));
      (void)q;
    } catch (const std::bad_alloc&) {
    }
    Peer::set_alloc_fail_countdown(step);
    try {
      arch::portable::FastMPMCQueue<TrackedMoveOnly> q(
          QueueOpts{}.set_max_size(16));
      (void)q;
    } catch (const std::bad_alloc&) {
    }
  }
  Peer::clear_alloc_fail_countdown();
}

TEST(AuditRound2Test, WordLaneSupportsNonDefaultAndNonAssignableQueueElements) {
  struct StrongOrderId {
    std::uint64_t id;
    explicit StrongOrderId(std::uint64_t v) noexcept : id(v) {}
    StrongOrderId() = delete;
    StrongOrderId(const StrongOrderId&) = default;
    StrongOrderId(StrongOrderId&&) = default;
    StrongOrderId& operator=(const StrongOrderId&) = delete;
    StrongOrderId& operator=(StrongOrderId&&) = delete;
  };
  static_assert(QueueElement<StrongOrderId>);
  static_assert(sizeof(StrongOrderId) == 8U &&
                std::is_trivially_copyable_v<StrongOrderId>);

  struct StrongTag32 {
    std::uint32_t tag;
    explicit StrongTag32(std::uint32_t v) noexcept : tag(v) {}
    StrongTag32() = delete;
    StrongTag32(const StrongTag32&) = default;
    StrongTag32(StrongTag32&&) = default;
    StrongTag32& operator=(const StrongTag32&) = delete;
    StrongTag32& operator=(StrongTag32&&) = delete;
  };
  static_assert(QueueElement<StrongTag32>);
  static_assert(sizeof(StrongTag32) == 4U &&
                std::is_trivially_copyable_v<StrongTag32>);

  struct MoveOnlyWord {
    std::uint64_t token;
    explicit MoveOnlyWord(std::uint64_t v) noexcept : token(v) {}
    MoveOnlyWord() = delete;
    MoveOnlyWord(const MoveOnlyWord&) = delete;
    MoveOnlyWord(MoveOnlyWord&&) noexcept = default;
    MoveOnlyWord& operator=(const MoveOnlyWord&) = delete;
    MoveOnlyWord& operator=(MoveOnlyWord&&) = delete;
  };
  static_assert(QueueElement<MoveOnlyWord>);
  static_assert(sizeof(MoveOnlyWord) == 8U &&
                std::is_trivially_copyable_v<MoveOnlyWord>);

  FastMPSCQueue<StrongOrderId, 4> fmpsc;
  FastMPMCQueue<StrongOrderId, 4> fmpmc;
  arch::portable::FastMPSCQueue<StrongOrderId, 4> p_fmpsc;
  arch::portable::FastMPMCQueue<StrongOrderId, 4> p_fmpmc;

  ASSERT_TRUE(fmpsc.try_emplace(101U));
  ASSERT_TRUE(fmpmc.try_push(StrongOrderId{202U}));
  ASSERT_TRUE(p_fmpsc.try_emplace(252U));
  ASSERT_TRUE(p_fmpmc.try_emplace(303U));

  const auto a = fmpsc.try_pop();
  ASSERT_TRUE(a.has_value());
  EXPECT_EQ(a->id, 101U);
  EXPECT_EQ(fmpmc.pop().id, 202U);
  EXPECT_EQ(p_fmpsc.pop().id, 252U);
  std::uint64_t drained = 0;
  EXPECT_EQ(p_fmpmc.drain([&](StrongOrderId&& x) { drained = x.id; }), 1U);
  EXPECT_EQ(drained, 303U);

  // Sub-8B (`4B`) `StrongTag32` + move-only `MoveOnlyWord` across multi-lane
  // consumer steals and `> 15`-producer overflow into `fallback_`.
  auto verify_overflow_and_steal = []<typename Q>(Q& q, auto make_elem,
                                                  auto get_id) {
    using Elem = typename Q::value_type;
    constexpr std::size_t kProds = 18U;
    std::barrier all_live(kProds);
    std::atomic<std::uint64_t> expected_sum{0};
    std::vector<std::thread> prods;
    prods.reserve(kProds);
    for (std::size_t p = 1U; p <= kProds; ++p) {
      prods.emplace_back([&, p] {
        all_live.arrive_and_wait();
        const auto v = static_cast<std::uint64_t>(p * 10U);
        q.emplace(make_elem(v));
        q.push(Elem{make_elem(v + 1U)});
        expected_sum.fetch_add((2U * v) + 1U, std::memory_order_relaxed);
      });
    }
    for (auto& t : prods) {
      t.join();
    }
    std::uint64_t got_sum = 0U;
    std::size_t popped = 0U;
    while (popped < 18U) {
      if (auto item = q.try_pop(); item.has_value()) {
        got_sum += get_id(*item);
        ++popped;
      }
    }
    popped += q.drain([&](Elem&& item) { got_sum += get_id(item); });
    EXPECT_EQ(popped, kProds * 2U);
    EXPECT_EQ(got_sum, expected_sum.load());
  };

  FastMPSCQueue<StrongOrderId, 64> ov_mpsc;
  FastMPMCQueue<StrongTag32, 64> ov_tag;
  arch::portable::FastMPSCQueue<MoveOnlyWord, 64> ov_p_mpsc;
  arch::portable::FastMPMCQueue<MoveOnlyWord, 64> ov_p_mpmc;

  verify_overflow_and_steal(
      ov_mpsc, [](std::uint64_t v) { return v; },
      [](const StrongOrderId& x) { return x.id; });
  verify_overflow_and_steal(
      ov_tag, [](std::uint64_t v) { return static_cast<std::uint32_t>(v); },
      [](const StrongTag32& x) { return static_cast<std::uint64_t>(x.tag); });
  verify_overflow_and_steal(
      ov_p_mpsc, [](std::uint64_t v) { return v; },
      [](const MoveOnlyWord& x) { return x.token; });
  verify_overflow_and_steal(
      ov_p_mpmc, [](std::uint64_t v) { return v; },
      [](const MoveOnlyWord& x) { return x.token; });
}

TEST(AuditRound2Test, PortableWaitBucketCollisionNeverStealsSingleWakeup) {
  using Peer = queue::detail::QueueTestPeer;
  auto bucket_of = [](std::uintptr_t addr) noexcept -> std::size_t {
    const std::uintptr_t x = addr >> 6U;
    return static_cast<std::size_t>((x ^ (x >> 6U)) & 63U);
  };

  auto verify_collision = [&]<typename Q>(auto get_epoch_addr,
                                          std::size_t align_step) {
    constexpr std::size_t kCount = 65U;
    std::vector<std::unique_ptr<Q>> qs;
    qs.reserve(kCount);
    std::array<int, 64> seen{};
    seen.fill(-1);
    int idx_a = -1;
    int idx_b = -1;

    for (std::size_t i = 0U; i < kCount; ++i) {
      qs.push_back(std::make_unique<Q>());
      const std::size_t b = bucket_of(get_epoch_addr(*qs[i]));
      if (seen[b] != -1) {
        idx_a = seen[b];
        idx_b = static_cast<int>(i);
        break;
      }
      seen[b] = static_cast<int>(i);
    }
    ASSERT_GE(idx_a, 0);
    ASSERT_GE(idx_b, 0);
    auto& qa = *qs[static_cast<std::size_t>(idx_a)];
    auto& qb = *qs[static_cast<std::size_t>(idx_b)];

    // Park an idle waiter `c_a` at the head of the shared `PortableWaitBucket`.
    std::thread c_a([&] { EXPECT_EQ(qa.pop(), 999'999U); });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    constexpr std::size_t kPings = 32U;
    std::vector<std::uint64_t> wake_ns(kPings, 0U);
    std::atomic<std::uint64_t> push_ts{0U};
    std::barrier next_round(2);

    std::thread c_b([&] {
      for (std::size_t i = 0U; i < kPings; ++i) {
        next_round.arrive_and_wait();
        const uint64_t v = qb.pop();
        const auto now = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        const std::uint64_t t0 = push_ts.load(std::memory_order_acquire);
        wake_ns[i] = now > t0 ? (now - t0) : 0U;
        EXPECT_EQ(v, i + 1U);
      }
    });

    for (std::size_t i = 0U; i < kPings; ++i) {
      if (i > 0U && align_step > 1U) {
        for (std::size_t pad = 1U; pad < align_step; ++pad) {
          ASSERT_TRUE(qb.try_push(0U));
          ASSERT_EQ(qb.try_pop(), 0U);
        }
      }
      next_round.arrive_and_wait();
      std::this_thread::sleep_for(std::chrono::microseconds(150));
      push_ts.store(static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count()),
                    std::memory_order_release);
      qb.push(i + 1U);
    }
    c_b.join();

    qa.push(999'999U);
    c_a.join();

    std::sort(wake_ns.begin(), wake_ns.end());
    const std::uint64_t median_wake_ns = wake_ns[kPings / 2U];
    if constexpr (!arch::kTsanEnabled) {
      EXPECT_LT(median_wake_ns, 80'000U)
          << "Colliding PortableWaitBucket wakeup stalled near 100us timeout "
             "(median="
          << median_wake_ns << " ns)";
    }
  };

  verify_collision.template operator()<arch::portable::SPSCQueue<uint64_t, 16>>(
      [](auto& q) { return Peer::spsc_cons_epoch_addr(q); }, 1U);
  verify_collision.template operator()<arch::portable::MPMCQueue<uint64_t, 16>>(
      [](auto& q) { return Peer::mpmc_cons_stripe0_epoch_addr(q); }, 16U);
}

}  // namespace
}  // namespace theta
