// Queues between pipeline threads.
//  SpscRing    bounded lock-free single-producer/single-consumer ring (capture -> pose,
//              pose -> kinematics, ...). push() never drops: the producer spins/yields and
//              the caller counts the overload instead (pose frames are never dropped).
//  LatestSlot  single-element mailbox for the detector: a newer frame replaces an unread
//              one (counted as a detector drop; the tracker predicts boxes in between).
#pragma once
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace hi {
template <class T>
class SpscRing {
 public:
  explicit SpscRing(size_t capacity) : buf_(capacity + 1) {}
  bool try_push(T v) {
    const size_t h = head_.load(std::memory_order_relaxed);
    const size_t n = (h + 1) % buf_.size();
    if (n == tail_.load(std::memory_order_acquire)) return false;
    buf_[h] = std::move(v);
    head_.store(n, std::memory_order_release);
    return true;
  }
  // Blocks (yielding) until there is room; returns true if it had to wait (overload).
  bool push(T v) {
    bool waited = false;
    while (!try_push(v)) {
      waited = true;
      std::this_thread::yield();
    }
    return waited;
  }
  std::optional<T> try_pop() {
    const size_t t = tail_.load(std::memory_order_relaxed);
    if (t == head_.load(std::memory_order_acquire)) return std::nullopt;
    T v = std::move(buf_[t]);
    tail_.store((t + 1) % buf_.size(), std::memory_order_release);
    return v;
  }
  T pop() {
    for (;;) {
      if (auto v = try_pop()) return std::move(*v);
      std::this_thread::yield();
    }
  }

 private:
  std::vector<T> buf_;
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};
};

template <class T>
class LatestSlot {
 public:
  void put(std::shared_ptr<T> v) {
    auto old = slot_.exchange(std::move(v));
    if (old) dropped_.fetch_add(1, std::memory_order_relaxed);
  }
  std::shared_ptr<T> take() { return slot_.exchange(nullptr); }
  uint64_t dropped() const { return dropped_.load(); }

 private:
  struct Atomic {  // std::atomic<shared_ptr> is C++20; a tiny mutex is fine at 120 Hz
    std::mutex m;
    std::shared_ptr<T> p;
    std::shared_ptr<T> exchange(std::shared_ptr<T> v) {
      std::lock_guard<std::mutex> l(m);
      std::swap(p, v);
      return v;
    }
  } slot_;
  std::atomic<uint64_t> dropped_{0};
};
}  // namespace hi
