#ifndef PARLAY_INTERNAL_SPORK_SIGSAFE_PTR_H_
#define PARLAY_INTERNAL_SPORK_SIGSAFE_PTR_H_

#include <atomic>

namespace spork {

template <typename T>
class sigsafe_ptr {
  static_assert(__atomic_always_lock_free(sizeof(T*), 0),
                "sigsafe_ptr relies on being always lock free!");
 private:
  // Accessed only atomically: relaxed, behind signal fences.
  T* ptr;
 public:
  inline void store(T* p) noexcept {
    std::atomic_signal_fence(std::memory_order_release);
    __atomic_store_n(&ptr, p, __ATOMIC_RELAXED);
  }

  inline T* load() const noexcept {
    T* p = __atomic_load_n(&ptr, __ATOMIC_RELAXED);
    std::atomic_signal_fence(std::memory_order_acquire);
    return p;
  }

  inline constexpr sigsafe_ptr() noexcept : ptr(nullptr) {}

  // Not copyable: a copy would bypass load and store.
  sigsafe_ptr(const sigsafe_ptr&) = delete;
  sigsafe_ptr& operator=(const sigsafe_ptr&) = delete;

  // x = p is x.store(p).
  inline sigsafe_ptr& operator=(T* p) noexcept {
    store(p);
    return *this;
  }
};

}  // namespace spork

#endif  // PARLAY_INTERNAL_SPORK_SIGSAFE_PTR_H_
