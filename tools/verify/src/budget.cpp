#include <kin/verify/budget.h>

#include <string>

namespace kin {
namespace verify {

void Budget::set_time_budget_ms(uint64_t ms) {
  if (ms == 0) {
    has_deadline_ = false;
    return;
  }
  deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  has_deadline_ = true;
}

bool Budget::deadline_passed() {
  // Probe the clock every 1024 acquisitions: steady_clock::now() in the hot
  // loop is measurable, and 1024 states is far below the default 65536 cap.
  if (!has_deadline_ || (++deadline_probe_ & 1023u) != 0) {
    return false;
  }
  return std::chrono::steady_clock::now() > deadline_;
}

void Budget::reset(std::string_view function) {
  std::string key(function);
  consumed_[key] = 0;
  latched_[key] = false;
}

bool Budget::acquire(std::string_view function, uint64_t n) {
  std::string key(function);
  if (latched_[key]) {
    return false;
  }
  if (deadline_passed()) {
    latched_[key] = true;
    return false;
  }
  uint64_t& used = consumed_[key];
  if (used + n > max_states_per_function_) {
    latched_[key] = true;
    return false;
  }
  used += n;
  return true;
}

bool Budget::exceeded(std::string_view function) const {
  auto it = latched_.find(std::string(function));
  return it != latched_.end() && it->second;
}

uint64_t Budget::consumed(std::string_view function) const {
  auto it = consumed_.find(std::string(function));
  return it == consumed_.end() ? 0 : it->second;
}

}  // namespace verify
}  // namespace kin
