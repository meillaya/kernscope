// kin::verify — path/complexity budget (todo 30).
//
// eBPF analog: the kernel verifier caps explored work (BPF_COMPLEXITY_LIMIT_
// INSNS 1M / BPF_COMPLEXITY_LIMIT_STATES 64 per instruction) and reports a
// "BPF program is too large" rejection instead of hanging. The kin
// budget does the same per GPU kernel *function*: every state the engine
// explores (basic block visited, instruction processed, range-lattice step)
// must be acquired from the Budget. When the cap is hit the engine stops
// exploring that function and emits an EngineClass::kBudgetExceeded
// diagnostic ("budget exceeded") — a degraded verdict, never a hang.
//
// Default: 65536 state acquisitions per function (documented; configurable
// via VerifierOptions and the --budget CLI flag). The synthetic budget test
// (verify_core) exercises a small cap on a large synthetic function and
// asserts termination < 5s with the budget diagnostic.

#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

namespace kin {
namespace verify {

/// Per-function explored-state budget. Thread-affine (single-threaded use).
class Budget {
 public:
  /// Default per-function cap on explored states (documented default).
  static constexpr uint64_t kDefaultMaxStatesPerFunction = 65536;

  explicit Budget(uint64_t max_states_per_function = kDefaultMaxStatesPerFunction)
      : max_states_per_function_(max_states_per_function) {}

  /// Wall-clock cap for one file's analysis, in milliseconds (0 = no cap).
  ///
  /// A pathological input can burn CPU without ever exhausting the state
  /// cap (one huge function with expensive per-instruction work). The
  /// deadline produces the same graceful outcome as a state-budget hit:
  /// the function latches as exceeded and the engine reports a degraded
  /// verdict instead of the process hanging.
  void set_time_budget_ms(uint64_t ms);

  /// Resets the counter for `function` (called when starting a new function).
  void reset(std::string_view function);

  /// Acquires `n` state slots for `function`. Returns false (and latches the
  /// function as exceeded) when the acquisition would cross the cap.
  bool acquire(std::string_view function, uint64_t n = 1);

  /// True once `function` has hit the cap (latched; stays true until reset).
  bool exceeded(std::string_view function) const;

  /// States consumed by `function` so far (0 if never touched).
  uint64_t consumed(std::string_view function) const;

  uint64_t max_states_per_function() const { return max_states_per_function_; }

 private:
  bool deadline_passed();

  uint64_t max_states_per_function_;
  std::chrono::steady_clock::time_point deadline_{};
  bool has_deadline_ = false;
  uint64_t deadline_probe_ = 0;
  std::unordered_map<std::string, uint64_t> consumed_;
  std::unordered_map<std::string, bool> latched_;
};

}  // namespace verify
}  // namespace kin
