// kin — the todo-35 CLI (Wave 6 closer).
//
// The full user-facing verifier: ingests CUDA/HIP source through
// libkin_verify (clang -x cuda|hip, host+device merged into ONE
// module by default; --device-only secondary mode), runs the core pipeline
// AND every registered check plugin (the engine dispatches each plugin on
// each kernel), prints a verdict summary + per-check JSON with source
// locations, and performs the approved-IR handoff:
//
//   kin <src.cu|src.hip>
//       [--device-only]   degraded ingestion (device IR only -> symbolic dims)
//       [--json]          emit the full verdict document as JSON on stdout
//       [--out <base>]    approved-IR base name (default: <src> stem, CWD)
//       [--list-checks]   enumerate registered check plugins, then exit 0
//       [--budget N]      per-function explored-state cap (default 65536)
//       [--opt O1|O2]     ingestion optimization level (default O1)
//       [--arch sm_80|gfx1101]  GPU arch (default sm_80 / gfx1101)
//       [--version]
//
// Verdict model: per (kernel, check class) the CLI reports the module-owned
// verdict vocabulary (SAFE, MAY_OOB, SYMBOLIC_DIMS, DIVERGENT_BARRIER,
// BARRIER_MISMATCH, MAY_RACE, UNKNOWN_RACE, PTR_OOB, INVALID_ADDRSPACE_CAST,
// MAY_UNINIT_READ). SAFE is the only approval-class verdict: when every
// emitted verdict is SAFE the verified module is written to <out>.verified.ll
// and the process exits 0; any non-SAFE verdict (including the degraded
// SYMBOLIC_DIMS / SCEV_RECONSTRUCTION_FAILED / BUDGET_EXCEEDED engine
// verdicts) means no bound was proven, so no approved IR is emitted and the
// process exits 1. Ingestion failure exits 2 with the clang diagnostics
// forwarded verbatim (never a crash). Usage errors exit 3.
//
// The verdict vocabulary is the modules' own (embedded in their
// "verdict_json:" diagnostic payloads; the per-check corpus tests parse the
// same payloads); the CLI surfaces those claims per kernel/class instead of
// duplicating module internals, and the lit suite diffs them against the
// committed corpus manifest (tests/verify/manifest.json) — an
// anti-self-report gate: the CLI never sees the manifest.

#include <llvm/Config/llvm-config.h>

#include <kin/verify/budget.h>
#include <kin/verify/check_plugin.h>
#include <kin/verify/diagnostic.h>
#include <kin/verify/ingestion.h>
#include <kin/verify/launch_config.h>

namespace kin {
namespace selftest {
/// Runs the embedded regression corpus; 0 on full match, 4 on any mismatch.
int run(bool json);
}  // namespace selftest
}  // namespace kin

namespace CheckClass = kin::verify::CheckClass;
namespace EngineClass = kin::verify::EngineClass;

namespace {

/// Product identity. Bump the version and, only on a breaking output change,
/// the schema id.
constexpr const char* kVersion = "1.0.0";
constexpr const char* kSchema = "kin/verify/v1";

#if defined(LLVM_VERSION_STRING)
constexpr const char* kLlvmVersion = LLVM_VERSION_STRING;
#else
constexpr const char* kLlvmVersion = "unknown";
#endif

}  // namespace
#include <kin/verify/verifier_state.h>

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

// CheckClass / EngineClass (diagnostic.h) are namespaces: qualified refs only.
using kin::verify::CheckRegistry;
using kin::verify::Diagnostic;
using kin::verify::KernelInfo;
using kin::verify::LaunchConfig;
using kin::verify::Severity;
using kin::verify::VerifierState;

// ---------------------------------------------------------------------------
// Args
// ---------------------------------------------------------------------------

struct Args {
  std::string source;
  bool device_only = false;
  bool json = false;
  bool list_checks = false;
  bool version = false;
  bool selftest = false;
  bool checks = false;
  bool tsv = false;
  /// Promote UNKNOWN to a non-zero exit (CI mode: "prove it or fail").
  bool strict = false;
  std::string out_base;
  uint64_t budget = kin::verify::Budget::kDefaultMaxStatesPerFunction;
  uint64_t time_budget_ms = 60000;
  bool allow_empty = false;
  int opt_level = 1;
  std::string arch;
  std::vector<std::string> extra_args;
};

int usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s [verify] <src.cu|src.hip> [--device-only] [--json]\n"
               "      [--out <base>] [--list-checks] [--budget N]\n"
               "      [--opt O1|O2] [--arch sm_80|gfx1101] [--version]\n"
               "  --device-only   degraded ingestion (device IR only)\n"
               "  --json          verdict document as JSON on stdout\n"
               "  --out <base>    approved-IR base (default: <src> stem in CWD)\n"
               "  --strict        exit 1 when any kernel is UNKNOWN\n"
               "  --list-checks   enumerate registered check plugins\n"
               "  --budget N      per-function explored-state cap\n"
               "  --time-budget MS  wall-clock cap for this file (0 = none)\n"
               "  --allow-empty   accept a file that contains no kernels\n"
               "  --opt O1|O2     ingestion opt level (default O1)\n"
               "  --arch <arch>   GPU arch (default sm_80 / gfx1101)\n"
               "  -I <dir>        add an include directory (repeatable)\n"
               "  -D <name[=v]>   add a preprocessor define (repeatable)\n"
               "  --extra-arg <s> pass <s> to clang verbatim (repeatable)\n"
               "  --tsv           one line per (kernel, check) verdict\n"
               "  --version\n"
               "\n"
               "  kin selftest [--json]   run the embedded regression corpus\n"
               "  kin checks      what each class proves, and whether it can fail\n"
               "exit codes: 0 approved (all verdicts SAFE; IR emitted)\n"
               "            1 error-class verdict (no IR emitted)\n"
               "            2 ingestion failure\n",
               argv0);
  return 3;
}

bool parse_args(int argc, char** argv, Args* out) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device-only") {
      out->device_only = true;
    } else if (arg == "--json") {
      out->json = true;
    } else if (arg == "--strict") {
      out->strict = true;
    } else if (arg == "--list-checks") {
      out->list_checks = true;
    } else if (arg == "--version") {
      out->version = true;
    } else if (arg == "selftest") {
      out->selftest = true;
    } else if (arg == "checks") {
      out->checks = true;
    } else if (arg == "verify" && out->source.empty()) {
      // Explicit subcommand; `kin <file>` remains valid shorthand.
      continue;
    } else if (arg == "--tsv") {
      out->tsv = true;
    } else if (arg == "--out" && i + 1 < argc) {
      out->out_base = argv[++i];
    } else if (arg == "--budget" && i + 1 < argc) {
      out->budget = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--time-budget" && i + 1 < argc) {
      out->time_budget_ms = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--allow-empty") {
      out->allow_empty = true;
    } else if (arg == "--opt" && i + 1 < argc) {
      const std::string level = argv[++i];
      out->opt_level = (level == "O2" || level == "2") ? 2 : 1;
    } else if (arg == "--arch" && i + 1 < argc) {
      out->arch = argv[++i];
    } else if ((arg == "-I" || arg == "--include-dir") && i + 1 < argc) {
      out->extra_args.push_back(std::string("-I") + argv[++i]);
    } else if ((arg == "-D" || arg == "--define") && i + 1 < argc) {
      out->extra_args.push_back(std::string("-D") + argv[++i]);
    } else if (arg == "--extra-arg" && i + 1 < argc) {
      out->extra_args.push_back(argv[++i]);
    } else if (arg.starts_with("--")) {
      std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
      return false;
    } else if (out->source.empty()) {
      out->source = arg;
    } else {
      std::fprintf(stderr, "unexpected extra argument: %s\n", arg.c_str());
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// JSON helpers (module payloads + the CLI document use a restricted grammar:
// objects/arrays/strings/ints/bools — same design as the corpus tests' mini
// parsers).
// ---------------------------------------------------------------------------

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (const char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += c;
    }
  }
  return out;
}

/// Extracts the `"verdict":"..."` field from a module-owned "verdict_json:"
/// payload embedded in a diagnostic message. std::nullopt when the message
/// carries no payload verdict. Module-owned vocabulary; this is the same
/// channel the per-check corpus tests parse (oob/race/ptr emit payloads;
/// barrier derives its verdict from class + severity instead).
std::optional<std::string> payload_verdict(const Diagnostic& d) {
  constexpr const char* kMarker = "verdict_json: ";
  const size_t at = d.message.find(kMarker);
  if (at == std::string::npos) {
    return std::nullopt;
  }
  const std::string payload = d.message.substr(at + std::string(kMarker).size());
  // Scan for the "verdict" key (order-insensitive), then its string value.
  const size_t key = payload.find("\"verdict\"");
  if (key == std::string::npos) {
    return std::nullopt;
  }
  size_t colon = payload.find(':', key);
  if (colon == std::string::npos) {
    return std::nullopt;
  }
  const size_t quote = payload.find('"', colon);
  if (quote == std::string::npos) {
    return std::nullopt;
  }
  const size_t end = payload.find('"', quote + 1);
  if (end == std::string::npos) {
    return std::nullopt;
  }
  return payload.substr(quote + 1, end - quote - 1);
}

// ---------------------------------------------------------------------------
// Verdict model
// ---------------------------------------------------------------------------

/// Three-valued outcome. Only FAIL may fail a build.
///
/// PASS   the check proved the property holds for every access it covers.
/// FAIL   the check proved a violation (a concrete, reported reason).
/// UNKNOWN the check could not decide; `reason` says why, and the coverage
///        counters expose how much of the kernel is undecided. "Could not
///        prove it fits" is NOT "proved it does not fit".
enum class Status { Pass, Fail, Unknown };

const char* status_name(Status s) {
  switch (s) {
    case Status::Pass:
      return "PASS";
    case Status::Fail:
      return "FAIL";
    case Status::Unknown:
      return "UNKNOWN";
  }
  return "UNKNOWN";
}

/// The class table. FAIL is reserved for a PROVEN violation; every other
/// non-SAFE verdict is UNKNOWN. Barrier, race and uninitialized-read findings
/// are advisory in v1 -- they are heuristics, not proofs, and a tool that
/// fails a build on a heuristic is a tool people switch off.
Status status_for(int class_id, const std::string& verdict) {
  if (class_id >= 100) {
    return Status::Unknown;  // engine coverage facts, never defects
  }
  if (verdict == "SAFE") {
    return Status::Pass;
  }
  switch (class_id) {
    case CheckClass::kGlobalOob:
    case CheckClass::kSmemBounds:
      return verdict == "OUT_OF_BOUNDS" ? Status::Fail : Status::Unknown;
    case CheckClass::kPtrArith:
      return verdict == "PTR_OOB" ? Status::Fail : Status::Unknown;
    case CheckClass::kAddrSpaceCast:
      return verdict == "INVALID_ADDRSPACE_CAST" ? Status::Fail
                                                 : Status::Unknown;
    default:
      return Status::Unknown;
  }
}

/// Why a verdict is UNKNOWN, for the JSON `reason` field.
const char* reason_for(int class_id, Status s) {
  if (s != Status::Unknown) {
    return "";
  }
  if (class_id == EngineClass::kSymbolicDims) {
    return "symbolic_dims";
  }
  if (class_id == EngineClass::kBudgetExceeded) {
    return "budget";
  }
  if (class_id == EngineClass::kScevReconstructionFailed) {
    return "scev";
  }
  if (class_id >= 100) {
    return "engine";
  }
  switch (class_id) {
    case CheckClass::kBarrier:
    case CheckClass::kDivergentBarrier:
    case CheckClass::kRace:
    case CheckClass::kUninitRead:
      return "advisory";
    default:
      return "unproven";
  }
}

/// One per-(kernel, check class) verdict. `verdict` uses the module-owned
/// vocabulary; `status` is the contract the exit code and JSON expose.
struct Verdict {
  int check = 0;
  std::string class_name;
  std::string verdict;
  Severity severity = Severity::Info;
  Status status = Status::Pass;
  const char* reason = "";
  std::vector<const Diagnostic*> diagnostics;
};

/// The derived verdict for a (kernel, class) whose diagnostics carry no
/// payload: barrier + engine verdicts are reconstructed from class/severity
/// (module-owned semantics; see the per-check tests).
std::string derived_verdict(int class_id, Severity worst) {
  switch (class_id) {
    case kin::verify::CheckClass::kDivergentBarrier:
      return "DIVERGENT_BARRIER";
    case kin::verify::CheckClass::kBarrier:
      return "BARRIER_MISMATCH";
    case kin::verify::EngineClass::kSymbolicDims:
      return "SYMBOLIC_DIMS";
    case kin::verify::EngineClass::kScevReconstructionFailed:
      return "SCEV_RECONSTRUCTION_FAILED";
    case kin::verify::EngineClass::kBudgetExceeded:
      return "BUDGET_EXCEEDED";
    default:
      break;
  }
  return worst == Severity::Error ? "ERROR" : "WARNING";
}

/// Assembles the per-(kernel, class) verdict from all diagnostics of that
/// class attributed to that kernel. Payload verdicts (oob/race/ptr) win over
/// derived ones (barrier/engine); any non-SAFE payload beats SAFE. When the
/// class had no findings at all the verdict is SAFE (the registered plugin
/// covered it and found nothing — the engine dispatched it on this kernel).
Verdict build_verdict(int class_id, std::vector<const Diagnostic*> diags) {
  Verdict v;
  v.check = class_id;
  v.class_name = kin::verify::check_class_name(class_id);
  v.severity = Severity::Info;
  for (const Diagnostic* d : diags) {
    if (d->severity == Severity::Error) {
      v.severity = Severity::Error;
    } else if (d->severity == Severity::Warning && v.severity != Severity::Error) {
      v.severity = Severity::Warning;
    }
  }
  std::optional<std::string> first_payload;
  std::optional<std::string> first_non_safe;
  for (const Diagnostic* d : diags) {
    if (auto pv = payload_verdict(*d)) {
      if (!first_payload) {
        first_payload = pv;
      }
      if (*pv != "SAFE") {
        first_non_safe = pv;
        break;  // worst-case payload found; no need to scan further
      }
    }
  }
  if (first_non_safe) {
    v.verdict = *first_non_safe;
  } else if (first_payload) {
    v.verdict = *first_payload;
  } else if (!diags.empty()) {
    v.verdict = derived_verdict(class_id, v.severity);
  } else {
    v.verdict = "SAFE";  // plugin covered the class on this kernel, no findings
  }
  v.status = status_for(class_id, v.verdict);
  v.reason = reason_for(class_id, v.status);
  v.diagnostics = std::move(diags);
  return v;
}

/// Kernel / file roll-up: a kernel that has one proven violation is FAIL even
/// if other checks are undecided; a kernel with nothing proven but something
/// undecided is UNKNOWN.
Status worst_status(Status a, Status b) {
  if (a == Status::Fail || b == Status::Fail) {
    return Status::Fail;
  }
  if (a == Status::Unknown || b == Status::Unknown) {
    return Status::Unknown;
  }
  return Status::Pass;
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

std::string tier_name(const LaunchConfig& c) {
  return kin::verify::launch_tier_name(c.tier);
}

/// Canonical kernel label for the verdict document: the demangled name
/// without its parameter list (llvm::demangle yields "name(int*, int)" /
/// "name()"); the manifest + per-check corpus tests use the bare form.
std::string kernel_label(const std::string& demangled) {
  const size_t paren = demangled.find('(');
  if (paren == std::string::npos) {
    return demangled;
  }
  std::string bare = demangled.substr(0, paren);
  while (!bare.empty() && (bare.back() == ' ' || bare.back() == '\t')) {
    bare.pop_back();
  }
  return bare;
}

/// Drops dangling references to erased host functions from the module's
/// annotation globals (llvm.global_ctors / llvm.global_dtors entries and
/// llvm.used / llvm.compiler.used operands). HIP modules carry a host-side
/// global constructor that the host-code projection would otherwise dangle.
void drop_dangling_annotations(
    llvm::Module& m,
    const llvm::SmallPtrSetImpl<llvm::Function*>& dropped) {
  const char* struct_names[] = {"llvm.global_ctors", "llvm.global_dtors"};
  for (const char* name : struct_names) {
    llvm::GlobalVariable* gv = m.getNamedGlobal(name);
    if (gv == nullptr || !gv->hasInitializer()) {
      continue;
    }
    auto* arr = llvm::dyn_cast<llvm::ConstantArray>(gv->getInitializer());
    if (arr == nullptr) {
      continue;
    }
    std::vector<llvm::Constant*> keep;
    for (const llvm::Use& u : arr->operands()) {
      auto* entry = llvm::dyn_cast<llvm::ConstantStruct>(u.get());
      if (entry == nullptr || entry->getNumOperands() < 2 ||
          !dropped.contains(
              llvm::dyn_cast_or_null<llvm::Function>(entry->getOperand(1)))) {
        keep.push_back(llvm::cast<llvm::Constant>(u.get()));
      }
    }
    if (keep.empty()) {
      gv->eraseFromParent();
    } else if (keep.size() != arr->getNumOperands()) {
      llvm::ArrayType* ty =
          llvm::ArrayType::get(arr->getType()->getElementType(), keep.size());
      gv->setInitializer(llvm::ConstantArray::get(ty, keep));
    }
  }
  const char* ptr_names[] = {"llvm.used", "llvm.compiler.used"};
  for (const char* name : ptr_names) {
    llvm::GlobalVariable* gv = m.getNamedGlobal(name);
    if (gv == nullptr || !gv->hasInitializer()) {
      continue;
    }
    auto* arr = llvm::dyn_cast<llvm::ConstantArray>(gv->getInitializer());
    if (arr == nullptr) {
      continue;
    }
    std::vector<llvm::Constant*> keep;
    for (const llvm::Use& u : arr->operands()) {
      if (!dropped.contains(llvm::dyn_cast_or_null<llvm::Function>(u.get()))) {
        keep.push_back(llvm::cast<llvm::Constant>(u.get()));
      }
    }
    if (keep.empty()) {
      gv->eraseFromParent();
    } else if (keep.size() != arr->getNumOperands()) {
      llvm::ArrayType* ty =
          llvm::ArrayType::get(arr->getType()->getElementType(), keep.size());
      gv->setInitializer(llvm::ConstantArray::get(ty, keep));
    }
  }
}

/// Projects the analyzed module onto its GPU code: kernels + every function
/// reachable from them (device helpers), keeping declarations. Host
/// functions (main, launch stubs, host helpers) are erased — the approved
/// artifact is the device code the proofs apply to, and the AMDGPU backend
/// rejects addrspace(0) allocas, which only host functions use.
void strip_host_code(llvm::Module& m) {
  std::vector<llvm::Function*> worklist;
  for (llvm::Function& f : m) {
    if (f.isDeclaration()) {
      continue;
    }
    const llvm::CallingConv::ID cc = f.getCallingConv();
    if (cc == llvm::CallingConv::PTX_Kernel ||
        cc == llvm::CallingConv::AMDGPU_KERNEL ||
        f.hasFnAttribute("kernel")) {
      worklist.push_back(&f);
    }
  }
  llvm::SmallPtrSet<llvm::Function*, 32> reached(worklist.begin(), worklist.end());
  while (!worklist.empty()) {
    llvm::Function* f = worklist.back();
    worklist.pop_back();
    for (llvm::BasicBlock& bb : *f) {
      for (llvm::Instruction& i : bb) {
        if (auto* call = llvm::dyn_cast<llvm::CallBase>(&i)) {
          if (llvm::Function* callee = call->getCalledFunction()) {
            if (reached.insert(callee).second && !callee->isDeclaration()) {
              worklist.push_back(callee);
            }
          }
        }
      }
    }
  }
  std::vector<llvm::Function*> drop;
  for (llvm::Function& f : m) {
    if (!f.isDeclaration() && !reached.contains(&f)) {
      drop.push_back(&f);
    }
  }
  llvm::SmallPtrSet<llvm::Function*, 32> dropped(drop.begin(), drop.end());
  // Rewrite the annotation globals BEFORE erasing: eraseFromParent() deletes
  // the Function object, and a live constant (e.g. a global_ctors entry)
  // would dangle past it.
  drop_dangling_annotations(m, dropped);
  for (llvm::Function* f : drop) {
    f->eraseFromParent();
  }
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!parse_args(argc, argv, &args)) {
    return usage(argv[0]);
  }
  if (args.version) {
    std::printf("kin %s (LLVM %s, %s)\n", kVersion, kLlvmVersion, kSchema);
    return 0;
  }
  if (args.list_checks) {
    const std::vector<CheckRegistry::Entry> checks =
        CheckRegistry::instance().enumerate();
    std::printf("kin: %zu registered check plugin(s)\n",
                checks.size());
    for (const CheckRegistry::Entry& e : checks) {
      std::printf("  %-16s %-40s classes {", e.id.c_str(), e.name.c_str());
      for (size_t j = 0; j < e.class_ids.size(); ++j) {
        if (j) {
          std::printf(", ");
        }
        std::printf("%d", e.class_ids[j]);
      }
      std::printf("}\n");
    }
    return 0;
  }
  if (args.checks) {
    std::printf(
        "kin check classes\n\n"
        "  FAIL-capable  only a PROVEN violation fails the build\n"
        "  advisory      reported as UNKNOWN; never fails (see --strict)\n\n"
        "  class 1   global out-of-bounds        FAIL-capable (Exact launch config)\n"
        "  class 2   shared-memory bounds        FAIL-capable (Exact launch config)\n"
        "  class 5   illegal pointer arithmetic  FAIL-capable (Exact launch config)\n"
        "  class 8   invalid address-space cast  FAIL-capable (structural)\n"
        "  class 3   barrier correctness         advisory\n"
        "  class 6   divergent barriers          advisory\n"
        "  class 4   race-prone shared writes    advisory\n"
        "  class 7   uninitialized reads         advisory\n"
        "  class 100 symbolic launch dims        coverage gap, never a defect\n"
        "  class 101 SCEV reconstruction failed  coverage gap, never a defect\n"
        "  class 102 state budget exhausted      coverage gap, never a defect\n");
    return 0;
  }
  if (args.selftest) {
    return kin::selftest::run(args.json);
  }
  if (args.source.empty()) {
    return usage(argv[0]);
  }

  kin::verify::ClangIngester ingester;
  kin::verify::IngestionOptions options;
  options.device_only = args.device_only;
  options.opt_level = args.opt_level;
  options.gpu_arch = args.arch;
  options.extra_args = args.extra_args;
  kin::verify::IngestionResult result = ingester.ingest(args.source, options);
  if (!result.success) {
    // QA negative contract: forward clang diagnostics verbatim, exit 2.
    std::fprintf(stderr, "kin: ingestion failed (exit 2)\n");
    for (const std::string& line : result.clang_diagnostics) {
      std::fprintf(stderr, "%s\n", line.c_str());
    }
    return 2;
  }

  kin::verify::VerifierOptions vopts;
  vopts.max_states_per_function = args.budget;
  vopts.time_budget_ms = args.time_budget_ms;
  vopts.ingestion_opt_level = args.opt_level;
  auto module = std::shared_ptr<llvm::Module>(std::move(result.module));
  VerifierState state(module, result.context, vopts);
  state.analyze();

  // A file with no kernels is an ingestion outcome, not a clean bill of
  // health: reporting SAFE for zero analysed kernels is exactly the vacuous
  // pass the corpus scan exposed.
  if (state.kernels().empty() && !args.allow_empty) {
    std::fprintf(stderr,
                 "kin: %s: no kernels found (pass --allow-empty to accept)\n",
                 args.source.c_str());
    return 2;
  }

  // Classes the registered plugins cover (the engine dispatches every plugin
  // on every kernel, so each covered class yields a per-kernel verdict).
  std::set<int> plugin_classes;
  for (const auto& p : CheckRegistry::instance().plugins()) {
    for (int c : p->check_class_ids) {
      plugin_classes.insert(c);
    }
  }

  // Per kernel: verdicts grouped by class, in kernel order (contiguous).
  std::vector<std::vector<Verdict>> per_kernel;
  std::vector<Status> kernel_status;
  std::vector<size_t> kernel_decided;  // checks with a PASS/FAIL outcome
  size_t check_pass = 0, check_fail = 0, check_unknown = 0;
  const auto& kernels = state.kernels();
  for (const KernelInfo& ki : kernels) {
    std::set<int> classes = plugin_classes;
    // Engine classes appear only when the engine emitted a diagnostic for
    // this kernel (symbolic dims / SCEV / budget).
    for (const Diagnostic& d : state.diagnostics()) {
      if ((d.function == ki.name || d.function == ki.mangled_name) &&
          d.class_id >= 100) {
        classes.insert(d.class_id);
      }
    }
    std::vector<Verdict> vk;
    for (int c : classes) {
      std::vector<const Diagnostic*> diags;
      for (const Diagnostic& d : state.diagnostics()) {
        if (d.class_id == c &&
            (d.function == ki.name || d.function == ki.mangled_name)) {
          diags.push_back(&d);
        }
      }
      Verdict v = build_verdict(c, std::move(diags));
      switch (v.status) {
        case Status::Fail:
          ++check_fail;
          break;
        case Status::Unknown:
          ++check_unknown;
          break;
        case Status::Pass:
          ++check_pass;
          break;
      }
      vk.push_back(std::move(v));
    }
    Status ks = Status::Pass;
    size_t decided = 0;
    for (const Verdict& v : vk) {
      ks = worst_status(ks, v.status);
      if (v.status != Status::Unknown) {
        ++decided;
      }
    }
    kernel_status.push_back(ks);
    kernel_decided.push_back(decided);
    per_kernel.push_back(std::move(vk));
  }

  size_t kernel_pass = 0, kernel_fail = 0, kernel_unknown = 0;
  Status file_status = Status::Pass;
  for (Status s : kernel_status) {
    if (s == Status::Fail) {
      ++kernel_fail;
    } else if (s == Status::Unknown) {
      ++kernel_unknown;
    } else {
      ++kernel_pass;
    }
    file_status = worst_status(file_status, s);
  }
  const bool strict_fail = args.strict && file_status == Status::Unknown;
  const bool exit_fail = file_status == Status::Fail || strict_fail;
  const std::string summary = status_name(file_status);

  // Approved-IR handoff: emit ONLY when every check on every kernel passed.
  // "Approved" has to mean proven; an UNKNOWN kernel is not approved.
  std::string approved_ir;
  if (file_status == Status::Pass) {
    if (args.out_base.empty()) {
      std::filesystem::path src(args.source);
      args.out_base = src.stem().string();
    }
    approved_ir = args.out_base + ".verified.ll";
    strip_host_code(*module);
    std::error_code ec;
    llvm::raw_fd_ostream os(approved_ir, ec, llvm::sys::fs::OF_Text);
    if (ec) {
      std::fprintf(stderr, "kin: cannot write %s: %s\n",
                   approved_ir.c_str(), ec.message().c_str());
      return 2;
    }
    os << *module;
    os.close();
  }

  // One line per (kernel, check): the stable surface `kin selftest` and the
  // corpus harness diff against. No JSON parsing needed to consume it.
  if (args.tsv) {
    for (size_t k = 0; k < per_kernel.size(); ++k) {
      for (const Verdict& v : per_kernel[k]) {
        std::printf("%s\t%d\t%s\n", kernel_label(kernels[k].name).c_str(),
                    v.check, v.verdict.c_str());
      }
    }
    return 0;
  }

  // Emit the verdict document (JSON or human summary).
  if (args.json) {
    llvm::outs() << "{\n";
    llvm::outs() << "  \"schema\": \"" << kSchema << "\",\n";
    llvm::outs() << "  \"tool\": {\"name\": \"kin\", \"version\": \"" << kVersion
                 << "\", \"llvm\": \"" << kLlvmVersion << "\"},\n";
    llvm::outs() << "  \"source\": \"" << json_escape(args.source) << "\",\n";
    llvm::outs() << "  \"arch\": \""
                 << json_escape(args.arch.empty() ? "auto" : args.arch)
                 << "\",\n";
    llvm::outs() << "  \"ingest\": {\"device_only\": "
                 << (args.device_only ? "true" : "false") << "},\n";
    llvm::outs() << "  \"summary\": {\"verdict\": \"" << summary
                 << "\", \"kernels\": " << kernels.size()
                 << ", \"pass\": " << kernel_pass
                 << ", \"fail\": " << kernel_fail
                 << ", \"unknown\": " << kernel_unknown
                 << ", \"checks\": {\"pass\": " << check_pass
                 << ", \"fail\": " << check_fail
                 << ", \"unknown\": " << check_unknown << "}},\n";
    const std::vector<CheckRegistry::Entry> checks =
        CheckRegistry::instance().enumerate();
    llvm::outs() << "  \"checks\": [";
    for (size_t i = 0; i < checks.size(); ++i) {
      if (i) {
        llvm::outs() << ",";
      }
      llvm::outs() << "\n    {\"id\": \"" << json_escape(checks[i].id)
                   << "\", \"name\": \"" << json_escape(checks[i].name)
                   << "\", \"classes\": [";
      for (size_t j = 0; j < checks[i].class_ids.size(); ++j) {
        if (j) {
          llvm::outs() << ", ";
        }
        llvm::outs() << checks[i].class_ids[j];
      }
      llvm::outs() << "]}";
    }
    llvm::outs() << (checks.empty() ? "],\n" : "\n  ],\n");
    llvm::outs() << "  \"kernels\": [";
    for (size_t k = 0; k < per_kernel.size(); ++k) {
      if (k) {
        llvm::outs() << ",";
      }
      llvm::outs() << "\n    {\"kernel\": \"" << json_escape(kernel_label(kernels[k].name))
                   << "\",\n"
                   << "     \"tier\": \"" << tier_name(kernels[k].config)
                   << "\",\n"
                   << "     \"launch\": \""
                   << json_escape(kernels[k].config.render()) << "\",\n"
                   << "     \"status\": \"" << status_name(kernel_status[k])
                   << "\",\n"
                   << "     \"coverage\": {\"decided\": "
                   << kernel_decided[k] << ", \"unknown\": "
                   << (per_kernel[k].size() - kernel_decided[k]) << "},\n"
                   << "     \"verdicts\": [";
      for (size_t j = 0; j < per_kernel[k].size(); ++j) {
        if (j) {
          llvm::outs() << ",";
        }
        const Verdict& v = per_kernel[k][j];
        llvm::outs() << "\n       {\"check\": " << v.check
                     << ", \"class\": \"" << json_escape(v.class_name)
                     << "\", \"verdict\": \"" << v.verdict
                     << "\", \"status\": \"" << status_name(v.status)
                     << "\", \"reason\": \"" << v.reason
                     << "\", \"severity\": \""
                     << kin::verify::severity_name(v.severity)
                     << "\", \"diagnostics\": [";
        for (size_t di = 0; di < v.diagnostics.size(); ++di) {
          if (di) {
            llvm::outs() << ",";
          }
          const Diagnostic& d = *v.diagnostics[di];
          llvm::outs() << "\n         {\"severity\": \""
                       << kin::verify::severity_name(d.severity)
                       << "\", \"class\": " << d.class_id
                       << ", \"location\": \"" << json_escape(d.loc.render())
                       << "\", \"file\": \"" << json_escape(d.loc.file)
                       << "\", \"line\": " << d.loc.line
                       << ", \"col\": " << d.loc.col
                       << ", \"function\": \"" << json_escape(d.function)
                       << "\", \"instruction\": \""
                       << json_escape(d.instruction) << "\", \"message\": \""
                       << json_escape(d.message) << "\"}";
        }
        llvm::outs() << "]}";
      }
      llvm::outs() << "]\n     }";
    }
    llvm::outs() << (per_kernel.empty() ? "],\n" : "\n  ],\n");
    llvm::outs() << "  \"approved_ir\": "
                 << (approved_ir.empty()
                         ? "null"
                         : ("\"" + json_escape(approved_ir) + "\""))
                 << ",\n";
    llvm::outs() << "  \"exit_code\": " << (exit_fail ? 1 : 0) << "\n";
    llvm::outs() << "}\n";
  } else {
    std::printf("kin: %s (%s) — %zu kernel(s)\n",
                args.source.c_str(),
                args.device_only ? "device-only" : "host+device",
                kernels.size());
    for (size_t k = 0; k < kernels.size(); ++k) {
      const KernelInfo& ki = kernels[k];
      std::printf("  %-7s %s (%s, %zu/%zu decided)\n",
                  status_name(kernel_status[k]),
                  kernel_label(ki.name).c_str(),
                  ki.config.render().c_str(), kernel_decided[k],
                  per_kernel[k].size());
      for (const Verdict& v : per_kernel[k]) {
        if (v.status == Status::Pass) {
          continue;  // human output shows what needs attention
        }
        std::printf("    %-7s [%s] %s%s\n", status_name(v.status),
                    v.class_name.c_str(), v.verdict.c_str(),
                    v.status == Status::Unknown ? " (not proven)" : "");
        for (const Diagnostic* d : v.diagnostics) {
          if (v.status == Status::Fail || d->severity != Severity::Info) {
            std::printf("      %s\n", d->render().c_str());
          }
        }
      }
    }
    std::printf(
        "kin: %s — %zu kernel(s): %zu pass, %zu fail, %zu unknown; "
        "%zu check(s): %zu pass, %zu fail, %zu unknown%s\n",
        summary.c_str(), kernels.size(), kernel_pass, kernel_fail,
        kernel_unknown, check_pass + check_fail + check_unknown, check_pass,
        check_fail, check_unknown,
        approved_ir.empty() ? "" : "; approved IR written");
  }

  return exit_fail ? 1 : 0;
}
