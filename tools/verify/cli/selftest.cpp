// kin selftest — "does this install work?" in one command.
//
// The regression corpus and its expected verdicts are compiled into the
// binary (corpus/tools/embed.py). selftest writes them to a temp dir and runs
// THIS binary over each file with --tsv, then diffs the verdicts. It exercises
// the real CLI path, so a broken toolchain (no clang, no CUDA headers) is
// reported as such rather than as a silent pass.

#include "kin_corpus_embedded.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <utility>

namespace kin {
namespace selftest {
namespace {

std::string self_path() {
  char buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) {
    return "kin";
  }
  buf[n] = '\0';
  return buf;
}

std::string shell_quote(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out += c;
    }
  }
  out += "'";
  return out;
}

/// Runs `<self> --tsv <path>` and returns (kernel, check) -> verdict.
std::map<std::pair<std::string, int>, std::string> verdicts_for(
    const std::string& self, const std::string& path, std::string* err) {
  std::map<std::pair<std::string, int>, std::string> out;
  const std::string cmd =
      shell_quote(self) + " " + shell_quote(path) + " --tsv 2>/dev/null";
  FILE* p = ::popen(cmd.c_str(), "r");
  if (p == nullptr) {
    *err = "cannot run " + self;
    return out;
  }
  char line[4096];
  while (std::fgets(line, sizeof(line), p) != nullptr) {
    // <kernel>\t<check>\t<verdict>
    std::string s(line);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
      s.pop_back();
    }
    const size_t t1 = s.find('\t');
    if (t1 == std::string::npos) {
      continue;
    }
    const size_t t2 = s.find('\t', t1 + 1);
    if (t2 == std::string::npos) {
      continue;
    }
    out[{s.substr(0, t1), std::atoi(s.substr(t1 + 1, t2 - t1 - 1).c_str())}] =
        s.substr(t2 + 1);
  }
  ::pclose(p);
  return out;
}

}  // namespace

int run(bool json) {
  const std::string self = self_path();
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("kin-selftest-" + std::to_string(::getpid()));
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);

  for (unsigned i = 0; i < kFileCount; ++i) {
    std::ofstream fh(dir / kFiles[i].name, std::ios::binary);
    fh.write(kFiles[i].data, static_cast<std::streamsize>(kFiles[i].size));
  }

  // One analysis per file, cached: the manifest names many kernels per file.
  std::map<std::string, std::map<std::pair<std::string, int>, std::string>>
      cache;
  unsigned matched = 0;
  unsigned failed = 0;
  std::string first_error;
  for (unsigned i = 0; i < kExpectedCount; ++i) {
    const KinExpected& e = kExpected[i];
    auto it = cache.find(e.file);
    if (it == cache.end()) {
      std::string err;
      auto v = verdicts_for(self, (dir / e.file).string(), &err);
      if (v.empty() && !err.empty()) {
        if (first_error.empty()) {
          first_error = err;
        }
      }
      it = cache.emplace(e.file, std::move(v)).first;
    }
    const auto got = it->second.find({e.kernel, e.check});
    const std::string actual =
        got == it->second.end() ? std::string("<missing>") : got->second;
    if (actual == e.verdict) {
      ++matched;
    } else {
      ++failed;
      if (!json) {
        std::printf("  FAIL %s:%s check %d: expected %s, got %s\n",
                    e.file, e.kernel, e.check, e.verdict, actual.c_str());
      }
    }
  }

  std::filesystem::remove_all(dir, ec);
  const unsigned total = matched + failed;
  if (json) {
    std::printf("{\"schema\": \"kin/selftest/v1\", \"tool\": \"%s\", "
                "\"corpus\": %u, \"kernels\": %u, \"matched\": %u, "
                "\"failed\": %u, \"verdict\": \"%s\"}\n",
                "kin", kFileCount, kExpectedCount, matched, failed,
                failed == 0 ? "PASS" : "FAIL");
  } else if (failed == 0) {
    std::printf("selftest: PASS — %u/%u corpus verdicts matched across %u "
                "files\n", matched, total, kFileCount);
  } else {
    std::printf("selftest: FAIL — %u/%u matched\n", matched, total);
    if (!first_error.empty()) {
      std::printf("  %s\n", first_error.c_str());
    }
  }
  return failed == 0 ? 0 : 4;
}

}  // namespace selftest
}  // namespace kin
