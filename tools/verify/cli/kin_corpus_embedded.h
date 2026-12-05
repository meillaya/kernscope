// Access to the regression corpus compiled into the binary (see
// corpus/tools/embed.py). `kin selftest` uses it so the check that the tool
// works needs no files next to the binary.
#pragma once

namespace kin {
namespace selftest {

struct KinEmbeddedFile {
  const char* name;
  const char* data;
  unsigned long long size;
};

struct KinExpected {
  const char* file;
  const char* kernel;
  int check;
  const char* verdict;
};

extern const KinEmbeddedFile kFiles[];
extern const unsigned kFileCount;
extern const KinExpected kExpected[];
extern const unsigned kExpectedCount;

}  // namespace selftest
}  // namespace kin
