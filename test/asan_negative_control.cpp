// The negative control of the front-end AddressSanitizer + UBSan phase
// (CMakeLists.txt, FASTLIO_TEST_SANITIZER=address,undefined).
//
// Deliberately writes one byte past a heap allocation. Built only with
// FASTLIO_TEST_SANITIZER=address,undefined, through the same target-level
// function that instruments the node test component and unit suites, and never
// registered with CTest. The parent repository's `tools/ci/run_local.sh sanitize asan`
// runs it under the phase's own ASAN_OPTIONS/UBSAN_OPTIONS and requires
// "ERROR: AddressSanitizer: heap-buffer-overflow" and a nonzero exit before it
// trusts a clean run of the front-end tests.
#include <cstdio>
#include <cstdlib>

int main()
{
  auto * buf = static_cast<volatile char *>(std::malloc(4));
  if (buf == nullptr) {
    return 0;
  }
  buf[4] = 42;  // intentional 1-byte heap-buffer-overflow negative control
  std::printf("asan negative control: %d\n", static_cast<int>(buf[0]));
  std::free(const_cast<char *>(buf));
  return 0;
}
