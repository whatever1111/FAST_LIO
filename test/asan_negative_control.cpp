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
  // Keep size and index runtime-only so UBSan object-size cannot short-circuit
  // before ASan's shadow-memory heap-buffer-overflow check runs.
  volatile std::size_t size = 4;
  auto * buf = static_cast<volatile char *>(std::malloc(size));
  if (buf == nullptr) {
    return 0;
  }
  volatile std::size_t idx = 4;
  buf[idx] = 42;  // intentional 1-byte heap-buffer-overflow negative control
  std::printf("asan negative control: %d\n", static_cast<int>(buf[0]));
  std::free(const_cast<char *>(buf));
  return 0;
}
