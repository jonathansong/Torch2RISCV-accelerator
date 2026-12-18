// Linked into the aarch64 shared engine library (libsa_llm, S1 of
// integrations/llama_vllm_framework_integration.md §4.8): the cross toolchain's
// glibc is 2.38, the board's 2.35 (Ubuntu 22.04). The IREE runtime and the sa
// driver, compiled against the 2.38 headers and linked to its libm, reference
// three symbols at version GLIBC_2.38, so the library would not load on the
// board. Local (hidden) definitions resolve them inside the library: fmod and
// fmodf to their aarch64 base versions (GLIBC_2.17), the C23 strtoul to
// strtoul. (The static sa-llm-run needs none of this.) Check after linking:
//   aarch64-linux-gnu-objdump -T libsa_llm.so | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1   # <= 2.35
// S0 (2026-12-18): with it, a shared build of sa-llm-run loaded and ran through
// ctypes under the board's Python 3.10.
#include <stdlib.h>

__asm__(".symver sa_fmod_217, fmod@GLIBC_2.17");
__asm__(".symver sa_fmodf_217, fmodf@GLIBC_2.17");
double sa_fmod_217(double, double);
float sa_fmodf_217(float, float);

__attribute__((visibility("hidden"))) double fmod(double x, double y) { return sa_fmod_217(x, y); }
__attribute__((visibility("hidden"))) float fmodf(float x, float y) { return sa_fmodf_217(x, y); }

#undef strtoul
__attribute__((visibility("hidden"))) unsigned long __isoc23_strtoul(const char* s, char** end, int base) {
  return strtoul(s, end, base);
}
