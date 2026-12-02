#pragma once
// Register-only, bounded affine recurrence. Each iteration contributes one
// actual fma.s-equivalent instruction per element, with a loop-carried dependency.
template<unsigned Count, typename Values>
inline __attribute__((always_inline)) void postprocess(Values& values) {
#pragma unroll
  for (unsigned j = 0; j < Count; ++j)
    values[j] = __builtin_fmaxf(values[j], 0.0f);
#if POST_ROUNDS > 0
#pragma clang loop unroll(disable)
  for (unsigned r = 0; r < POST_ROUNDS; ++r) {
#pragma unroll
    for (unsigned j = 0; j < Count; ++j)
      asm("fmadd.s %0, %0, %1, %2" : "+f"(values[j]) : "f"(0.984375f), "f"(0.03125f));
  }
#endif
}

