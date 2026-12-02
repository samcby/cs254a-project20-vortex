#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

static inline uint32_t add_zero(volatile uint32_t* ptr) {
    uint32_t old;
    asm volatile("amoadd.w.aqrl %0, zero, (%1)" : "=r"(old) : "r"(ptr) : "memory");
    return old;
}

static inline uint32_t swap(volatile uint32_t* ptr, uint32_t value) {
    uint32_t old;
    asm volatile("amoswap.w.aqrl %0, %2, (%1)" : "=r"(old) : "r"(ptr), "r"(value) : "memory");
    return old;
}

static inline void swap_discard(volatile uint32_t* ptr, uint32_t value) {
    asm volatile("amoswap.w.aqrl zero, %1, (%0)" :: "r"(ptr), "r"(value) : "memory");
}

__kernel void kernel_main(Args* __UNIFORM__ arg) {
    auto& out = *reinterpret_cast<volatile Output*>(arg->address);
    out.core = vx_core_id();
    switch (arg->operation) {
    case Plain:
        out.first = out.value;
        out.value = 37;
        break;
    case AddZero:
        out.first = add_zero(&out.value);
        break;
    case Swap:
        out.first = swap(&out.value, 37);
        break;
    case SwapDiscard:
        swap_discard(&out.value, 37);
        break;
    case RoundTrip:
        out.first = add_zero(&out.value);
        out.second = swap(&out.value, 23);
        out.third = add_zero(&out.value);
        swap_discard(&out.value, 37);
        break;
    }
    vx_fence();
    out.readback = out.value;
}
