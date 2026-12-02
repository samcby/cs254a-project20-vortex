#pragma once
#include <stdint.h>

enum Operation { Plain, AddZero, Swap, SwapDiscard, RoundTrip };
constexpr uint32_t untouched = 0xdeadbeef;
struct Args { uint64_t address; uint32_t operation; };
struct Output {
    uint32_t value, core, first, second, third, readback;
};
