#pragma once
#include "../cross_core_queue/common.h"

constexpr unsigned max_lanes = 32;
struct WarpState {
  Shared queue;
  uint32_t digest[rounds][max_lanes];
  uint32_t processed[2][max_lanes];
  uint32_t prime_errors[max_lanes];
  uint32_t errors[max_lanes];
};
