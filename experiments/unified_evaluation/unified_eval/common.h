#pragma once
#include <stdint.h>

struct kernel_arg_t {
  uint32_t M, N, K;
  uint64_t A_addr, B_addr, Y_addr, queue_addr, A_panel, B_panel, C_addr;
};
constexpr uint32_t tile_rows = 64, tile_cols = 32;
constexpr uint32_t slot_words = tile_rows * tile_cols;
struct alignas(128) Flag { uint32_t value; };
struct alignas(128) Stage { uint32_t core, tiles, wait_cycles; };
struct TileQueue {
  Flag ready[2], ack[2];
  Stage stage[2];
  alignas(128) float data[2][slot_words];
};
