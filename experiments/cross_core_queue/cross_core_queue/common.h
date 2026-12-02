#pragma once
#include <stdint.h>

constexpr uint32_t rounds = 32;
constexpr uint32_t max_depth = 4;
constexpr uint32_t max_words = 2048;
constexpr uint32_t initial_word = 0xaaaaaaaau;

struct alignas(128) Flag { uint32_t value; };
struct alignas(128) Stats {
  uint32_t core, completed, timed_out, errors, prime_errors, poll_cycles, first, eighth, last, origin;
  uint32_t first_bad_round, first_bad_word, first_bad_value;
  uint32_t digest[rounds];
};
struct Shared {
  Flag start, ready[max_depth], ack[max_depth];
  Stats stats[2];
  alignas(128) uint32_t data[max_depth][max_words];
};
struct Args { uint64_t addr; uint32_t depth, words, seed; };
