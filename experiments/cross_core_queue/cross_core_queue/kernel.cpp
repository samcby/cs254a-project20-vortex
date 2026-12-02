#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

static inline uint32_t now() {
  return static_cast<uint32_t>(vx_rdcycle_sync());
}

static inline void publish(Flag& flag, uint32_t value) {
  asm volatile("amoswap.w.aqrl zero, %1, (%0)" :: "r"(&flag.value), "r"(value) : "memory");
}

static bool wait_for(Flag& flag, uint32_t target, uint32_t& ticks) {
  const uint32_t begin = now();
  for (uint32_t attempt = 0; attempt < 65536; ++attempt) {
    uint32_t observed;
    asm volatile("amoadd.w.aqrl %0, zero, (%1)" : "=r"(observed) : "r"(&flag.value) : "memory");
    if (observed == target) {
      ticks += now() - begin;
      return true;
    }
  }
  return false;
}

__kernel void kernel_main(Args* __UNIFORM__ arg) {
  auto& q = *reinterpret_cast<Shared*>(arg->addr);
  const uint32_t role = blockIdx.x;
  auto& stats = q.stats[role];
  stats.core = vx_core_id();
  uint32_t poll = 0;
  if (role == 1) {
    for (uint32_t slot = 0; slot < arg->depth; ++slot) {
      volatile uint32_t* data = q.data[slot];
      for (uint32_t i = 0; i < arg->words; ++i) {
        if (data[i] != initial_word) ++stats.prime_errors;
      }
    }
    vx_fence();
    stats.origin = now();
    publish(q.start, 1);
  } else if (!wait_for(q.start, 1, poll)) {
    stats.timed_out = 1;
    return;
  }
  poll = 0;
  for (uint32_t seq = 1; seq <= rounds; ++seq) {
    const uint32_t slot = (seq - 1) % arg->depth;
    volatile uint32_t* data = q.data[slot];
    const uint32_t base = arg->seed + seq * 65537u;
    if (role == 0) {
      if (seq > arg->depth && !wait_for(q.ack[slot], seq - arg->depth, poll)) {
        stats.timed_out = 1;
        break;
      }
      for (uint32_t i = 0; i < arg->words; ++i) data[i] = base + i * 17;
      vx_fence();
      publish(q.ready[slot], seq);
    } else {
      if (!wait_for(q.ready[slot], seq, poll)) {
        stats.timed_out = 1;
        break;
      }
      vx_fence();
      uint32_t digest = 0;
      for (uint32_t i = 0; i < arg->words; ++i) {
        const uint32_t actual = data[i];
        digest += actual;
        if (actual != base + i * 17) {
          if (stats.errors == 0) {
            stats.first_bad_round = seq;
            stats.first_bad_word = i;
            stats.first_bad_value = actual;
          }
          ++stats.errors;
        }
      }
      stats.digest[seq - 1] = digest;
      vx_fence();
      publish(q.ack[slot], seq);
    }
    stats.completed = seq;
    if (seq == 1) stats.first = now();
    if (seq == 8) stats.eighth = now();
    if (seq == rounds) stats.last = now();
  }
  stats.poll_cycles = poll;
}
