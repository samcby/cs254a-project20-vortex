#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "warp_state.h"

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


static bool warp_wait(Flag& flag, uint32_t target, uint32_t& poll, unsigned lane) {
  uint32_t ok = 0;
  if (lane == 0) ok = wait_for(flag, target, poll);
  return vx_shfl_idx(ok, 0, 31, 0) != 0;
}

static void release_slot(Flag& flag, uint32_t seq, unsigned lane) {
  vx_fence();
  __syncthreads();
  if (lane == 0) publish(flag, seq);
}

__kernel void kernel_main(Args* __UNIFORM__ arg) {
  auto& state = *reinterpret_cast<WarpState*>(arg->addr);
  auto& q = state.queue;
  const unsigned role = blockIdx.x, lane = threadIdx.x, width = blockDim.x;
  auto& stats = q.stats[role];
  uint32_t poll = 0, seen = 0, errors = 0;
  if (lane == 0) stats.core = vx_core_id();
  if (role == 1) {
    uint32_t bad = 0;
    for (unsigned slot = 0; slot < arg->depth; ++slot) {
      volatile uint32_t* data = q.data[slot];
      for (unsigned i = lane; i < arg->words; i += width) bad += data[i] != initial_word;
    }
    state.prime_errors[lane] = bad;
    vx_fence();
    __syncthreads();
    if (lane == 0) {
      stats.origin = now();
      publish(q.start, 1);
    }
  } else if (!warp_wait(q.start, 1, poll, lane)) {
    if (lane == 0) stats.timed_out = 1;
    return;
  }
  poll = 0;
  for (uint32_t seq = 1; seq <= rounds; ++seq) {
    const unsigned slot = (seq - 1) % arg->depth;
    volatile uint32_t* data = q.data[slot];
    const uint32_t base = arg->seed + seq * 65537u;
    if (role == 0) {
      if (seq > arg->depth && !warp_wait(q.ack[slot], seq - arg->depth, poll, lane)) {
        if (lane == 0) stats.timed_out = 1;
        break;
      }
      for (unsigned i = lane; i < arg->words; i += width) {
        data[i] = base + 17 * i;
        ++seen;
      }
      release_slot(q.ready[slot], seq, lane);
    } else {
      if (!warp_wait(q.ready[slot], seq, poll, lane)) {
        if (lane == 0) stats.timed_out = 1;
        break;
      }
      vx_fence();
      uint32_t sum = 0;
      for (unsigned i = lane; i < arg->words; i += width) {
        const uint32_t word = data[i];
        sum += word;
        errors += word != base + 17 * i;
        ++seen;
      }
      state.digest[seq-1][lane] = sum;
      release_slot(q.ack[slot], seq, lane);
    }
    if (lane == 0) {
      stats.completed = seq;
      if (seq == 1) stats.first = now();
      if (seq == 8) stats.eighth = now();
      if (seq == rounds) stats.last = now();
    }
  }
  state.processed[role][lane] = seen;
  if (role == 1) state.errors[lane] = errors;
  if (lane == 0) stats.poll_cycles = poll;
}
