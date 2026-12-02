#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC>;
constexpr uint32_t kComputeWarps = VX_CFG_ISSUE_WIDTH;
constexpr uint32_t kRows = kComputeWarps * ctx::xtileM;
constexpr uint32_t kCols = ctx::xtileN;
constexpr uint32_t kAElements = kRows * ctx::tileK;
constexpr uint32_t kInputElements = kAElements + ctx::tileK * kCols;
constexpr uint32_t kOutputElements = kRows * kCols;

inline __attribute__((always_inline)) void load_tile(ctx::input_t* a, uint32_t bar, uint32_t row,
                      uint32_t col, uint32_t k) {
  vx_barrier_expect_tx(bar, 2);
  vx_dxa_issue_2d_wg(0, bar, a, k, row);
  vx_dxa_issue_2d_wg(1, bar, a + kAElements, col, k);
}

inline __attribute__((always_inline)) void compute_tile(ctx::fragment_acc& frag, ctx::input_t* a, uint32_t rank) {
  auto desc_b = vt::vx_make_smem_desc(a + kAElements, 0);
  auto a_warp = a + rank * ctx::xtileM * ctx::tileK;
#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
  ctx::fragment_a frag_a;
  ctx::load_matrix_sync(frag_a, a_warp, ctx::tileK);
  ctx::wgmma_sync(frag, frag_a, desc_b, frag);
#else
  auto desc_a = vt::vx_make_smem_desc(a_warp, ctx::tileK * sizeof(ctx::input_t));
  ctx::wgmma_sync(frag, desc_a, desc_b, frag);
#endif
}

inline __attribute__((always_inline)) void store_fused(ctx::fragment_acc& frag, float* output, uint32_t row,
                        uint32_t col, uint32_t rank, uint32_t stride) {
#pragma unroll
  for (uint32_t i = 0; i < ctx::fragment_acc::NR; ++i) {
    frag.data[i] = __builtin_fmaxf(frag.data[i], 0.0f);
  }
  ctx::store_matrix_sync(output + (row + rank * ctx::xtileM) * stride + col, frag, stride);
}

static_assert(kRows == tile_rows && kCols == tile_cols);

static inline void publish(Flag& flag, uint32_t value) {
  asm volatile("amoswap.w.aqrl zero, %1, (%0)" :: "r"(&flag.value), "r"(value) : "memory");
}

static inline void wait_seq(Flag& flag, uint32_t target, uint32_t& ticks) {
  const uint32_t begin = vx_rdcycle_sync();
  for (;;) {
    uint32_t seen;
    asm volatile("amoadd.w.aqrl %0, zero, (%1)" : "=r"(seen) : "r"(&flag.value) : "memory");
    if (seen == target) break;
  }
  ticks += uint32_t(vx_rdcycle_sync()) - begin;
}

template<bool Split>
static inline void run_gemm(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t rank = get_sub_group_id();
  const uint32_t cta = get_local_group_id();
  const uint32_t columns = arg->N / kCols;
  const uint32_t outputs = (arg->M / kRows) * columns;
  const uint32_t k_tiles = arg->K / ctx::tileK;
  const uint32_t first = Split ? 0 : blockIdx.x;
  const uint32_t stride = Split ? 1 : gridDim.x;
  auto& queue = *reinterpret_cast<TileQueue*>(arg->queue_addr);
  const bool leader = threadIdx.x == 0;
  uint32_t done = 0, waiting = 0;
  const uint32_t input_tiles = (1 + (outputs - 1 - first) / stride) * k_tiles;
  auto smem = reinterpret_cast<ctx::input_t*>(__local_mem());
  auto output = reinterpret_cast<float*>(arg->Y_addr);
  if (rank == 0) {
    load_tile(smem, cta, (first / columns) * kRows, (first % columns) * kCols, 0);
  }
  uint32_t step = 0;
  for (uint32_t q = first; q < outputs; q += stride) {
    const uint32_t row = (q / columns) * kRows;
    const uint32_t col = (q % columns) * kCols;
    ctx::fragment_acc frag;
    ctx::fill_fragment(frag, 0);
    for (uint32_t i = 0; i < k_tiles; ++i, ++step) {
      const uint32_t slot = step & 1;
      if (rank == 0 && step + 1 < input_tiles) {
        const uint32_t next_slot = slot ^ 1;
        const bool same_output = i + 1 < k_tiles;
        const uint32_t next_q = same_output ? q : q + stride;
        load_tile(smem + next_slot * kInputElements, (next_slot << 8) | cta,
                  (next_q / columns) * kRows, (next_q % columns) * kCols,
                  same_output ? (i + 1) * ctx::tileK : 0);
      }
      const uint32_t bar = (slot << 8) | cta;
      vx_barrier(bar, kComputeWarps);
      compute_tile(frag, smem + slot * kInputElements, rank);
      if (step + 2 < input_tiles) {
        vx_barrier(bar, kComputeWarps);
      }
    }
    if constexpr (Split) {
      const unsigned slot = q & 1;
      if (q >= 2) {
        if (leader) wait_seq(queue.ack[slot], q - 1, waiting);
        vx_barrier((4 << 8) | cta, kComputeWarps);
      }
      ctx::store_matrix_sync(queue.data[slot] + rank * ctx::xtileM * kCols, frag, kCols);
      vx_fence();
      vx_barrier((5 << 8) | cta, kComputeWarps);
      if (leader) publish(queue.ready[slot], q + 1);
    } else {
      store_fused(frag, output, row, col, rank, arg->N);
    }
    ++done;
  }
  if (leader) queue.stage[blockIdx.x] = {uint32_t(vx_core_id()), done, waiting};
}

static void activation(kernel_arg_t* __UNIFORM__ arg) {
  if (get_sub_group_id() != 0) return;
  const unsigned lane = threadIdx.x;
  const unsigned columns = arg->N / kCols;
  const unsigned count = (arg->M / kRows) * columns;
  const unsigned barrier = (5 << 8) | get_local_group_id();
  auto& queue = *reinterpret_cast<TileQueue*>(arg->queue_addr);
  auto* output = reinterpret_cast<float*>(arg->Y_addr);
  uint32_t waiting = 0;
  for (unsigned q = 0; q < count; ++q) {
    const unsigned slot = q & 1;
    if (lane == 0) wait_seq(queue.ready[slot], q + 1, waiting);
    vx_fence();
    const unsigned row = (q / columns) * kRows, col = (q % columns) * kCols;
#pragma unroll 4
    for (unsigned i = lane; i < kOutputElements; i += VX_CFG_NUM_THREADS) {
      output[(row + i / kCols) * arg->N + col + i % kCols] =
          __builtin_fmaxf(queue.data[slot][i], 0.0f);
    }
    vx_fence();
    vx_barrier(barrier, 1);
    if (lane == 0) publish(queue.ack[slot], q + 1);
  }
  if (lane == 0) queue.stage[1] = {uint32_t(vx_core_id()), count, waiting};
}

__kernel void fused(kernel_arg_t* __UNIFORM__ arg) { run_gemm<false>(arg); }
__kernel void split(kernel_arg_t* __UNIFORM__ arg) {
  if (blockIdx.x == 0) run_gemm<true>(arg);
  else activation(arg);
}
