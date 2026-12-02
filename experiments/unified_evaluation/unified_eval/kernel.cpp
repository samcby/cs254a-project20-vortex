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

template<bool Split, bool Packed = false>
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
  auto fetch = [&](ctx::input_t* dest, unsigned bar, unsigned row, unsigned col, unsigned kk) {
    if constexpr (Packed) {
      vx_barrier_expect_tx(bar, 2);
      vx_dxa_issue_2d_wg(0, bar, dest, 0, (row / kRows * k_tiles + kk / ctx::tileK) * kRows);
      vx_dxa_issue_2d_wg(1, bar, dest + kAElements, 0, (col / kCols * k_tiles + kk / ctx::tileK) * ctx::tileK);
    } else {
      load_tile(dest, bar, row, col, kk);
    }
  };
  if (rank == 0) {
    fetch(smem, cta, (first / columns) * kRows, (first % columns) * kCols, 0);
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
        fetch(smem + next_slot * kInputElements, (next_slot << 8) | cta,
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
    } else if constexpr (Packed) {
      auto c = reinterpret_cast<float*>(arg->C_addr);
      ctx::store_matrix_sync(c + (row + rank * ctx::xtileM) * arg->N + col, frag, arg->N);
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
__kernel void pack_inputs(kernel_arg_t* __UNIFORM__ arg) {
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step = gridDim.x * blockDim.x;
  const unsigned ktiles = arg->K / ctx::tileK;
  const auto* a = reinterpret_cast<const uint16_t*>(arg->A_addr);
  const auto* b = reinterpret_cast<const uint16_t*>(arg->B_addr);
  auto* ap = reinterpret_cast<uint16_t*>(arg->A_panel);
  auto* bp = reinterpret_cast<uint16_t*>(arg->B_panel);
  for (unsigned i = tid; i < arg->M * arg->K; i += step) {
    unsigned panel = i / kAElements, within = i % kAElements;
    unsigned row = panel / ktiles * kRows + within / ctx::tileK;
    unsigned col = panel % ktiles * ctx::tileK + within % ctx::tileK;
    ap[i] = a[row * arg->K + col];
  }
  constexpr unsigned bsize = ctx::tileK * kCols;
  for (unsigned i = tid; i < arg->K * arg->N; i += step) {
    unsigned panel = i / bsize, within = i % bsize;
    unsigned row = panel % ktiles * ctx::tileK + within / kCols;
    unsigned col = panel / ktiles * kCols + within % kCols;
    bp[i] = b[row * arg->N + col];
  }
}

__kernel void gemm_raw(kernel_arg_t* __UNIFORM__ arg) { run_gemm<false,true>(arg); }
__kernel void relu_only(kernel_arg_t* __UNIFORM__ arg) {
  auto c = reinterpret_cast<const float*>(arg->C_addr);
  auto y = reinterpret_cast<float*>(arg->Y_addr);
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < arg->M * arg->N;
       i += blockDim.x * gridDim.x)
    y[i] = __builtin_fmaxf(c[i], 0.0f);
}

__kernel void intra(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t rank = get_sub_group_id();
  const uint32_t lane = threadIdx.x % VX_CFG_NUM_THREADS;
  const uint32_t cta = get_local_group_id();
  const uint32_t first = blockIdx.x;
  const uint32_t stride = gridDim.x;
  const uint32_t columns = arg->N / kCols;
  const uint32_t outputs = (arg->M / kRows) * columns;
  const uint32_t count = 1 + (outputs - 1 - first) / stride;
  const uint32_t k_tiles = arg->K / ctx::tileK;
  const uint32_t input_tiles = count * k_tiles;
  auto smem = reinterpret_cast<ctx::input_t*>(__local_mem());
  auto c_queue = reinterpret_cast<float*>(smem + 2 * kInputElements);
  auto output = reinterpret_cast<float*>(arg->Y_addr);

  if (threadIdx.x == 0) {
    auto& queue = *reinterpret_cast<TileQueue*>(arg->queue_addr);
    queue.stage[first] = {uint32_t(vx_core_id()), count, 0};
  }
  if (rank == kComputeWarps) {
    uint32_t step = 0;
    for (uint32_t q = first; q < outputs; q += stride) {
      const uint32_t row = (q / columns) * kRows;
      const uint32_t col = (q % columns) * kCols;
      for (uint32_t i = 0; i < k_tiles; ++i, ++step) {
        const uint32_t slot = step & 1;
        const uint32_t ready = (slot << 8) | cta;
        if (step >= 2) {
          vx_barrier(((slot + 2) << 8) | cta, kComputeWarps + 1);
        }
        load_tile(smem + slot * kInputElements, ready, row, col, i * ctx::tileK);
        vx_barrier_arrive(ready, kComputeWarps + 1);
      }
    }
    const uint32_t tail = input_tiles > 2 ? input_tiles - 2 : 0;
    for (uint32_t i = tail; i < input_tiles; ++i) {
      vx_barrier((((i & 1) + 2) << 8) | cta, kComputeWarps + 1);
    }
  } else if (rank > kComputeWarps) {
    for (uint32_t q = first; q < outputs; q += stride) {
      const uint32_t row = (q / columns) * kRows;
      const uint32_t col = (q % columns) * kCols;
      vx_barrier((4 << 8) | cta, kComputeWarps + 1);
      const float* tile = c_queue;
      constexpr uint32_t step = VX_CFG_NUM_THREADS;
      const uint32_t first_element = lane;
      for (uint32_t base = first_element; base < kOutputElements; base += step * 4) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t i = base + j * step;
          float value = __builtin_fmaxf(tile[i], 0.0f);
          output[(row + i / kCols) * arg->N + col + i % kCols] = value;
        }
      }
      vx_barrier_arrive((6 << 8) | cta, kComputeWarps + 1);
    }
  } else {
    uint32_t step = 0;
    uint32_t ordinal = 0;
    for (uint32_t q = first; q < outputs; q += stride, ++ordinal) {
      ctx::fragment_acc frag;
      ctx::fill_fragment(frag, 0);
      for (uint32_t i = 0; i < k_tiles; ++i, ++step) {
        const uint32_t slot = step & 1;
        vx_barrier((slot << 8) | cta, kComputeWarps + 1);
        compute_tile(frag, smem + slot * kInputElements, rank);
        vx_barrier_arrive(((slot + 2) << 8) | cta, kComputeWarps + 1);
      }
      if (ordinal > 0) vx_barrier((6 << 8) | cta, kComputeWarps + 1);
      ctx::store_matrix_sync(c_queue + rank * ctx::xtileM * kCols, frag, kCols);
      vx_barrier_arrive((4 << 8) | cta, kComputeWarps + 1);
    }
    vx_barrier((6 << 8) | cta, kComputeWarps + 1);
  }
}
