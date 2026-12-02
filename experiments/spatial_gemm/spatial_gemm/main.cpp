#include "common.h"
#include <vortex2.h>
#include <VX_types.h>
#include <dxa.h>
#include <rvfloats.h>
#include <tensor_cfg.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <unistd.h>

namespace vt = vortex::tensor;
using cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::fp16, vt::fp32, WGMMA_NRC>;

vx_device_h device = nullptr;
vx_queue_h queue = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h gemm = nullptr;

vx_buffer_h buffers[4] = {};

void cleanup() {
  for (auto buffer : buffers) {
    if (buffer) { vx_buffer_release(buffer); }
  }
  if (gemm) { vx_kernel_release(gemm); }
  if (module_) { vx_module_release(module_); }
  if (queue) { vx_queue_release(queue); }
  if (device) { vx_device_release(device); }
}

#define CHECK(expr) do { \
  int status = (expr); \
  if (status) { \
    std::cerr << #expr << " failed: " << status << std::endl; \
    cleanup(); \
    std::exit(1); \
  } \
} while (false)

uint16_t encode_half(int value) {
  const float input = value / 16.0f;
  uint32_t bits;
  std::memcpy(&bits, &input, sizeof(bits));
  return rv_ftoh_s(bits, 0, nullptr);
}


uint64_t counter(uint32_t csr, unsigned core) {
  uint64_t value;
  CHECK(vx_device_mpm_query(device, VX_DCR_MPM_CLASS_CORE, csr, core, &value));
  return value;
}

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const std::string mode = argv[1];
  const bool split = mode == "split";
  const bool single = mode == "one_cta";
  kernel_arg_t arg{};
  arg.M = 256; arg.N = 128;
  arg.K = std::strtoul(argv[2], nullptr, 10);
  const unsigned seed = std::strtoul(argv[3], nullptr, 10);
  if ((!split && !single && mode != "fused") || (arg.K != 64 && arg.K != 256)) return 2;
  CHECK(vx_device_open(0, &device));
  uint64_t isa, width, cores, threads, warps;
  CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa));
  CHECK(vx_device_query(device, VX_CAPS_ISSUE_WIDTH, &width));
  CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &threads));
  CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &warps));
  const uint64_t required = VX_ISA_EXT_TCU | VX_ISA_EXT_DXA | VX_ISA_STD_A | VX_ISA_EXT_L2CACHE;
  if ((isa & required) != required || (isa & (VX_ISA_EXT_DCACHE | VX_ISA_EXT_L3CACHE)) ||
      cores != 2 || width != 4 || warps != 8 || threads != 32) return 2;
  const unsigned cta_m = width * cfg::xtileM;
  if (cta_m != tile_rows || cfg::xtileN != tile_cols) return 2;
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  CHECK(vx_queue_create(device, &qi, &queue));
  const uint32_t size_a = arg.M * arg.K, size_b = arg.K * arg.N, size_c = arg.M * arg.N;
  std::vector<int16_t> a(size_a), b(size_b);
  std::vector<uint16_t> a_half(size_a), b_half(size_b);
  std::vector<float> raw(size_c), expected(size_c), output(size_c);
  uint32_t rng = seed;
  for (uint32_t i = 0; i < size_a; ++i) {
    rng = rng * 1664525u + 1013904223u;
    a[i] = i < arg.K ? 0 : static_cast<int>(rng % 33) - 16;
    a_half[i] = encode_half(a[i]);
  }
  for (uint32_t i = 0; i < size_b; ++i) {
    rng = rng * 1664525u + 1013904223u;
    b[i] = i % arg.N == 0 ? 0 : static_cast<int>(rng % 33) - 16;
    b_half[i] = encode_half(b[i]);
  }
  uint32_t positive = 0, negative = 0, zero = 0;
  for (uint32_t r = 0; r < arg.M; ++r) {
    for (uint32_t c = 0; c < arg.N; ++c) {
      int32_t sum = 0;
      for (uint32_t k = 0; k < arg.K; ++k) {
        sum += a[r * arg.K + k] * b[k * arg.N + c];
      }
      const uint32_t i = r * arg.N + c;
      raw[i] = sum / 256.0f;
      expected[i] = std::fmax(raw[i], 0.0f);
      positive += sum > 0; negative += sum < 0; zero += sum == 0;
    }
  }
  if (!positive || !negative || !zero) {
    cleanup(); return 1;
  }

  const unsigned tiles = (arg.M / tile_rows) * (arg.N / tile_cols);
  TileQueue channel{};
  for (auto& stage : channel.stage) stage.core = UINT32_MAX;
  for (auto& slot : channel.data) std::fill_n(slot, slot_words, NAN);
  const unsigned bytes[] = {size_a * 2, size_b * 2, unsigned(sizeof(channel) + 127), size_c * 4};
  uint64_t addr[4];
  for (unsigned i = 0; i < 4; ++i) {
    CHECK(vx_buffer_create(device, bytes[i], VX_MEM_READ | VX_MEM_WRITE, &buffers[i]));
    CHECK(vx_buffer_address(buffers[i], &addr[i]));
  }
  const unsigned offset = (-addr[2]) & 127;
  arg.A_addr = addr[0]; arg.B_addr = addr[1]; arg.queue_addr = addr[2] + offset; arg.Y_addr = addr[3];
  std::fill(output.begin(), output.end(), NAN);
  CHECK(vx_enqueue_write(queue, buffers[0], 0, a_half.data(), bytes[0], 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(queue, buffers[1], 0, b_half.data(), bytes[1], 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(queue, buffers[2], offset, &channel, sizeof(channel), 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(queue, buffers[3], 0, output.data(), bytes[3], 0, nullptr, nullptr));
  CHECK(vortex::dxa::program_2d(device, 0, arg.A_addr, arg.K, arg.M,
                               arg.K * 2, cfg::tileK, cta_m, 2));
  CHECK(vortex::dxa::program_2d(device, 1, arg.B_addr, arg.N, arg.K,
                               arg.N * 2, cfg::xtileN, cfg::tileK, 2));
  CHECK(vortex::dxa::set_layout(device, 1, vortex::dxa::Layout::BlockMajor, 2, 2));
  CHECK(vortex::dxa::set_tile_geometry(device, 1, cfg::tcN, cfg::b_blk_k));
  CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));

  CHECK(vx_module_get_kernel(module_, split ? "split" : "fused", &gemm));
  vx_launch_info_t li{};
  li.struct_size = sizeof(li); li.kernel = gemm; li.ndim = 1;
  li.args_host = &arg; li.args_size = sizeof(arg);
  li.grid_dim[0] = single ? 1 : 2;
  li.block_dim[0] = width * threads;
  li.lmem_size = 2 * (cta_m + cfg::xtileN) * cfg::tileK * sizeof(uint16_t);
  CHECK(vx_check_occupancy(device, li.block_dim[0], li.lmem_size));
  const uint64_t begin[] = {counter(VX_CSR_MCYCLE, 0), counter(VX_CSR_MCYCLE, 1)};
  vx_event_h launch, read;
  CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch));
  CHECK(vx_event_wait_value(launch, 1, VX_TIMEOUT_INFINITE));
  const uint64_t cycles[] = {counter(VX_CSR_MCYCLE, 0) - begin[0], counter(VX_CSR_MCYCLE, 1) - begin[1]};
  const uint64_t tcu[] = {counter(VX_CSR_MPM_INSTR_TCU, 0), counter(VX_CSR_MPM_INSTR_TCU, 1)};
  CHECK(vx_enqueue_read(queue, output.data(), buffers[3], 0, bytes[3], 1, &launch, &read));
  CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read);
  CHECK(vx_enqueue_read(queue, &channel, buffers[2], offset, sizeof(channel), 1, &launch, &read));
  CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read);
  vx_event_release(launch);
  unsigned errors = 0, slot_errors = 0, flag_errors = 0;
  uint64_t hash = 14695981039346656037ull;
  for (unsigned i = 0; i < size_c; ++i) {
    if (output[i] != expected[i]) {
      if (errors < 3) std::cerr << "Output " << i << " got " << output[i] << " expected " << expected[i] << '\n';
      ++errors;
    }
    uint32_t bits;
    std::memcpy(&bits, &output[i], sizeof(bits));
    hash = (hash ^ bits) * 1099511628211ull;
  }
  for (unsigned s = 0; s < 2; ++s) {
    const unsigned q = tiles - 2 + s;
    flag_errors += channel.ready[s].value != (split ? q + 1 : 0);
    flag_errors += channel.ack[s].value != (split ? q + 1 : 0);
    for (unsigned i = 0; i < slot_words; ++i) {
      const unsigned r = q / (arg.N / tile_cols) * tile_rows + i / tile_cols;
      const unsigned c = q % (arg.N / tile_cols) * tile_cols + i % tile_cols;
      slot_errors += split ? channel.data[s][i] != raw[r * arg.N + c] : !std::isnan(channel.data[s][i]);
    }
  }
  const auto& p = channel.stage[0];
  const auto& c = channel.stage[1];
  const bool placed = p.core < 2 && (single ? c.core == UINT32_MAX : c.core < 2 && c.core != p.core);
  const bool tcu_ok = placed && tcu[p.core] && ((split || single) ? tcu[1-p.core] == 0 : tcu[c.core] > 0);
  const bool pass = placed && tcu_ok && cycles[0] == cycles[1] && cycles[0] &&
      p.tiles == ((split || single) ? tiles : tiles/2) && c.tiles == (single ? 0 : p.tiles)
      && !(errors || slot_errors || flag_errors);
  std::cout << "STAGES core0=" << p.core << " core1=" << c.core << " tiles0=" << p.tiles
            << " tiles1=" << c.tiles << " wait0=" << p.wait_cycles << " wait1=" << c.wait_cycles
            << " tcu0=" << tcu[0] << " tcu1=" << tcu[1] << '\n';
  std::cout << "RESULT mode=" << mode << " M=" << arg.M << " N=" << arg.N << " K=" << arg.K
            << " seed=" << seed << " cycles=" << cycles[0] << " cycles1=" << cycles[1]
            << " output_hash=" << hash << " errors=" << errors << " slot_errors=" << slot_errors
            << " flag_errors=" << flag_errors << " positive=" << positive << " negative=" << negative
            << " zero=" << zero << '\n';
  cleanup();
  std::cout << (pass ? "PASSED!" : "FAILED!") << std::endl;
  return pass ? 0 : 1;
}
