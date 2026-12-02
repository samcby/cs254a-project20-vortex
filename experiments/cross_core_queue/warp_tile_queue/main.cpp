#include <vortex2.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include "warp_state.h"

#define CHECK(expr) do { int rc = (expr); if (rc) { std::fprintf(stderr, "%s failed (%d)\n", #expr, rc); return 1; } } while (0)

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  Args args{};
  args.depth = std::strtoul(argv[1], nullptr, 10);
  args.words = std::strtoul(argv[2], nullptr, 10);
  args.seed = std::strtoul(argv[3], nullptr, 10);
  const unsigned width = std::strtoul(argv[4], nullptr, 10);
  if (width == 0 || width > max_lanes) return 2;
  if (!args.depth || args.depth > max_depth || args.words > max_words) return 2;
  vx_device_h device{};
  vx_queue_h queue{};
  vx_module_h module{};
  vx_kernel_h kernel{};
  vx_buffer_h buffer{};
  vx_event_h launch{}, read{};
  CHECK(vx_device_open(0, &device));
  uint64_t cores, warps, lanes, isa;
  CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &warps));
  CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &lanes));
  CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa));
  const bool cache = isa & VX_ISA_EXT_DCACHE;
  if (cores != 2 || warps != 8 || lanes != 32 || cache ||
      !(isa & VX_ISA_EXT_L2CACHE) || !(isa & VX_ISA_STD_A) || (isa & VX_ISA_EXT_L3CACHE)) {
    std::fprintf(stderr, "Unexpected device cores=%llu warps=%llu lanes=%llu ISA=%llx\n",
        (unsigned long long)cores, (unsigned long long)warps, (unsigned long long)lanes, (unsigned long long)isa);
    return 1;
  }
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  CHECK(vx_queue_create(device, &qi, &queue));
  CHECK(vx_module_load_file(device, "kernel.vxbin", &module));
  CHECK(vx_module_get_kernel(module, "main", &kernel));
  WarpState state{};
  auto& q = state.queue;
  for (auto& row : state.digest) std::fill_n(row, max_lanes, 0xdeadbeefu);
  for (auto& row : state.processed) std::fill_n(row, max_lanes, UINT32_MAX);
  for (auto& slot : q.data) std::fill_n(slot, max_words, initial_word);
  for (auto& record : q.stats) record.core = std::numeric_limits<uint32_t>::max();
  CHECK(vx_buffer_create(device, sizeof(state) + 127, VX_MEM_READ | VX_MEM_WRITE, &buffer));
  CHECK(vx_buffer_address(buffer, &args.addr));
  const uint64_t offset = (-args.addr) & 127;
  args.addr += offset;
  CHECK(vx_enqueue_write(queue, buffer, offset, &state, sizeof(state), 0, nullptr, nullptr));
  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &args;
  li.args_size = sizeof(args);
  li.ndim = 1;
  li.grid_dim[0] = 2;
  li.block_dim[0] = width;
  CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch));
  CHECK(vx_enqueue_read(queue, &state, buffer, offset, sizeof(state), 1, &launch, &read));
  CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
  const auto& p = q.stats[0];
  const auto& c = q.stats[1];
  unsigned digest_errors = 0, flag_errors = 0, coverage_errors = 0, prime_errors = 0, word_errors = 0;
  for (unsigned lane = 0; lane < max_lanes; ++lane) {
    const bool active = lane < width;
    unsigned count = active && lane < args.words ? 1 + (args.words - 1 - lane) / width : 0;
    for (const auto& role : state.processed)
      coverage_errors += role[lane] != (active ? count * rounds : UINT32_MAX);
    prime_errors += state.prime_errors[lane];
    word_errors += state.errors[lane];
    for (unsigned seq = 1; seq <= rounds; ++seq) {
      const uint64_t n = count;
      const uint64_t first = args.seed + seq * 65537ull + 17 * lane;
      const uint32_t expected = active ? uint32_t(n * first + 17ull * width * n * (n ? n - 1 : 0) / 2) : 0xdeadbeefu;
      digest_errors += state.digest[seq-1][lane] != expected;
    }
  }
  for (uint32_t s = 0; s < args.depth; ++s) {
    const uint32_t last = rounds - ((rounds - 1 - s) % args.depth);
    flag_errors += q.ack[s].value != last || q.ready[s].value != last;
  }
  std::printf("WARP width=%u depth=%u words=%u seed=%u p_core=%u c_core=%u p_done=%u c_done=%u "
              "timeouts=%u prime_errors=%u word_errors=%u digest_errors=%u coverage_errors=%u flag_errors=%u "
              "first_cycles=%u steady24_cycles=%u p_poll=%u c_poll=%u\n",
              width, args.depth, args.words, args.seed, p.core, c.core, p.completed, c.completed,
              p.timed_out+c.timed_out, prime_errors, word_errors, digest_errors, coverage_errors, flag_errors,
              c.first-c.origin, c.last-c.eighth, p.poll_cycles, c.poll_cycles);
  const bool pass = p.core < 2 && c.core < 2 && p.core != c.core && p.completed == rounds &&
                    c.completed == rounds && !p.timed_out && !c.timed_out && !prime_errors &&
                    !word_errors && !digest_errors && !coverage_errors && !flag_errors &&
                    c.last != c.eighth && c.first != c.origin;
  vx_event_release(read);
  vx_event_release(launch);
  vx_kernel_release(kernel);
  vx_module_release(module);
  vx_buffer_release(buffer);
  vx_queue_release(queue);
  vx_device_release(device);
  return pass ? 0 : 3;
}
