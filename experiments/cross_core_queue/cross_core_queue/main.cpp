#include <vortex2.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include "common.h"

#define CHECK(expr) do { int rc = (expr); if (rc) { std::fprintf(stderr, "%s failed (%d)\n", #expr, rc); return 1; } } while (0)

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  Args args{};
  args.depth = std::strtoul(argv[1], nullptr, 10);
  args.words = std::strtoul(argv[2], nullptr, 10);
  args.seed = std::strtoul(argv[3], nullptr, 10);
  const bool expect_cache = std::strtoul(argv[4], nullptr, 10) != 0;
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
  if (cores != 2 || warps != 8 || lanes != 32 || cache != expect_cache ||
      !(isa & VX_ISA_EXT_L2CACHE) || !(isa & VX_ISA_STD_A) || (isa & VX_ISA_EXT_L3CACHE)) {
    std::fprintf(stderr, "Unexpected device cores=%llu warps=%llu lanes=%llu ISA=%llx\n",
        (unsigned long long)cores, (unsigned long long)warps, (unsigned long long)lanes, (unsigned long long)isa);
    return 1;
  }
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  CHECK(vx_queue_create(device, &qi, &queue));
  CHECK(vx_module_load_file(device, "kernel.vxbin", &module));
  CHECK(vx_module_get_kernel(module, "main", &kernel));
  Shared state{};
  for (auto& slot : state.data) std::fill_n(slot, max_words, initial_word);
  for (auto& record : state.stats) record.core = std::numeric_limits<uint32_t>::max();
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
  li.block_dim[0] = 1;
  CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch));
  CHECK(vx_enqueue_read(queue, &state, buffer, offset, sizeof(state), 1, &launch, &read));
  CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
  const auto& p = state.stats[0];
  const auto& c = state.stats[1];
  unsigned digest_errors = 0, flag_errors = 0;
  for (unsigned seq = 1; seq <= rounds; ++seq) {
    const uint64_t n = args.words;
    const uint64_t expected = n * (args.seed + seq * 65537ull) + 17 * n * (n ? n - 1 : 0) / 2;
    digest_errors += c.digest[seq - 1] != uint32_t(expected);
  }
  for (uint32_t s = 0; s < args.depth; ++s) {
    const uint32_t last = rounds - ((rounds - 1 - s) % args.depth);
    flag_errors += state.ack[s].value != last || state.ready[s].value != last;
  }
  std::printf("QUEUE depth=%u words=%u seed=%u l1=%u p_core=%u c_core=%u p_done=%u c_done=%u "
              "timeouts=%u prime_errors=%u word_errors=%u digest_errors=%u flag_errors=%u "
              "first_cycles=%u steady24_cycles=%u p_poll=%u c_poll=%u first_bad_round=%u first_bad_word=%u first_bad_value=%u\n",
              args.depth, args.words, args.seed, cache, p.core, c.core, p.completed, c.completed,
              p.timed_out+c.timed_out, c.prime_errors, c.errors, digest_errors, flag_errors,
              c.first-c.origin, c.last-c.eighth, p.poll_cycles, c.poll_cycles,
              c.first_bad_round, c.first_bad_word, c.first_bad_value);
  const bool pass = p.core < 2 && c.core < 2 && p.core != c.core && p.completed == rounds &&
                    c.completed == rounds && !p.timed_out && !c.timed_out && !c.prime_errors &&
                    !c.errors && !digest_errors && !flag_errors;
  vx_event_release(read);
  vx_event_release(launch);
  vx_kernel_release(kernel);
  vx_module_release(module);
  vx_buffer_release(buffer);
  vx_queue_release(queue);
  vx_device_release(device);
  return pass ? 0 : 3;
}
