#include <vortex2.h>
#include <cstdio>
#include <cstring>
#include "common.h"

#define CHECK(expr) do { int rc = (expr); if (rc) { std::fprintf(stderr, "%s failed (%d)\n", #expr, rc); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const char* modes[] = {"plain", "add0", "swap", "swap_x0", "roundtrip"};
    unsigned op = 0;
    while (op < 5 && std::strcmp(modes[op], argv[1]) != 0) ++op;
    if (op == 5) return 2;
    vx_device_h dev{};
    vx_queue_h queue{};
    vx_module_h module{};
    vx_kernel_h kernel{};
    vx_buffer_h buffer{};
    vx_event_h launch{}, read{};
    CHECK(vx_device_open(0, &dev));
    vx_queue_info_t qi{sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
    CHECK(vx_queue_create(dev, &qi, &queue));
    CHECK(vx_module_load_file(dev, "kernel.vxbin", &module));
    CHECK(vx_module_get_kernel(module, "main", &kernel));
    Args args{0, op};
    Output out{11, untouched, untouched, untouched, untouched, untouched};
    CHECK(vx_buffer_create(dev, sizeof(out), VX_MEM_READ | VX_MEM_WRITE, &buffer));
    CHECK(vx_buffer_address(buffer, &args.address));
    CHECK(vx_enqueue_write(queue, buffer, 0, &out, sizeof(out), 0, nullptr, nullptr));
    vx_launch_info_t li{};
    li.struct_size = sizeof(li); li.kernel = kernel; li.ndim = 1;
    li.args_host = &args; li.args_size = sizeof(args);
    li.grid_dim[0] = 1; li.block_dim[0] = 1;
    CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch));
    std::printf("LAUNCHED mode=%s one_CTA one_lane\n", modes[op]);
    std::fflush(stdout);
    CHECK(vx_event_wait_value(launch, 1, VX_TIMEOUT_INFINITE));
    std::puts("LAUNCH retired");
    CHECK(vx_enqueue_read(queue, &out, buffer, 0, sizeof(out), 0, nullptr, &read));
    CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
    const unsigned expect_final = op == AddZero ? 11 : 37;
    const bool ok = out.core < 2 && out.value == expect_final && out.readback == expect_final
        && out.first == (op == SwapDiscard ? untouched : 11)
        && out.second == (op == RoundTrip ? 11 : untouched)
        && out.third == (op == RoundTrip ? 23 : untouched);
    std::printf("RESULT mode=%s core=%u first=%u second=%u third=%u device_read=%u host_read=%u pass=%u\n",
        modes[op], out.core, out.first, out.second, out.third, out.readback, out.value, ok);
    vx_event_release(read); vx_event_release(launch); vx_buffer_release(buffer);
    vx_kernel_release(kernel); vx_module_release(module); vx_queue_release(queue); vx_device_release(dev);
    return ok ? 0 : 3;
}
