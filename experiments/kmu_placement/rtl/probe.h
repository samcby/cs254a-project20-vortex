// Uses the host harness' device, module, kernel and buffers so all launches
// in a sequence share the same device context and DCR state.
static int probe_ids() {
  CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  CHECK(vx_queue_create(device, &qi, &queue));
  CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  CHECK(vx_module_get_kernel(module_, "placement_probe", &gemm));
  uint32_t ids[64];
  uint64_t addr;
  CHECK(vx_buffer_create(device, sizeof(ids), VX_MEM_READ | VX_MEM_WRITE, &buffers[0]));
  CHECK(vx_buffer_address(buffers[0], &addr));
  vx_launch_info_t li{};
  li.struct_size = sizeof(li); li.kernel = gemm; li.ndim = 1;
  li.args_host = &addr; li.args_size = sizeof(addr);
  li.grid_dim[0] = 2; li.block_dim[0] = 1;
  for (const std::string map : {"default", "0,1", "1,0", "default"}) {
    std::fill_n(ids, 64, UINT32_MAX);
    CHECK(vx_enqueue_write(queue, buffers[0], 0, ids, sizeof(ids), 0, nullptr, nullptr));
    vx_event_h launch{};
    if (map == "default") {
      CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch));
    } else {
      const unsigned pair = map == "0,1" ? 0x00020001u : 0x00010002u;
      vx_command_t cmds[2]{};
      cmds[0].type = VX_COMMAND_DCR_WRITE;
      cmds[0].data.dcr = {VX_DCR_KMU_CTA_PAIR, pair};
      cmds[1].type = VX_COMMAND_LAUNCH;
      cmds[1].data.launch = &li;
      CHECK(vx_enqueue_commands(queue, cmds, 2, 0, nullptr, &launch));
    }
    CHECK(vx_event_wait_value(launch, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(launch);
    vx_event_h read{};
    CHECK(vx_enqueue_read(queue, ids, buffers[0], 0, sizeof(ids), 0, nullptr, &read));
    CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(read);
    const unsigned first = map == "1,0" ? 1 : 0;
    bool ok = ids[0] < 2 && ids[32] < 2;
    if (map != "default")
      ok = ok && ids[0] == first && ids[32] == 1u - first;
    for (unsigned i = 0; i < 64; ++i)
      if (i != 0 && i != 32 && ids[i] != UINT32_MAX) ok = false;
    std::cout << "PROBE requested=" << map << " cta0=" << ids[0] << " cta1=" << ids[32]
              << " pass=" << ok << std::endl;
    if (!ok) { cleanup(); return 1; }
  }
  cleanup();
  std::cout << "PASSED!" << std::endl;
  return 0;
}
