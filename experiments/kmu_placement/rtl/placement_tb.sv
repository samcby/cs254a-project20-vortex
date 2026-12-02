`include "VX_define.vh"

// Drive the real KMU and the core-selection fan-out. The two ready/valid
// sinks model core launch receivers; a transfer is sampled before each edge.
module placement_tb;
    import VX_gpu_pkg::*;

    bit clk;
    always #5 clk = ~clk;
    logic reset, start, busy, dcr_valid;
    logic [VX_DCR_ADDR_WIDTH-1:0] dcr_addr;
    logic [VX_DCR_DATA_WIDTH-1:0] dcr_data;
    logic [1:0] ready, valid, eop;
    kmu_req_t [1:0] request;
    VX_kmu_bus_if kmu_link[1]();
    VX_kmu_bus_if core_link[2]();

    VX_kmu kmu (
        .clk(clk), .reset(reset), .start(start), .busy(busy),
        .dcr_req_valid(dcr_valid), .dcr_req_rw(1'b1),
        .dcr_req_addr(dcr_addr), .dcr_req_data(dcr_data),
        .kmu_bus_if(kmu_link[0])
    );
    VX_kmu_bus_arb #(.NUM_INPUTS(1), .NUM_OUTPUTS(2), .DEST_LSB(0), .OUT_BUF(0)) fanout (
        .clk(clk), .reset(reset), .bus_in_if(kmu_link), .bus_out_if(core_link)
    );
    for (genvar i = 0; i < 2; ++i) begin : g_sink
        assign core_link[i].ready = ready[i];
        assign valid[i] = core_link[i].valid;
        assign eop[i] = core_link[i].eop;
        assign request[i] = kmu_req_t'(core_link[i].data);
    end

    int handshakes = 0, launches = 0, completed = 0, stalled_edges = 0;
    int ordinal, initial_count, nx;
    bit rr_ptr;
    string label;
    always @(posedge clk) begin
        if (!reset) begin
            if (!$onehot0(valid & ready)) $fatal(1, "Multiple dispatches on same edge");
            if (|(valid & ready)) handshakes += 1;
        end
    end

    task automatic write_dcr(input logic [VX_DCR_ADDR_WIDTH-1:0] addr, input int value);
        dcr_valid = 1;
        dcr_addr = addr;
        dcr_data = value;
        @(negedge clk);
        dcr_valid = 0;
    endtask

    task automatic launch(input string name, input int grid_x, input int cluster_x,
                          input logic [1:0] first_ready);
        label = name;
        nx = grid_x;
        write_dcr(`VX_DCR_KMU_GRID_DIM_X, grid_x);
        write_dcr(`VX_DCR_KMU_CLUSTER_DIM_X, cluster_x);
        ready = first_ready;
        ordinal = 0;
        initial_count = handshakes;
        launches++;
        start = 1;
        @(negedge clk);
        start = 0;
    endtask

    task automatic check_beat(input bit dst, input bit last);
        kmu_req_t req;
        req = request[dst];
        if (valid !== (2'b01 << dst) || !busy || eop[dst] !== last ||
            req.kind != KMU_KIND_COMPUTE || req.ctx_id != 8'(launches) ||
            req.args.compute.block_idx != {64'b0, 32'(ordinal)} ||
            req.args.compute.grid_dim != {32'd1, 32'd1, 32'(nx)})
            $fatal(1, "%s block=%0d expected_core=%0d valid=%b busy=%b eop=%b grid=%h idx=%h ctx=%0d",
                   label, ordinal, dst, valid, busy, eop[dst], req.args.compute.grid_dim,
                   req.args.compute.block_idx, req.ctx_id);
    endtask

    task automatic take(input bit dst, input bit last = 1);
        #1;
        check_beat(dst, last);
        if (!ready[dst]) $fatal(1, "%s accepting blocked core", label);
        $display("ACCEPT launch=%s block=%0d core=%0d eop=%0d", label, ordinal, dst, last);
        @(negedge clk);
        if (last) rr_ptr = ~dst;
        ordinal++;
        if (handshakes != initial_count + ordinal) $fatal(1, "%s transfer count", label);
    endtask

    task automatic stall(input bit dst, input int ticks);
        kmu_req_t held;
        int before_count;
        ready = ~(2'b01 << dst);  // Wrong core can accept on every stalled cycle.
        #1;
        held = request[dst];
        before_count = handshakes;
        repeat (ticks) begin
            check_beat(dst, 1);
            if (request[dst] !== held || kmu_link[0].ready) $fatal(1, "%s unstable stall", label);
            @(negedge clk);
        end
        if (handshakes != before_count) $fatal(1, "%s consumed blocked request", label);
        $display("STALL launch=%s block=%0d core=%0d edges=%0d", label, ordinal, dst, ticks);
        stalled_edges += ticks;
        ready = 2'b11;
    endtask

    task automatic finish_launch;
        #1;
        if (busy || valid != 0 || handshakes - initial_count != nx)
            $fatal(1, "%s did not retire exactly %0d CTAs", label, nx);
        @(negedge clk);
        completed++;
        $display("PASS case=%s transfers=%0d", label, nx);
    endtask

    task automatic default_on_one_ready(input string name);
        // Force core 0 while core 1 is blocked. A stale reverse pin would stall.
        launch(name, 2, 1, 2'b01);
        take(0);
        ready = 2'b11;
        take(rr_ptr);
        finish_launch();
    endtask

    initial begin
        if (`VX_CFG_NUM_CORES != 2 || `VX_CFG_NUM_CLUSTERS != 1)
            $fatal(1, "test requires exactly two cores");
        reset = 1; start = 0; dcr_valid = 0; ready = 2'b11; rr_ptr = 0;
        repeat (3) @(negedge clk);
        reset = 0;
        write_dcr(`VX_DCR_KMU_GRID_DIM_Y, 1);
        write_dcr(`VX_DCR_KMU_GRID_DIM_Z, 1);
        write_dcr(`VX_DCR_KMU_BLOCK_DIM_X, 32);
        write_dcr(`VX_DCR_KMU_BLOCK_DIM_Y, 1);
        write_dcr(`VX_DCR_KMU_BLOCK_DIM_Z, 1);
        write_dcr(`VX_DCR_KMU_BLOCK_SIZE, 32);
        write_dcr(`VX_DCR_KMU_LMEM_SIZE, 0);
        write_dcr(`VX_DCR_KMU_STARTUP_ADDR0, 'h80000000);
        write_dcr(`VX_DCR_KMU_KERNEL_ENTRY0, 'h80000000);
        write_dcr(`VX_DCR_KMU_STARTUP_ARG0, 'h1000);
        write_dcr(`VX_DCR_KMU_WARP_STEP_X, 32);
        write_dcr(`VX_DCR_KMU_WARP_STEP_Y, 0);
        write_dcr(`VX_DCR_KMU_WARP_STEP_Z, 0);

        launch("default", 2, 1, 2'b11);
        take(rr_ptr); take(rr_ptr);
        finish_launch();

        write_dcr(`VX_DCR_KMU_CTA_PAIR, 32'h0002_0001);
        launch("forward", 2, 1, 2'b10);
        stall(0, 7); take(0); take(1);
        finish_launch();

        write_dcr(`VX_DCR_KMU_CTA_PAIR, 32'h0001_0002);
        launch("reverse", 2, 1, 2'b01);
        stall(1, 9); take(1); stall(0, 5); take(0);
        finish_launch();
        default_on_one_ready("default_after_reverse");

        write_dcr(`VX_DCR_KMU_CTA_PAIR, 32'h0001_0001);
        launch("duplicate_ids_fall_back", 2, 1, 2'b10);
        take(1); ready = 2'b11; take(rr_ptr);
        finish_launch();
        write_dcr(`VX_DCR_KMU_CTA_PAIR, 32'h0003_0002);
        default_on_one_ready("out_of_range_falls_back");
        write_dcr(`VX_DCR_KMU_CTA_PAIR, 32'h0000_0002);
        default_on_one_ready("zero_id_falls_back");

        write_dcr(`VX_DCR_KMU_CTA_PAIR, 32'h0001_0002);
        launch("three_ctas_fall_back", 3, 1, 2'b01);
        take(0); ready=2'b11; take(rr_ptr); take(rr_ptr);
        finish_launch();
        default_on_one_ready("unused_pair_consumed");
        write_dcr(`VX_DCR_KMU_CTA_PAIR, 32'h0001_0002);
        launch("cluster_stays_together", 2, 2, 2'b01);
        take(0, 0); ready = 2'b11; take(0, 1);
        finish_launch();
        default_on_one_ready("default_after_cluster");

        $display("RESULT cases=%0d handshakes=%0d stalled_edges=%0d", completed, handshakes, stalled_edges);
        $display("PASSED!");
        $finish;
    end
    initial begin
        #5000;
        $fatal(1, "timeout");
    end
endmodule

