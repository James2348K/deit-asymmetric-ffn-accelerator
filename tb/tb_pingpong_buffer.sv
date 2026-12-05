// ==============================================================================
// Testbench:    tb_pingpong_buffer
// Project:      Decoupled Asymmetric FFN Accelerator for Vision Transformers
// Description:  Cycle-accurate verification of pingpong_buffer.sv.
//               Properly handles 1-cycle synchronous SRAM read latency.
// Simulator:    Icarus Verilog (iverilog) + GTKWave
// ==============================================================================

`timescale 1ns / 1ps

module tb_pingpong_buffer;

    // -------------------------------------------------------------------------
    // Parameters & Clock Configuration
    // -------------------------------------------------------------------------
    localparam int DATA_WIDTH = 16;
    localparam int BANK_DEPTH = 64;
    localparam int ADDR_WIDTH = $clog2(BANK_DEPTH);
    localparam int CLK_PERIOD = 10; // 100 MHz clock (10ns period)
    localparam int CHUNK_SIZE = 16; // 16 surviving activations per fine-grained chunk

    logic                  clk;
    logic                  rst_n;

    // Producer Interface (FFN1)
    logic                  wr_valid;
    logic [DATA_WIDTH-1:0] wr_data;
    logic [ADDR_WIDTH-1:0] wr_addr;
    logic                  wr_chunk_done;
    logic                  wr_ready;

    // Consumer Interface (FFN2)
    logic                  rd_valid;
    logic [DATA_WIDTH-1:0] rd_data;
    logic [ADDR_WIDTH-1:0] rd_addr;
    logic                  rd_chunk_done;

    // Test tracking variables
    int error_count;

    // -------------------------------------------------------------------------
    // Device Under Test (DUT) Instantiation
    // -------------------------------------------------------------------------
    pingpong_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BANK_DEPTH(BANK_DEPTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_valid     (wr_valid),
        .wr_data      (wr_data),
        .wr_addr      (wr_addr),
        .wr_chunk_done(wr_chunk_done),
        .wr_ready     (wr_ready),
        .rd_valid     (rd_valid),
        .rd_data      (rd_data),
        .rd_addr      (rd_addr),
        .rd_chunk_done(rd_chunk_done)
    );

    // -------------------------------------------------------------------------
    // Clock Generation
    // -------------------------------------------------------------------------
    always #(CLK_PERIOD / 2) clk = ~clk;

    // -------------------------------------------------------------------------
    // Simulation Initialization & VCD Waveform Dump
    // -------------------------------------------------------------------------
    initial begin
        $dumpfile("pingpong_waveform.vcd");
        $dumpvars(0, tb_pingpong_buffer);

        clk           = 0;
        rst_n         = 0;
        wr_valid      = 0;
        wr_data       = '0;
        wr_addr       = '0;
        wr_chunk_done = 0;
        rd_addr       = '0;
        rd_chunk_done = 0;
        error_count   = 0;

        // Apply Reset (Active Low)
        #(CLK_PERIOD * 3);
        rst_n = 1;
        #(CLK_PERIOD * 2);

        $display("---------------------------------------------------------------");
        $display("[TB START] Starting Ping-Pong Buffer Cycle-Accurate Verification");
        $display("---------------------------------------------------------------");

        // Fork concurrent tasks: FFN1 Producer and FFN2 Consumer
        fork
            ffn1_producer_thread();
            ffn2_consumer_thread();
        join

        #(CLK_PERIOD * 5);
        $display("---------------------------------------------------------------");
        if (error_count == 0) begin
            $display("[TB RESULT] ALL TESTS PASSED! Zero errors encountered.");
            $display("            Dual-bank ping-pong handshakes & latency hiding verified.");
        end else begin
            $display("[TB RESULT] FAILED with %0d errors.", error_count);
        end
        $display("---------------------------------------------------------------");
        $finish;
    end

    // -------------------------------------------------------------------------
    // Producer Thread: Models FFN1 writing multiple chunks of activations
    // -------------------------------------------------------------------------
    task automatic ffn1_producer_thread();
        for (int chunk = 0; chunk < 4; chunk++) begin
            $display("[Time %0t ns] [FFN1] Begin producing Chunk %0d", $time, chunk);

            for (int i = 0; i < CHUNK_SIZE; i++) begin
                @(posedge clk);
                while (!wr_ready) @(posedge clk);

                wr_valid      <= 1'b1;
                wr_addr       <= i;
                wr_data       <= (chunk << 8) | i;
                wr_chunk_done <= (i == CHUNK_SIZE - 1) ? 1'b1 : 1'b0;
            end

            @(posedge clk);
            wr_valid      <= 1'b0;
            wr_chunk_done <= 1'b0;

            // FFN1 compute interval (dense MAC time)
            repeat (5) @(posedge clk);
        end
    endtask

    // -------------------------------------------------------------------------
    // Consumer Thread: Corrected with #1 to prevent Testbench/DUT Race Condition
    // -------------------------------------------------------------------------
    task automatic ffn2_consumer_thread();
        logic [DATA_WIDTH-1:0] expected_data;

        for (int chunk = 0; chunk < 4; chunk++) begin
            // 1. 等待 Ping-Pong Buffer 準備好新 Chunk
            @(posedge clk);
            while (!rd_valid) @(posedge clk);

            $display("[Time %0t ns] [FFN2] Chunk ready detected. Begin consuming Chunk %0d", $time, chunk);

            for (int i = 0; i < CHUNK_SIZE; i++) begin
                // 給定位址
                @(posedge clk);
                rd_addr <= i;

                // 等待時鐘邊緣讓 SRAM 讀出，並加上 #1 避開 Verilog 的 Race Condition！
                @(posedge clk);
                #1; 

                expected_data = (chunk << 8) | i;
                if (rd_data !== expected_data) begin
                    $display("[ERROR] [Time %0t ns] Mismatch in Chunk %0d, Addr %0d: Expected 0x%04h, Got 0x%04h",
                             $time, chunk, i, expected_data, rd_data);
                    error_count++;
                end
            end

            // 發出該 Chunk 讀取與計算完成訊號
            @(posedge clk);
            rd_chunk_done <= 1'b1;
            @(posedge clk);
            rd_chunk_done <= 1'b0;

            $display("[Time %0t ns] [FFN2] Finished accumulating Chunk %0d", $time, chunk);
        end
    endtask

endmodule