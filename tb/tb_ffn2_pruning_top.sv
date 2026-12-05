`timescale 1ns / 1ps

module tb_ffn2_pruning_top;

    localparam int DATA_WIDTH  = 8;   // 對齊論文 INT8
    localparam int TREE_WIDTH  = 10;  // 8 + 2
    localparam int ACC_WIDTH   = 16;  // 10 + 6
    localparam int COUNT_LIMIT = 48;
    localparam int BATCH_SIZE  = 8;
    localparam int INDEX_WIDTH = 11;

    logic                   clk;
    logic                   rst_n;
    logic                   enable;
    logic [DATA_WIDTH-1:0]  in0, in1, in2, in3;
    logic [ACC_WIDTH-1:0]   threshold;
    logic [INDEX_WIDTH-1:0] dim_index;

    logic                   output_ready;
    logic [INDEX_WIDTH-1:0] needed_index;
    logic                   needed_valid;

    // Instantiate Top-Level Module
    ffn2_pruning_top #(
        .DATA_WIDTH  (DATA_WIDTH),
        .TREE_WIDTH  (TREE_WIDTH),
        .ACC_WIDTH   (ACC_WIDTH),
        .COUNT_LIMIT (COUNT_LIMIT),
        .BATCH_SIZE  (BATCH_SIZE),
        .INDEX_WIDTH (INDEX_WIDTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .enable       (enable),
        .in0          (in0),
        .in1          (in1),
        .in2          (in2),
        .in3          (in3),
        .threshold    (threshold),
        .dim_index    (dim_index),
        .output_ready (output_ready),
        .needed_index (needed_index),
        .needed_valid (needed_valid)
    );

    // Clock generator: 100MHz (Period: 10ns)
    always #5 clk = ~clk;

    initial begin
        // Signal Initialization
        clk       = 0;
        rst_n     = 0;
        enable    = 0;
        in0       = 0;
        in1       = 0;
        in2       = 0;
        in3       = 0;
        dim_index = 0;
        threshold = 24'd500; // Energy threshold = 500

        $display("------------------------------------------------------------");
        $display("          Testing Full FFN2 Pruning Top Subsystem           ");
        $display("------------------------------------------------------------");

        // 1. System Reset
        #15 rst_n = 1;
        // =========================================================
        // 測試神經元 0：低能量 (每拍輸入皆為 2, 單拍 Sum=8, 48拍總和=384 <= 500)
        // =========================================================
        @(posedge clk);
        enable    <= 1;
        dim_index <= 11'd0;
        in0 <= 16'd2; in1 <= 16'd2; in2 <= 16'd2; in3 <= 16'd2;

        // // 連續餵入 47 拍
        repeat (47) @(posedge clk);
        
        // // 來到第 48 拍結算瞬間 (此時 local_full = 1, 即將敲時鐘鎖存)
        #1;
        $display(
            "[Neuron 0 - Final Result] Total Sum=%0d (acc=%0d + tree=%0d), needed_valid=%0b -> %s",
            dut.acc_out + dut.tree_sum, dut.acc_out, dut.tree_sum, needed_valid,
            (needed_valid == 0) ? "PASS (Pruned Successfully)" : "FAIL"
        );
        @(posedge clk);
        #1;

        // =========================================================
        // 測試神經元 1：高能量 (每拍輸入皆為 5, 單拍 Sum=20, 48拍總和=960 > 500)
        // =========================================================
        dim_index <= 11'd1;
        in0 <= 16'd5; in1 <= 16'd5; in2 <= 16'd5; in3 <= 16'd5;

        // 連續餵入 47 拍
        repeat (47) @(posedge clk);
        
        // 來到第 48 拍結算瞬間 (此時 local_full = 1, 即將敲時鐘鎖存)
        #1;
        $display(
            "[Neuron 1 - Final Result] Total Sum=%0d (acc=%0d + tree=%0d), needed_valid=%0b, needed_index=%0d -> %s",
            dut.acc_out + dut.tree_sum, dut.acc_out, dut.tree_sum, needed_valid, needed_index,
            (needed_valid == 1 && needed_index == 1) ? "PASS (Saved Successfully)" : "FAIL"
        );
        @(posedge clk);
        $display("------------------------------------------------------------");
        $finish;
    end

endmodule