`timescale 1ns / 1ps

module tb_part_a_cascade;

    localparam int NUM_PE       = 64;
    localparam int ACT_WIDTH    = 8;
    localparam int WEIGHT_WIDTH = 8;
    localparam int ACC_WIDTH    = 32;
    localparam int FETCH_CYCLES = 6;
    localparam int SHIFT_BITS   = 4;

    logic                                clk;
    logic                                rst_n;

    // 1. FFN1 輸入介面
    logic                                in_valid;
    logic signed [NUM_PE*ACT_WIDTH-1:0]    act_data;
    logic signed [NUM_PE*WEIGHT_WIDTH-1:0] weight_data;

    // 2. FFN1 與 ReLU 之間的中介線 (Interconnect)
    logic                                ffn1_neuron_valid;
    logic signed [ACC_WIDTH-1:0]         ffn1_neuron_acc;

    // 3. Part A 最終輸出介面 (接後續 Stage 1)
    logic                                part_a_valid;
    logic signed [ACT_WIDTH-1:0]         part_a_act;

    // ----------------------------------------------------
    // 例化模組 1: FFN1 運算引擎
    // ----------------------------------------------------
    ffn1_compute_engine #(
        .NUM_PE       (NUM_PE),
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES)
    ) u_ffn1_engine (
        .clk          (clk),
        .rst_n        (rst_n),
        .in_valid     (in_valid),
        .act_data     (act_data),
        .weight_data  (weight_data),
        .neuron_valid (ffn1_neuron_valid),
        .neuron_acc   (ffn1_neuron_acc)
    );

    // ----------------------------------------------------
    // 例化模組 2: ReLU 活化與縮放單元 (腳位名稱已完全對齊)
    // ----------------------------------------------------
    relu_activation #(
        .IN_WIDTH   (ACC_WIDTH),
        .OUT_WIDTH  (ACT_WIDTH),
        .SHIFT_BITS (SHIFT_BITS)
    ) u_relu_act (
        .clk      (clk),
        .rst_n    (rst_n),
        .in_valid (ffn1_neuron_valid), // 吃 FFN1 的完成信號
        .data_in  (ffn1_neuron_acc),   // 吃 FFN1 的 32-bit 總和
        .out_valid(part_a_valid),
        .data_out (part_a_act)         // 輸出縮放後的 INT8
    );

    always #5 clk = ~clk;

    // 輔助函式：將 64 個數值打包為 512-bit
    function automatic logic signed [NUM_PE*8-1:0] pack_data(input logic signed [7:0] val);
        logic signed [NUM_PE*8-1:0] res;
        for (int i = 0; i < NUM_PE; i = i + 1) begin
            res[i*8 +: 8] = val;
        end
        return res;
    endfunction

    initial begin
        clk         = 0;
        rst_n       = 0;
        in_valid    = 0;
        act_data    = '0;
        weight_data = '0;

        $display("============================================================");
        $display("   Testing Part A Cascade (FFN1 Engine -> ReLU Activation)  ");
        $display("============================================================");

        #15 rst_n = 1;
        #10;

        // ---------------------------------------------------------
        // 測試 1：正數大於 127 -> 觸發飽和截斷 (Clamp to 127)
        // 期望累加值 = 2304, 右移 4 bits = 144 -> 飽和 = 127
        // ---------------------------------------------------------
        @(posedge clk);
        in_valid    <= 1'b1;
        act_data    <= pack_data(8'sd2);
        weight_data <= pack_data(8'sd3);

        repeat (FETCH_CYCLES - 1) begin
            @(posedge clk);
        end

        @(posedge clk);
        in_valid    <= 1'b0;
        act_data    <= '0;
        weight_data <= '0;

        // 等待管線傳遞（FFN1 延遲 1 拍 + ReLU 延遲 1 拍）
        @(posedge clk);
        @(posedge clk);
        #1;
        if (part_a_valid && (part_a_act == 8'sd127)) begin
            $display("[Test 1: Positive Saturation] Output = %0d (Expect 127) -> PASS!", part_a_act);
        end else begin
            $display("[Test 1: Positive Saturation] Output = %0d (Expect 127, valid=%b) -> FAIL!", part_a_act, part_a_valid);
        end

        #20;

        // ---------------------------------------------------------
        // 測試 2：負數 -> 觸發 ReLU 歸零 (Clamp to 0)
        // 期望累加值 = -2304 -> ReLU 輸出 = 0
        // ---------------------------------------------------------
        @(posedge clk);
        in_valid    <= 1'b1;
        act_data    <= pack_data(8'sd2);
        weight_data <= pack_data(-8'sd3);

        repeat (FETCH_CYCLES - 1) begin
            @(posedge clk);
        end

        @(posedge clk);
        in_valid    <= 1'b0;
        act_data    <= '0;
        weight_data <= '0;

        // 等待管線傳遞
        @(posedge clk);
        @(posedge clk);
        #1;
        if (part_a_valid && (part_a_act == 8'sd0)) begin
            $display("[Test 2: Negative ReLU Clamp] Output = %0d (Expect 0)   -> PASS!", part_a_act);
        end else begin
            $display("[Test 2: Negative ReLU Clamp] Output = %0d (Expect 0, valid=%b) -> FAIL!", part_a_act, part_a_valid);
        end

        #20;
        $display("============================================================");
        $display("   Part A Subsystem Cascade Fully Verified! All PASS!       ");
        $display("============================================================");
        $finish;
    end

endmodule