`timescale 1ns / 1ps

module tb_part_a_real_golden;

    localparam int NUM_PE       = 64;
    localparam int ACT_WIDTH    = 8;
    localparam int WEIGHT_WIDTH = 8;
    localparam int ACC_WIDTH    = 32;
    localparam int FETCH_CYCLES = 6;
    localparam int SHIFT_BITS   = 4;

    // 定義 PyTorch 算出的真實 Golden 真值
    localparam signed [ACC_WIDTH-1:0] EXPECT_ACC  = -32'sd11834;
    localparam signed [ACT_WIDTH-1:0] EXPECT_RELU = 8'sd0;

    logic                                clk;
    logic                                rst_n;

    // FFN1 輸入介面
    logic                                in_valid;
    logic signed [NUM_PE*ACT_WIDTH-1:0]    act_data;
    logic signed [NUM_PE*WEIGHT_WIDTH-1:0] weight_data;

    // Part A 中介線
    logic                                ffn1_neuron_valid;
    logic signed [ACC_WIDTH-1:0]         ffn1_neuron_acc;

    // ReLU 輸出介面
    logic                                part_a_valid;
    logic signed [ACT_WIDTH-1:0]         part_a_act;

    // 儲存真實 Hex 的記憶體陣列 (深度 6，寬度 512-bit)
    logic [NUM_PE*ACT_WIDTH-1:0]    mem_token  [0:FETCH_CYCLES-1];
    logic [NUM_PE*WEIGHT_WIDTH-1:0] mem_weight [0:FETCH_CYCLES-1];

    // 例化 FFN1 矩陣乘法引擎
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

    // 例化 ReLU 活化單元
    relu_activation #(
        .IN_WIDTH   (ACC_WIDTH),
        .OUT_WIDTH  (ACT_WIDTH),
        .SHIFT_BITS (SHIFT_BITS)
    ) u_relu_act (
        .clk      (clk),
        .rst_n    (rst_n),
        .in_valid (ffn1_neuron_valid),
        .data_in  (ffn1_neuron_acc),
        .out_valid(part_a_valid),
        .data_out (part_a_act)
    );

    always #5 clk = ~clk;

    initial begin
        clk         = 0;
        rst_n       = 0;
        in_valid    = 0;
        act_data    = '0;
        weight_data = '0;

        $display("============================================================");
        $display("   Testing Part A with Real DeiT-Small Golden Model Data    ");
        $display("============================================================");

        // 讀入 Python 產出的真實 Hex 資料
        $readmemh("golden_data/ffn1_input_token.hex", mem_token);
        $readmemh("golden_data/ffn1_weight_n0.hex", mem_weight);

        #15 rst_n = 1;
        #10;

        // ---------------------------------------------------------
        // 連續 6 拍餵入真實的 384 維度 Token 特徵與權重
        // ---------------------------------------------------------
        $display("[Step 1] Feeding 384-dim real model data (6 cycles x 64 INT8)...");
        for (int cycle = 0; cycle < FETCH_CYCLES; cycle++) begin
            @(posedge clk);
            in_valid    <= 1'b1;
            act_data    <= mem_token[cycle];
            weight_data <= mem_weight[cycle];
        end

        @(posedge clk);
        in_valid    <= 1'b0;
        act_data    <= '0;
        weight_data <= '0;

        // ---------------------------------------------------------
        // 檢驗 1：FFN1 運算引擎的 32-bit 點積累加值
        // ---------------------------------------------------------
        wait (ffn1_neuron_valid == 1'b1);
        #1;
        $display("------------------------------------------------------------");
        if (ffn1_neuron_acc == EXPECT_ACC) begin
            $display("[Check 1] FFN1 INT32 Accumulation = %0d (Expect %0d) -> PASS!", 
                     ffn1_neuron_acc, EXPECT_ACC);
        end else begin
            $display("[Check 1] FFN1 INT32 Accumulation = %0d (Expect %0d) -> FAIL!", 
                     ffn1_neuron_acc, EXPECT_ACC);
        end

        // ---------------------------------------------------------
        // 檢驗 2：ReLU 縮放與截斷後的 INT8 輸出
        // ---------------------------------------------------------
        wait (part_a_valid == 1'b1);
        #1;
        if (part_a_act == EXPECT_RELU) begin
            $display("[Check 2] ReLU Activation Output  = %0d (Expect %0d)     -> PASS!", 
                     part_a_act, EXPECT_RELU);
        end else begin
            $display("[Check 2] ReLU Activation Output  = %0d (Expect %0d)     -> FAIL!", 
                     part_a_act, EXPECT_RELU);
        end
        $display("============================================================");
        $display("   Real DeiT Model HW/SW Co-Verification Completed!         ");
        $display("============================================================");

        #20;
        $finish;
    end

endmodule