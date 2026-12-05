`timescale 1ns / 1ps

module tb_pe_unit;

    localparam int ACT_WIDTH    = 8;
    localparam int WEIGHT_WIDTH = 8;
    localparam int ACC_WIDTH    = 32;

    logic                             clk;
    logic                             rst_n;
    logic                             clr;
    logic                             en;
    logic signed [ACT_WIDTH-1:0]      act_in;
    logic signed [WEIGHT_WIDTH-1:0]   weight_in;
    logic signed [ACC_WIDTH-1:0]      acc_out;

    // 實例化 DUT
    pe_unit #(
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .clr       (clr),
        .en        (en),
        .act_in    (act_in),
        .weight_in (weight_in),
        .acc_out   (acc_out)
    );

    always #5 clk = ~clk;

    initial begin
        clk       = 0;
        rst_n     = 0;
        clr       = 0;
        en        = 0;
        act_in    = 0;
        weight_in = 0;

        $display("------------------------------------------------------------");
        $display("                 Testing Single PE Unit                     ");
        $display("------------------------------------------------------------");

        // 1. 系統重置
        #15 rst_n = 1;
        @(posedge clk);

        // =========================================================
        // 測試 1：初次載入 (clr=1, en=1)，算 3 * 4 = 12
        // =========================================================
        clr       <= 1'b1;
        en        <= 1'b1;
        act_in    <= 8'sd3;
        weight_in <= 8'sd4;
        @(posedge clk);

        #1;
        $display("[Step 1: Init] acc_out=%0d (Expect 12) -> %s", 
                 acc_out, (acc_out == 32'sd12) ? "PASS" : "FAIL");

        // =========================================================
        // 測試 2：連續累加 (clr=0, en=1)，累加 (-2) * 5 = -10，總和應為 2
        // =========================================================
        clr       <= 1'b0;
        act_in    <= -8'sd2;
        weight_in <= 8'sd5;
        @(posedge clk);

        #1;
        $display("[Step 2: Accumulate Negative] acc_out=%0d (Expect 2) -> %s", 
                 acc_out, (acc_out == 32'sd2) ? "PASS" : "FAIL");

        // =========================================================
        // 測試 3：保持不變 (en=0)，數值應凍結在 2
        // =========================================================
        en        <= 1'b0;
        act_in    <= 8'sd10;
        weight_in <= 8'sd10;
        @(posedge clk);

        #1;
        $display("[Step 3: Enable Low / Freeze] acc_out=%0d (Expect 2) -> %s", 
                 acc_out, (acc_out == 32'sd2) ? "PASS" : "FAIL");

        // =========================================================
        // 測試 4：純清零 (clr=1, en=0)
        // =========================================================
        clr <= 1'b1;
        @(posedge clk);

        #1;
        $display("[Step 4: Clear to Zero] acc_out=%0d (Expect 0) -> %s", 
                 acc_out, (acc_out == 32'sd0) ? "PASS" : "FAIL");

        $display("------------------------------------------------------------");
        $finish;
    end

endmodule