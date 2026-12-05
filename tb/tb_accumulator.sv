`timescale 1ns / 1ps

module tb_accumulator;

    localparam int IN_WIDTH  = 18;
    localparam int ACC_WIDTH = 24;

    logic                 clk;
    logic                 rst_n;
    logic                 clear;
    logic                 enable;
    logic [IN_WIDTH-1:0]  tree_sum;
    logic [ACC_WIDTH-1:0] acc_out;

    // 例化剛才寫好的累加器模組
    accumulator #(
        .IN_WIDTH(IN_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .clear(clear),
        .enable(enable),
        .tree_sum(tree_sum),
        .acc_out(acc_out)
    );

    // 產生時脈：週期 10ns (每 5ns 反轉一次)
    always #5 clk = ~clk;

    initial begin
        // 1. 初始化訊號
        clk      = 0;
        rst_n    = 0;
        clear    = 0;
        enable   = 0;
        tree_sum = 0;

        $display("----------------------------------------------");
        $display("          Testing Accumulator Module          ");
        $display("----------------------------------------------");

        // 2. 釋放重設
        #15;
        rst_n = 1;
        #10;

        // 3. 測試第 1 拍：送入 100，enable 開啟
        @(posedge clk);
        enable   <= 1;
        tree_sum <= 18'd100;

        // 4. 測試第 2 拍：送入 50，此時累積值應為 100 + 50 = 150
        @(posedge clk);
        tree_sum <= 18'd50;

        // 5. 測試第 3 拍：送入 25，累積值應為 150 + 25 = 175
        @(posedge clk);
        tree_sum <= 18'd25;

        // 6. 測試 Enable = 0 (保持功能，Mux 切回原值)
        @(posedge clk);
        enable   <= 0;
        tree_sum <= 18'd999; // 此值不應被加進去

        @(posedge clk);
        $display("[Check Hold] acc_out = %0d (Expected: 175) -> %s",
                 acc_out, (acc_out == 175) ? "PASS" : "FAIL");

        // 7. 測試 Clear = 1 (清零功能，準備算下一個神經元)
        @(posedge clk);
        clear <= 1;

        @(posedge clk);
        clear <= 0;
        #1;
        $display("[Check Clear] acc_out = %0d (Expected: 0) -> %s",
                 acc_out, (acc_out == 0) ? "PASS" : "FAIL");

        $display("----------------------------------------------");
        $finish;
    end

endmodule