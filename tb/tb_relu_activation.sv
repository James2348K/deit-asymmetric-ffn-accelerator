`timescale 1ns / 1ps

module tb_relu_activation;

    localparam int IN_WIDTH   = 32;
    localparam int OUT_WIDTH  = 8;
    localparam int SHIFT_BITS = 4; // 右移 4 bits (除以 16)

    logic                        clk;
    logic                        rst_n;
    logic                        in_valid;
    logic signed [IN_WIDTH-1:0]  data_in;
    logic                        out_valid;
    logic signed [OUT_WIDTH-1:0] data_out;

    // 實例化 DUT
    relu_activation #(
        .IN_WIDTH   (IN_WIDTH),
        .OUT_WIDTH  (OUT_WIDTH),
        .SHIFT_BITS (SHIFT_BITS)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (in_valid),
        .data_in   (data_in),
        .out_valid (out_valid),
        .data_out  (data_out)
    );

    always #5 clk = ~clk;

    initial begin
        clk      = 0;
        rst_n    = 0;
        in_valid = 0;
        data_in  = '0;

        $display("------------------------------------------------------------");
        $display("          Testing ReLU & Quantization Scale Unit            ");
        $display("------------------------------------------------------------");

        #15 rst_n = 1;
        #10;

        // ---------------------------------------------------------
        // 測試 1: 負數 (-160) -> 預期右移後為負，ReLU 輸出 0
        // ---------------------------------------------------------
        @(posedge clk);
        in_valid <= 1'b1;
        data_in  <= -32'sd160;

        @(posedge clk); // 等待 1 拍管線延遲
        #1;
        $display("[Test 1] Input = -160  -> Output = %0d (Expect 0)   -> %s", 
                 data_out, (data_out == 8'sd0) ? "PASS" : "FAIL");

        // ---------------------------------------------------------
        // 測試 2: 正常正數 (320 -> 320 / 16 = 20) -> 預期輸出 20
        // ---------------------------------------------------------
        data_in  <= 32'sd320;

        @(posedge clk); // 等待 1 拍管線延遲
        #1;
        $display("[Test 2] Input = 320   -> Output = %0d (Expect 20)  -> %s", 
                 data_out, (data_out == 8'sd20) ? "PASS" : "FAIL");

        // ---------------------------------------------------------
        // 測試 3: 極大值 (3200 -> 3200 / 16 = 200 > 127) -> 預期飽和截斷 127
        // ---------------------------------------------------------
        data_in  <= 32'sd3200;

        @(posedge clk); // 等待 1 拍管線延遲
        #1;
        $display("[Test 3] Input = 3200  -> Output = %0d (Expect 127) -> %s", 
                 data_out, (data_out == 8'sd127) ? "PASS" : "FAIL");

        // 結束測試
        in_valid <= 1'b0;
        data_in  <= '0;

        $display("------------------------------------------------------------");
        #20;
        $finish;
    end

endmodule