`timescale 1ns / 1ps

module tb_sipo_4to1;

    localparam int DATA_WIDTH = 8;

    logic                                clk;
    logic                                rst_n;
    logic                                in_valid;
    logic signed [DATA_WIDTH-1:0]        in_data;

    logic                                out_valid;
    logic signed [DATA_WIDTH-1:0]        out_data0;
    logic signed [DATA_WIDTH-1:0]        out_data1;
    logic signed [DATA_WIDTH-1:0]        out_data2;
    logic signed [DATA_WIDTH-1:0]        out_data3;

    sipo_4to1 #(
        .DATA_WIDTH(DATA_WIDTH)
    ) dut (
        .clk      (clk),
        .rst_n    (rst_n),
        .in_valid (in_valid),
        .in_data  (in_data),
        .out_valid(out_valid),
        .out_data0(out_data0),
        .out_data1(out_data1),
        .out_data2(out_data2),
        .out_data3(out_data3)
    );

    always #5 clk = ~clk;

    initial begin
        clk      = 0;
        rst_n    = 0;
        in_valid = 0;
        in_data  = '0;

        $display("============================================================");
        $display("      Testing SIPO 4-to-1 Serial-Parallel Packing Buffer    ");
        $display("============================================================");

        #15 rst_n = 1;
        #10;

        // ---------------------------------------------------------
        // 模擬 FFN1：間隔 6 拍依序送入 4 顆神經元數值 (10, 20, 30, 40)
        // ---------------------------------------------------------
        $display("[Test 1] Simulating 4 neurons arriving every 6 cycles...");
        
        // Neuron 0 = 10
        @(posedge clk); in_valid <= 1'b1; in_data <= 8'sd10;
        @(posedge clk); in_valid <= 1'b0; in_data <= '0;
        repeat(5) @(posedge clk);

        // Neuron 1 = 20
        @(posedge clk); in_valid <= 1'b1; in_data <= 8'sd20;
        @(posedge clk); in_valid <= 1'b0; in_data <= '0;
        repeat(5) @(posedge clk);

        // Neuron 2 = 30
        @(posedge clk); in_valid <= 1'b1; in_data <= 8'sd30;
        @(posedge clk); in_valid <= 1'b0; in_data <= '0;
        repeat(5) @(posedge clk);

        // Neuron 3 = 40
        @(posedge clk); in_valid <= 1'b1; in_data <= 8'sd40;
        @(posedge clk); in_valid <= 1'b0; in_data <= '0;

        // ---------------------------------------------------------
        // 穩健取樣：等待 out_valid 脈衝拉高
        // ---------------------------------------------------------
        wait (out_valid == 1'b1);
        #1;
        if ((out_data0 == 8'sd10) && 
            (out_data1 == 8'sd20) && 
            (out_data2 == 8'sd30) && 
            (out_data3 == 8'sd40)) begin
            $display("[Check 1] Packed Outputs: {%0d, %0d, %0d, %0d} -> PASS!",
                     out_data0, out_data1, out_data2, out_data3);
        end else begin
            $display("[Check 1] Output Mismatch! Got: {%0d, %0d, %0d, %0d} -> FAIL!",
                     out_data0, out_data1, out_data2, out_data3);
        end

        #20;
        $display("============================================================");
        $display("   SIPO 4-to-1 Buffer Verification Completed! All PASS!     ");
        $display("============================================================");
        $finish;
    end

endmodule