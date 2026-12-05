`timescale 1ns / 1ps

module tb_adder_tree_4in;

    localparam int DATA_WIDTH = 16;
    localparam int OUT_WIDTH  = DATA_WIDTH + 2;

    logic [DATA_WIDTH-1:0] tb_in0, tb_in1, tb_in2, tb_in3;
    logic [OUT_WIDTH-1:0]  tb_sum_out;

    // 例化 DUT
    adder_tree_4in #(
        .DATA_WIDTH(DATA_WIDTH),
        .OUT_WIDTH(OUT_WIDTH)
    ) dut (
        .in0(tb_in0), .in1(tb_in1), .in2(tb_in2), .in3(tb_in3),
        .sum_out(tb_sum_out)
    );

    initial begin
        $display("----------------------------------------");
        $display("     Testing Adder Tree 4-to-1          ");
        $display("----------------------------------------");

        // 測試案例 1：常見小數值
        tb_in0 = 16'd10; tb_in1 = 16'd20; tb_in2 = 16'd30; tb_in3 = 16'd40;
        #10;
        $display("[Test 1] 10+20+30+40 = %0d | %s", 
                 tb_sum_out, (tb_sum_out == 18'd100) ? "PASS" : "FAIL");

        測試案例 2：部分神經元為 0 (被 ReLU 砍掉的情況)
        tb_in0 = 16'd0; tb_in1 = 16'd15; tb_in2 = 16'd0; tb_in3 = 16'd25;
        #10;
        $display("[Test 2] 0+15+0+25 = %0d | %s", 
                 tb_sum_out, (tb_sum_out == 18'd40) ? "PASS" : "FAIL");

        $display("----------------------------------------");
        $finish;
    end

endmodule