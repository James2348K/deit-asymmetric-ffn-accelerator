`timescale 1ns / 1ps

// Figure 4.9 最左側：Adder Tree (4 輸入並行加總)
module adder_tree_4in #(
    parameter int DATA_WIDTH = 16,
    // 4 個 16-bit 數相加，最大可能進位 2 bit，輸出寬度擴展為 18-bit 避免溢位
    parameter int OUT_WIDTH  = DATA_WIDTH + 2
)(
    input  logic [DATA_WIDTH-1:0] in0,
    input  logic [DATA_WIDTH-1:0] in1,
    input  logic [DATA_WIDTH-1:0] in2,
    input  logic [DATA_WIDTH-1:0] in3,
    output logic [OUT_WIDTH-1:0]  sum_out
);

    // 第一層加法 (Level 1: 兩兩相加)
    logic [DATA_WIDTH:0] level1_sum0;
    logic [DATA_WIDTH:0] level1_sum1;


    assign level1_sum0 = in0 + in1;
    assign level1_sum1 = in2 + in3;

    // 第二層加法 (Level 2: 樹狀收斂)
    assign sum_out = level1_sum0 + level1_sum1;

endmodule