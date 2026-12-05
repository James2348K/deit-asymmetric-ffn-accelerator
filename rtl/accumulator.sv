`timescale 1ns / 1ps

module accumulator #(
    parameter int IN_WIDTH  = 18,  // 來自 Adder Tree 的 18-bit 總和
    parameter int ACC_WIDTH = 24   // 累加 48 輪
)(
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 clear,      // 來自 evaluator 的 local_full
    input  logic                 enable,
    input  logic [IN_WIDTH-1:0]  tree_sum,
    output logic [ACC_WIDTH-1:0] acc_out
);

    // 讓清零動作慢一拍，把第 48 拍的最終總和留給外面看
    logic clear_d;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            clear_d <= 1'b0;
            acc_out <= '0;
        end else if (enable) begin
            clear_d <= clear;
            if (clear_d) begin
                // 上一顆神經元結算完成後的「下一拍」，才載入新神經元的第一筆值
                acc_out <= { {(ACC_WIDTH-IN_WIDTH){1'b0}}, tree_sum };
            end else begin
                // 平時正常累加
                acc_out <= acc_out + { {(ACC_WIDTH-IN_WIDTH){1'b0}}, tree_sum };
            end
        end
    end

endmodule