

module pruning_evaluator #(
    parameter int ACC_WIDTH   = 24,
    parameter int COUNT_LIMIT = 48
)(
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 enable,        // 與累積器同步的 Enable
    input  logic [ACC_WIDTH-1:0] acc_out,       // 來自累加器的總能量
    input  logic [ACC_WIDTH-1:0] threshold,     // Predefined Threshold 門檻值

    output logic                 local_full,    // ==48? 滿額旗標 (也是累加器的 clear 依據)
    output logic                 is_to_save     // AND Gate 輸出: 滿 48 且能量超標，准許保留！
);

    // 48 需要 6 個 bit (0 ~ 63)
    logic [$clog2(COUNT_LIMIT)-1:0] local_cnt;

    // 1. Local Counter: 負責數到 48
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            local_cnt <= '0;
        end else if (enable) begin
            if (local_cnt == COUNT_LIMIT - 1) begin
                local_cnt <= '0;  // 數滿 48 拍歸零，開始下一輪
            end else begin
                local_cnt <= local_cnt + 1'b1;
            end
        end
    end

    // 2. 判斷是否數滿 48 拍 (==48?)，此訊號通知 accumulator 在下一拍準備清零
    assign local_full = (enable && (local_cnt == COUNT_LIMIT - 1));

    // 3. 延遲 1 拍等待 accumulator 將第 48 拍的 tree_sum 寫入 acc_out 暫存器
    logic eval_check_en;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            eval_check_en <= 1'b0;
        end else begin
            eval_check_en <= local_full;
        end
    end

    // 4. 在第 48 拍結束後的下一拍，直接拿乾淨的暫存器輸出 acc_out 與門檻比較
    logic pass_threshold;
    assign pass_threshold = (acc_out > threshold);

    // 5. 半圓形 AND 閘 (is_to_save)
    assign is_to_save = eval_check_en && pass_threshold;

endmodule