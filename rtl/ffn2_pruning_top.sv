`timescale 1ns / 1ps

module ffn2_pruning_top #(
    parameter int DATA_WIDTH  = 8,     // 單一活化值寬度 (對齊論文 INT8)
    parameter int TREE_WIDTH  = 10,    // 4-to-1 Adder Tree 加總後寬度 (8 + 2)
    parameter int ACC_WIDTH   = 16,    // 累加 48 拍後的數值寬度 (10 + 6)
    parameter int COUNT_LIMIT = 48,    // Local Counter 拍數 (DeiT-S: 192 tokens / 4)
    parameter int BATCH_SIZE  = 8,     // Global Counter 批次神經元數 (數滿 8 顆通知)
    parameter int INDEX_WIDTH = 11     // 神經元編號寬度 (1536 顆需要 11-bit)
)(
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   enable,

    // 1. 外部輸入：每拍進來 4 個 Token 的活化值 (Post-activation values)
    input  logic [DATA_WIDTH-1:0]  in0,
    input  logic [DATA_WIDTH-1:0]  in1,
    input  logic [DATA_WIDTH-1:0]  in2,
    input  logic [DATA_WIDTH-1:0]  in3,

    // 2. 外部控制與門檻
    input  logic [ACC_WIDTH-1:0]   threshold,    // 能量門檻 (大於此值才保留)
    input  logic [INDEX_WIDTH-1:0] dim_index,    // 當前受審神經元的座號 (0~1535)

    // 3. 頂層輸出
    output logic                   output_ready, // 滿 8 顆合格神經元打包通知
    output logic [INDEX_WIDTH-1:0] needed_index, // 輸出的合格神經元座號
    output logic                   needed_valid  // 號碼有效旗標
);

    // ====================================================
    // 內部跳線（用來連接 4 個子模組）
    // ====================================================
    logic [TREE_WIDTH-1:0] tree_sum;     // Adder Tree 加總輸出
    logic [ACC_WIDTH-1:0]  acc_out;      // Accumulator 累加總值
    logic                  local_full;   // Local Counter 數滿 48 拍旗標
    logic                  is_to_save;   // AND 閘合格存入旗標

    // ====================================================
    // 模組 1：4-to-1 加法樹 (空間並行加總)
    // ====================================================
    adder_tree_4in #(
        .DATA_WIDTH (DATA_WIDTH),
        .OUT_WIDTH  (TREE_WIDTH)
    ) u_adder_tree (
        .in0     (in0),
        .in1     (in1),
        .in2     (in2),
        .in3     (in3),
        .sum_out (tree_sum)
    );

    // ====================================================
    // 模組 2：累加器 (時間 48 拍滾動累加)
    // 注意：當 local_full 拉高時，下一拍要清零換下一顆神經元！
    // ====================================================
    accumulator #(
        .IN_WIDTH  (TREE_WIDTH),
        .ACC_WIDTH (ACC_WIDTH)
    ) u_accumulator (
        .clk      (clk),
        .rst_n    (rst_n),
        .clear    (local_full),
        .enable   (enable),
        .tree_sum (tree_sum),
        .acc_out  (acc_out)
    );

    // ====================================================
    // 模組 3：剪枝評估器 (數 48 拍 + 比較器 + AND 閘)
    // ====================================================
    pruning_evaluator #(
        .ACC_WIDTH   (ACC_WIDTH),
        .COUNT_LIMIT (COUNT_LIMIT)
    ) u_evaluator (
        .clk         (clk),
        .rst_n       (rst_n),
        .enable      (enable),
        .acc_out     (acc_out),
        .threshold   (threshold),
        .local_full  (local_full),
        .is_to_save  (is_to_save)
    );

    // ====================================================
    // 模組 4：合格索引緩衝區 (Global Counter + Index Buffer)
    // ====================================================
    index_buffer #(
        .INDEX_WIDTH (INDEX_WIDTH),
        .BATCH_SIZE  (BATCH_SIZE)
    ) u_index_buffer (
        .clk          (clk),
        .rst_n        (rst_n),
        .local_full   (local_full),
        .is_to_save   (is_to_save),
        .dim_index    (dim_index),
        .output_ready (output_ready),
        .needed_index (needed_index),
        .needed_valid (needed_valid)
    );

endmodule