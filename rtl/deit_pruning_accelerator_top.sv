module deit_pruning_accelerator_top #(
    parameter int ACT_WIDTH    = 8,
    parameter int WEIGHT_WIDTH = 8,
    parameter int ACC_WIDTH    = 32,
    parameter int NUM_PE       = 64,
    parameter int FETCH_CYCLES = 6,
    parameter int INDEX_WIDTH  = 11,
    parameter int ADDR_WIDTH   = 14
)(
    input  logic                                            clk,
    input  logic                                            rst_n,

    // ====================================================
    // 1. Stage 1 剪枝評估輸入介面 (吃 4 路 INT8 激活流)
    // ====================================================
    input  logic signed [ACT_WIDTH-1:0]                     stage1_act_in0,
    input  logic signed [ACT_WIDTH-1:0]                     stage1_act_in1,
    input  logic signed [ACT_WIDTH-1:0]                     stage1_act_in2,
    input  logic signed [ACT_WIDTH-1:0]                     stage1_act_in3,
    input  logic                                            stage1_valid_in,
    input  logic [INDEX_WIDTH-1:0]                          current_eval_index, // 當前評估之神經元座號
    input  logic [15:0]                                     prune_threshold,    // 剪枝能量門檻

    // ====================================================
    // 2. Stage 3 計算特徵值輸入介面
    // ====================================================
    input  logic signed [ACT_WIDTH-1:0]                     engine_act_in,

    // ====================================================
    // 3. 系統級累加控制與 Dump 輸出介面 (論文 Fig 4.7)
    // ====================================================
    input  logic                                            start_new_batch,  // 啟動新批次 (重設首顆神經元旗標)
    input  logic                                            dump_en,          // 讀取致能
    input  logic [7:0]                                      dump_addr,        // 支援動態分頁 0 ~ FETCH_CYCLES-1
    output logic signed [NUM_PE*ACC_WIDTH-1:0]              dump_data,        // 384 維度分頁輸出 (2048-bit)
    output logic                                            dim_compute_done  // 單顆神經元 6 拍累積完畢
);

    // ====================================================
    // 內部跨 Stage 訊號線
    // ====================================================
    // Stage 1 -> Stage 2
    logic [INDEX_WIDTH-1:0] stage1_needed_index;
    logic                   stage1_needed_valid;
    logic                   stage1_output_ready;
    logic                   stage2_fetcher_ready;

    // Stage 2 -> Stage 3
    logic [NUM_PE*WEIGHT_WIDTH-1:0] stage2_weight_data;
    logic                           stage2_weight_valid;
    logic                           stage2_dim_done;

    // ====================================================
    // 實例化 Stage 1：FFN2 剪枝決策子系統
    // ====================================================
    ffn2_pruning_top #(
        .DATA_WIDTH   (ACT_WIDTH),
        .TREE_WIDTH   (10),
        .ACC_WIDTH    (16),
        .COUNT_LIMIT  (48),
        .BATCH_SIZE   (8),
        .INDEX_WIDTH  (INDEX_WIDTH)
    ) u_stage1_pruning (
        .clk          (clk),
        .rst_n        (rst_n),
        .enable       (stage1_valid_in),
        .in0          (stage1_act_in0),
        .in1          (stage1_act_in1),
        .in2          (stage1_act_in2),
        .in3          (stage1_act_in3),
        .threshold    (prune_threshold),
        .dim_index    (current_eval_index),
        .output_ready (stage1_output_ready),
        .needed_index (stage1_needed_index),
        .needed_valid (stage1_needed_valid)
    );

    // ====================================================
    // 實例化 Stage 2：稀疏權重讀取子系統 (含 SRAM)
    // ====================================================
    sparse_weight_subsystem #(
        .INDEX_WIDTH  (INDEX_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES),
        .ADDR_WIDTH   (ADDR_WIDTH),
        .DATA_WIDTH   (NUM_PE * WEIGHT_WIDTH)
    ) u_stage2_fetcher_sram (
        .clk              (clk),
        .rst_n            (rst_n),
        .needed_valid     (stage1_needed_valid),
        .needed_index     (stage1_needed_index),
        .fetcher_ready    (stage2_fetcher_ready),
        .weight_data      (stage2_weight_data),
        .weight_valid     (stage2_weight_valid),
        .dim_done_aligned (stage2_dim_done)
    );

    // ====================================================
    // 實例化 Stage 3：稀疏矩陣運算引擎 (內建 Temp SRAM 與管線對齊)
    // ====================================================
    ffn2_compute_engine #(
        .NUM_PE       (NUM_PE),
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES),
        .TOTAL_CH     (384)
    ) u_stage3_compute (
        .clk              (clk),
        .rst_n            (rst_n),
        .start_new_batch  (start_new_batch),
        .weight_valid     (stage2_weight_valid),
        .weight_data      (stage2_weight_data),
        .dim_done         (stage2_dim_done),
        .act_in           (engine_act_in),
        .dim_compute_done (dim_compute_done),
        .dump_en          (dump_en),
        .dump_addr        (dump_addr),
        .dump_data        (dump_data)
    );

endmodule