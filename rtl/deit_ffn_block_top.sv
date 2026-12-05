
module deit_ffn_block_top #(
    parameter int ACT_WIDTH    = 8,   // INT8 特徵
    parameter int WEIGHT_WIDTH = 8,   // INT8 權重
    parameter int ACC_WIDTH    = 32,  // INT32 累加
    parameter int FFN1_NUM_PE    = 64,  // FFN1 密集層固定 64 MAC
    parameter int FFN1_FETCH_CYC = 6,   // FFN1 展開拍數: 384 / 64 = 6 拍
    parameter int FFN2_NUM_PE    = 64,  // FFN2 稀疏層 PE 數 (DSE 可覆蓋為 32)
    parameter int FFN2_FETCH_CYC = 6,   // FFN2 展開拍數 (DSE 可覆蓋為 12)
    parameter int INDEX_WIDTH  = 11,  // 1536 神經元索引寬度
    parameter int ADDR_WIDTH   = 14,  // 9216 深度 SRAM 位址寬度
    parameter int SHIFT_BITS   = 4,    // ReLU 縮放右移位元數
    parameter int ENABLE_PINGPONG = 1   // 1: 啟用雙 Bank Ping-Pong 緩衝; 0: 原版直通模式
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // ====================================================
    // Part A: FFN1 升維矩陣乘法輸入介面
    // ====================================================
    input  logic                                ffn1_in_valid,
    input  logic signed [FFN1_NUM_PE*ACT_WIDTH-1:0]    ffn1_act_data,     // 64 個特徵純量 (512 bits)
    input  logic signed [FFN1_NUM_PE*WEIGHT_WIDTH-1:0] ffn1_weight_data,  // 64 個 FFN1 權重 (512 bits)
    output logic                                ffn1_relu_valid,   // Part A 輸出有效旗標
    output logic signed [ACT_WIDTH-1:0]         ffn1_relu_data,    // Part A 活化後輸出 (INT8)

    // ====================================================
    // Part B - Stage 1: 剪枝評估配置
    // ====================================================
    input  logic [INDEX_WIDTH-1:0]              current_eval_index, // 當前評估之神經元座號
    input  logic [15:0]                         prune_threshold,    // 剪枝能量門檻

    // ====================================================
    // Part B - Stage 3: 計算特徵值選擇 (內部閉環 vs 外部除錯)
    // ====================================================
    input  logic                                sel_part_a_act,     // 1: 吃 Part A 活化值, 0: 吃外部輸入
    input  logic signed [ACT_WIDTH-1:0]         ext_engine_act_in,  // 外部特徵輸入 (除錯用)

    // ====================================================
    // Part B - 系統級累加控制與 Dump 輸出介面 (論文 Fig 4.7)
    // ====================================================
    input  logic                                start_new_batch,    // 啟動新批次 (重設首顆神經元旗標)
    input  logic                                dump_en,            // 讀取致能
    input  logic [7:0]                                 dump_addr,          // 支援動態分頁 0 ~ FFN2_FETCH_CYC-1
    output logic signed [FFN2_NUM_PE*ACC_WIDTH-1:0]  dump_data,          // 384 維度分頁輸出 (2048-bit)
    output logic                                dim_compute_done    // 單顆神經元 6 拍累積完畢
);

    // ====================================================
    // 內部中介訊號線
    // ====================================================
    // FFN1 Engine -> ReLU
    logic                                ffn1_neuron_valid;
    logic signed [ACC_WIDTH-1:0]         ffn1_neuron_acc;

    // SIPO -> Stage 1 (Part B)
    logic                                w_sipo_valid;
    logic signed [ACT_WIDTH-1:0]         w_sipo_data0;
    logic signed [ACT_WIDTH-1:0]         w_sipo_data1;
    logic signed [ACT_WIDTH-1:0]         w_sipo_data2;
    logic signed [ACT_WIDTH-1:0]         w_sipo_data3;

    // Token 0 鎖存控制：每顆神經元的第一包 SIPO 必須鎖存其專屬的 Token 0 活化值
    logic signed [ACT_WIDTH-1:0]         reg_token0_act;
    logic                                is_first_sipo_pack;
    logic [INDEX_WIDTH-1:0]              prev_eval_index;


    // 🆕 Ping-Pong Buffer 橋接與切換訊號（加在 prev_eval_index 的正下方）
    logic [$clog2(64)-1:0]               pp_wr_addr_q;
    logic                                pp_wr_chunk_done;
    logic                                pp_wr_ready;
    logic                                pp_rd_valid;
    logic [ACT_WIDTH-1:0]                pp_rd_data;
    logic [$clog2(64)-1:0]               pp_rd_addr;
    logic                                pp_rd_chunk_done;
    logic [ACT_WIDTH-1:0]                w_ffn2_act_data;
    logic                                w_ffn2_act_valid;

    // =========================================================================
    // [架構備忘 & 暫存器控制]: Token 0 活化值鎖存控制 (reg_token0_act)
    // -------------------------------------------------------------------------
    // 1. 當前驗證限制 (Current Prototype Scope):
    //    - 此處為單一 Token 端到端驗證版 (針對 Class Token / Token 0 專屬運算)。
    //    - FFN1 雖然完整評估了全部 192 Tokens 的能量總和來決定神經元剪枝名單，
    //      但在 FFN2 (Stage 3) 目前僅鎖存 Token 0 的數值進行累加驗證。
    //
    // 2. 控制行為說明:
    //    - 每當 current_eval_index 切換 (換下一顆神經元)，立即將 is_first_sipo_pack 置 1 (重新武裝)。
    //    - 只有收到第一包 SIPO (w_sipo_valid && is_first_sipo_pack) 時，
    //      才將第一顆 Token 的活化值 (w_sipo_data0) 鎖存至 reg_token0_act。
    //    - 之後 47 包 SIPO 不會覆寫此暫存器，確保 Stage 3 取用的特徵固定為 Token 0。
    //
    // 3. 未來擴充 (Roadmap / Full Deployment):
    //    - 若未來需支援全 12 層的全部 192 Tokens，需將此處擴充為特徵 Buffer 或
    //      加入 Token 輪詢計數器；若作為最終層專用加速，則維持當前 Token 0 邏輯。
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_token0_act     <= '0;
            is_first_sipo_pack <= 1'b1;
            prev_eval_index    <= '0;
        end else if (start_new_batch) begin
            reg_token0_act     <= '0;
            is_first_sipo_pack <= 1'b1;
            prev_eval_index    <= current_eval_index;
        end else begin
            // 只要切換到下一顆神經元 (座號改變)，就重新武裝，準備鎖存新神經元的 Token 0
            if (current_eval_index != prev_eval_index) begin
                prev_eval_index    <= current_eval_index;
                is_first_sipo_pack <= 1'b1;
            end

            // 鎖存該神經元的第一包 Token 0
            if (w_sipo_valid && is_first_sipo_pack) begin
                reg_token0_act     <= w_sipo_data0;
                is_first_sipo_pack <= 1'b0;
            end
        end
    end

    // 多工選擇：決定 Stage 3 運算核心是吃鎖存的 Token 0 活化值、還是外部手動值
    logic signed [ACT_WIDTH-1:0]         w_selected_act;

    // ====================================================
    // 📦 Part A: FFN1 升維運算與活化 (Expansion & Activation)
    // ====================================================
    // 1. FFN1 矩陣乘法運算核心
    ffn1_compute_engine #(
        .NUM_PE       (FFN1_NUM_PE),    // 改為綁定 FFN1_NUM_PE
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH),
        .FETCH_CYCLES (FFN1_FETCH_CYC)  // 改為綁定 FFN1_FETCH_CYC
    ) u_ffn1_compute (
        .clk          (clk),
        .rst_n        (rst_n),
        .in_valid     (ffn1_in_valid),
        .act_data     (ffn1_act_data),
        .weight_data  (ffn1_weight_data),
        .neuron_valid (ffn1_neuron_valid),
        .neuron_acc   (ffn1_neuron_acc)
    );

    // 2. ReLU 縮放與活化單元
    relu_activation #(
        .IN_WIDTH   (ACC_WIDTH),
        .OUT_WIDTH  (ACT_WIDTH),
        .SHIFT_BITS (SHIFT_BITS)
    ) u_relu_activation (
        .clk        (clk),
        .rst_n      (rst_n),
        .in_valid   (ffn1_neuron_valid),
        .data_in    (ffn1_neuron_acc),
        .out_valid  (ffn1_relu_valid),
        .data_out   (ffn1_relu_data)
    );

    // ====================================================
    // 📦 Dataflow Bridge: SIPO 4-to-1 打包緩衝區
    // ====================================================
    sipo_4to1 #(
        .DATA_WIDTH (ACT_WIDTH)
    ) u_sipo_bridge (
        .clk        (clk),
        .rst_n      (rst_n),
        .in_valid   (ffn1_relu_valid),
        .in_data    (ffn1_relu_data),
        .out_valid  (w_sipo_valid),
        .out_data0  (w_sipo_data0),
        .out_data1  (w_sipo_data1),
        .out_data2  (w_sipo_data2),
        .out_data3  (w_sipo_data3)
    );

    // 多工選擇：決定 Stage 3 運算核心是吃 Part A 產出的真實活化值、還是外部手動值
    assign w_selected_act = (sel_part_a_act) ? reg_token0_act : ext_engine_act_in;


    // =========================================================================
    // 🔀 Datapath Router: Ping-Pong Buffer vs. Legacy Bypass (已修復剪枝跨神經元同步)
    // =========================================================================
    generate
        if (ENABLE_PINGPONG) begin : gen_pingpong_datapath

            // 1. 偵測 SIPO 串流結束（48 包送完瞬間產生 1 拍換 Bank 脈衝）
            logic prev_sipo_valid;
            logic pp_stream_end_pulse;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) prev_sipo_valid <= 1'b0;
                else        prev_sipo_valid <= w_sipo_valid;
            end

            assign pp_stream_end_pulse = prev_sipo_valid && !w_sipo_valid;

            // 2. 實例化雙 Bank Ping-Pong 緩衝區
            pingpong_buffer #(
                .DATA_WIDTH (ACT_WIDTH),
                .BANK_DEPTH (64)
            ) u_pingpong (
                .clk           (clk),
                .rst_n         (rst_n),
                .wr_valid      (pp_stream_end_pulse),
                .wr_data       (reg_token0_act),
                .wr_addr       ('0),
                .wr_chunk_done (pp_stream_end_pulse),
                .wr_ready      (pp_wr_ready),
                .rd_valid      (pp_rd_valid),
                .rd_data       (pp_rd_data),
                .rd_addr       ('0),
                .rd_chunk_done (dim_compute_done)
            );

            // 3. 穩定鎖存特徵值供 Stage 3 使用
            // 當新神經元評估完成時，確保取用的是新神經元的 Token 0
            logic signed [ACT_WIDTH-1:0] hold_ffn2_act;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    hold_ffn2_act <= '0;
                end else if (start_new_batch) begin
                    hold_ffn2_act <= '0;
                end else begin
                    // 只要該神經元 48 包串流結束，立刻同步當前神經元的 Token 0
                    if (pp_stream_end_pulse) begin
                        hold_ffn2_act <= reg_token0_act;
                    end
                end
            end

            assign w_ffn2_act_data  = hold_ffn2_act;
            assign w_ffn2_act_valid = pp_rd_valid;

        end else begin : gen_legacy_bypass_datapath
            assign w_ffn2_act_data  = w_selected_act;
            assign w_ffn2_act_valid = ffn1_relu_valid;
            assign pp_wr_ready      = 1'b1;
            assign pp_rd_valid      = 1'b0;
            assign pp_rd_data       = '0;
        end
    endgenerate

    // ====================================================
    // 📦 Part B: 稀疏剪枝與 FFN2 壓縮 (Pruning & Sparse Compression)
    // ====================================================
    deit_pruning_accelerator_top #(
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH),
        .NUM_PE       (FFN2_NUM_PE),    // 改為綁定 FFN2_NUM_PE
        .FETCH_CYCLES (FFN2_FETCH_CYC), // 改為綁定 FFN2_FETCH_CYC
        .INDEX_WIDTH  (INDEX_WIDTH),
        .ADDR_WIDTH   (ADDR_WIDTH)
    ) u_pruning_accelerator_top (
        .clk                (clk),
        .rst_n              (rst_n),
        // Stage 1 輸入：直接由 SIPO 4-to-1 打包提供，自動串接！
        .stage1_act_in0     (w_sipo_data0),
        .stage1_act_in1     (w_sipo_data1),
        .stage1_act_in2     (w_sipo_data2),
        .stage1_act_in3     (w_sipo_data3),
        .stage1_valid_in    (w_sipo_valid),
        .current_eval_index (current_eval_index),
        .prune_threshold    (prune_threshold),
        .engine_act_in      (w_ffn2_act_data),
        .start_new_batch    (start_new_batch),
        .dump_en            (dump_en),
        .dump_addr          (dump_addr),
        .dump_data          (dump_data),
        .dim_compute_done   (dim_compute_done)
    );

endmodule