// D:\DeiT_Pruning_Project\tb\tb_deit_ffn_block_cat_eval.sv
// ==============================================================================
// Testbench:    tb_deit_ffn_block_cat_eval.sv
// Description:  Real-World ImageNet (Tabby Cat) Block 11 FFN Hardware Evaluation.
//               - Loads real quantized INT8 features (192 tokens x 384 dim)
//               - Evaluates all 1,536 FFN1 neurons & dynamic energy pruning
//               - Compares hardware Temp SRAM output bit-exact against Python Golden
// ==============================================================================

`timescale 1ns / 1ps

module tb_deit_ffn_block_cat_eval;

    // -------------------------------------------------------------------------
    // 測資路徑與預期驗收參數 (切換 Top-K 只需修改此處！)
    // -------------------------------------------------------------------------
    localparam string DATA_DIR        = "golden_data/relu_finetuned_topk";
    localparam int    EXP_QUALIFIED   = 1021;   // 微調 Top-K: 1021 顆 (跳過率 33.53%)
    localparam real   EXP_SKIP_RATIO  = 33.53;
    localparam int    EXP_SRAM_0      = -4800;
    localparam int    EXP_SRAM_63     = -6850;

    // -------------------------------------------------------------------------
    // 硬體參數配置 (與頂層 RTL 嚴格對齊)
    // -------------------------------------------------------------------------
    localparam int ACT_WIDTH       = 8;
    localparam int WEIGHT_WIDTH    = 8;
    localparam int ACC_WIDTH       = 32;
    localparam int FFN1_NUM_PE     = 64;
    localparam int FFN1_FETCH_CYC  = 6;
    parameter  int FFN2_NUM_PE     = 64;
    parameter  int FFN2_FETCH_CYC  = 6;


    localparam int NUM_TOKENS      = 192;
    localparam int HIDDEN_DIM      = 384;
    localparam int FFN1_NEURONS    = 1536;
    
    localparam int INDEX_WIDTH     = 11;
    localparam int ADDR_WIDTH      = $clog2(FFN1_NEURONS * FFN2_FETCH_CYC);
    localparam int SHIFT_BITS      = 4;
    localparam int ENABLE_PINGPONG = 1;

    logic clk;
    logic rst_n;

    // 頂層介面訊號
    logic                                      ffn1_in_valid;
    logic signed [FFN1_NUM_PE*ACT_WIDTH-1:0]   ffn1_act_data;
    logic signed [FFN1_NUM_PE*WEIGHT_WIDTH-1:0]ffn1_weight_data;
    logic                                      ffn1_relu_valid;
    logic signed [ACT_WIDTH-1:0]               ffn1_relu_data;

    logic [INDEX_WIDTH-1:0]                    current_eval_index;
    logic [15:0]                               prune_threshold;
    logic                                      sel_part_a_act;
    logic signed [ACT_WIDTH-1:0]               ext_engine_act_in;

    logic                                      start_new_batch;
    logic                                      dump_en;
    logic [7:0]                                dump_addr;
    logic signed [FFN2_NUM_PE*ACC_WIDTH-1:0]   dump_data;
    logic                                      dim_compute_done;

    // -------------------------------------------------------------------------
    // 軟體測資與黃金標準記憶體陣列
    // -------------------------------------------------------------------------
    logic [7:0]   act_mem          [0 : NUM_TOKENS*HIDDEN_DIM - 1];   // 73,728 bytes
    logic [511:0] ffn1_weight_mem  [0 : FFN1_NEURONS*FFN1_FETCH_CYC - 1]; // 9,216 words
    logic [31:0]  golden_sram_mem  [0 : HIDDEN_DIM - 1];              // 384 INT32 words
    logic [511:0] ffn2_raw_512_mem [0 : FFN1_NEURONS*6 - 1];          // 暫存原始 64-PE 打包權重

    int qualified_hw_count;
    int error_count = 0;
    longint total_sim_cycles;

    // -------------------------------------------------------------------------
    // 實例化頂層模組 (DUT)
    // -------------------------------------------------------------------------
    deit_ffn_block_top #(
        .ACT_WIDTH      (ACT_WIDTH),
        .WEIGHT_WIDTH   (WEIGHT_WIDTH),
        .ACC_WIDTH      (ACC_WIDTH),
        .FFN1_NUM_PE    (FFN1_NUM_PE),
        .FFN2_NUM_PE    (FFN2_NUM_PE),
        .FFN2_FETCH_CYC (FFN2_FETCH_CYC),
        .INDEX_WIDTH    (INDEX_WIDTH),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .SHIFT_BITS     (SHIFT_BITS),
        .ENABLE_PINGPONG(ENABLE_PINGPONG)
    ) dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .ffn1_in_valid     (ffn1_in_valid),
        .ffn1_act_data     (ffn1_act_data),
        .ffn1_weight_data  (ffn1_weight_data),
        .ffn1_relu_valid   (ffn1_relu_valid),
        .ffn1_relu_data    (ffn1_relu_data),
        .current_eval_index(current_eval_index),
        .prune_threshold   (prune_threshold),
        .sel_part_a_act    (sel_part_a_act),
        .ext_engine_act_in (ext_engine_act_in),
        .start_new_batch   (start_new_batch),
        .dump_en           (dump_en),
        .dump_addr         (dump_addr),
        .dump_data         (dump_data),
        .dim_compute_done  (dim_compute_done)
    );

    // 100MHz 時鐘與週期計數器
    always #5 clk = ~clk;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            total_sim_cycles   <= 0;
            qualified_hw_count <= 0;
        end else begin
            total_sim_cycles <= total_sim_cycles + 1;
            // 直接在每個 Clock 正緣監聽 Stage 1 剪枝器判定合格的脈衝 (絕不漏數)
            if (dut.u_pruning_accelerator_top.stage1_needed_valid) begin
                qualified_hw_count <= qualified_hw_count + 1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 輔助任務：灌入單顆 Token 的 384 維真實特徵與第 n_idx 顆神經元的 FFN1 權重 (6 拍)
    // -------------------------------------------------------------------------
    task automatic stream_real_token(input int token_idx, input int neuron_idx);
        logic [511:0] act_word;
        int act_base_addr;
        int w_base_addr;

        act_base_addr = token_idx * HIDDEN_DIM;
        w_base_addr   = neuron_idx * FFN1_FETCH_CYC;

        for (int cyc = 0; cyc < FFN1_FETCH_CYC; cyc++) begin
            // 打包 64 個真實特徵 byte (PE[63] 在 MSB, PE[0] 在 LSB)
            for (int pe = 0; pe < FFN1_NUM_PE; pe++) begin
                act_word[pe*8 +: 8] = act_mem[act_base_addr + cyc*FFN1_NUM_PE + pe];
            end

            @(posedge clk);
            ffn1_in_valid    <= 1'b1;
            ffn1_act_data    <= act_word;
            ffn1_weight_data <= ffn1_weight_mem[w_base_addr + cyc];
        end

        @(posedge clk);
        ffn1_in_valid    <= 1'b0;
        ffn1_act_data    <= '0;
        ffn1_weight_data <= '0;
    endtask

    // -------------------------------------------------------------------------
    // 主測試流程 (Main Evaluation Flow)
    // -------------------------------------------------------------------------
    initial begin
        #2; // 等待 2ps，確保覆蓋掉 weight_sram.sv 內部預設載入的舊測試權重
        // 1. 載入所有真實測資與黃金答案
        $display("======================================================================");
        $display("   [Cat Eval] Loading Real ImageNet Block 11 Vectors & Golden Data...");
        $readmemh({DATA_DIR, "/act_block11.hex"},              act_mem);
        $readmemh({DATA_DIR, "/ffn1_weight_b11_cat.hex"},      ffn1_weight_mem);
        $readmemh({DATA_DIR, "/golden_sram_b11.hex"},          golden_sram_mem);
        // 覆寫內部 FFN2 Weight SRAM 為真實 Block 11 權重 (自動依 FFN2_NUM_PE 裁切位寬)
        $readmemh({DATA_DIR, "/ffn2_weight_sram_b11_cat.hex"}, ffn2_raw_512_mem);
        begin
            int ratio;
            ratio = 64 / FFN2_NUM_PE;
            for (int w_idx = 0; w_idx < FFN1_NEURONS * 6; w_idx++) begin
                for (int sub = 0; sub < ratio; sub++) begin
                    dut.u_pruning_accelerator_top.u_stage2_fetcher_sram.u_sram.mem[w_idx * ratio + sub]
                        = ffn2_raw_512_mem[w_idx][sub * (FFN2_NUM_PE * 8) +: (FFN2_NUM_PE * 8)];
                end
            end
        end
        $display("   [Cat Eval] All Hex files loaded successfully!");
        $display("======================================================================");

        // 2. 系統復位與初始狀態設定
        clk = 0; rst_n = 0;
        ffn1_in_valid = 0; ffn1_act_data = '0; ffn1_weight_data = '0;
        current_eval_index = '0;
        prune_threshold = 16'd500;
        sel_part_a_act = 1'b1;
        ext_engine_act_in = '0;
        start_new_batch = 0; dump_en = 0; dump_addr = '0;

        #20 rst_n = 1;
        @(posedge clk);
        start_new_batch <= 1'b1;
        @(posedge clk);
        start_new_batch <= 1'b0;

        // 3. 依序評估全部 1,536 顆 FFN1 神經元
        $display("[*] Starting full-layer inference across %0d neurons...", FFN1_NEURONS);

        for (int n = 0; n < FFN1_NEURONS; n++) begin
            current_eval_index <= n[INDEX_WIDTH-1:0];

            // 連續灌入 192 個真實 Token 特徵
            for (int t = 0; t < NUM_TOKENS; t++) begin
                stream_real_token(t, n);
            end

            // 動態等待管線消化完當前神經元的 SIPO 能量評估與 FFN2 累加
            repeat (FFN2_FETCH_CYC + 19) @(posedge clk);

            // 每 256 顆印一次進度日誌
            if ((n + 1) % 256 == 0) begin
                $display("    -> Progress: %4d / %4d neurons evaluated | Qualified so far: %0d",
                         (n + 1), FFN1_NEURONS, qualified_hw_count);
            end
        end

        // 4. 核對通過門檻的神經元總數
        $display("\n======================================================================");
        $display("   [Pruning Summary]");
        $display("   Hardware Qualified Neurons : %0d (Expected: %0d)", qualified_hw_count, EXP_QUALIFIED);
        $display("   Hardware Skip Ratio        : %0.2f%% (Expected: %0.2f%%)",
                 (1.0 - real'(qualified_hw_count)/real'(FFN1_NEURONS)) * 100.0, EXP_SKIP_RATIO);
        if (qualified_hw_count != EXP_QUALIFIED) begin
            $display("   [FAIL] Qualified neuron count mismatch!");
            error_count++;
        end

        // 5. 動態分頁 Dump 讀出全部 384 維度 Temp SRAM 數值，逐一與 Python Golden 比對
        $display("\n   [SRAM Bit-Exact Verification across all 384 channels (FFN2_NUM_PE=%0d)]", FFN2_NUM_PE);
        begin
            int num_pages;
            int sram0_hw, sram63_hw;
            num_pages = HIDDEN_DIM / FFN2_NUM_PE;
            sram0_hw  = 0;
            sram63_hw = 0;

            for (int page = 0; page < num_pages; page++) begin
                @(posedge clk);
                dump_en   <= 1'b1;
                dump_addr <= page[7:0];
                @(posedge clk);
                #1;

                for (int pe = 0; pe < FFN2_NUM_PE; pe++) begin
                    int ch_idx;
                    int hw_val;
                    int exp_val;
                    ch_idx  = page * FFN2_NUM_PE + pe;
                    hw_val  = $signed(dump_data[pe*ACC_WIDTH +: ACC_WIDTH]);
                    exp_val = $signed(golden_sram_mem[ch_idx]);

                    if (ch_idx == 0)  sram0_hw  = hw_val;
                    if (ch_idx == 63) sram63_hw = hw_val;

                    if (hw_val !== exp_val) begin
                        if (error_count < 10) begin // 最多印前 10 筆錯誤避免洗版
                            $display("   [MISMATCH] Ch[%3d] (Page %0d, PE %2d): HW = %0d | Golden = %0d",
                                     ch_idx, page, pe, hw_val, exp_val);
                        end
                        error_count++;
                    end
                end
            end
            dump_en <= 1'b0;

            // 特別印出指標通道 SRAM[0] 與 SRAM[63] 供論文核對
            $display("   Spot Check -> SRAM[0]  = %0d (Golden: %0d)", sram0_hw, EXP_SRAM_0);
            $display("   Spot Check -> SRAM[63] = %0d (Golden: %0d)", sram63_hw, EXP_SRAM_63);
        end

        // 6. 最終驗收判定
        $display("======================================================================");
        if (error_count == 0) begin
            $display("   [PASS] REAL IMAGENET INFERENCE BIT-EXACT MATCH (384/384 Channels)!");
            $display("   Total Simulation Cycles: %0d", total_sim_cycles);
        end else begin
            $display("   [FAIL] Verification failed with %0d total errors.", error_count);
        end
        $display("======================================================================");
        #20;
        $finish;
    end

endmodule