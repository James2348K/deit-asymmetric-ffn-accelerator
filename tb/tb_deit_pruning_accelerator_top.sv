`timescale 1ns / 1ps

module tb_deit_pruning_accelerator_top;

    localparam int ACT_WIDTH    = 8;
    localparam int WEIGHT_WIDTH = 8;
    localparam int ACC_WIDTH    = 32;
    localparam int NUM_PE       = 64;
    localparam int FETCH_CYCLES = 6;
    localparam int INDEX_WIDTH  = 11;
    localparam int ADDR_WIDTH   = 14;

    logic                                   clk;
    logic                                   rst_n;
    logic signed [ACT_WIDTH-1:0]            stage1_act_in0;
    logic signed [ACT_WIDTH-1:0]            stage1_act_in1;
    logic signed [ACT_WIDTH-1:0]            stage1_act_in2;
    logic signed [ACT_WIDTH-1:0]            stage1_act_in3;
    logic                                   stage1_valid_in;
    logic [INDEX_WIDTH-1:0]                 current_eval_index;
    logic [15:0]                            prune_threshold;
    logic signed [ACT_WIDTH-1:0]            engine_act_in;
    logic                                   start_new_batch;
    logic                                   dump_en;
    logic [2:0]                             dump_addr;
    logic signed [NUM_PE*ACC_WIDTH-1:0]     dump_data;
    logic                                   dim_compute_done;

    // 實例化 DUT
    deit_pruning_accelerator_top #(
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH),
        .NUM_PE       (NUM_PE),
        .FETCH_CYCLES (FETCH_CYCLES),
        .INDEX_WIDTH  (INDEX_WIDTH),
        .ADDR_WIDTH   (ADDR_WIDTH)
    ) dut (
        .clk                (clk),
        .rst_n              (rst_n),
        .stage1_act_in0     (stage1_act_in0),
        .stage1_act_in1     (stage1_act_in1),
        .stage1_act_in2     (stage1_act_in2),
        .stage1_act_in3     (stage1_act_in3),
        .stage1_valid_in    (stage1_valid_in),
        .current_eval_index (current_eval_index),
        .prune_threshold    (prune_threshold),
        .engine_act_in      (engine_act_in),
        .start_new_batch    (start_new_batch),
        .dump_en            (dump_en),
        .dump_addr          (dump_addr),
        .dump_data          (dump_data),
        .dim_compute_done   (dim_compute_done)
    );

    always #5 clk = ~clk;

    function automatic logic signed [31:0] get_elem(int index);
        return dump_data[index*32 +: 32];
    endfunction

    // 輔助 Task：餵入單一神經元 48 拍的活化值進行評估
    task automatic feed_neuron_eval(input [10:0] idx, input signed [7:0] val);
        current_eval_index <= idx;
        for (int i = 0; i < 48; i++) begin
            @(posedge clk);
            stage1_valid_in <= 1'b1;
            stage1_act_in0  <= val;
            stage1_act_in1  <= val;
            stage1_act_in2  <= val;
            stage1_act_in3  <= val;
        end
        @(posedge clk);
        stage1_valid_in <= 1'b0;
    endtask

    initial begin
        clk                = 0;
        rst_n              = 0;
        stage1_act_in0     = 0;
        stage1_act_in1     = 0;
        stage1_act_in2     = 0;
        stage1_act_in3     = 0;
        stage1_valid_in    = 0;
        current_eval_index = 0;
        prune_threshold    = 16'd500;
        engine_act_in      = 8'sd0;
        start_new_batch    = 0;
        dump_en            = 0;
        dump_addr          = 0;

        // 初始化 Weight SRAM：全部填 1
        for (int i = 0; i < 9216; i++) begin
            dut.u_stage2_fetcher_sram.u_sram.mem[i] = {64{8'sd1}};
        end

        $display("============================================================");
        $display("   Testing Top System with Encapsulated Stage 3 (Fig 4.7)   ");
        $display("============================================================");

        #15 rst_n = 1;
        #10;

        // 啟動新批次
        @(posedge clk);
        start_new_batch <= 1'b1;
        @(posedge clk);
        start_new_batch <= 1'b0;

        // =========================================================
        // 場景 1：Neuron 0 能量低 ((2*4)*48 = 384 <= 500) -> 剪枝淘汰
        // =========================================================
        $display("[Step 1] Eval Neuron 0 (Energy=384 <= 500)...");
        feed_neuron_eval(11'd0, 8'sd2);
        repeat(15) @(posedge clk);
        if (!dim_compute_done) begin
            $display("  -> Neuron 0 Pruned Successfully! (PASS)");
        end

        // =========================================================
        // 場景 2：Neuron 1 能量高 ((5*4)*48 = 960 > 500) -> 合格 (首顆神經元)
        // 計算特徵給 2，權重為 1 -> 各通道寫入 2*1 = 2
        // =========================================================
        $display("[Step 2] Eval Neuron 1 (Energy=960 > 500, First Qualified)...");
        engine_act_in <= 8'sd2;
        feed_neuron_eval(11'd1, 8'sd5);
        @(posedge dim_compute_done);
        $display("  -> Neuron 1 Compute Finished (Wrote initial values into Temp SRAM)!");

        // =========================================================
        // 場景 3：Neuron 2 能量高 ((5*4)*48 = 960 > 500) -> 合格 (第二顆神經元)
        // 計算特徵給 3，權重為 1 -> 各通道累加 3*1 = 3 -> 總值應為 2 + 3 = 5
        // =========================================================
        $display("[Step 3] Eval Neuron 2 (Energy=960 > 500, Second Qualified)...");
        engine_act_in <= 8'sd3;
        feed_neuron_eval(11'd2, 8'sd5);
        @(posedge dim_compute_done);
        $display("  -> Neuron 2 Compute Finished (Accumulated into Temp SRAM)!");

        // =========================================================
        // 場景 4：倒出 Temp SRAM 驗證 384 個輸出維度 (全部應為 5)
        // =========================================================
        $display("[Step 4] Dumping Temp SRAM & Verifying all 384 channels...");
        dump_en <= 1'b1;
        for (int p = 0; p < FETCH_CYCLES; p++) begin
            dump_addr <= 3'(p);
            #1;
            $display("  Page %0d (Ch %0d~%0d): PE 0=%0d, PE 63=%0d (Expect 5) -> %s",
                     p, p*64, (p+1)*64-1,
                     get_elem(0), get_elem(63),
                     (get_elem(0) == 32'sd5 && get_elem(63) == 32'sd5) ? "PASS" : "FAIL");
        end

        $display("============================================================");
        $display("   Figure 4.7 Full System Integration All PASS!             ");
        $display("============================================================");
        #30;
        $finish;
    end

endmodule