`timescale 1ns / 1ps

module tb_ffn2_compute_engine;

    localparam int NUM_PE       = 64;
    localparam int ACT_WIDTH    = 8;
    localparam int WEIGHT_WIDTH = 8;
    localparam int ACC_WIDTH    = 32;
    localparam int FETCH_CYCLES = 6;

    logic                                   clk;
    logic                                   rst_n;
    logic                                   start_new_batch;
    logic                                   weight_valid;
    logic signed [NUM_PE*WEIGHT_WIDTH-1:0]  weight_data;
    logic                                   dim_done;
    logic signed [ACT_WIDTH-1:0]            act_in;
    logic                                   dim_compute_done;
    logic                                   dump_en;
    logic [2:0]                             dump_addr;
    logic signed [NUM_PE*ACC_WIDTH-1:0]     dump_data;

    // 實例化 DUT
    ffn2_compute_engine #(
        .NUM_PE       (NUM_PE),
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES),
        .TOTAL_CH     (384)
    ) dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .start_new_batch  (start_new_batch),
        .weight_valid     (weight_valid),
        .weight_data      (weight_data),
        .dim_done         (dim_done),
        .act_in           (act_in),
        .dim_compute_done (dim_compute_done),
        .dump_en          (dump_en),
        .dump_addr        (dump_addr),
        .dump_data        (dump_data)
    );

    always #5 clk = ~clk;

    function automatic logic signed [31:0] get_elem(int index);
        return dump_data[index*32 +: 32];
    endfunction

    // 輔助 Task：餵入單顆神經元的 6 拍權重與特徵值
    task automatic feed_neuron_compute(input signed [7:0] a_val, input signed [7:0] w_val);
        act_in <= a_val;
        for (int c = 0; c < FETCH_CYCLES; c++) begin
            @(posedge clk);
            weight_valid <= 1'b1;
            for (int p = 0; p < NUM_PE; p++) begin
                weight_data[p*8 +: 8] <= w_val;
            end
            dim_done <= (c == FETCH_CYCLES - 1);
        end
        @(posedge clk);
        weight_valid <= 1'b0;
        dim_done     <= 1'b0;
    endtask

    initial begin
        clk             = 0;
        rst_n           = 0;
        start_new_batch = 0;
        weight_valid    = 0;
        weight_data     = '0;
        dim_done        = 0;
        act_in          = 0;
        dump_en         = 0;
        dump_addr       = 0;

        $display("------------------------------------------------------------");
        $display("       Testing Stage 3 Compute Engine + Temp SRAM           ");
        $display("------------------------------------------------------------");

        #15 rst_n = 1;
        #10;

        // 啟動新批次
        @(posedge clk);
        start_new_batch <= 1'b1;
        @(posedge clk);
        start_new_batch <= 1'b0;

        // 1. 第 1 顆神經元：act=2, weight=1 -> 初值應為 2*1 = 2
        $display("[Step 1] Feeding Neuron 1 (Act=2, Weight=1)...");
        feed_neuron_compute(8'sd2, 8'sd1);
        @(posedge dim_compute_done);
        $display("  -> Neuron 1 finished writing into Temp SRAM!");

        // 2. 第 2 顆神經元：act=3, weight=1 -> 累加 3*1 = 3 -> 總和應為 2 + 3 = 5
        $display("[Step 2] Feeding Neuron 2 (Act=3, Weight=1)...");
        feed_neuron_compute(8'sd3, 8'sd1);
        @(posedge dim_compute_done);
        $display("  -> Neuron 2 finished accumulating into Temp SRAM!");

        // 3. 倒出資料檢查所有 6 個 Page
        $display("[Step 3] Dumping Temp SRAM (Checking 384 channels)...");
        dump_en <= 1'b1;
        for (int p = 0; p < FETCH_CYCLES; p++) begin
            dump_addr <= 3'(p);
            #1;
            $display("  Page %0d (Ch %0d~%0d): PE 0=%0d, PE 63=%0d (Expect 5) -> %s",
                     p, p*64, (p+1)*64-1,
                     get_elem(0), get_elem(63),
                     (get_elem(0) == 32'sd5 && get_elem(63) == 32'sd5) ? "PASS" : "FAIL");
        end

        $display("------------------------------------------------------------");
        $finish;
    end

endmodule