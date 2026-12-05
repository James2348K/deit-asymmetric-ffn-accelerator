`timescale 1ns / 1ps

module tb_sparse_weight_subsystem;

    localparam int INDEX_WIDTH  = 11;
    localparam int FETCH_CYCLES = 6;
    localparam int ADDR_WIDTH   = 14;
    localparam int DATA_WIDTH   = 512;

    logic                   clk;
    logic                   rst_n;
    logic                   needed_valid;
    logic [INDEX_WIDTH-1:0] needed_index;
    logic                   fetcher_ready;
    logic [DATA_WIDTH-1:0]  weight_data;
    logic                   weight_valid;
    logic                   dim_done_aligned;

    // 實例化頂層子系統
    sparse_weight_subsystem #(
        .INDEX_WIDTH  (INDEX_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES),
        .ADDR_WIDTH   (ADDR_WIDTH),
        .DATA_WIDTH   (DATA_WIDTH)
    ) dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .needed_valid     (needed_valid),
        .needed_index     (needed_index),
        .fetcher_ready    (fetcher_ready),
        .weight_data      (weight_data),
        .weight_valid     (weight_valid),
        .dim_done_aligned (dim_done_aligned)
    );

    always #5 clk = ~clk;

    initial begin
        clk          = 0;
        rst_n        = 0;
        needed_valid = 0;
        needed_index = 0;

        // 在 TB 直接替內部的 SRAM 填入已知假資料
        for (int i = 0; i < 9216; i++) begin
            dut.u_sram.mem[i] = {64{i[7:0]}};
        end

        $display("------------------------------------------------------------");
        $display("       Testing Full Stage 2 Sparse Weight Subsystem         ");
        $display("------------------------------------------------------------");

        #15 rst_n = 1;
        #10;

        // =========================================================
        // 測試：輸入神經元 1 號 (讀取位址 6 ~ 11，對應內容 0x06 ~ 0x0B)
        // =========================================================
        @(posedge clk);
        needed_index <= 11'd1;
        needed_valid <= 1'b1;

        @(posedge clk);
        needed_valid <= 1'b0;

        // 等待第 1 拍：SRAM 延遲，尚未吐出資料
        #1;
        $display("[Cycle 0 - Addr Sent] weight_valid=%0b", weight_valid);

        // 連續 6 拍接收權重資料
        for (int i = 0; i < FETCH_CYCLES; i++) begin
            @(posedge clk);
            #1;
            $display("[Cycle %0d - Data Recv] valid=%0b | byte0=0x%02h (Expect 0x%02h) | dim_done=%0b", 
                     i+1, weight_valid, weight_data[7:0], (6 + i), dim_done_aligned);
        end

        // 檢查最後一拍 dim_done 是否剛好在第 6 筆資料時拉起
        if (dim_done_aligned && weight_valid && weight_data[7:0] == 8'h0b) begin
            $display("------------------------------------------------------------");
            $display("[PASS] Stage 2 Sparse Weight Subsystem Verified Successfully!");
            $display("------------------------------------------------------------");
        end else begin
            $display("------------------------------------------------------------");
            $display("[FAIL] Timing mismatch on Stage 2 Subsystem!");
            $display("------------------------------------------------------------");
        end

        #30;
        $finish;
    end

endmodule