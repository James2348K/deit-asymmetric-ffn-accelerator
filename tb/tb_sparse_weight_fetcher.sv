`timescale 1ns / 1ps

module tb_sparse_weight_fetcher;

    localparam int INDEX_WIDTH  = 11;
    localparam int FETCH_CYCLES = 6;
    localparam int ADDR_WIDTH   = 14;

    logic                   clk;
    logic                   rst_n;
    logic                   needed_valid;
    logic [INDEX_WIDTH-1:0] needed_index;
    logic                   fetcher_ready;
    logic                   sram_rd_en;
    logic [ADDR_WIDTH-1:0]  sram_addr;
    logic                   dim_done;

    // 實例化受測模組 (DUT)
    sparse_weight_fetcher #(
        .INDEX_WIDTH  (INDEX_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES),
        .ADDR_WIDTH   (ADDR_WIDTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .needed_valid (needed_valid),
        .needed_index (needed_index),
        .fetcher_ready(fetcher_ready),
        .sram_rd_en   (sram_rd_en),
        .sram_addr    (sram_addr),
        .dim_done     (dim_done)
    );

    // 時脈產生：週期 10ns (100MHz)
    always #5 clk = ~clk;

    initial begin
        clk          = 0;
        rst_n        = 0;
        needed_valid = 0;
        needed_index = 0;

        $display("------------------------------------------------------------");
        $display("        Testing Sparse Weight Fetcher Subsystem             ");
        $display("------------------------------------------------------------");

        // 1. 系統重置
        #15 rst_n = 1;
        #10;

        // =========================================================
        // 測試 1：讀取神經元 0 號權重 (預期位址 0 ~ 5)
        // =========================================================
        @(posedge clk);
        needed_index <= 11'd0;
        needed_valid <= 1'b1;

        @(posedge clk);
        needed_valid <= 1'b0; // 握手脈衝拉低

        // 前 5 拍 (cycle 0 ~ 4)
        for (int i = 0; i < FETCH_CYCLES - 1; i++) begin
            #1;
            $display("[Fetch Neuron 0] cycle=%0d | sram_rd_en=%0b | sram_addr=%0d (Expect %0d)", 
                     i, sram_rd_en, sram_addr, (0 * 6 + i));
            @(posedge clk);
        end

        // 第 6 拍 (cycle 5)：讀取最後一筆並同步發出 dim_done
        #1;
        $display("[Fetch Neuron 0] cycle=5 | sram_rd_en=%0b | sram_addr=%0d (Expect %0d)", 
                 sram_rd_en, sram_addr, (0 * 6 + 5));
        $display("[Neuron 0 Done] dim_done=%0b -> %s", dim_done, (dim_done == 1'b1) ? "PASS" : "FAIL");
        @(posedge clk); // 時脈敲擊，完成該維度，回歸 IDLE

        // 等待一拍空檔
        #1;

        // =========================================================
        // 測試 2：讀取神經元 1 號權重 (預期位址 6 ~ 11)
        // =========================================================
        @(posedge clk);
        needed_index <= 11'd1;
        needed_valid <= 1'b1;

        @(posedge clk);
        needed_valid <= 1'b0;

        // 前 5 拍 (cycle 0 ~ 4)
        for (int i = 0; i < FETCH_CYCLES - 1; i++) begin
            #1;
            $display("[Fetch Neuron 1] cycle=%0d | sram_rd_en=%0b | sram_addr=%0d (Expect %0d)", 
                     i, sram_rd_en, sram_addr, (1 * 6 + i));
            @(posedge clk);
        end

        // 第 6 拍 (cycle 5)：讀取最後一筆並同步發出 dim_done
        #1;
        $display("[Fetch Neuron 1] cycle=5 | sram_rd_en=%0b | sram_addr=%0d (Expect %0d)", 
                 sram_rd_en, sram_addr, (1 * 6 + 5));
        $display("[Neuron 1 Done] dim_done=%0b -> %s", dim_done, (dim_done == 1'b1) ? "PASS" : "FAIL");
        @(posedge clk);

        $display("------------------------------------------------------------");
        $finish;
    end

endmodule