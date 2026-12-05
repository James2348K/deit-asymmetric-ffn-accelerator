`timescale 1ns / 1ps

module tb_temp_sram_accumulator;

    localparam int NUM_PE       = 64;
    localparam int ACC_WIDTH    = 32;
    localparam int FETCH_CYCLES = 6;

    logic                                   clk;
    logic                                   rst_n;
    logic                                   pe_valid;
    logic [2:0]                             ch_page_addr;
    logic                                   is_first_neuron;
    logic signed [NUM_PE*ACC_WIDTH-1:0]     pe_data_in;
    logic                                   dump_en;
    logic [2:0]                             dump_addr;
    logic signed [NUM_PE*ACC_WIDTH-1:0]     dump_data;

    // 實例化 DUT
    temp_sram_accumulator #(
        .NUM_PE       (NUM_PE),
        .ACC_WIDTH    (ACC_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES)
    ) dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .pe_valid        (pe_valid),
        .ch_page_addr    (ch_page_addr),
        .is_first_neuron (is_first_neuron),
        .pe_data_in      (pe_data_in),
        .dump_en         (dump_en),
        .dump_addr       (dump_addr),
        .dump_data       (dump_data)
    );

    always #5 clk = ~clk;

    // 輔助函式：切出第 index 顆 PE 的數值
    function automatic logic signed [31:0] get_elem(logic signed [NUM_PE*ACC_WIDTH-1:0] bus, int index);
        return bus[index*32 +: 32];
    endfunction

    initial begin
        clk             = 0;
        rst_n           = 0;
        pe_valid        = 0;
        ch_page_addr    = 0;
        is_first_neuron = 0;
        pe_data_in      = '0;
        dump_en         = 0;
        dump_addr       = 0;

        $display("------------------------------------------------------------");
        $display("         Testing Temp SRAM Accumulator (Fig 4.7)            ");
        $display("------------------------------------------------------------");

        #15 rst_n = 1;
        #10;

        // =========================================================
        // 場景 1：第一顆合格神經元 (Neuron 1) 抵達，連續 6 拍覆寫
        // 第 p 拍的所有 64 個 PE 數值給定為 (p + 10)
        // 預期：Page p 的初始值全為 (p + 10)
        // =========================================================
        $display("[Step 1] Neuron 1 (First Neuron): Overwriting 6 Cycles...");
        @(posedge clk);
        pe_valid        <= 1'b1;
        is_first_neuron <= 1'b1;

        for (int p = 0; p < FETCH_CYCLES; p++) begin
            ch_page_addr <= 3'(p);
            for (int i = 0; i < NUM_PE; i++) begin
                pe_data_in[i*32 +: 32] <= 32'(p + 10);
            end
            @(posedge clk);
        end
        pe_valid <= 1'b0;

        // =========================================================
        // 場景 2：第二顆合格神經元 (Neuron 5) 抵達，連續 6 拍累加
        // 第 p 拍的所有 64 個 PE 數值給定為 5
        // 預期：Page p 的累加值全為 (p + 10) + 5 = p + 15
        // =========================================================
        $display("[Step 2] Neuron 5 (Second Neuron): Accumulating 6 Cycles...");
        @(posedge clk);
        pe_valid        <= 1'b1;
        is_first_neuron <= 1'b0; // 跨神經元累積！

        for (int p = 0; p < FETCH_CYCLES; p++) begin
            ch_page_addr <= 3'(p);
            for (int i = 0; i < NUM_PE; i++) begin
                pe_data_in[i*32 +: 32] <= 32'sd5;
            end
            @(posedge clk);
        end
        pe_valid <= 1'b0;

        // =========================================================
        // 場景 3：全部神經元算完，讀出 6 個分頁逐一檢查
        // =========================================================
        $display("[Step 3] Verifying Final Accumulated Channels (0 ~ 383)...");
        dump_en <= 1'b1;

        for (int p = 0; p < FETCH_CYCLES; p++) begin
            dump_addr <= 3'(p);
            #1; // 組合邏輯讀出
            $display("  Page %0d (Ch %0d~%0d): PE 0=%0d, PE 63=%0d (Expect %0d) -> %s",
                     p, p*64, (p+1)*64-1, 
                     get_elem(dump_data, 0), get_elem(dump_data, 63), 
                     (p + 15),
                     (get_elem(dump_data, 0) == (p + 15) && get_elem(dump_data, 63) == (p + 15)) ? "PASS" : "FAIL");
        end

        $display("------------------------------------------------------------");
        $finish;
    end

endmodule