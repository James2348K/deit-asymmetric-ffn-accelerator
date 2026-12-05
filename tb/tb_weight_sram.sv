`timescale 1ns / 1ps

module tb_weight_sram;

    logic         clk;
    logic         rst_n;
    logic         rd_en;
    logic [13:0]  rd_addr;
    logic [511:0] rd_data;
    logic         rd_valid;

    // 實例化待測模組 (DUT)
    weight_sram dut (
        .clk(clk),
        .rst_n(rst_n),
        .rd_en(rd_en),
        .rd_addr(rd_addr),
        .rd_data(rd_data),
        .rd_valid(rd_valid)
    );

    // 時脈產生 (100MHz, 週期 10ns)
    always #5 clk = ~clk;

    // 測試流程與灌假資料
    initial begin
        // 1. 初始化信號
        clk = 0;
        rst_n = 0;
        rd_en = 0;
        rd_addr = 0;

        // 2. 在 Testbench 這裡直接幫 SRAM 填假資料！(完全不污染 RTL)
        for (int i = 0; i < 9216; i++) begin
            dut.mem[i] = {64{i[7:0]}}; // 透過 dut.mem 直接存取
        end

        // 3. 放開重置
        #20;
        rst_n = 1;
        #10;

        // 4. Issue read request (Read Address 1)
        @(posedge clk);
        rd_en   <= 1'b1;
        rd_addr <= 14'd1;

        // 等待 SRAM 取樣讀取請求，並在下一拍產出資料
        @(posedge clk);
        rd_en   <= 1'b0; // De-assert read enable

        // 此時資料與 valid 剛好有效，等 1ns 訊號穩定後立刻檢查！
        #1;

        // Self-checking with display
        if (rd_valid && rd_data[7:0] == 8'h01) begin
            $display("========================================");
            $display("[PASS] Read Address 1 SUCCESS!");
            $display("       rd_valid = %b", rd_valid);
            $display("       rd_data[7:0] = 0x%02h", rd_data[7:0]);
            $display("       rd_data (512-bit) = 0x%h", rd_data);
            $display("========================================");
        end else begin
            $display("========================================");
            $display("[FAIL] Read Address 1 FAILED!");
            $display("       rd_valid = %b (expected 1)", rd_valid);
            $display("       rd_data[7:0] = 0x%02h (expected 0x01)", rd_data[7:0]);
            $display("========================================");
        end

        #50;
        $finish;
    end

endmodule