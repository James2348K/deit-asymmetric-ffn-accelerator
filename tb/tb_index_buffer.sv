`timescale 1ns / 1ps

module tb_index_buffer;

    localparam int INDEX_WIDTH = 11;
    localparam int BATCH_SIZE  = 8;

    logic                   clk;
    logic                   rst_n;
    logic                   local_full;
    logic                   is_to_save;
    logic [INDEX_WIDTH-1:0] dim_index;
    logic                   output_ready;
    logic [INDEX_WIDTH-1:0] needed_index;
    logic                   needed_valid;

    // 連接 DUT
    index_buffer #(
        .INDEX_WIDTH(INDEX_WIDTH),
        .BATCH_SIZE(BATCH_SIZE)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .local_full(local_full),
        .is_to_save(is_to_save),
        .dim_index(dim_index),
        .output_ready(output_ready),
        .needed_index(needed_index),
        .needed_valid(needed_valid)
    );

    // 時脈產生：週期 10ns
    always #5 clk = ~clk;

    initial begin
        clk        = 0;
        rst_n      = 0;
        local_full = 0;
        is_to_save = 0;
        dim_index  = 0;

        $display("----------------------------------------------");
        $display("       Testing Modified Index Buffer Module   ");
        $display("----------------------------------------------");

        // 1. 重置硬體
        #15 rst_n = 1;

        // 2. 模擬連續測試 16 顆神經元
        // 設定偶數號及格 (0, 2, 4, 6, 8, 10, 12, 14)，剛好湊齊 8 顆及格
        for (int i = 0; i < 16; i++) begin
            @(posedge clk);
            local_full <= 1;
            dim_index  <= i;
            // 偶數給及格，奇數不及格
            is_to_save <= (i % 2 == 0);

            @(posedge clk); // 等待 DUT 寫入
            #1; // 錯開時鐘正緣，安全讀取訊號

            if (is_to_save) begin
                $display("[Saved Index %0d] cnt=%0d, wr_ptr=%0d, ready=%0b", 
                         i, dut.global_cnt, dut.wr_ptr, output_ready);
            end

            // 拉低驅動訊號
            local_full <= 0;
            is_to_save <= 0;
            #10;
        end

        // 3. 檢查最後結果
        #1;
        if (dut.global_cnt == 0 && dut.wr_ptr == 0) begin
            $display("[Status] SUCCESS: Batch of 8 collected and counter reset!");
        end else begin
            $display("[Status] FAIL: Expected reset to 0, but cnt=%0d", dut.global_cnt);
        end

        $display("----------------------------------------------");
        $finish;
    end

endmodule