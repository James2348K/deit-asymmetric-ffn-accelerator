`timescale 1ns / 1ps

module index_buffer #(
    parameter int INDEX_WIDTH = 11, // 1536 顆神經元需要 11-bit (0 ~ 1535)
    parameter int BATCH_SIZE  = 8   // Global Counter 每湊滿 8 顆合格神經元通知一次
)(
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   local_full,      // 來自 Local Counter：一顆算完了（若外面已跟閾值做成 is_to_save，此處可保留做介面相容）
    input  logic                   is_to_save,      // 來自 AND 閘：這顆神經元及格，需要存入
    input  logic [INDEX_WIDTH-1:0] dim_index,       // 當前神經元座號 (Dimension Index)

    output logic                   output_ready,    // 湊滿 8 顆及格神經元發出通知
    output logic [INDEX_WIDTH-1:0] needed_index,    // 輸出的合格座號
    output logic                   needed_valid     // 號碼有效訊號
);

    // ----------------------------------------------------
    // 內部變數宣告（必須先宣告再使用）
    // ----------------------------------------------------
    logic [$clog2(BATCH_SIZE)-1:0] global_cnt;       // 3-bit 計數器 (0~7)
    logic [INDEX_WIDTH-1:0]        mem [0:BATCH_SIZE-1]; // 8 格抽屜
    logic [$clog2(BATCH_SIZE):0]   wr_ptr;           // 寫入指標 (0~8)

    // ----------------------------------------------------
    // 核心邏輯：Global Counter 與 Index Buffer 同步管理
    // ----------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            global_cnt <= '0;
            wr_ptr     <= '0;
        end else if (is_to_save) begin
            // 只要合格，就把號碼寫進抽屜
            mem[wr_ptr] <= dim_index;

            // 檢查是否剛好湊齊第 8 顆 (值為 7)
            if (global_cnt == BATCH_SIZE - 1) begin
                global_cnt <= '0; // 滿 8 顆及格，計數器歸零
                wr_ptr     <= '0; // 抽屜指針重置回 0，準備接收下一批 8 顆
            end else begin
                global_cnt <= global_cnt + 1'b1;
                wr_ptr     <= wr_ptr + 1'b1;
            end
        end
    end

    // 當及格的第 8 顆到來的這一拍，向外發出通知
    assign output_ready = (is_to_save && (global_cnt == BATCH_SIZE - 1));

    // ----------------------------------------------------
    // 直通輸出邏輯
    // ----------------------------------------------------
    assign needed_index = dim_index;
    assign needed_valid = is_to_save;

endmodule