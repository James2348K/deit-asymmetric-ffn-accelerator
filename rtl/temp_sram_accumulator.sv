// D:\DeiT_Pruning_Project\rtl\temp_sram_accumulator.sv
module temp_sram_accumulator #(
    parameter int NUM_PE       = 64,  // 64 顆 PE
    parameter int ACC_WIDTH    = 32,  // 每個輸出通道 32-bit
    parameter int TOTAL_CH     = 384, // 總輸出維度 384
    parameter int FETCH_CYCLES = 6    // 384 / 64 = 6 拍分頁
)(
    input  logic                                            clk,
    input  logic                                            rst_n,

    // 1. 來自 PE Array 的輸入介面
    input  logic                                            pe_valid,         // 當拍 PE 輸出有效旗標
    input logic [7:0] ch_page_addr,     // 支援動態分頁 0 ~ FETCH_CYCLES-1
    input  logic                                            is_first_neuron,  // 1: 覆寫初值, 0: 與舊值累加
    input  logic signed [NUM_PE*ACC_WIDTH-1:0]              pe_data_in,       // 64 個 INT32 (2048-bit)

    // 2. Dump 輸出介面 (全部合格神經元累積完畢後倒出資料)
    input  logic                                            dump_en,          // 讀取致能
    input  logic [7:0]                                      dump_addr,        // 支援動態分頁 0 ~ FETCH_CYCLES-1
    output logic signed [NUM_PE*ACC_WIDTH-1:0]              dump_data         // 讀出該分頁 64 個最終數值
);

    // 內部暫存器陣列：6 個位址，每個位址存放 64 個 32-bit 累加和
    logic signed [ACC_WIDTH-1:0] temp_mem [0:FETCH_CYCLES-1][0:NUM_PE-1];

    // ====================================================
    // 寫入與累加邏輯 (Write / Accumulate)
    // ====================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int p = 0; p < FETCH_CYCLES; p = p + 1) begin
                for (int i = 0; i < NUM_PE; i = i + 1) begin
                    temp_mem[p][i] <= '0;
                end
            end
        end else if (pe_valid) begin
            for (int i = 0; i < NUM_PE; i = i + 1) begin
                if (is_first_neuron) begin
                    // 第一顆合格神經元：覆寫載入初始值 (直接切片賦值)
                    temp_mem[ch_page_addr][i] <= pe_data_in[i*ACC_WIDTH +: ACC_WIDTH];
                end else begin
                    // 後續合格神經元：跨神經元累積相加
                    temp_mem[ch_page_addr][i] <= temp_mem[ch_page_addr][i] + pe_data_in[i*ACC_WIDTH +: ACC_WIDTH];
                end
            end
        end
    end

    // ====================================================
    // 讀出邏輯 (Dump Out)
    // ====================================================
    always_comb begin
        if (dump_en) begin
            for (int i = 0; i < NUM_PE; i = i + 1) begin
                dump_data[i*ACC_WIDTH +: ACC_WIDTH] = temp_mem[dump_addr][i];
            end
        end else begin
            dump_data = '0;
        end
    end

endmodule