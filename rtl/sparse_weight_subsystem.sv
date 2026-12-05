`timescale 1ns / 1ps

module sparse_weight_subsystem #(
    parameter int INDEX_WIDTH  = 11,   // 神經元編號寬度 (1536 顆需要 11-bit)
    parameter int FETCH_CYCLES = 6,    // 每個維度讀取 6 拍
    parameter int ADDR_WIDTH   = 14,   // SRAM 位址寬度 (深度 9216)
    parameter int DATA_WIDTH   = 512   // 單拍 64 個 INT8 權重 (512 bits)
)(
    input  logic                   clk,
    input  logic                   rst_n,

    // 1. 接收來自 Stage 1 (Index Buffer) 的合格神經元座號
    input  logic                   needed_valid,
    input  logic [INDEX_WIDTH-1:0] needed_index,
    output logic                   fetcher_ready,

    // 2. 輸出給下游 Stage 3 (PE Array) 的權重資料與旗標
    output logic [DATA_WIDTH-1:0]  weight_data,
    output logic                   weight_valid,
    output logic                   dim_done_aligned // 對齊 SRAM 1 拍延遲後的完成旗標
);

    // ====================================================
    // 內部走線 (Fetcher -> SRAM)
    // ====================================================
    logic                  sram_rd_en;
    logic [ADDR_WIDTH-1:0] sram_addr;
    logic                  fetcher_dim_done;

    // ====================================================
    // 模組 1：稀疏權重讀取控制大腦 (產生 6 拍連續位址)
    // ====================================================
    sparse_weight_fetcher #(
        .INDEX_WIDTH  (INDEX_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES),
        .ADDR_WIDTH   (ADDR_WIDTH)
    ) u_fetcher (
        .clk          (clk),
        .rst_n        (rst_n),
        .needed_valid (needed_valid),
        .needed_index (needed_index),
        .fetcher_ready(fetcher_ready),
        .sram_rd_en   (sram_rd_en),
        .sram_addr    (sram_addr),
        .dim_done     (fetcher_dim_done)
    );

    // ====================================================
    // 模組 2：權重 SRAM 模型 (1 拍同步讀取)
    // ====================================================
    weight_sram #(
        .DATA_WIDTH (DATA_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .DEPTH      (1536 * FETCH_CYCLES)
    ) u_sram (
        .clk        (clk),
        .rst_n      (rst_n),
        .rd_en      (sram_rd_en),
        .rd_addr    (sram_addr),
        .rd_data    (weight_data),
        .rd_valid   (weight_valid)
    );

    // ====================================================
    // 時序對齊邏輯：dim_done 延遲 1 拍對齊資料
    // ====================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dim_done_aligned <= 1'b0;
        end else begin
            dim_done_aligned <= fetcher_dim_done;
        end
    end

endmodule