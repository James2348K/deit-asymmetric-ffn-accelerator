module relu_activation #(
    parameter int IN_WIDTH   = 32, // 輸入為 MAC 累加和 (INT32)
    parameter int OUT_WIDTH  = 8,  // 輸出為量化後激活值 (INT8, 0~127)
    parameter int SHIFT_BITS = 4   // 縮放右移位元數 (可由軟體量化 scale 設定)
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // 輸入介面
    input  logic                                in_valid,
    input  logic signed [IN_WIDTH-1:0]          data_in,

    // 輸出介面 (管線延遲 1 拍暫存輸出)
    output logic                                out_valid,
    output logic signed [OUT_WIDTH-1:0]         data_out
);

    // 內部組合邏輯訊號
    logic signed [IN_WIDTH-1:0] scaled_val;
    logic signed [OUT_WIDTH-1:0] relu_val;

    // 1. 算術右移縮放 (保留正負號)
    assign scaled_val = data_in >>> SHIFT_BITS;

    // 2. ReLU 與飽和截斷組合邏輯
    always_comb begin
        if (scaled_val <= 0) begin
            // ReLU: 小於等於 0 一律截斷為 0
            relu_val = '0;
        end else if (scaled_val > 32'sd127) begin
            // 飽和截斷: 超過 INT8 最大正數則鎖定在 127
            relu_val = 8'sd127;
        end else begin
            // 正常範圍: 直接取低 8 位元
            relu_val = OUT_WIDTH'(scaled_val);
        end
    end

    // 3. 輸出暫存器 (1 拍 Pipeline Latency，保持高速時脈)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            data_out  <= '0;
        end else begin
            out_valid <= in_valid;
            data_out  <= relu_val;
        end
    end

endmodule