

module sipo_4to1 #(
    parameter int DATA_WIDTH = 8
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // 1. 串列輸入介面 (吃 Part A ReLU 的輸出)
    input  logic                                in_valid,
    input  logic signed [DATA_WIDTH-1:0]        in_data,

    // 2. 並列輸出介面 (送給 Stage 1 加法樹)
    output logic                                out_valid,
    output logic signed [DATA_WIDTH-1:0]        out_data0,
    output logic signed [DATA_WIDTH-1:0]        out_data1,
    output logic signed [DATA_WIDTH-1:0]        out_data2,
    output logic signed [DATA_WIDTH-1:0]        out_data3
);

    // 內部暫存器：計數器 (0 ~ 3) 與前 3 筆資料的儲存 Buffer
    logic [1:0] count_q;
    logic signed [DATA_WIDTH-1:0] buf_q [0:2];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            count_q   <= 2'd0;
            buf_q[0]  <= '0;
            buf_q[1]  <= '0;
            buf_q[2]  <= '0;
            out_valid <= 1'b0;
            out_data0 <= '0;
            out_data1 <= '0;
            out_data2 <= '0;
            out_data3 <= '0;
        end else begin
            out_valid <= 1'b0; // 預設拉低，確保輸出為精準的 1 拍脈衝
            
            if (in_valid) begin
                if (count_q == 2'd3) begin
                    // 湊滿第 4 筆資料！打包輸出並觸發 valid
                    count_q   <= 2'd0;
                    out_valid <= 1'b1;
                    out_data0 <= buf_q[0];
                    out_data1 <= buf_q[1];
                    out_data2 <= buf_q[2];
                    out_data3 <= in_data;   // 第 4 筆當拍直接接出
                end else begin
                    // 尚未湊滿，先依序放入暫存陣列
                    buf_q[count_q] <= in_data;
                    count_q        <= count_q + 1'b1;
                end
            end
        end
    end

endmodule