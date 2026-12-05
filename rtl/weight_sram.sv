// D:\DeiT_Pruning_Project\rtl\weight_sram.sv
// ====================================================
// FFN2 稀疏權重靜態記憶體 (Weight SRAM)
// 用途：專門存放 FFN2 投影層權重 (1536 顆神經元 x 384 維度)
// ====================================================
module weight_sram #(
    parameter int DATA_WIDTH = 512,  // 單拍 64 個 INT8 (64 * 8 = 512 bits)
    parameter int ADDR_WIDTH = 14,   // 深度 9216 (2^14 = 16384)
    parameter int DEPTH      = 9216  // 1536 * 6
)(
    input  logic                  clk,
    input  logic                  rst_n,
    
    // 讀取介面 (接 sparse_weight_fetcher)
    input  logic                  rd_en,
    input  logic [ADDR_WIDTH-1:0] rd_addr,
    output logic [DATA_WIDTH-1:0] rd_data,
    output logic                  rd_valid // 配合 1 拍讀取延遲的有效旗標
);

    // 宣告內部記憶體陣列
    logic [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    // 載入外部權重檔
    initial begin
        $readmemh("golden_data/weight_sram.hex", mem);
    end


    // 同步讀取邏輯 (標準 SRAM：時脈正緣取樣位址，1 拍後出資料)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_data  <= '0;
            rd_valid <= 1'b0;
        end else begin
            rd_valid <= rd_en;
            if (rd_en) begin
                rd_data <= mem[rd_addr];
            end
        end
    end

endmodule