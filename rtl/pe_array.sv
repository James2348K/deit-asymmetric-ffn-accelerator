
// D:\DeiT_Pruning_Project\rtl\pe_array.sv
module pe_array #(
    parameter int NUM_PE       = 64,  // 64 顆 PE 並行
    parameter int ACT_WIDTH    = 8,   // 激活值 8-bit
    parameter int WEIGHT_WIDTH = 8,   // 權重值 8-bit
    parameter int ACC_WIDTH    = 32   // 累加器 32-bit
)(
    input  logic                                            clk,
    input  logic                                            rst_n,

    // 全域控制介面 (廣播給所有 64 顆 PE)
    input  logic                                            clr,
    input  logic                                            en,

    // 特徵值輸入 (1 個 INT8，廣播給所有 64 顆 PE)
    input  logic signed [ACT_WIDTH-1:0]                     act_in,

    // 權重輸入 (512-bit 總線 = 64 個 INT8，切片分配)
    input  logic signed [NUM_PE*WEIGHT_WIDTH-1:0]           weights_in,

    // 運算結果輸出 (64 顆 PE 各自的 32-bit 累加結果，打包成 2048-bit 總線)
    output logic signed [NUM_PE*ACC_WIDTH-1:0]              acc_array_out
);

    // 使用 generate for 迴圈例化 64 顆 PE 單元
    genvar i;
    generate
        for (i = 0; i < NUM_PE; i = i + 1) begin : gen_pe_units
            
            // 權重切片：取出第 i 顆 PE 對應的 8-bit
            logic signed [WEIGHT_WIDTH-1:0] pe_weight;
            assign pe_weight = weights_in[i*WEIGHT_WIDTH +: WEIGHT_WIDTH];

            // 累加結果接出：對齊至總輸出總線
            logic signed [ACC_WIDTH-1:0] pe_acc;
            assign acc_array_out[i*ACC_WIDTH +: ACC_WIDTH] = pe_acc;

            // 例化底層單一 PE
            pe_unit #(
                .ACT_WIDTH    (ACT_WIDTH),
                .WEIGHT_WIDTH (WEIGHT_WIDTH),
                .ACC_WIDTH    (ACC_WIDTH)
            ) u_pe (
                .clk       (clk),
                .rst_n     (rst_n),
                .clr       (clr),
                .en        (en),
                .act_in    (act_in),
                .weight_in (pe_weight),
                .acc_out   (pe_acc)
            );

        end
    endgenerate

endmodule