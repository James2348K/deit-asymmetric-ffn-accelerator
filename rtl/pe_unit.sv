module pe_unit #(
    parameter int ACT_WIDTH   = 8,
    parameter int WEIGHT_WIDTH = 8,
    parameter int ACC_WIDTH   = 32
)(
    input  logic                             clk,
    input  logic                             rst_n,

    // 控制介面
    input  logic                             clr,  // 同步清零累加器
    input  logic                             en,   // MAC 致能訊號

    // 資料輸入 (有號數 INT8)
    input  logic signed [ACT_WIDTH-1:0]      act_in,
    input  logic signed [WEIGHT_WIDTH-1:0]   weight_in,

    // 累加輸出 (有號數 INT32)
    output logic signed [ACC_WIDTH-1:0]      acc_out
);

    // 乘法內部連線 (8-bit * 8-bit = 16-bit)
    logic signed [ACT_WIDTH+WEIGHT_WIDTH-1:0] mult_res;

    // 組合邏輯乘法
    always_comb begin
        mult_res = act_in * weight_in;
    end

    // 循序邏輯累加暫存器 (MAC Register)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= '0;
        end else if (clr) begin
            // clr 為高且同時有致能時，直接載入該拍乘積；否則歸零
            if (en) begin
                acc_out <= ACC_WIDTH'(mult_res);
            end else begin
                acc_out <= '0;
            end
        end else if (en) begin
            acc_out <= acc_out + ACC_WIDTH'(mult_res);
        end
    end

endmodule