
module ffn1_compute_engine #(
    parameter int NUM_PE       = 64,  // 64 顆並行 MAC
    parameter int ACT_WIDTH    = 8,   // 特徵 INT8
    parameter int WEIGHT_WIDTH = 8,   // 權重 INT8
    parameter int ACC_WIDTH    = 32,  // 累加位元數 INT32
    parameter int FETCH_CYCLES = 6    // 384 / 64 = 6 拍算完一顆神經元
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // 1. 運算控制與資料輸入
    input  logic                                in_valid,     // 當拍輸入有效 (特徵與權重同步)
    input  logic signed [NUM_PE*ACT_WIDTH-1:0]    act_data,     // 64 個特徵 (512 bits)
    input  logic signed [NUM_PE*WEIGHT_WIDTH-1:0] weight_data,  // 64 個權重 (512 bits)

    // 2. 神經元計算完成輸出介面 (接 relu_activation)
    output logic                                neuron_valid, // 單顆神經元 6 拍算完有效旗標
    output logic signed [ACC_WIDTH-1:0]         neuron_acc    // 384 維度完整累加結果 (INT32)
);

    // ====================================================
    // 內部訊號宣告
    // ====================================================
    // 6 拍計數器 (0 ~ 5)
    logic [2:0] cycle_cnt_q;

    // 64 顆 PE 乘法結果匯流排 (每顆 PE 內部延遲 1 拍)
    logic signed [ACC_WIDTH-1:0] pe_results [0:NUM_PE-1];
    logic signed [NUM_PE*ACC_WIDTH-1:0] pe_bus_data;

    // 管線對齊訊號
    logic pipe_valid_q;
    logic pipe_cycle_last_q;

    // 空間加法總和
    logic signed [ACC_WIDTH-1:0] spatial_sum;

    // 時間累加暫存器
    logic signed [ACC_WIDTH-1:0] acc_reg;

    // ====================================================
    // 1. 6 拍輸入週期管理 (Cycle Counter)
    // ====================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cycle_cnt_q <= 3'd0;
        end else if (in_valid) begin
            if (cycle_cnt_q == 3'(FETCH_CYCLES - 1)) begin
                cycle_cnt_q <= 3'd0;
            end else begin
                cycle_cnt_q <= cycle_cnt_q + 1'b1;
            end
        end else begin
            cycle_cnt_q <= 3'd0;
        end
    end

    // ====================================================
    // 2. 例化 64 顆底層 pe_unit (單拍乘法)
    // ====================================================
    genvar i;
    generate
        for (i = 0; i < NUM_PE; i = i + 1) begin : gen_pe_units
            logic signed [ACT_WIDTH-1:0]    act_slice;
            logic signed [WEIGHT_WIDTH-1:0] weight_slice;
            logic signed [ACC_WIDTH-1:0]    pe_out_slice;

            assign act_slice    = act_data[i*ACT_WIDTH +: ACT_WIDTH];
            assign weight_slice = weight_data[i*WEIGHT_WIDTH +: WEIGHT_WIDTH];
            assign pe_results[i] = pe_out_slice;

            // 例化共用 IP: pe_unit (clr=1 讓它每拍只當純乘法暫存器)
            pe_unit #(
                .ACT_WIDTH    (ACT_WIDTH),
                .WEIGHT_WIDTH (WEIGHT_WIDTH),
                .ACC_WIDTH    (ACC_WIDTH)
            ) u_pe (
                .clk       (clk),
                .rst_n     (rst_n),
                .clr       (1'b1),        // 單拍載入乘積
                .en        (in_valid),    // 有效才運算
                .act_in    (act_slice),
                .weight_in (weight_slice),
                .acc_out   (pe_out_slice)
            );
        end
    endgenerate

    // ====================================================
    // 3. 空間加法組合邏輯 (加總當拍 64 個乘積)
    // ====================================================
    always_comb begin
        spatial_sum = '0;
        for (int k = 0; k < NUM_PE; k = k + 1) begin
            spatial_sum = spatial_sum + pe_results[k];
        end
    end

    // ====================================================
    // 4. 管線延遲對齊 (對齊 PE 的 1 拍延遲)
    // ====================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pipe_valid_q      <= 1'b0;
            pipe_cycle_last_q <= 1'b0;
        end else begin
            pipe_valid_q      <= in_valid;
            pipe_cycle_last_q <= (in_valid && (cycle_cnt_q == 3'(FETCH_CYCLES - 1)));
        end
    end

    // ====================================================
    // 5. 6 拍時間累加器 (Temporal Accumulation)
    // ====================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg      <= '0;
            neuron_valid <= 1'b0;
            neuron_acc   <= '0;
        end else if (pipe_valid_q) begin
            if (pipe_cycle_last_q) begin
                // 第 6 拍：結算當前神經元的最終 384 維度總和，向外輸出
                neuron_valid <= 1'b1;
                neuron_acc   <= acc_reg + spatial_sum;
                acc_reg      <= '0; // 歸零，準備接下一顆神經元
            end else begin
                // 第 1 ~ 5 拍：持續滾動累積
                neuron_valid <= 1'b0;
                acc_reg      <= acc_reg + spatial_sum;
            end
        end else begin
            neuron_valid <= 1'b0;
        end
    end

endmodule