module ffn2_compute_engine #(
    parameter int NUM_PE       = 64,
    parameter int ACT_WIDTH    = 8,
    parameter int WEIGHT_WIDTH = 8,
    parameter int ACC_WIDTH    = 32,
    parameter int FETCH_CYCLES = 6,
    parameter int TOTAL_CH     = 384
)(
    input  logic                                            clk,
    input  logic                                            rst_n,

    // 1. 批次控制 (新的一批特徵/新影像開始時重設首顆神經元旗標)
    input  logic                                            start_new_batch,

    // 2. 與 Stage 2 (Sparse Weight Subsystem) 的資料與時序介面
    input  logic                                            weight_valid,
    input  logic signed [NUM_PE*WEIGHT_WIDTH-1:0]           weight_data,
    input  logic                                            dim_done,    // 對齊後的第 6 拍完成信號

    // 3. 特徵值輸入 (來自 Activation Buffer)
    input  logic signed [ACT_WIDTH-1:0]                     act_in,

    // 4. 運算狀態通知介面
    output logic                                            dim_compute_done, // 單一顆神經元 6 拍累積完畢

    // 5. Temp SRAM 結果 Dump 介面 (論文 Fig 4.7)
    input  logic                                            dump_en,
    input  logic [7:0]                                      dump_addr,
    output logic signed [NUM_PE*ACC_WIDTH-1:0]              dump_data
);

    // ====================================================
    // 內部計數器與管線延遲對齊 (動態寬度支援至 192 拍)
    // ====================================================
    localparam int CNT_WIDTH = $clog2(FETCH_CYCLES > 1 ? FETCH_CYCLES : 2);

    logic [CNT_WIDTH-1:0] cycle_cnt_q;

    // PE 輸出資料總線 (有 1 拍 DFF 延遲)
    logic signed [NUM_PE*ACC_WIDTH-1:0] pe_bus_data;

    // 為了對齊 PE 輸出的 1 拍延遲暫存器
    logic                 pipe_valid_q;
    logic [CNT_WIDTH-1:0] pipe_page_addr_q;
    logic                 pipe_dim_done_q;

    logic                 first_neuron_flag;

    // FETCH_CYCLES 拍計數器 (0 ~ FETCH_CYCLES - 1)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cycle_cnt_q <= '0;
        end else if (weight_valid) begin
            if (cycle_cnt_q == CNT_WIDTH'(FETCH_CYCLES - 1)) begin
                cycle_cnt_q <= '0;
            end else begin
                cycle_cnt_q <= cycle_cnt_q + 1'b1;
            end
        end else begin
            cycle_cnt_q <= '0;
        end
    end

    // 管線對齊：將控制信號精準推遲 1 拍，與 PE 乘法結果同步抵達 Temp SRAM！
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pipe_valid_q     <= 1'b0;
            pipe_page_addr_q <= '0;
            pipe_dim_done_q  <= 1'b0;
        end else begin
            pipe_valid_q     <= weight_valid;
            pipe_page_addr_q <= cycle_cnt_q;
            pipe_dim_done_q  <= (weight_valid && dim_done);
        end
    end

    // is_first_neuron 旗標控制
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            first_neuron_flag <= 1'b1;
        end else if (start_new_batch) begin
            first_neuron_flag <= 1'b1;
        end else if (pipe_dim_done_q) begin
            // 當第 1 顆神經元的最後一拍寫入 Temp SRAM 後，轉為累積模式 (0)
            first_neuron_flag <= 1'b0;
        end
    end

    // 單一神經元累積完成旗標：延後 1 拍，確保 Temp SRAM 最後一拍完全寫入才通報！
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dim_compute_done <= 1'b0;
        end else begin
            dim_compute_done <= pipe_dim_done_q;
        end
    end

    // ====================================================
    // 例化底層 64 顆 PE 陣列 (只做單拍乘法，不跨拍累加)
    // ====================================================
    pe_array #(
        .NUM_PE       (NUM_PE),
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH)
    ) u_pe_array (
        .clk           (clk),
        .rst_n         (rst_n),
        .clr           (1'b1),               // 始終單拍載入乘積
        .en            (weight_valid),       // 隨權重進來運算
        .act_in        (act_in),
        .weights_in    (weight_data),
        .acc_array_out (pe_bus_data)
    );

    // ====================================================
    // 例化 Temp SRAM 跨神經元累積器 (論文 Fig 4.7)
    // ====================================================
    temp_sram_accumulator #(
        .NUM_PE       (NUM_PE),
        .ACC_WIDTH    (ACC_WIDTH),
        .TOTAL_CH     (TOTAL_CH),
        .FETCH_CYCLES (FETCH_CYCLES)
    ) u_temp_sram (
        .clk             (clk),
        .rst_n           (rst_n),
        .pe_valid        (pipe_valid_q),     // 延遲 1 拍，完美對齊！
        .ch_page_addr    (8'(pipe_page_addr_q)), // 延遲 1 拍，顯式擴充至 8-bit 完美對齊！
        .is_first_neuron (first_neuron_flag),
        .pe_data_in      (pe_bus_data),
        .dump_en         (dump_en),
        .dump_addr       (dump_addr),
        .dump_data       (dump_data)
    );

endmodule