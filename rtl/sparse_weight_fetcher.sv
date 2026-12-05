

module sparse_weight_fetcher #(
    parameter int INDEX_WIDTH  = 11,    // 神經元編號寬度 (DeiT-S: 1536 顆需要 11-bit)
    parameter int FETCH_CYCLES = 6,     // 每個維度需讀取 6 拍 (384 / 64)
    parameter int ADDR_WIDTH   = 14     // SRAM 深度 1536 * 6 = 9216 字組 (2^14 = 16384)

)(

    input  logic                    clk,
    input  logic                    rst_n,

    // 1. 與 Stage 1 (Index Buffer) 的握手介面
    input  logic                    needed_valid,   // 合格神經元座號有效
    input  logic [INDEX_WIDTH-1:0]  needed_index,   // 合格神經元座號 (0~1535)
    output logic                    fetcher_ready,  // Fetcher 準備好接收下一個座號

    // 2. 對 Weight SRAM 的讀取控制介面
    output logic                    sram_rd_en,     // SRAM 讀取致能
    output logic [ADDR_WIDTH-1:0]   sram_addr,      // SRAM 實體存取位址

    // 3. 對下游管線旗標
    output logic                    dim_done        // 單一維度 6 拍讀取命令發送完畢
);

    // 動態寬度宣告，確保數到 192 (2 PE) 也不溢位
    localparam int CNT_WIDTH = $clog2(FETCH_CYCLES > 1 ? FETCH_CYCLES : 2);

    typedef enum logic [0:0] {
        S_IDLE  = 1'b0,
        S_FETCH = 1'b1
    } state_t;

    state_t state_q, state_d;

    logic [CNT_WIDTH-1:0]  count_q, count_d;
    logic [ADDR_WIDTH-1:0] base_addr_q, base_addr_d; // 基底門牌位址

    // ====================================================
    // 組合邏輯區 (狀態轉移與輸出映射)
    // ====================================================
    always_comb begin
        // 預設值，避免產生 Latch
        state_d       = state_q;
        count_d       = count_q;
        base_addr_d   = base_addr_q;
        fetcher_ready = 1'b0;
        sram_rd_en    = 1'b0;
        dim_done      = 1'b0;
        sram_addr = base_addr_q + ADDR_WIDTH'(count_q);

        case (state_q)
            S_IDLE: begin
                fetcher_ready = 1'b1;
                if (needed_valid) begin
                    // 動態乘上 FETCH_CYCLES，不再硬寫死 * 6
                    base_addr_d   = ADDR_WIDTH'(needed_index) * ADDR_WIDTH'(FETCH_CYCLES);
                    count_d       = '0;
                    state_d       = S_FETCH;
                end
            end

            S_FETCH: begin
                    sram_rd_en = 1'b1;
                    sram_addr  = base_addr_q + ADDR_WIDTH'(count_q);

                    if (count_q == CNT_WIDTH'(FETCH_CYCLES - 1)) begin
                        dim_done = 1'b1;
                        count_d  = '0;
                        state_d  = S_IDLE;
                    end else begin
                        count_d  = count_q + 1'b1;
                    end
            end

            default: state_d = S_IDLE;
        endcase
    end

    // ====================================================
    // 循序邏輯區 (D-FF 更新)
    // ====================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q     <= S_IDLE;
            count_q     <= '0;
            base_addr_q <= '0;
        end else begin
            state_q     <= state_d;
            count_q     <= count_d;
            base_addr_q <= base_addr_d;
        end
    end

endmodule