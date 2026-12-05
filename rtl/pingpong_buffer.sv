// ==============================================================================
// Module Name: pingpong_buffer
// Project:     Decoupled Asymmetric FFN Accelerator for Vision Transformers
// Description: Dual-bank Ping-Pong Buffer between dense FFN1 (64-PE) and 
//              sparse FFN2 (8-PE) engines for latency hiding.
// Target:      DeiT-Small, Cycle-accurate SystemVerilog RTL (Synthesizable)
// ==============================================================================



module pingpong_buffer #(
    parameter int DATA_WIDTH = 16,             // Activation bit-width (INT16 / FP16)
    parameter int BANK_DEPTH = 64,             // Entries per bank (covers fine-grained chunk)
    parameter int ADDR_WIDTH = $clog2(BANK_DEPTH)
)(
    input  logic                   clk,
    input  logic                   rst_n,

    // -------------------------------------------------------------------------
    // Producer Interface (Connected to FFN1 Dense Engine)
    // -------------------------------------------------------------------------
    input  logic                   wr_valid,     // FFN1 has valid activation to write
    input  logic [DATA_WIDTH-1:0]  wr_data,      // Non-zero activation data
    input  logic [ADDR_WIDTH-1:0]  wr_addr,      // Write address inside current chunk
    input  logic                   wr_chunk_done,// FFN1 finished writing current chunk
    output logic                   wr_ready,     // Buffer ready to accept FFN1 writes

    // -------------------------------------------------------------------------
    // Consumer Interface (Connected to FFN2 Sparse Engine)
    // -------------------------------------------------------------------------
    output logic                   rd_valid,     // Valid chunk available for FFN2
    output logic [DATA_WIDTH-1:0]  rd_data,      // Activation read data
    input  logic [ADDR_WIDTH-1:0]  rd_addr,      // Read address from FFN2
    input  logic                   rd_chunk_done // FFN2 finished reading/accumulating chunk
);

    // ==========================================================================
    // Internal Bank Storage (Dual Single-Port / Pseudo Dual-Port SRAM Emulation)
    // ==========================================================================
    logic [DATA_WIDTH-1:0] bank_a_mem [0:BANK_DEPTH-1];
    logic [DATA_WIDTH-1:0] bank_b_mem [0:BANK_DEPTH-1];

    logic [DATA_WIDTH-1:0] bank_a_rdata;
    logic [DATA_WIDTH-1:0] bank_b_rdata;

    // Bank Role Pointer:
    // 0: FFN1 writes to Bank A, FFN2 reads from Bank B
    // 1: FFN1 writes to Bank B, FFN2 reads from Bank A
    logic bank_sel;

    // Chunk Completion Status Flags
    logic ffn1_chunk_finished;
    logic ffn2_chunk_finished;
    logic bank_has_valid_data; // High if there is processed data waiting for FFN2

    // ==========================================================================
    // FSM State Definition
    // ==========================================================================
    typedef enum logic [1:0] {
        IDLE_INIT,     // Power-on / waiting for initial chunk from FFN1
        RUNNING,       // Normal ping-pong pipelined operation
        WAIT_SWAP      // Handshake synchronization (waiting for either FFN1 or FFN2)
    } pp_state_t;

    pp_state_t state_q, state_d;

    // ==========================================================================
    // Ping-Pong Control & Swap Handshake Logic
    // ==========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q             <= IDLE_INIT;
            bank_sel            <= 1'b0;
            ffn1_chunk_finished <= 1'b0;
            ffn2_chunk_finished <= 1'b0;
            bank_has_valid_data <= 1'b0;
        end else begin
            state_q <= state_d;

            // Latch chunk completion from upstream/downstream
            if (wr_valid && wr_chunk_done) begin
                ffn1_chunk_finished <= 1'b1;
            end

            if (rd_chunk_done) begin
                ffn2_chunk_finished <= 1'b1;
            end

            case (state_q)
                IDLE_INIT: begin
                    // Initial priming: FFN1 fills the first chunk (into Bank A)
                    if (wr_valid && wr_chunk_done) begin
                        bank_sel            <= ~bank_sel; // Swap roles -> Bank A now for FFN2
                        ffn1_chunk_finished <= 1'b0;
                        ffn2_chunk_finished <= 1'b0;
                        bank_has_valid_data <= 1'b1;      // FFN2 can now start
                    end
                end

                RUNNING, WAIT_SWAP: begin
                    // Trigger instantaneous swap when BOTH engines have finished their chunks
                    if ((ffn1_chunk_finished || (wr_valid && wr_chunk_done)) &&
                        (ffn2_chunk_finished || rd_chunk_done)) begin
                        bank_sel            <= ~bank_sel;   // Swap Bank roles
                        ffn1_chunk_finished <= 1'b0;
                        ffn2_chunk_finished <= 1'b0;
                        bank_has_valid_data <= 1'b1;
                    end else if (ffn1_chunk_finished && !bank_has_valid_data) begin
                        // Corner case: downstream finished early, upstream fills immediately
                        bank_sel            <= ~bank_sel;
                        ffn1_chunk_finished <= 1'b0;
                        bank_has_valid_data <= 1'b1;
                    end
                end

                default: ;
            endcase
        end
    end

    // Next-State Logic
    always_comb begin
        state_d = state_q;
        case (state_q)
            IDLE_INIT: begin
                if (wr_valid && wr_chunk_done)
                    state_d = RUNNING;
            end

            RUNNING: begin
                // If one engine finishes before the other, wait for sync
                if ((ffn1_chunk_finished || (wr_valid && wr_chunk_done)) ^ 
                    (ffn2_chunk_finished || rd_chunk_done)) begin
                    state_d = WAIT_SWAP;
                end
            end

            WAIT_SWAP: begin
                // Synchronized swap complete
                if ((ffn1_chunk_finished || (wr_valid && wr_chunk_done)) &&
                    (ffn2_chunk_finished || rd_chunk_done)) begin
                    state_d = RUNNING;
                end
            end

            default: state_d = IDLE_INIT;
        endcase
    end

    // Back-pressure & Consumer Valid
    // wr_ready is low ONLY if FFN1 finished its chunk but FFN2 is lagging behind (prevent overwrite)
    assign wr_ready  = !ffn1_chunk_finished;
    assign rd_valid  = bank_has_valid_data && !ffn2_chunk_finished;

    // ==========================================================================
    // Dual-Bank Datapath & Crossbar Routing
    // ==========================================================================
    // Bank A Write & Read
    always_ff @(posedge clk) begin
        if ((bank_sel == 1'b0) && wr_valid && wr_ready) begin
            bank_a_mem[wr_addr] <= wr_data;
        end
        bank_a_rdata <= bank_a_mem[rd_addr];
    end

    // Bank B Write & Read
    always_ff @(posedge clk) begin
        if ((bank_sel == 1'b1) && wr_valid && wr_ready) begin
            bank_b_mem[wr_addr] <= wr_data;
        end
        bank_b_rdata <= bank_b_mem[rd_addr];
    end

    // Output Multiplexer based on current active Bank role
    assign rd_data = (bank_sel == 1'b0) ? bank_b_rdata : bank_a_rdata;

endmodule