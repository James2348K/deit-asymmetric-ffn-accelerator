`timescale 1ns / 1ps

module tb_ffn1_compute_engine;

    localparam int NUM_PE       = 64;
    localparam int ACT_WIDTH    = 8;
    localparam int WEIGHT_WIDTH = 8;
    localparam int ACC_WIDTH    = 32;
    localparam int FETCH_CYCLES = 6;

    logic                                clk;
    logic                                rst_n;
    logic                                in_valid;
    logic signed [NUM_PE*ACT_WIDTH-1:0]    act_data;
    logic signed [NUM_PE*WEIGHT_WIDTH-1:0] weight_data;
    logic                                neuron_valid;
    logic signed [ACC_WIDTH-1:0]         neuron_acc;

    // 實例化 DUT
    ffn1_compute_engine #(
        .NUM_PE       (NUM_PE),
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH),
        .FETCH_CYCLES (FETCH_CYCLES)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .in_valid     (in_valid),
        .act_data     (act_data),
        .weight_data  (weight_data),
        .neuron_valid (neuron_valid),
        .neuron_acc   (neuron_acc)
    );

    always #5 clk = ~clk;

    // 輔助函式：將 64 個相同數值打包成 512-bit
    function automatic logic signed [NUM_PE*8-1:0] pack_data(input logic signed [7:0] val);
        logic signed [NUM_PE*8-1:0] res;
        for (int i = 0; i < NUM_PE; i = i + 1) begin
            res[i*8 +: 8] = val;
        end
        return res;
    endfunction

    initial begin
        clk         = 0;
        rst_n       = 0;
        in_valid    = 0;
        act_data    = '0;
        weight_data = '0;

        $display("============================================================");
        $display("       Testing FFN1 Compute Engine (6-Cycle Accumulation)   ");
        $display("============================================================");

        #15 rst_n = 1;
        #10;

        // ---------------------------------------------------------
        // 測試神經元 0：
        // 餵入 6 拍，每拍 64 路全是 act=2, weight=3
        // 每拍乘積總和 = 64 * (2 * 3) = 64 * 6 = 384
        // 6 拍累積預期值 = 384 * 6 = 2304
        // ---------------------------------------------------------
        @(posedge clk);
        in_valid    <= 1'b1;
        act_data    <= pack_data(8'sd2);
        weight_data <= pack_data(8'sd3);

        repeat (FETCH_CYCLES - 1) begin
            @(posedge clk);
        end

        // 餵完 6 拍後拉低 in_valid
        @(posedge clk);
        in_valid    <= 1'b0;
        act_data    <= '0;
        weight_data <= '0;

        // 等待 1 拍管線延遲產出結果
        @(posedge clk);
        #1;
        if (neuron_valid && (neuron_acc == 32'sd2304)) begin
            $display("[Test 1: Neuron 0] Output = %0d (Expect 2304) -> PASS!", neuron_acc);
        end else begin
            $display("[Test 1: Neuron 0] Output = %0d (Expect 2304, valid=%b) -> FAIL!", neuron_acc, neuron_valid);
        end

        #20;
        $display("============================================================");
        $finish;
    end

endmodule