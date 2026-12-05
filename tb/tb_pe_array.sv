`timescale 1ns / 1ps

module tb_pe_array;

    localparam int NUM_PE       = 64;
    localparam int ACT_WIDTH    = 8;
    localparam int WEIGHT_WIDTH = 8;
    localparam int ACC_WIDTH    = 32;

    logic                                   clk;
    logic                                   rst_n;
    logic                                   clr;
    logic                                   en;
    logic signed [ACT_WIDTH-1:0]            act_in;
    logic signed [NUM_PE*WEIGHT_WIDTH-1:0]  weights_in;
    logic signed [NUM_PE*ACC_WIDTH-1:0]     acc_array_out;

    // 實例化 DUT
    pe_array #(
        .NUM_PE       (NUM_PE),
        .ACT_WIDTH    (ACT_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .ACC_WIDTH    (ACC_WIDTH)
    ) dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .clr           (clr),
        .en            (en),
        .act_in        (act_in),
        .weights_in    (weights_in),
        .acc_array_out (acc_array_out)
    );

    always #5 clk = ~clk;

    // 輔助函式：從輸出總線切出第 index 顆 PE 的 32-bit 結果
    function automatic logic signed [31:0] get_pe_acc(int index);
        return acc_array_out[index*32 +: 32];
    endfunction

    initial begin
        clk        = 0;
        rst_n      = 0;
        clr        = 0;
        en         = 0;
        act_in     = 0;
        weights_in = '0;

        $display("------------------------------------------------------------");
        $display("             Testing 64-PE Parallel Array                   ");
        $display("------------------------------------------------------------");

        #15 rst_n = 1;
        @(posedge clk);

        // =========================================================
        // 測試 1：初次廣播乘法 (clr=1, en=1)
        // act_in = 2
        // 各 PE 的權重給定為其編號 i (PE 0 給 0, PE 1 給 1 ... PE 63 給 63)
        // 預期：PE i 的輸出 = 2 * i
        // =========================================================
        clr    <= 1'b1;
        en     <= 1'b1;
        act_in <= 8'sd2;
        for (int i = 0; i < NUM_PE; i++) begin
            weights_in[i*8 +: 8] <= 8'(i);
        end
        @(posedge clk);

        #1;
        $display("[Step 1: Init Broadcast (2 * i)]");
        $display("  PE 0  acc = %0d (Expect 0)  -> %s", get_pe_acc(0),  (get_pe_acc(0) == 0)   ? "PASS" : "FAIL");
        $display("  PE 1  acc = %0d (Expect 2)  -> %s", get_pe_acc(1),  (get_pe_acc(1) == 2)   ? "PASS" : "FAIL");
        $display("  PE 63 acc = %0d (Expect 126)-> %s", get_pe_acc(63), (get_pe_acc(63) == 126) ? "PASS" : "FAIL");

        // =========================================================
        // 測試 2：第二拍累加 (clr=0, en=1)
        // act_in = 3
        // 所有 PE 權重固定給 1
        // 預期：PE i 的新輸出 = (2 * i) + (3 * 1) = 2*i + 3
        // =========================================================
        clr    <= 1'b0;
        act_in <= 8'sd3;
        for (int i = 0; i < NUM_PE; i++) begin
            weights_in[i*8 +: 8] <= 8'sd1;
        end
        @(posedge clk);

        #1;
        $display("[Step 2: Accumulate (+ 3)]");
        $display("  PE 0  acc = %0d (Expect 3)  -> %s", get_pe_acc(0),  (get_pe_acc(0) == 3)   ? "PASS" : "FAIL");
        $display("  PE 1  acc = %0d (Expect 5)  -> %s", get_pe_acc(1),  (get_pe_acc(1) == 5)   ? "PASS" : "FAIL");
        $display("  PE 63 acc = %0d (Expect 129)-> %s", get_pe_acc(63), (get_pe_acc(63) == 129) ? "PASS" : "FAIL");

        $display("------------------------------------------------------------");
        $finish;
    end

endmodule