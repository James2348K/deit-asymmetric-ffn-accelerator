`timescale 1ns / 1ps

module tb_pruning_evaluator;

    localparam int ACC_WIDTH   = 24;
    localparam int COUNT_LIMIT = 48;

    logic                 clk;
    logic                 rst_n;
    logic                 enable;
    logic [ACC_WIDTH-1:0] acc_out;
    logic [ACC_WIDTH-1:0] threshold;
    logic                 local_full;
    logic                 is_to_save;

    pruning_evaluator #(
        .ACC_WIDTH(ACC_WIDTH),
        .COUNT_LIMIT(COUNT_LIMIT)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .enable(enable),
        .acc_out(acc_out),
        .threshold(threshold),
        .local_full(local_full),
        .is_to_save(is_to_save)
    );

    always #5 clk = ~clk;

    initial begin
        clk       = 0;
        rst_n     = 0;
        enable    = 0;
        acc_out   = 0;
        threshold = 24'd500; // Threshold = 500

        $display("----------------------------------------------");
        $display("       Testing Pruning Evaluator Module       ");
        $display("----------------------------------------------");

        #15 rst_n = 1;

        // ----------------------------------------------------
        // Test 1: Count 48 cycles, Low Energy (acc_out=200 <= 500) -> Prune (Don't save)
        // ----------------------------------------------------
        @(posedge clk);
        enable  <= 1;
        acc_out <= 24'd200;

        // Advance 46 cycles (local_cnt reaches 46)
        repeat (46) @(posedge clk);
        #1;
        $display("[Round 1 - Before Full] cnt=%0d, local_full=%0b, is_to_save=%0b", 
          dut.local_cnt, local_full, is_to_save);

        // 47th step from start: local_cnt reaches 47 (COUNT_LIMIT - 1), local_full should be 1
        @(posedge clk);
        #1;
        $display("[Round 1 - Cycle 48 (Low Energy)] cnt=%0d, local_full=%0b, is_to_save=%0b -> %s",
         dut.local_cnt, local_full, is_to_save, 
         (local_full == 1 && is_to_save == 0) ? "PASS" : "FAIL");

// ----------------------------------------------------
        // Test 2: Next round 48 cycles, High Energy (acc_out=800 > 500) -> Save!
        // ----------------------------------------------------
        acc_out <= 24'd800;

        // Advance 48 cycles to reach local_cnt == 47 again
        @(posedge clk);
        #1;
        $display("[Round 2 - Cycle 48] local_cnt=%0d, local_full=%0b, is_to_save=%0b -> %s",
                dut.local_cnt, local_full, is_to_save,
                (dut.local_cnt == 47 && local_full == 1 && is_to_save == 1) ? "PASS" : "FAIL");
        $display("----------------------------------------------");
        $finish;
    end

endmodule