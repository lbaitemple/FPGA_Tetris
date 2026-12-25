// Compares every output word and action with the software model.
`timescale 1ns/1ps
`include "net_params.vh"
module tb_mlp;
    reg clk = 0, rst = 1; always #10 clk = ~clk;
    reg in_we = 0, start = 0; reg [5:0] in_addr = 0; reg [7:0] in_byte = 0;
    wire busy, done, out_we; wire [2:0] action, out_idx; wire signed [15:0] out_word;
    mlp #(.H1(`NET_H1), .H2(`NET_H2), .WORDS(`NET_WORDS)) dut (.*);
    integer f, n, k, r, errors = 0, cycles = 0; reg [15:0] v [0:45];
    always @(posedge clk) begin
        if (busy) cycles = cycles + 1;
        if (out_we && out_word !== $signed(v[40 + out_idx])) begin errors = errors + 1;
            if (errors < 10) $display("vector %0d output %0d: got %h want %h", n, out_idx, out_word, v[40 + out_idx]); end
    end
    initial begin
        f = $fopen("vectors.hex", "r"); if (f == 0) begin $display("FAIL: no vectors.hex"); $finish; end
        repeat (4) @(negedge clk); rst = 0;
        for (n = 0; n < `NUM_VECTORS; n = n + 1) begin
            for (k = 0; k < 46; k = k + 1) r = $fscanf(f, "%h", v[k]);
            for (k = 0; k < 40; k = k + 1) begin @(negedge clk); in_we = 1; in_addr = k; in_byte = v[k][7:0]; end
            @(negedge clk); in_we = 0; start = 1; @(negedge clk); start = 0;
            while (!done) @(negedge clk);
            if (action !== v[45][2:0]) begin errors = errors + 1; $display("vector %0d: action %0d want %0d", n, action, v[45]); end
        end
        $display("%s tb_mlp: %0d vectors, %0d errors, %0d clocks each (%0d us at 50 MHz)", errors ? "FAIL" : "PASS", n, errors, cycles/n, cycles/n/50);
        $finish;
    end
endmodule
