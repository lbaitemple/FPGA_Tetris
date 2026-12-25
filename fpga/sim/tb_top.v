// Whole design over the serial pins at 115200 baud: good packets, bad packets, recovery.
`timescale 1ns/1ps
`include "net_params.vh"
module tb_top;
    localparam BIT = 8681;                       // ns, the PC's own clock (not a multiple of 20 ns)
    reg clk = 0; always #10 clk = ~clk;
    reg [0:0] key = 0; reg rx = 1; wire tx; wire [9:0] led; wire [6:0] hex0;
    tetris_top dut (.MAX10_CLK1_50(clk), .KEY(key), .UART_RX(rx), .UART_TX(tx), .LEDR(led), .HEX0(hex0));
    integer f, n, k, r, b, errors = 0, got = 0; reg [15:0] v [0:45]; reg [7:0] c, reply [0:1];
    task send(input [7:0] d); begin rx = 0; #BIT; for (b = 0; b < 8; b = b + 1) begin rx = d[b]; #BIT; end rx = 1; #BIT; end endtask
    task number(input integer d); begin if (d >= 100) send("0" + d/100); if (d >= 10) send("0" + (d/10)%10); send("0" + d%10); end endtask
    integer q; always begin @(negedge tx); #(BIT*3/2); for (q = 0; q < 8; q = q + 1) begin c[q] = tx; #BIT; end
        if (!tx) begin errors = errors + 1; $display("bad stop bit"); end if (got < 2) reply[got] = c; got = got + 1; end
    task expect_none(input [8*20:1] what); begin #(BIT*60); if (got != 0) begin errors = errors + 1; $display("unexpected reply after %0s", what); end got = 0; end endtask
    task packet; begin for (k = 0; k < 40; k = k + 1) begin number(v[k]); send(k == 39 ? 8'h0A : ","); end end endtask
    task check; begin #(BIT*60); if (got != 2 || reply[0] !== "0" + v[45] || reply[1] !== 8'h0A) begin errors = errors + 1; $display("packet %0d: %0d bytes, %c want %0d", n, got, reply[0], v[45]); end got = 0; end endtask
    initial begin
        f = $fopen("vectors.hex", "r"); #1000 key = 1; #1000;
        for (n = 0; n < 20; n = n + 1) for (k = 0; k < 46; k = k + 1) r = $fscanf(f, "%h", v[k]);
        for (n = 0; n < 12; n = n + 1) begin for (k = 0; k < 46; k = k + 1) r = $fscanf(f, "%h", v[k]); packet; check; end
        if (led[9]) begin errors = errors + 1; $display("error LED set by good packets"); end
        send("1"); send(","); send("2"); send(8'h0A); expect_none("short packet");
        for (k = 0; k < 41; k = k + 1) begin send("7"); send(k == 40 ? 8'h0A : ","); end expect_none("long packet");
        for (k = 0; k < 40; k = k + 1) begin number(k == 5 ? 256 : 9); send(k == 39 ? 8'h0A : ","); end expect_none("value 256");
        for (k = 0; k < 40; k = k + 1) begin if (k == 9) send("x"); else send("3"); send(k == 39 ? 8'h0A : ","); end expect_none("letter");
        if (!led[9]) begin errors = errors + 1; $display("error LED not set"); end
        packet; check;
        key = 0; #1000 key = 1; #1000 if (led != 0) begin errors = errors + 1; $display("reset failed"); end packet; check;
        $display("%s tb_top: serial replies, bad packets, recovery and reset, %0d errors", errors ? "FAIL" : "PASS", errors); $finish;
    end
endmodule
