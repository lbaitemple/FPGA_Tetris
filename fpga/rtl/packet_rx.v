// Turns "255,0,...,12\n" (40 decimal bytes) into 40 writes, then pulses ok.
// A malformed packet pulses bad at its line feed and is not answered.
module packet_rx (
    input  wire       clk, rst,
    input  wire [7:0] ch,
    input  wire       ch_valid,
    output reg        we,
    output reg  [5:0] waddr,
    output reg  [7:0] wbyte,
    output reg        ok, bad
);
    reg [9:0] value;                // room for 999, so 256-999 can be rejected
    reg [1:0] digits;
    reg [5:0] index;
    reg       error;
    wire is_digit = (ch >= "0") && (ch <= "9");
    wire is_sep   = (ch == ",") || (ch == 8'h0A);
    wire number_ok = (digits != 0) && (value <= 255) && (index <= 39) && !error;

    always @(posedge clk) begin
        we <= 0; ok <= 0; bad <= 0;
        if (rst) begin value <= 0; digits <= 0; index <= 0; error <= 0; end
        else if (ch_valid && ch != 8'h0D) begin          // ignore carriage return
            if (is_digit) begin
                if (digits == 3) error <= 1;
                else begin value <= value*10 + ch[3:0]; digits <= digits + 2'd1; end
            end
            else if (is_sep) begin
                we <= number_ok; waddr <= index; wbyte <= value[7:0];
                value <= 0; digits <= 0;
                if (ch == ",") begin
                    if (!number_ok) error <= 1;
                    if (index != 63) index <= index + 6'd1;
                end
                else begin
                    ok  <= number_ok && (index == 39);
                    bad <= !(number_ok && (index == 39));
                    index <= 0; error <= 0;
                end
            end
            else error <= 1;
        end
    end
endmodule
