// UART receiver, 8-N-1. valid is high for one clock when data holds a new byte.
module uart_rx #(parameter CLKS_PER_BIT = 434) (   // 50 MHz / 115200
    input  wire       clk, rst, rx,
    output reg  [7:0] data,
    output reg        valid
);
    localparam IDLE = 2'd0, START = 2'd1, DATA = 2'd2, STOP = 2'd3;
    reg [1:0] state, next_state;
    reg [1:0] sync;                 // two flip-flops: rx is asynchronous
    reg [15:0] cnt;
    reg [2:0]  bit_idx;
    reg clr_cnt, shift, clr_bit, done;
    wire rxd  = sync[1];
    wire half = (cnt == CLKS_PER_BIT/2 - 1);
    wire full = (cnt == CLKS_PER_BIT - 1);

    always @(posedge clk) state <= next_state;

    always @* begin
        next_state = state; clr_cnt = 0; shift = 0; clr_bit = 0; done = 0;
        case (state)
            IDLE:  begin clr_cnt = 1; clr_bit = 1; if (!rxd) next_state = START; end
            START: if (half) begin clr_cnt = 1; next_state = rxd ? IDLE : DATA; end
            DATA:  if (full) begin clr_cnt = 1; shift = 1; if (bit_idx == 7) next_state = STOP; end
            STOP:  if (full) begin done = rxd; next_state = IDLE; end   // drop bytes without a stop bit
        endcase
        if (rst) next_state = IDLE;
    end

    always @(posedge clk) begin
        sync  <= rst ? 2'b11 : {sync[0], rx};
        cnt   <= clr_cnt ? 16'd0 : cnt + 16'd1;
        if (clr_bit) bit_idx <= 0; else if (shift) bit_idx <= bit_idx + 3'd1;
        if (shift) data <= {rxd, data[7:1]};
        valid <= done & ~rst;
    end
endmodule
