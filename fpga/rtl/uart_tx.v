// UART transmitter, 8-N-1. Pulse send for one clock while busy is low.
module uart_tx #(parameter CLKS_PER_BIT = 434) (
    input  wire       clk, rst, send,
    input  wire [7:0] data,
    output wire       tx,
    output wire       busy
);
    localparam IDLE = 1'b0, SHIFT = 1'b1;
    reg state, next_state, load, next_bit;
    reg [9:0]  frame;               // stop, 8 data bits, start
    reg [15:0] cnt;
    reg [3:0]  bit_idx;
    wire full = (cnt == CLKS_PER_BIT - 1);
    assign tx   = (state == IDLE) ? 1'b1 : frame[0];
    assign busy = (state != IDLE);

    always @(posedge clk) state <= next_state;

    always @* begin
        next_state = state; load = 0; next_bit = 0;
        case (state)
            IDLE:  if (send) begin load = 1; next_state = SHIFT; end
            SHIFT: if (full) begin next_bit = 1; if (bit_idx == 9) next_state = IDLE; end
        endcase
        if (rst) next_state = IDLE;
    end

    always @(posedge clk) begin
        cnt <= (load | next_bit) ? 16'd0 : cnt + 16'd1;
        if (load) begin frame <= {1'b1, data, 1'b0}; bit_idx <= 0; end
        else if (next_bit) begin frame <= {1'b1, frame[9:1]}; bit_idx <= bit_idx + 4'd1; end
    end
endmodule
