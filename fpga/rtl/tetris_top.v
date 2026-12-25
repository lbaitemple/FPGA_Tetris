// DE10-Lite top level. Browser -> UART -> network -> one digit back.
`include "net_params.vh"
module tetris_top #(parameter CLKS_PER_BIT = 434) (
    input  wire       MAX10_CLK1_50,
    input  wire [0:0] KEY,              // KEY0 = reset (active low)
    input  wire       UART_RX,          // from adapter TXD
    output wire       UART_TX,          // to adapter RXD
    output reg  [9:0] LEDR,             // 0-4 action, 8 toggles per reply, 9 bad packet seen
    output reg  [6:0] HEX0              // action digit
);
    wire clk = MAX10_CLK1_50;
    reg [1:0] rst_sync = 2'b11;
    always @(posedge clk) rst_sync <= {rst_sync[0], ~KEY[0]};
    wire rst = rst_sync[1];

    wire [7:0] ch; wire ch_valid;
    uart_rx #(CLKS_PER_BIT) u_rx (.clk(clk), .rst(rst), .rx(UART_RX), .data(ch), .valid(ch_valid));

    wire we, ok, bad; wire [5:0] waddr; wire [7:0] wbyte;
    packet_rx u_packet (.clk(clk), .rst(rst), .ch(ch), .ch_valid(ch_valid),
                        .we(we), .waddr(waddr), .wbyte(wbyte), .ok(ok), .bad(bad));

    wire done, net_busy; wire [2:0] action;
    // The last byte is written in the same clock that ok is high, so start one clock later.
    reg start;
    always @(posedge clk) start <= ok & ~rst;
    mlp #(.H1(`NET_H1), .H2(`NET_H2), .WORDS(`NET_WORDS)) u_mlp (
        .clk(clk), .rst(rst), .in_we(we), .in_addr(waddr), .in_byte(wbyte), .start(start),
        .busy(net_busy), .done(done), .action(action), .out_we(), .out_idx(), .out_word());

    // ---- reply: digit, then line feed
    localparam IDLE = 2'd0, DIGIT = 2'd1, GAP = 2'd2, LF = 2'd3;
    reg [1:0] state, next_state;
    reg send; reg [7:0] tx_data; wire tx_busy;
    uart_tx #(CLKS_PER_BIT) u_tx (.clk(clk), .rst(rst), .send(send), .data(tx_data), .tx(UART_TX), .busy(tx_busy));

    always @(posedge clk) state <= next_state;

    always @* begin
        next_state = state; send = 0; tx_data = 8'h0A;
        case (state)
            IDLE:  if (done) next_state = DIGIT;
            DIGIT: begin send = 1; tx_data = {5'b00110, action}; next_state = GAP; end   // "0" + action
            GAP:   if (!tx_busy) next_state = LF;
            LF:    begin send = 1; next_state = IDLE; end
        endcase
        if (rst) next_state = IDLE;
    end

    always @(posedge clk) begin
        if (rst) begin LEDR <= 0; HEX0 <= 7'b0111111; end           // dash until the first reply
        else begin
            if (bad) LEDR[9] <= 1;
            if (done) begin
                LEDR[8] <= ~LEDR[8]; LEDR[4:0] <= 5'd1 << action;
                case (action)                                       // gfedcba, active low
                    3'd0: HEX0 <= 7'b1000000;
                    3'd1: HEX0 <= 7'b1111001;
                    3'd2: HEX0 <= 7'b0100100;
                    3'd3: HEX0 <= 7'b0110000;
                    default: HEX0 <= 7'b0011001;
                endcase
            end
        end
    end
endmodule
