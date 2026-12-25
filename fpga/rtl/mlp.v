// 40 - H1 - H2 - 5 network with ReLU, signed Q8.8, one multiplier, one weight per clock.
// The bias is stored as one more weight whose input is 1.0 (256), so it needs no special adder.
module mlp #(parameter H1 = 64, H2 = 64, WORDS = 7109) (
    input  wire        clk, rst,
    input  wire        in_we,           // load input bytes while idle
    input  wire [5:0]  in_addr,
    input  wire [7:0]  in_byte,
    input  wire        start,
    output wire        busy,
    output reg         done,            // one clock; action is valid and holds
    output reg  [2:0]  action,
    output wire        out_we,          // debug: the five output words
    output wire [2:0]  out_idx,
    output wire signed [15:0] out_word
);
    localparam N0 = 40, N3 = 5;
    localparam IDLE = 3'd0, FEED = 3'd1, WAIT1 = 3'd2, WAIT2 = 3'd3, STORE = 3'd4, FINISH = 3'd5;

    // ---- memories (M9K blocks)
    (* romstyle = "M9K" *) reg signed [15:0] rom [0:WORDS-1];
    initial $readmemh("weights.hex", rom);
    (* ramstyle = "M9K, no_rw_check" *) reg signed [15:0] ram [0:1023];     // activations: 4 banks (layers) of 256 words

    // ---- control
    reg [2:0]  state, next_state;
    reg [1:0]  layer;                   // 0, 1, 2
    reg [7:0]  i, j;                    // input index, neuron index
    reg [12+2:0] waddr;                 // weight address, up to 32767
    reg feed, store, finish, clear;
    wire [7:0] n_in   = (layer == 0) ? N0[7:0] : (layer == 1) ? H1[7:0] : H2[7:0];
    wire [7:0] n_out  = (layer == 0) ? H1[7:0] : (layer == 1) ? H2[7:0] : N3[7:0];
    wire is_bias      = (i == n_in);
    wire last_neuron  = (j == n_out - 8'd1);
    wire last_layer   = (layer == 2'd2);
    assign busy = (state != IDLE);

    always @(posedge clk) state <= next_state;

    always @* begin
        next_state = state; feed = 0; store = 0; finish = 0; clear = 0;
        case (state)
            IDLE:   begin clear = 1; if (start) next_state = FEED; end
            FEED:   begin feed = 1; if (is_bias) next_state = WAIT1; end
            WAIT1:  next_state = WAIT2;             // let the pipeline empty
            WAIT2:  next_state = STORE;
            STORE:  begin store = 1; next_state = (last_neuron && last_layer) ? FINISH : FEED; end
            FINISH: begin finish = 1; next_state = IDLE; end
            default: next_state = IDLE;
        endcase
        if (rst) next_state = IDLE;
    end

    always @(posedge clk) begin
        if (clear) begin i <= 0; j <= 0; layer <= 0; waddr <= 0; end
        else if (feed) begin i <= i + 8'd1; waddr <= waddr + 15'd1; end
        else if (store) begin
            i <= 0;
            if (last_neuron) begin j <= 0; layer <= layer + 2'd1; end
            else j <= j + 8'd1;
        end
    end

    // ---- datapath: read -> multiply -> accumulate
    reg signed [15:0] w_q, x_q;
    reg signed [31:0] product;
    reg signed [47:0] acc;
    reg v1, v2, bias1;
    wire signed [15:0] x = bias1 ? 16'sd256 : x_q;

    always @(posedge clk) begin
        w_q <= rom[waddr];
        x_q <= ram[{layer, i}];
        v1 <= feed; bias1 <= is_bias;
        product <= w_q * x; v2 <= v1;
        if (clear | store) acc <= 48'sd0;
        else if (v2) acc <= acc + product;
    end

    // ---- back to Q8.8: shift, ReLU on hidden layers, saturate
    wire signed [39:0] shifted = acc[47:8];
    wire neg  = shifted[39];
    wire over = !neg && (shifted[38:15] != 0);
    wire under =  neg && (shifted[38:15] != 24'hFFFFFF);
    wire signed [15:0] y = (neg && !last_layer) ? 16'sd0 :
                           over  ? 16'sh7FFF :
                           under ? 16'sh8000 : shifted[15:0];

    // Input byte to Q8.8: round(byte * 256 / 255) = byte + 1 when byte >= 128.
    wire [8:0] in_q = {1'b0, in_byte} + {8'd0, in_byte[7]};
    wire load = in_we && !busy;
    always @(posedge clk)
        if (load | store)
            ram[load ? {4'b0000, in_addr} : {layer + 2'd1, j}] <= load ? {7'd0, in_q} : y;

    // ---- largest output wins; the first one wins a tie
    reg signed [15:0] best;
    assign out_we = store && last_layer;
    assign out_idx = j[2:0];
    assign out_word = y;
    always @(posedge clk) begin
        done <= finish & ~rst;
        if (rst) action <= 3'd4;
        else if (out_we && (j == 0 || y > best)) begin best <= y; action <= j[2:0]; end
    end
endmodule
