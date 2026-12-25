# 128 × 128 Tetris actor on the DE10-Lite

The browser runs the game. Every 100 ms it sends 40 numbers; the FPGA runs the network and returns one digit, 0 to 4.

    UART_RX -> uart_rx -> packet_rx -> mlp -> tetris_top (reply) -> uart_tx -> UART_TX

## Try it

1. Open `rtl/tetris.qpf` in Quartus Prime and compile. The weights are already in `rtl/weights.hex`.
2. Wire a **3.3 V** USB-UART adapter to the 2x20 GPIO header. Power the board from its own USB cable and leave the adapter's power pin unconnected.

   | Adapter | DE10-Lite header | FPGA pin |
   |---|---|---|
   | TXD | pin 1, GPIO_[0] | V10 (UART_RX) |
   | RXD | pin 2, GPIO_[1] | W10 (UART_TX) |
   | GND | pin 12 | |

   Pin 11, next to ground, is 5 V. Do not connect it.
3. Program `rtl/output_files/tetris.sof`. HEX0 shows a dash.
4. Open the V20 page in desktop Chrome or Edge. Game tab: choose **DE10-Lite over USB-UART**, click **Connect serial**, then **Start game**.

HEX0 shows the action digit and LEDR0-4 show the same action. LEDR8 toggles with every reply. LEDR9 lights after a malformed packet. KEY0 resets.
If nothing answers, swap TXD and RXD first.

## How it works

`mlp.v` uses one multiplier and handles one weight per clock: read, multiply, accumulate.
Each 128 × 128 decision takes 23,189 clocks, or 0.46 ms at 50 MHz. The bias is stored as one more weight whose input is 1.0.
Weights use 22,405 words of 16 bits, about 44 of the 182 M9K blocks. The activation RAM adds 2. Logic should be well under 2% of the chip (Yosys estimate; Quartus will give the real figure).

## Check it

    sim/run.sh       needs Icarus Verilog and Node

- `tb_mlp.v` compares all five output words and the action with the software model.
- `tb_top.v` drives the serial pins at 115200 baud: good packets, bad packets, recovery and reset.
- A made-up stress network covers saturation and ties, which the trained one never reaches.

The 128 × 128 network was also simulated on 20,000 consecutive game states, with no mismatch.

## Use other weights

    node fpga/export.mjs my-checkpoint.json

Use a checkpoint saved from the Train tab with two hidden layers of up to 255 neurons, and at most 32,768 weights in total, such as 16,16. This rewrites the weights and layer sizes; then recompile.
