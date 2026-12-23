# FPGA Tetris PPO Lab V5 — Standalone HTML & USB-UART

## Quick start

V5 is a self-contained classic-script HTML document. **Double-click `index.html` to open manual play and PPO training directly**, without a local server, separate JavaScript imports, CSS files, or other dependencies. The separately downloadable V5 HTML is identical to the `index.html` in the ZIP.

For FPGA communication, use desktop Chrome/Edge at an HTTPS or localhost URL. Run `python3 -m http.server 8000` from this directory and open http://localhost:8000/, or upload `index.html` to your GitHub Pages repository root. Chrome may restrict USB-UART access in certain contexts. Unsupported/blocked Web Serial does not stop the rest of the application from loading.

The top header displays **V5**. The lab's startup banner disappears on success. If JavaScript encounters a startup error, the banner now displays the actual error message instead of remaining indefinitely on "Loading lab". If the banner says "Starting V5" indefinitely, verify JavaScript is enabled and use the latest Chrome or Edge. Do not open the HTML in a previewer that blocks scripts.

Source files are included for educational development. To make changes, edit `template.html`, `style.css`, or the JavaScript modules and run `npm run build` using Node 20 or later. This creates the complete standalone `index.html`. You only need that one generated file for GitHub Pages; separate sources are optional.

## Game and controller
- **Human / keyboard:** left/right arrow, Z/X rotate, no key stays. On-screen buttons provide the same five actions.
- **Browser PPO actor:** greedy action selection from the current trained policy.
- **DE10-Lite / USB-UART:** click Connect serial, select the USB-UART adapter, then Start game. The browser shows connection status, all 33 raw and transmitted observation values, TX/RX counts, malformed/unsolicited reply count, and the last actual request and reply.
- Use Disconnect before switching adapters. Browser Web Serial requires a supported desktop Chromium browser on HTTPS or localhost; manual play and PPO training do work when opening the standalone HTML directly, even if USB-UART is unavailable.
- The nominal control rate is 10 Hz (100 ms per step). The Game tab gravity slider is independent of the RL training gravity setting. Default gravity in both is 500 ms per row (five action steps). There is no automatic level speed progression yet.
- Pausing, changing controller, switching to RL Training, or hiding the browser tab stops gameplay. A pending reply is not reused. The browser waits for a valid reply before advancing a hardware-controlled step, so slow hardware may reduce the effective control and gravity rates.

## UART protocol (Pong-style ASCII)
115200 baud, 8 data bits, no parity, 1 stop bit, no flow control. Idle HIGH. One request in flight. All numbers are ASCII decimal, NOT raw byte values.

Each request consists of exactly 33 integers, each 0–255, separated by commas, terminated with LF (0x0A). Example (initial I piece, x=3, y=0, rotation=0, empty board):
```text
255,0,0,0,0,0,0,85,0,255,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
```
Each response is exactly ONE ASCII action digit (0–4) followed by LF. CRLF is also accepted.

| Action digit | Meaning |
| --- | --- |
| 0 | Move left |
| 1 | Move right |
| 2 | Rotate counterclockwise |
| 3 | Rotate clockwise |
| 4 | Stay |

The FPGA must send exactly one response per observation request. No unsolicited replies or extra diagnostic text. A complete valid response advances exactly one game tick, avoiding accidental repeated rotations or moves. Malformed/unsolicited replies are counted and ignored. If no valid response arrives within 200 ms, or serial I/O fails, gameplay pauses; disconnect and reconnect before starting again. This simple classroom protocol has no checksum or sequence number; hardware must not send duplicate or out-of-order replies.

Maximum request length: 132 ASCII characters (99 digits + 32 commas + LF); about 11.46 ms of wire time at 115200 baud, 8-N-1. A two-character response takes about 0.17 ms. Aim to return the action comfortably within the 100 ms target interval. USB and browser scheduling vary.

### 33 observation values (zero-based indices)
| Index | Meaning | Raw maximum |
| --- | --- | --- |
| 0–6 | One-hot current piece, I,O,T,S,Z,J,L | 1 |
| 7 | Piece X (upper-left anchor) | 9 |
| 8 | Piece Y (upper-left anchor) | 19 |
| 9–12 | One-hot orientation, 0°,90°,180°,270° clockwise | 1 |
| 13–22 | Heights of settled columns 0–9 | 20 |
| 23–32 | Hole counts in settled columns 0–9 | 20 |

Quantize each value as `q = round(255 * clamp(raw/max,0,1))`. Browser PPO inputs are `q/255`; the FPGA must reproduce this (not Pong's -1..1 normalization). Board coordinates start at the top-left. Heights and holes describe settled cells only. Rotation uses the top-left matrix anchor without wall kicks.

### Hardware connection and actor arithmetic
Use a suitable **3.3 V logic-level USB-UART adapter**, not RS-232 or 5 V signaling. Connect adapter TXD to FPGA RX, adapter RXD to FPGA TX, and GND to GND. Power the DE10-Lite normally; do not connect adapter VCC. Confirm voltage, GPIO selection and pin assignments against your board documentation. An FPGA UART implementation is required; the programming USB connector alone does not provide application UART.

Train a network in RL Training, then export the signed Q8.8 actor (critic output is removed). Default architecture 33 → 16 → 16 → 5. For each input use `round(256*q/255)`. Exported signed 16-bit weights and biases are scaled by 256, neuron-major within each layer. Accumulate products and bias × 256 with a sufficiently wide signed accumulator; arithmetic right shift 8 bits, apply ReLU in hidden layers, saturate to signed 16-bit range. Linear output, lowest-index argmax tie break. See the JSON architecture to configure the layer dimensions to match the selected hidden layers. A different architecture requires matching FPGA hardware configuration.

Pong firmware cannot be used unchanged: Pong takes five observations and returns one of three actions, while this lab uses 33 inputs and five actions. The browser-side Web Serial interface and protocol are supplied here, but FPGA RTL (UART RX/TX, parser, fixed-point actor) and Quartus pin assignments/synthesis are not supplied or tested. Exporting weights does not program the board.

## PPO and checkpoints

The V5 header must display **V5** next to the title. Click **RL Training · Rewards & Network** or **Configure PPO rewards & network** in the Game tab. The first two cards are now **Actor Network — Hidden Layer Configuration** and **Reward Function — Editable Weights**, above the training controls, checkpoints and preview.

Select an architecture preset or set the number of hidden layers (1–4), then edit each layer's neuron count (2–128). The proposed architecture and parameter/storage count update immediately. Click **Build new network** to apply (this resets weights). Edit any reward magnitude and click **Apply rewards** to retain weights and train with the new objective. Restore defaults fills in the five default magnitudes; apply them explicitly. If you try to start training with uncommitted architecture or reward edits, the lab prompts you to apply them first.

To update an existing local or GitHub Pages installation, replace the old index.html with the complete new V5 index.html. Refresh (on Mac Chrome: Command+Shift+R), and confirm the V5 header. V5 has embedded scripts and styles; older external JS/CSS files are not loaded. V2/V3/V4 33-input checkpoints and the UART protocol are unchanged.

The prior V2 reward editor, network presets (4×4, 8×8, 16×16, 16×32, 32×32, 64×64) and custom 1–4 hidden layers, policy preview, training graph and checkpoint format are retained. Apply rewards retains weights and clears the chart. Save checkpoint stores shared actor/critic weights, architecture, reward settings, update count, chart, learning rate and training gravity. Loading restores these and starts a fresh rollout; random state is not saved. Browser storage is origin-specific. V2, V3 and V4 33-input checkpoints remain compatible. The original 26-input V1 checkpoints are incompatible. Building a new network resets training.

PPO uses a shared trunk, clipped objective, GAE and stochastic gradient updates, not Adam. No convergence benchmark was performed.

## Tests
Run `npm test` (Node 20+): build and syntax-check the standalone file, network architectures, rollout/update, actor export/restore, gravity, observation byte packing, mock USB streams, malformed/unsolicited replies, parser framing, timeout, reconnect, one-request-in-flight and mocked-DOM end-to-end gameplay/checkpoint integration, static settings visibility, preset selection, custom layer controls, apply-rewards gating, and restored settings. All passed during development, including execution of the actual packaged inline classic JavaScript in a simulated DOM, with both mock Web Serial and a browser security policy blocking Web Serial.

Optional actual-browser smoke test: `npm install --no-save playwright`, `npx playwright install chromium`, then `node browser.test.cjs` (opens the standalone HTML using file://). You can also set TEST_URL to a local HTTP URL. Set CHROMIUM_PATH if using a separate installed Chromium binary. This test uses a simulated serial port. The local Chromium executable was unavailable in the development environment, so the actual-browser run could not be completed. Physical hardware and GitHub Pages deployment have not been tested.
