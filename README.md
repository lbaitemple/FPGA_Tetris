# FPGA Tetris PPO Lab V14 — Protected, verified Stage 3D reference

## V14: open, verify, and protect the actor

V14 loads the exact previously validated 32 × 32 actor from `reference-checkpoint.json` at startup. It runs the same balanced, independent 700-trial evaluations as V13; it does not claim success from stored evaluation metadata. The default target remains 95% overall and 95% for every piece in each of three batches. The reference has 33 inputs and 5 actor outputs; its critic shares the training trunk. It was repaired with supervised demonstrations and fixed-point calibration after PPO, not obtained from pure PPO alone.

Expected results (floating point): 695/700 (weakest 97%), 697/700 (weakest 98%), 699/700 (weakest 99%). Q8.8 software simulation: 697/700, 699/700, 698/700, respectively. The total historical counter is retained; **zero new PPO updates are needed** to pass this stage. The tests cover prepared single-line exercises, not normal empty-board gameplay, where this actor has not demonstrated line clearing.

- Open `index.html` and look at the Stage 3D reference panel at the top of the RL tab.
- Verify current actor runs the independent tests again without modifying the weights.
- Exact reference weights MATCH is based on equality of all network parameters. The short fingerprint is provided for diagnosis, not cryptographic security.
- Reference weights are protected until Unlock training is explicitly selected. Training, rebuilding, warm-start, adaptive correction and best-actor restoration are all blocked while locked.
- You can upload another compatible checkpoint to train it. That actor will be identified by its filename and architecture and flagged as different. Use Load verified 32 × 32 reference to recover the embedded actor.
- Opening V14 does not save over browser checkpoints; explicit Verify target, Save in browser, or reaching a training target may save a checkpoint as it did in V13.
- The embedded reference checkpoint and its weights are included in both the HTML and source package. If distributing on a public website, the weights will be publicly accessible.
- CPU software tests verify the reference, an actual failing 16 × 16 import, its numerical results, and recovery. Actual Mac WebGPU and FPGA RTL have not been run in this environment.

## Quick start

V14 is a self-contained classic-script HTML document. **Double-click `index.html` to open manual play and PPO training directly**, without a local server, separate JavaScript imports, CSS files, or other dependencies. The separately downloadable V14 HTML is identical to the `index.html` in the ZIP.

For FPGA communication, use desktop Chrome/Edge at an HTTPS or localhost URL. Run `python3 -m http.server 8000` from this directory and open http://localhost:8000/, or upload `index.html` to your GitHub Pages repository root. Chrome may restrict USB-UART access in certain contexts. Unsupported/blocked Web Serial does not stop the rest of the application from loading.

The top header displays **V14**. The lab's startup banner disappears on success. If JavaScript encounters a startup error, the banner now displays the actual error message instead of remaining indefinitely on "Loading lab". If the banner says "Starting V14" indefinitely, verify JavaScript is enabled and use the latest Chrome or Edge. Do not open the HTML in a previewer that blocks scripts.

Source files are included for educational development. To make changes, edit `template.html`, `style.css`, or the JavaScript modules and run `npm run build` using Node 20 or later. This creates the complete standalone `index.html`. You only need that one generated file for GitHub Pages; separate sources are optional.

## V13: verify the target without retraining a successful actor

- V12 counted confirmations across distinct PPO updates. Consequently, a successful actor could regress before obtaining three confirmations. V13 **replaces that rule** with verification of one unchanged actor on distinct reproducible seed cohorts. The old 100-trial fixed chart remains a progress monitor, not the acceptance test.
- Each confirmation uses 100 trials per active shape in Stage 3A–3D (three Stage 3D batches = 2,100 trials). Stage 1/2 evaluate their single assigned shape; legacy mixed uses its existing random-piece environment. Distinct seed cohorts are scrambled before feeding the game RNG. Every batch must reach the requested overall and per-piece percentages. No optimizer step occurs between checks. The first failed batch ends an automatic verification attempt; the explicit Verify target button evaluates and reports all batches. The 100-trial monitor is not a gate.
- Load a v2 checkpoint with target mode: V13 independently re-verifies its actual weights, ignoring an imported confirmation count. Click **Verify target (no training)** to repeat all batches and save a target checkpoint if successful. Start PPO training checks the loaded actor before allocating a GPU or performing any update; if already verified, it stops at zero additional updates. The result is invalidated when actor weights, training settings or target settings change. Explicit verification never advances the stage; Start PPO honors the optional auto-select setting.
- Three confirmations are different deterministic test batches, not three copies of a fixed chart score and not three PPO updates. The app shows each batch's success count, overall rate and weakest piece. These tests assess prepared one-line placements only; they are not evidence of mastery on an empty board. Quantized inference remains a separate reference simulation, not a measurement on the FPGA.
- Existing v2 checkpoint, WebGPU, UART and actor export formats remain compatible. An upgraded actor size still requires corresponding FPGA weight storage and datapath.

## V12: adaptive curriculum and plateau recovery
- Load your existing V11 checkpoint. Keep the architecture unchanged unless your FPGA implementation supports a new size.
- Adaptive sampling (default on) allocates 40% of practice starts and demonstration examples uniformly and 60% according to squared per-piece failure rates. It is available for Stage 3A–3D. The fixed greedy evaluation remains stratified; the raw reward from adaptive rollouts can vary as the practice mix changes.
- Best actor prioritizes the minimum active-piece success, then overall success, rather than merely aggregate. For target-mode runs, plateau patience (default 20 evaluations, roughly 500 updates) saves a separate checkpoint and stops if no better worst-piece/overall score occurs in that run. Zero disables this safeguard. It does not count as mastery or auto-advance the stage. **Restore plateau checkpoint** loads the snapshot; **Restore best evaluated actor** loads its best actor.
- Optional **Adaptive targeted correction** uses supervised legal shortest-path demonstrations (including tied legal actions) and states visited by the actor, with weak-piece sampling. It is NOT PPO and does not increment cumulative PPO updates or simulated training-action counters. It resizes no layers, optionally reduces actor output scale (preserves float argmax before training), keeps an improved evaluated candidate, and resets Adam/curves only if an improved candidate is chosen. Save a checkpoint before correction. CPU only; browser responsiveness may be limited during each epoch.
- Q8.8 range status reports clipped parameters. The export warns if any actor parameters exceed the representable range. **Evaluate float vs Q8.8 on 1,000 fresh trials** compares the applied practice stage, also reporting the Q8.8 fixed-seed score and fresh per-piece rates. This is a software reference using rounded Q8.8 inputs, integer MAC, arithmetic shift 8, ReLU, and signed 16-bit saturation. Verify your FPGA uses the same arithmetic; actual hardware has not been tested.
- The independently provided repaired 16×16 checkpoint preserves the user’s 33 → 16 → 16 → 5 dimensions, cumulative PPO update/action counters, reward settings and compute configuration. It resets Adam and comparison charts, since the repair is supervised. Its current/fresh scores do not establish general empty-board gameplay mastery. The optional 32×32 result requires matching FPGA datapath/weight storage.
- Run **Test WebGPU & CPU parity** on the Mac before additional PPO. CPU and GPU host tests are included; no on-device WebGPU or FPGA measurements are claimed.

## V11: native WebGPU PPO on Apple Silicon
No external models, libraries, CDN or Python installation is required. The standalone HTML contains the native WGSL kernels. Use a recent desktop Chrome/Edge with hardware acceleration enabled at GitHub Pages (HTTPS) or localhost; local HTML may work if the browser treats it as a secure context. The GPU adapter is requested with high-performance preference and identifies itself when the browser makes that information available.

### Recommended workflow on M3 Max
1. Save a downloadable JSON checkpoint from V10. Load it in V11; **do not rebuild the actor**. The older total action count is inferred as updates × 500, and V11 tracks the exact sum of variable rollout lengths.
2. Click **M3 Max starting preset**: WebGPU backend, 32 independent game environments, 2,048 actions per update, PPO minibatch 128, GPU rollout inference off. This is a starting experiment, not an established fastest setting. Keep the existing stage, reward settings, learning rate, network and target.
3. Click **Test WebGPU & CPU parity**. The button compiles the actual WGSL, compares two forward passes and a tiny PPO update against CPU copies, reports device information and numerical error, and leaves the learned actor and optimizer unchanged. If the test fails, use CPU and report the displayed error. WebGPU initialization/training errors do not silently switch to CPU or count a failed update.
4. Start with fixed 10–20 updates then compare the wall and compute actions/sec on CPU and GPU with *identical* rollout size, number of environments, minibatch, curriculum and network. Load the same initial checkpoint before each benchmark to reduce training-state differences. After benchmarking, reselect Train until target.
5. Optional: enable **GPU batched rollout inference** (at least 8 environments). This sends a batch of observation vectors and returns logits/values every environment step. For small networks the readback overhead may reduce speed; it is off by default. GPU mode always accelerates PPO optimization attempt; it never runs the browser environment physics on the GPU.
6. Try 16, 32 or 64 lanes, 1,024–4,096 rollout actions and minibatches 64/128/256. More lanes with a fixed rollout shorten the individual sequences used for GAE. More rollout actions change update cadence; success evaluation every 25 PPO updates then occurs after more game actions. Actual learning and GPU speed are not guaranteed to improve.

### GPU computation and accounting
- Native WebGPU kernels use one workgroup per sample to calculate actor/critic forward and backprop, one parallel invocation per parameter for minibatch gradient reduction, workgroup reduction for gradient-norm clipping and metrics, then parallel Adam weight/moment updates. Optional teacher examples contribute the same auxiliary cross-entropy loss as CPU V10. GPU calculations use float32; CPU uses JavaScript numbers. The original actor and optimizer are committed back from the GPU only after a successful readback. The optional supervised warm-start and greedy evaluation remain CPU-based.
- "Parallel environments" are independent environment lanes advanced in interleaved batches on the browser thread, not multiple CPU worker threads. GAE is separate per lane and respects terminal transitions. Practice/normal action totals match the selected fraction exactly to the nearest action.
- The total action counter is exact for V11. Changing rollout length retains actor, optimizer and total count but starts a fresh reward-comparison chart (raw reward per rollout depends on length). CPU/GPU selection, lane count and minibatch changes leave the existing reward curve intact when rollout length is unchanged. The compute setup is saved in checkpoints. Older checkpoints default to CPU, 1 lane, 500 rollout actions, minibatch 64.
- Throughput cards report actions/sec and updates/sec for the last 20 successful updates, mean rollout/optimization times, and wall actions/sec for the current/completed run (including periodic evaluation and graph drawing, excluding startup/adapter compilation). CPU and GPU must use identical settings for a useful comparison.
- FPGA actor float and Q8.8 exports, 33 observations, 5 actions, checkpoint targets and manual gameplay remain unchanged.

### Tests and limitations
`npm test` runs engine, UART, parallel-rollout action accounting, CPU-reference WebGPU *host* orchestration and checkpoint packing, and standalone mocked-DOM integration tests. The host mock does NOT compile or execute WGSL on hardware. This development environment has no usable native WebGPU adapter/browser binary, so the real GPU path and actual M3 Max speedup have not been verified here. Use the on-device parity button before starting GPU training. Optional real browser test: install Playwright and run `CHROMIUM_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" HEADLESS=0 node webgpu-browser.test.cjs` on Mac; it tests actual shader execution, optimizer and batched inference. Browser availability and adapter support depend on the local system. No speed-up or learning-convergence claim is made.

## V10: train until a configurable success target (historical; V13 replaces the confirmation rule)
1. Load your saved V9 JSON checkpoint (or Restore browser checkpoint on the same origin). Do not build a new network.
2. In **PPO Training Controls → Training target**, change **Run mode** to **Train until target**. Default overall target = 90%, each-piece minimum = 90%, consecutive greedy evaluations = 2, maximum additional updates = 0 (no cap).
3. Click Start PPO training. The greedy actor is evaluated immediately, every 25 PPO updates, and at run end. The run stops only when the current policy has met the configured criteria for the selected number of distinct evaluations. Setting confirmations to 1 stops on the first successful evaluation. Repeated evaluation of the same update does not count twice. Set each-piece minimum to 0 to consider only overall clear rate.
4. The target can be adjusted during training (field change applies when committed). Changing a threshold or confirmation count resets only the confirmation count; actor, Adam optimizer, and reward history remain unchanged. The success plot displays a dashed overall target line.
5. A zero maximum means no update limit. Enter a positive cap to stop if the actor has not reached the target after that many additional updates. The history still retains the latest 10,000 rollouts. Pause at any time; Start continues the same actor. There is no guarantee the target can be achieved, and browser throttling, sleep or closing the page can interrupt long training.
6. After a successful target stop the app attempts to save a **separate** local browser checkpoint (without replacing the manually saved browser checkpoint). Restore it with Restore target checkpoint. If storage is unavailable or full, use Save checkpoint to download JSON.
7. Optional Auto-select next stage uses the same configurable thresholds and confirmations; on success it stops at the current trained checkpoint and selects the next stage's settings without automatically starting it. Only 100% practice stages advance automatically. Fixed updates mode is still supported; auto-select may stop a fixed run early. Target mode requires practice >0%; ordinary empty-board gameplay is not evaluated by a one-line success criterion.

V10 preserves the V9 training algorithm and full hardware interface. Older checkpoints default to fixed-update mode and the new 90%/90% two-confirmation rule. Thresholds and the confirmation count are saved in V10 checkpoints. The previous V9 fixed 95% aggregate/90% per-piece auto-advance criterion is replaced by the configurable Training target controls.

## V9: staged rotation curriculum
Load your V8 Stage 2 checkpoint (the actor and critic, optimizer, update counter, rewards, and original histories are compatible). **Do not rebuild the actor.**
- Stage 1: O, center gap; Stage 2: O, random gap (unchanged).
- Stage 3A: O + I; Stage 3B: O + I + T; Stage 3C: O + I + T + J + L; Stage 3D: all seven pieces. Each stage samples eligible pieces, randomizes the spawn and gap, and ends at first placement. Legacy Stage 3 is still selectable solely for comparison with V8.
- Actual reward is unchanged. PPO shaping in new stages uses the fewest horizontal moves and quarter turns to any geometrically compatible clearing placement (including equivalent rotations), a dense distance penalty, and an extra training-only successful-placement bonus. In new practice stages the Adam update for first-layer column-height input weights is amplified 8×; actor observations and exported weights remain unchanged. This is separate from reward shaping.
- The greedy evaluation uses 100 fixed seeded trials, balanced across eligible piece types for 3A–3D. The per-piece table shows counts and rates. It is separate from sampled PPO rollout success.
- **Auto-select next stage after mastery** is optional and off by default. V10 uses the configurable Training target thresholds and confirmation count to stop the run and select the next stage, leaving the just-trained checkpoint and history visible. Save it before starting the next stage. Stage 3D stops; ordinary play transition remains manual.
- **Restore best evaluated actor** restores the highest recorded greedy clear success for the current unchanged environment, retaining the cumulative PPO update counter and resetting Adam and comparison history. The best snapshot is kept in the checkpoint. This is especially useful if later PPO updates regress.
- **Pure PPO:** set Demonstration loss weight to 0. **Optional hybrid:** Stage 3A–3D can use 15 supervised demonstration epochs to warm-start existing actor weights, then PPO with an auxiliary cross-entropy imitation loss. This is not pure PPO when the demonstration loss weight is nonzero. Warm-start does not increment the PPO update counter; it retains the best greedy-evaluated warm-start epoch, resets Adam and starts new curves. The teacher is used only on the host; it is never exported or required in FPGA inference.
- Recommended experimental hybrid workflow: click Set up Stage 3A (guided), optionally click Optional demonstration warm-start, save, then run 500 PPO updates with the prepared settings (gravity 500 ms, guidance 3, entropy .002, lr .00005, demonstration loss weight 8). Compare the current and best per-piece evaluation before progressing. If pure PPO is required, set demonstration weight to 0, skip warm-start and try the original .0005 learning rate / .01 entropy; expect learning to be slower and not necessarily successful.
- Reproducible 32×32 benchmark (seed 6373, starting from the included V7 Stage 1 sample, not the user's Stage 2 checkpoint): greedy Stage 3A initially 12/100; optional supervised warm-start reached 100/100 after 13–15 epochs; after 50 guided PPO updates it was 92/100, after 200 it was 85/100. PPO regressed relative to the warm-start; the best actor can be restored. A pure-PPO trial from the Stage 1 sample did not master Stage 3A within 500 updates. No claim of full-game success or guaranteed mastery is made. See `samples/v9-stage3a-benchmark.json`, `samples/v9-stage3a-checkpoint.json`, and rerun `node v9-bench.mjs 200`. The sample checkpoint retains the best warm-start actor as well as the final PPO actor. Actual results vary with network size and random seed.
- FPGA UART, 33 quantized observations, five actions, hidden-layer configuration, and Q8.8 export are unchanged. The 500 simulated actions per PPO update exclude demonstrations and evaluations.

## V8: preview and diagnostics
- Load an existing V7 JSON checkpoint using **Load checkpoint**. All actor/critic parameters, Adam moments, reward weights, applied training settings, update counter, and existing raw reward chart are preserved. The browser storage key is unchanged, so Restore browser checkpoint also works on the same origin if a checkpoint was saved there.
- The **Learned policy preview** now follows the selected practice settings by default, or choose Selected curriculum stage or Normal gameplay explicitly. Click **Play preview**. The practice attempt starts near a nearly completed bottom row and freezes at the first placement. Its outcome, reward, step count, attempts, and clear count are displayed. Click Play another attempt or New attempt to try again. Play full game switches to the normal Game tab.
- Preview is greedy, independent of training, and paused during training. Training does not count preview attempts. The preview reflects currently selected controls; the Applied training label identifies configuration used by the current reward history. A new Start PPO training applies edited controls and resets the comparison chart only if settings differ.
- The four separately scaled charts display actual reward, shaped PPO reward, sampled practice clear rate with greedy evaluation points, and policy entropy. All use the cumulative update index, and additional diagnostic metrics persist in checkpoints. V7 did not record these historical series, so older samples remain blank except for available last-rollout/evaluation values.
- After Stage 1 reaches 95–100% consistently, save the checkpoint. Select Stage 2 · Square, random gap, 100% practice, 500 updates, and start PPO without building a new network. Stage changes intentionally start a fresh comparison chart while preserving learned weights. The next stage is manual, not automatic.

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

The V8 header must display **V8** next to the title. Click **RL Training · Rewards & Network** or **Configure PPO rewards & network** in the Game tab. The first two cards are now **Actor Network — Hidden Layer Configuration** and **Reward Function — Editable Weights**, above the training controls, checkpoints and preview.

Select an architecture preset or set the number of hidden layers (1–4), then edit each layer's neuron count (2–128). The proposed architecture and parameter/storage count update immediately. Click **Build new network** to apply (this resets weights). Edit any reward magnitude and click **Apply rewards** to retain weights and train with the new objective. Restore defaults fills in the five default magnitudes; apply them explicitly. If you try to start training with uncommitted architecture or reward edits, the lab prompts you to apply them first.

To update an existing local or GitHub Pages installation, replace the old index.html with the complete new V8 index.html. Refresh (on Mac Chrome: Command+Shift+R), and confirm the V8 header. V8 has embedded scripts and styles; older external JS/CSS files are not loaded. V2/V3/V4/V5/V6 33-input checkpoints and the UART protocol are unchanged.

The prior V2 reward editor, network presets (4×4, 8×8, 16×16, 16×32, 32×32, 64×64) and custom 1–4 hidden layers, policy preview, training graph and checkpoint format are retained. Apply changed rewards retains weights and clears the comparison chart. Applying identical rewards leaves history untouched. Save checkpoint stores shared actor/critic weights, architecture, rewards, cumulative update count, up to 10,000 rollout values, optimizer moments, evaluation statistics, learning rate, and training settings. Older V2–V5 checkpoints load with a fresh Adam optimizer. Loading restores these and starts a fresh rollout; random state is not saved. Browser storage is origin-specific. V2, V3, V4, V5 and V6 33-input checkpoints remain compatible. The original 26-input V1 checkpoints are incompatible. Building a new network resets training.

### V8: reward monitor and faster one-line curriculum

- Previous versions kept only the newest 500 rollout points and automatically rescaled the graph; consecutive runs could look nearly identical. V8 retains the latest 10,000 points and labels absolute cumulative update numbers. Start PPO training adds to the current update count, without replacing the learned network or resetting the reward graph if settings remain the same.
- The chart displays real **game reward per 500 training actions** and a 25-update moving average, using actual sampled rewards (no manufactured improvement). The yellow marker identifies the latest rollout. Policy entropy and normal/practice lines cleared are visible. The fixed-piece-sequence evaluation compares the greedy policy on three empty-board games, up to 1,500 actions per game, at the start, every 25 updates, and at the end of each run. Evaluation is separate from stochastic training and its reward units are mean per episode rather than total per rollout.
- PPO uses one shared hidden trunk, standard clipped policy gradients, four shuffled epochs of 64-sample minibatches, Adam with gradient-norm clipping, a Huber value loss, entropy bonus, and generalized advantage estimation (gamma=.995, lambda=.97). The Adam state is checkpointed.
- The optional placement-guidance weight (default 1) adds gamma*Phi(next)-Phi(current) to PPO training rewards, where Phi is the bounded projected-landing heuristic computed from the current board and piece (line clears, change in holes, change in height, and a 0.15 bumpiness coefficient). This signal is NOT included in the plotted real game reward. It is not used at inference time. Set the weight to 0 to disable it.
- Optional practice placement actions (default 0%) allocate an indicated portion of the 500 actions in each rollout to short, reachable one-line placement exercises. These start near the bottom on a nearly complete row and end at the first placement; the remaining actions come from ordinary training games. Practice is excluded from normal empty-board evaluation. Changing practice percentage, gravity, entropy, guidance or actual reward weights begins a new comparison curve while retaining network weights. Learning rate changes do not reset history.
- The 33 observations and five actor actions, quantization, UART and FPGA actor export formats remain unchanged.

### Faster one-line curriculum

Click **Set up fast one-line practice**, select a 32×32 architecture (build only if you want to reset the current network), then start PPO. Setup sets practice=100%, stage 1, gravity 300 ms/row, guidance 2, entropy .02. Three stages:
1. **Square, center gap:** the fixed bottom-row opening is columns 4–5; O piece starts close to the bottom with randomized horizontal position. The episode ends upon the first lock. This is a deliberately simple exercise.
2. **Square, random gap:** the same piece, with randomly located two-cell gaps.
3. **All seven shapes:** randomly placed ready-to-clear bottom row with compatible shape/orientation (V6's original practice). Gradually reduce practice to 50%, 25%, and finally 0% normal games.
During practice, shaped reward additionally encourages the piece to approach the opening. Stage 1/2 use a training-only projected placement and distance guide, excluded from the actual reward chart. No board rows are removed artificially: each successful clearance uses the normal game line-clear logic. Normal gameplay, 33 observations, action codes, UART and exports are unchanged.
The rolling practice clear rate and a separate fixed 100-exercise success test are displayed independently of empty-board evaluation. Changing curriculum stage starts a new comparison curve but retains weights; old V2–V6 checkpoints load with the original mixed stage.
Included in samples: **tetris-one-line-stage1-checkpoint.json** (32×32 actor, 200 actual PPO updates, seeded 42). Load this to examine the learned easy-stage policy, not to claim full-game mastery. Reproduce with node curriculum-bench.mjs. In this seeded trial the initial easy-stage success rate was 12/100. See samples/one-line-benchmark.json for measured final success and normal-game evaluation. Stage 2/3 and normal-game convergence are not established.

### Learning diagnostic (not a convergence claim)
A seeded V5 test using the default 16×16 actor for 100 updates cleared zero lines and the mean rollout reward deteriorated from -26.19 (first 20) to -51.15 (last 20). The earlier V6 reproducible 400-update test (`node benchmark.mjs 400 42 50`) uses 50% practice, default 16×16 layers, and seed 42. In this trial the initial and final normal-game evaluation both cleared zero lines. This establishes that continuous chart recording and PPO updates work, **not that the trained agent has mastered the game**. This older diagnostic is distinct from the included stage-1 checkpoint. The compact 33-input representation omits board occupancy geometry and gravity phase; deeper networks and additional training may help, but reliable line clearing remains unverified. Try 32×32 or 64×64 during software experiments; compare the evaluation lines, then evaluate smaller FPGA-compatible networks separately.

## Tests
Run `npm test` (Node 20+): build and syntax-check the standalone file, network architectures, rollout/update, actor export/restore, gravity, observation byte packing, mock USB streams, malformed/unsolicited replies, parser framing, timeout, reconnect, one-request-in-flight and mocked-DOM end-to-end gameplay/checkpoint integration, static settings visibility, preset selection, custom layer controls, apply-rewards gating, and restored settings, cumulative reward history across multiple runs, appending past 500 updates, unchanged reward settings preserving history, older-checkpoint migration and optimizer state. All passed during development, including execution of the actual packaged inline classic JavaScript in a simulated DOM, with both mock Web Serial and a browser security policy blocking Web Serial.

Optional actual-browser smoke test: `npm install --no-save playwright`, `npx playwright install chromium`, then `node browser.test.cjs` (opens the standalone HTML using file://). You can also set TEST_URL to a local HTTP URL. Set CHROMIUM_PATH if using a separate installed Chromium binary. This test uses a simulated serial port. The local Chromium executable was unavailable in the development environment, so the actual-browser run could not be completed. Physical hardware and GitHub Pages deployment have not been tested.
