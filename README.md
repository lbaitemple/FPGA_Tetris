# FPGA Tetris RL Lab V20: five actions, one network, next piece visible

Open `index.html` in Chrome or Edge. The network chooses one of five actions every 100 ms tick:
0 left, 1 right, 2 rotate left, 3 rotate right, 4 stay. Nothing searches at play time.

## Results

Rows are for the 20 test games of 80 pieces (32 rows is the maximum). Game length is the average over 300 other games with no piece limit, at 500 ms per row.

| Actor | Rows, float / Q8.8 | Games surviving 80 pieces | Pieces per unlimited game |
|---|---:|---:|---:|
| V19, 64 × 64, no preview | 24.2 / 24.5 | 20 / 20 | 173 |
| V19, 128 × 128, no preview | 25.9 / 25.3 | 20 / 20 | 276 |
| **V20, 64 × 64, next piece visible** | 25.1 / 25.7 | 20 / 20 | 238 |
| **V20, 128 × 128, next piece visible** | 28.2 / 28.3 | 20 / 20 | **960** |

No network here plays forever: half of the 128 × 128 actor's games end before 758 pieces, and one in ten before 281.
For comparison, a search player that tries every landing spot for both pieces, still using only the five actions, was stopped at 400,000 pieces without losing. So the game itself allows very long play, and more training should help.

## New in V20

- The network sees the **next piece** (7 new inputs, 40 in total). Training credit also looks at both pieces.
- **Endless play:** the Game tab starts a new game automatically after a game over, and counts games, longest and average length.
- "As fast as possible" playback, to measure long games.
- V18 and V19 checkpoints load and play as before. The new inputs start with zero weights; train further to use them.
- **FPGA:** the packet has 40 values instead of 33, and the Verilog supports up to 255 neurons per layer (128 × 128 included). Older bitstreams and weights do not work with V20.

## What changed from V17

1. **Better inputs.** V17 sent the piece column as one number and absolute column heights. V18 sends the column one-hot and the skyline as height steps seen from the piece. It is still only the current state, with no lookahead. In supervised tests at equal network size this was worth 3 to 5 times more rows.
2. **Enough experience.** V17's published PPO run used about 40,000 actions. The V18 trainer is C code, compiled to WebAssembly for the browser, with an optional WebGPU network engine. The shipped actors had 40M guided actions, then 131M (128 × 128) or 159M (64 × 64) PPO actions.
3. **Faster training gravity.** Pieces fall one row every 1 or 2 ticks in training, so fewer actions are spent waiting. The actors were tested from 100 to 1000 ms per row.
4. **Credit for every move.** Shaping compares the best placement still available, minus the moves needed to reach it. Discounting is per piece, not per tick.
5. **A reward that does not favor losing.** Early versions learned to end the game quickly, because each badly placed piece cost more than game over. A bonus per piece and a larger game-over penalty fixed that.

## How the actors were trained

1. **Guided warm-up (supervised).** The actor plays, and each state it visits is labelled with the best one-piece-lookahead move. This alone gave about 6 rows (64 × 64) and 17 rows (128 × 128).
2. **PPO.** Reinforcement learning from reward only. The shaping reward does use the one-piece lookahead, inside the simulator.
3. **Polish.** More PPO aimed directly at cleared rows. Use it only on an actor that already survives; it makes weak actors worse.

PPO also learns with no warm-up: a 64 × 64 network went from 0 to about 7 rows in 12M actions.

## The reward function

    reward  = 1 x rows cleared + 0.5 x piece placed - 10 x game over + shaping
    shaping = gamma x Phi(next state) - Phi(state)          gamma = 0.985, applied once per piece
    Phi     = best over all landing spots of the current piece, then the next piece, of [ 0.3 x quality - 0.05 x moves still needed ]
    quality = 1 x rows - 0.2 x total height - 2 x holes - 0.4 x bumpiness

Every weight can be edited on the Train tab, which also shows what each term is currently contributing.
The code is one function, `reward_step()` in `trainer/core.c`, used by the CPU, GPU and native trainers.
The simulator computes Phi by checking landing spots for both pieces. The network never sees it, and is never told which action to take.

## Training in the browser

Training is reinforcement learning only (PPO) unless you set the optional guided warm-up.

1. Open `index.html` in desktop Chrome or Edge and go to the Train tab.
2. Choose **CPU, all fast cores** or **GPU (WebGPU)**, the actor's hidden layers and the training length, then click **Start training**.
3. The best actor appears in every list as "My trained actor". Save a checkpoint, and choose it under "Start from" to train further.
4. Once it survives most games, turn on **Polish** and train again.

**CPU, all fast cores** starts one worker per core. Each plays its own 128 games and runs PPO; after every 4,096 actions per core the workers average their weights and Adam moments. The page leaves 4 cores free when it finds more than 8, because on a Mac those are the slower efficiency cores and everyone waits for the slowest one. In testing with 10 workers, progress for the same computing time per core was about 4 times that of one worker: parallel games help, but not one for one.

**GPU** plays 2,048 games in parallel. The GPU runs every network evaluation, all PPO gradients and Adam (`src/gpu.js`); the game rules run on one CPU core. Its math was checked against a double-precision reference on a software GPU. Speed on a real GPU was not measured. Small networks often train faster on many CPU cores.

A 100M-action RL-only run (64 × 64, 10 workers, native trainer) scored 12.2 rows on the 20 test games. Continue the run, then polish, for more.

The critic is a separate 40-64-64-1 network, trained with the actor and saved in checkpoints. The FPGA does not need it.

## FPGA

- Framing is unchanged: 115200 baud, 8-N-1, 40 comma-separated decimal bytes and LF out, one digit 0-4 and LF back.
- 64 × 64 needs 7,109 words (13.9 KB) and 0.15 ms per move. 128 × 128 needs 22,405 words (43.8 KB) and 0.46 ms, simulated at 50 MHz, against a 100 ms tick.
- The Q8.8 export includes 64 test vectors (input bytes, output words, action) for an RTL testbench, and states the exact arithmetic.
- `fpga/` holds a complete DE10-Lite design with the 128 × 128 weights loaded. See `fpga/README.md`.
- The FPGA tab lists the meaning of every input byte.

## Files and commands

    npm test                 rebuild index.html and run all tests (Node 20 or newer, no packages needed)
    npm run bench            float and Q8.8 results on the 20 test games
    python browser.test.py   optional page check (needs Playwright)
    npm run wasm             rebuild the browser trainer (needs: pip install ziglang)

## Native trainer (Mac or Linux)

    cd trainer
    cc -O3 -ffast-math train.c -lm -lpthread -o train
    ./train --out a.json --hidden 64,64 --ppo 300 --entropy .01
    ./train --out b.json --hidden 64,64 --ppo 200 --init a.json --polish 1

It uses all fast cores by itself (`--threads` overrides this). Load the .json files in the page with "Load checkpoint".
The included actors started from the V18 actors (supervised warm-up, then PPO) and were trained further with PPO only, with the next piece visible.

- `src/game.js` engine and the 40 bytes, `src/actor.js` float and Q8.8 inference and export, `src/serial.js` UART (unchanged from V17), `src/parallel.js` all-cores training, `src/gpu.js` WebGPU training, `src/app.js` page
- `trainer/core.c` engine, networks and PPO in one file; `train.c` multi-core command line; `wasm.c` browser build
- `fpga/` Verilog, Quartus project, weight exporter and testbenches
- `models/` the two trained actors with their critics
