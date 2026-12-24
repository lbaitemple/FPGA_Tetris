# FPGA Falling-Block PPO Lab V17 — five-action empty-board curriculum

Start with the standalone `index.html` in Chrome/Edge. For USB UART or WebGPU, use HTTPS (GitHub Pages) or localhost. No separate server dependencies are needed for CPU training.

## Recommended workflow

1. The default actor is Stage B, I + O, a 33 → 32 → 32 → 5 movement policy. Click **Play fast actor demo** to see actual empty-board row clearing. The demo stops at 80 pieces or game over. For ordinary speed use Game → Start game.
2. Click **Load Stage A actor** (O only) or **Load Stage B actor** (I + O) to return to an embedded, validated warm-start. Both have zero retained PPO updates and were trained by imitation of a placement-search teacher on genuine empty-board games, including diverse valid positions and orientations. No teacher or search is used by the five-action actor at inference.
3. **Train current actor · PPO** runs the original PPO actor/critic code, now with the selected shape distribution. The fixed default is 10 updates. Update count, target, optimizer backend, reward weights, hidden layers and checkpoints are configurable below. If a restricted curriculum PPO run degrades its fixed benchmark, the best measured weights are restored; counters and reward history still count attempted optimizer updates. An already met target stops with no additional updates; fixed mode runs the requested count.
4. Change Training piece set to I + O + T only after saving Stage B. This changes only the falling piece distribution, not the wire protocol or board; trained weights remain, optimizer and reward comparison reset. **I + O + T and all-seven mastery are not established.** The earlier advanced one-line curriculum and the independent 40-output planner remain available but are not necessary for Stages A/B.
5. The Game tab offers human, browser actor and DE10-Lite serial modes. Its piece selector follows the applied actor checkpoint and may be changed before starting. Manual/FPGA use ordinary timing, not the accelerated demo. Serial sends exactly 33 decimal observation bytes and receives a single 0–4 action digit + LF. 115200 baud, 8-N-1. No protocol change.
6. For export use **Export Q8.8 actor** in Checkpoints. Actor architecture excludes the training critic output. The application supports earlier V16 checkpoints (no piece-set field means all seven). V17 checkpoints store allowedPieces and use it for evaluation and PPO. V16 does not understand these curricula.

## Benchmark (20 previously unused FULL_SEEDS games; 80 pieces maximum; 500ms/row)

| Embedded five-output actor | Float rows/game | Float games clearing a row | Q8.8 rows/game | Q8.8 clear rate |
|---|---:|---:|---:|---:|
| Stage A (O only) | 32.00 | 20/20 | 32.00 | 20/20 |
| Stage B (I + O) | 23.90 | 20/20 | 23.90 | 20/20 |

Stage A has no shape-sequence variability. Stage B uses shuffled I/O bags. The separate development cohort of 20 seeds gave Stage B 25.35 rows/game. These are restricted-piece games, not performance on all seven. Actual row removal also passes the 1/2/3/4-row lock tests. No real FPGA RTL or Mac WebGPU hardware was tested. CPU and mocked WebGPU/serial tests are included.

## Reproduction

- `node build.mjs` regenerates the standalone HTML; `npm test` runs the engine, PPO, serial, WebGPU orchestration and bundled integration tests.
- `node collect-curriculum-demos.mjs onlyO.bin 1 25 374011` and `node collect-curriculum-demos.mjs IO.bin 0,1 150 374011` collect new data (intermediate datasets intentionally excluded).
- `python train-curriculum.py onlyO.bin student-square.json 32,32 30 "" 1` and `python train-curriculum.py IO.bin student-io.json 32,32 50 "" 0,1` reproduce CPU NumPy behavioral cloning. Training is not PPO; use the PPO script or browser for reinforcement learning.
- `node curriculum-ppo.mjs student-io.json candidate.json 20` runs genuine PPO and selects the best development benchmark. Save different filenames to preserve embedded reference weights.
- `README_V14_LEGACY.md` documents the optional historical controls. Old build instructions are superseded here.

A bounded offline Stage B PPO experiment ran 20 additional updates (2048 actions/update). Development means at updates 0/5/10/15/20 were 25.35/25.35/24.50/24.50/25.25. No strict improvement was observed, so the original supervised Stage B checkpoint is embedded, not the fine-tuned candidate.
