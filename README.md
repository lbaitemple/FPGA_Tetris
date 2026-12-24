# FPGA Falling-Block PPO Lab V15 — real-game training

## Start here

Open the self-contained index.html. On the RL Training tab, click **Play neural planner · fast demo**. The default planner selects a placement once per piece and runs actual falling-block game physics. The demo uses a fixed seed and executes up to 30 ordinary actions per frame. It stops at 80 pieces or game over, starting from a genuinely empty board. The planner does not use a search-score fallback. Normal speed is available through the game control dropdown.

The previous Stage 3D reference solved pre-filled one-line exercises but failed to build rows in normal games. V15 separates line clearing, full-game gameplay, and practice success.

## Independent benchmark, 500 ms/row, 80-piece cap

20 seeded normal games per model, empty boards only.

| Controller | Mean lines | Games clearing a row | Method |
|--|--:|--:|--|
| V14 practice reference | 0 in initial five normal-game trials | 0/5 | Practice policy |
| V15 64×64 direct actor (5 actions) | 0.35 | 6/20 | Demonstrations + 10 retained PPO updates |
| V15 64×64 planner, before PPO | 17.15 | 20/20 | Supervised score regression |
| V15 64×64 planner, default | 18.95 | 20/20 | Supervised pretraining + 55 retained placement PPO updates |
| V15 128×128 planner | 22.35 | 20/20 | Supervised score regression |
| Hand-coded placement search | 28.20 | 20/20 | Diagnostic baseline, not RL |

A separate test of 20 disjoint seeds produced 20.10 lines/game for the default 64×64 planner and 24.90 for 128×128, with all 20 games clearing a row for both networks. Software Q8.8 evaluation of the compact PPO planner: 18.10 rows/game, 20/20 games clear a row. These are finite-horizon benchmark results, not indefinite survival.

## Physics diagnostic

In Game, select **Prepare row-clear test**, then **Lock test piece**. A completed bottom row disappears on lock. Unit tests verify one, two, three and four rows, and correct downward shift of retained blocks. The diagnostic does not contribute to training. The row is not removed while the overlapping piece is still active; it clears on lock.

## Two distinct neural interfaces

* Existing original actor: 33 inputs → configurable hidden layers → 5 action logits. Existing FPGA serial, manual controls, Stage 1–3D training, direct actor export and WebGPU PPO are unchanged.
* New planner: 33 observations → 64×64 or 128×128 → 40 destination scores, index = 10 × rotation + column. A geometric legality mask excludes unreachable destinations. A deterministic movement FSM sends the same five movement actions. No landing heuristic participates in neural inference. These 40 outputs require a new FPGA destination-selection and movement-FSM interface; they cannot be loaded into existing five-action RTL.
* Search baseline: separate, openly labeled heuristic controller, not RL.

## PPO and checkpoints

Choose the default 64×64 PPO planner or 128×128 supervised reference, select a count and learning rate, and click **Train placement PPO · CPU**. Rollout: 128 whole-piece decisions across 8 normal-game lanes, per-lane GAE, masked categorical action probabilities, four clipped PPO epochs, CPU Adam. Reward comes from real game transitions and uses the editable reward weights. Before PPO, the networks learn placement scores from legal search demonstrations collected in normal games; the default compact model retains 55 PPO updates, selected on a separate development benchmark. Additional PPO may degrade a strong policy; the interface retains the best development weights, including the original if no gain. The separate fixed benchmark is refreshed at run end. Planner checkpoints and exports are independent of direct-actor checkpoints. Planner Q8.8 test is a software calculation, not RTL.

For original five-action normal PPO, use **Set up normal-game PPO** and **Start PPO training**. The preset sets 0% practice, full-game demonstration assistance and higher line/hole penalties. The optional stop target uses actual mean rows and the fraction of games that clear at least one row. The existing fixed updates remain the maximum. The original actor remains substantially weaker than the new planner.

## Build/reproduce

- node build.mjs: regenerate standalone HTML.
- npm test: test row physics, planner benchmarks and masked PPO updates, older PPO functions, simulated DOM/Web Serial and CPU-reference WebGPU orchestration.
- collect-full-demos.mjs, train-full-demos.py and train-full-ppo.mjs: direct actor demonstrations and PPO.
- collect-planner-scores.mjs, train-planner.py and train-planner-ppo.mjs: placement score pretraining and placement PPO. Python requires NumPy. See arguments in source; demonstration datasets are regenerated, not included.
- Actual Mac GPU execution and FPGA RTL have not been tested. For serial use desktop Chrome/Edge in a secure context (HTTPS/localhost).
- The supplied package embeds learned model weights. Public hosting makes them available publicly.
- README_V14_LEGACY.md describes retained older features; the V15 startup workflow above supersedes it.
