# FPGA Tetris PPO Lab — prototype

Open a local server with `python3 -m http.server 8000`, then visit http://localhost:8000/.

This is a new self-contained educational browser prototype, not a verified modification of the original Pong repository. It preserves the two-tab Game/RL Training structure but does not reproduce all original controls, graphs, rewards, serial features, or tests.

PPO uses an actor and value head sharing two 16-unit ReLU layers. Training runs in the browser. The exported Q8.8 actor parameters are a starting point for a DE10-Lite hardware implementation, not working FPGA firmware. No FPGA RTL or UART interface is supplied. The training code is simplified, uses stochastic policy-gradient updates and GAE, and has not been benchmarked for convergence.

Actions: LEFT, RIGHT, ROTATE LEFT, ROTATE RIGHT, STAY.

For production integration, port the original repository's Web Serial protocol, tests, and precise game physics before deploying.
