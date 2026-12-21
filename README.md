# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> Space Invaders - Autonomous PPO Agent

A Space Invaders reinforcement learning project built on top of `ai-game-framework` (`>= 1.3.0`), forked from the original game/template created by Prof. Mário Antunes ([detiuaveiro/ai-space-invader-template](https://github.com/detiuaveiro/ai-space-invader-template)).

After playing several runs on the base template, the game was extended with richer enemy mechanics and progressive difficulty to provide a more demanding benchmark, and an autonomous **PPO + MLP** agent was trained to play in real time over WebSockets.

## Group Identification

| Number | Name | E-mail |
|---|---|---|
| 119240 | Pedro Ferreira | pedromf@ua.pt |

- **Group number:** 20
- **Course:** Fundamentos de Aprendizagem Automática (FAA)
- **Academic Year / Date:** 2026/2027 (December 2026)
- **Topic:** Space Invaders Agent
- **Project in one line:** An autonomous PPO + MLP reinforcement learning agent trained in two phases to play an extended Space Invaders environment in real time over WebSockets.

---

## Game Overview and Modifications From the Original Template

In the professor's original template:
- Every invader was a single-HP normal alien (`10` pts), starting with 2 rows (`10` aliens) and expanding to 3 rows (`15` aliens) from Wave 3.
- Aliens only attacked by diving.
- Agents were started manually from the terminal (`Dummy` or `Manual`).

To create a deeper tactical challenge for both human players and learning agents, this fork introduces:
1. **Progressive squad and dive scaling:** Squads grow gradually from `6` aliens (Wave 1) up to `20` aliens (`4 × 5` at Wave 10+), with dive speeds scaling from `6.5` to `13.0` and dive cooldowns from `3.4 s` down to `1.3 s`.
2. **Enemy plasma fire (Wave 3+):** Formation aliens fire downward plasma bolts (`1` to `3` concurrent bolts), which can also be intercepted mid-air by player lasers (`+5` bonus points).
3. **Enemy archetypes:**
   - **Normal:** 1 HP, `1.0x` speed (`+10` pts).
   - **Armored (Wave 5+):** 2 HP, `0.9x` speed (`+10` on armor break, `+20` on kill).
   - **Fast (Wave 7+):** 1 HP, `1.5x` formation and dive speed (`+20` pts).
4. **Coordinated burst double-dives (Wave 10+):** Rapid second diver launched `0.18–0.42 s` after the first, preferring the opposite side for pincer pressure.
5. **Mystery UFO:** Crosses the top at most once every 2 waves (Waves 2, 4, 6, …) for `+75` bonus points, preventing wave-stalling/farming.
6. **Direct WebSocket controller selection on the server:**
   - The web viewer includes a top-bar selector (**Human**, **Dummy**, **PPO**) that sends a `select_mode` command to `SpaceInvadersGameServer`.
   - **Human** connects from the browser over a dedicated WebSocket channel (`A`/`←`, `D`/`→`, `Space`); **Dummy** and **PPO** are spawned/stopped automatically by the server as managed WebSocket subprocesses while preserving direct CLI execution.
   - `agents/base_agent.py` is kept **completely unmodified** from the original template. Real-time 30 FPS responsiveness is achieved purely through fast MLP inference.

**Core rules:** Move West/East by 1 cell per action and shoot (`0.5 s` cooldown). Touching a diving alien or enemy plasma bolt costs 1 life (of 3) and resets the score to the current wave checkpoint. A diver reaching the bottom costs `10` points (never below the checkpoint). Clearing a wave awards `+100` points and sets a new checkpoint.

---

## Agent Architecture

### 1. Overview
- **Type of agent:** **Learning agent** (model-free Deep Reinforcement Learning) trained with **Proximal Policy Optimization (PPO)** using a decoupled Actor-Critic **MLP** (`MlpPolicy`).
- **Why:** With enemy plasma fire, armored/fast aliens, burst double-dives, and the bonus UFO, hand-crafted heuristics become brittle when balancing dodging, aiming, and wave progression. PPO learns these trade-offs directly from interaction, and a compact MLP easily satisfies the real-time 30 FPS frame budget (`33.3 ms/frame`).

![PPO + MLP Agent Pipeline](reports/figures/agent_pipeline.png)
*Diagram 1: End-to-end training and real-time deployment pipeline of the PPO + MLP agent.*

### 2. Perception
- **Raw state fields used:** `width`, `height`, `player_x`, `aliens` (`x`, `y`, `is_diving`, `speed_mult`, `hp`), `lasers`, `enemy_lasers`, `ufo` (`x`, `vx`, `active`), `wave`, `lives`, and `valid_actions`.
- **Derived observation (`63`-dim `float32` vector in `[-1, 1]`, `extract_features` in `agents/ppo_agent.py`):**
  - **Player (`4`):** normalized `player_x`, `can_shoot`, `can_west`, `can_east`.
  - **Top 3 diving aliens (`18`):** sorted by lowest `y`: relative `dx`, normalized `dy`, `is_homing` (`y > 3.0`), `in_danger` (`|dx| < 0.85`), normalized `speed_mult`, and `hp`.
  - **Top 3 incoming enemy lasers (`9`):** sorted by lowest `y`: relative `dx`, normalized `dy`, and `in_danger` (`|dx| < 0.75` and `y < 4.5`).
  - **Target and UFO (`6`):** horizontally closest alien (`dx`, `dy`, `aligned`) and Mystery UFO (`active`, `dx`, `vx`).
  - **Wave (`1`):** `min(1.0, wave / 10.0)`.
  - **Column maps (`22`):** 11-column alien occupancy + 11-column combined threat urgency (divers and plasma bolts).
  - **Global context (`3`):** normalized active alien count, remaining lives, and active player lasers.

### 3. Decision Making
- **Algorithm:** PPO (`stable-baselines3`) with separate Actor ($\pi_\theta$) and Critic ($V_\phi$) MLPs of width `[256, 256]` (`Tanh` activations, orthogonal initialization), trained inside a headless Gymnasium wrapper (`training/env.py`). PPO updates the policy using the clipped surrogate objective:

$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\left[\min\Big(r_t(\theta)\hat{A}_t,\;\text{clip}\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t\Big)\right], \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

  where $\hat{A}_t$ is the Generalized Advantage Estimate (`gamma = 0.99`, `gae_lambda = 0.95`) and $\epsilon = 0.2$.
- **Real-time inference speed:** At runtime, `PPOAgent` extracts the trained Actor weights into pure NumPy (`_build_fast_numpy_actor`), achieving **`~0.12 ms/frame`** on CPU (including feature extraction), over **280× faster** than the `33.3 ms` budget at 30 FPS.
- **Priorities when goals conflict:** Learned implicitly through reward shaping (`RewardConfig` in `training/env.py`):
  - **Survival first:** `-10.0` per life lost and `-0.05/step` under a low diver (`y < 4.5`) or low enemy laser (`y < 3.5`).
  - **Offensive progression:** `+10.0` per wave cleared, `+1.0` per alien killed, `+3.0` per UFO destroyed, `+0.3` for armor crack or laser interception, and `+0.05` for an aligned shot.
  - **Anti-stalling:** `-1.0` per missed diver reaching the bottom, `-0.01` for invalid actions (wall/cooldown), and `-0.001/step` to discourage passive camping.

### 4. Actions
- Discrete action space of 4 outputs: `0` (`idle` / `None`), `1` (`move WEST`), `2` (`move EAST`), and `3` (`shoot`).
- On every state received by the `BaseAgent`, the agent selects the action deterministically via $\arg\max_a \pi_\theta(a \mid s_t)$ over the actor logits and sends the corresponding JSON command over WebSocket.

### 5. Parameters, Two-Phase Training and Validation
- **Environment and seed separation:** Trained headless across `12` parallel environments (`SubprocVecEnv`, `fps = 30`, `max_steps = 9000`) with reproducible, separated seeds:
  - **Training:** The `12` parallel environment RNGs are seeded with `base_seed + rank` (`1000–1011` for `--seed 1000`). On every episode reset, each environment draws a fresh random game seed uniformly from `[0, 2³¹ − 1)` (over `2.14` billion possible values), ensuring every episode is different while keeping the full run reproducible.
  - **Validation:** `EvalCallback` evaluates every `25k` steps on `10` fixed seeds (`9990–9999`) to select `models/best/best_model.zip`.
  - **Final testing:** `30` fixed test seeds (`0–29`), separated from both the environment RNG seeds (`1000–1011`) and the validation seeds (`9990–9999`), with negligible probability of colliding with any random episode seed drawn from `[0, 2³¹ − 1)`.
- **Shared PPO hyperparameters** (full snapshot in `models/train_config.json`):

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| Architecture (`pi` / `vf`) | `[256, 256]` / `[256, 256]` (`Tanh`) | `clip_range` ($\epsilon$) | `0.2` |
| `n_envs` × `n_steps` | `12 × 1024` (`12,288` / rollout) | `vf_coef` / `max_grad_norm` | `0.5` / `0.5` |
| `batch_size` / `n_epochs` | `256` / `10` | `target_kl` | `0.03` |
| `gamma` / `gae_lambda` | `0.99` / `0.95` | `lr_schedule` | Linear (`end_factor = 0.1`) |

  Both phases decay the learning rate linearly with remaining progress $p \in [0, 1]$:

$$\alpha(p) = \alpha_0 \cdot \big(0.1 + 0.9 \cdot p\big)$$

- **Two-phase training strategy (`~5.08M` timesteps total):**
  1. **Phase 1 - Base Training (`0 → 2.5M` steps):** `lr = 3e-4 → 3e-5`, `ent_coef = 0.01`. The agent learned core dodging, aiming, and multi-wave progression, reaching its best validation checkpoint at **`2,074,668` steps** (`eval_mean_reward = 393.75`).
  2. **Phase 2 - Fine-Tuning (`2.07M → 5.08M`, `+3.0M` steps):** Resumed from the Phase 1 best checkpoint (`2,074,668`) with a lower learning rate (`lr = 1e-4 → 1e-5`) and reduced exploration (`ent_coef = 0.005`) to refine high-wave play (`Wave 10+` burst double-dives and plasma fire). Reached its best validation checkpoint at **`4,974,204` steps** (`eval_mean_reward = 433.68`), saved as `models/best/best_model.zip`.

#### Training Progression (Score and Waves Cleared)

![PPO Training Learning Curve](reports/figures/learning_curve.png)
*Figure 1: Training episode score and moving average (`w = 41`) from `0` to `5.08M` timesteps. Phase 1 climbs rapidly to `~3,500` points; starting Phase 2 fine-tuning at `2.07M` (`lr = 1e-4`) pushes the moving average steadily toward `~5,000` points.*

![PPO Training Waves Cleared](reports/figures/training_waves.png)
*Figure 2: Waves cleared per training episode across both phases. After mastering Waves 1–10 in the first `1.0M` steps, fine-tuning consistently lifts late-training runs to `16–17+` waves within the `9,000`-step episode cap.*

#### Validation During Training and Optimization Diagnostics

![Validation Mean Reward Across Training](reports/figures/validation_reward.png)
*Figure 3: Deterministic validation mean reward (`±1 std`) across the 10 fixed validation seeds (`9990–9999`), evaluated every `25k` steps. Fine-tuning lifts the best validation checkpoint from `393.8` (`2.07M`) to **`433.7`** at **`4.97M` steps**.*

![Critic Explained Variance](reports/figures/critic_explained_variance.png)
*Figure 4: Explained variance of the **Critic (value neural network)** over training. This measures how accurately the Critic predicts the future reward from a given game state (`1.0` = exact prediction, `0.0` = no better than guessing the mean). It rapidly reaches `~0.86` and holds cleanly at `0.88–0.90` through fine-tuning, giving the Actor reliable feedback to keep improving.*

![Policy Entropy and KL Divergence](reports/figures/entropy_and_kl.png)
*Figure 5: Policy entropy $H(\pi)$ decays smoothly from `1.38` nats (`ln 4`, uniform random) to `~0.55` nats without collapsing prematurely, while approximate KL stays well below `target_kl = 0.03` throughout all `5.08M` steps.*

---

## 6. Results and Conclusions

### 6.1 Live Real-Time Evaluation (Seeds `0–9`: Human vs. Dummy vs. PPO)
Each controller was tested live in real time via the WebSocket server on the exact same 10 unseen seeds (`0–9`), playing until Game Over (no step cap):

| Seed | Human (Waves) | Human (Score) | Dummy (Waves) | Dummy (Score) | PPO (Waves) | PPO (Score) |
|---|---|---|---|---|---|---|
| 0 | 9 | 1785 | 4 | 515 | 30 | 9525 |
| 1 | 9 | 1955 | 4 | 505 | 17 | 5165 |
| 2 | 8 | 1585 | 5 | 665 | 38 | 11985 |
| 3 | 10 | 2220 | 3 | 290 | 23 | 6855 |
| 4 | 9 | 1525 | 4 | 530 | 27 | 7995 |
| 5 | 8 | 1475 | 3 | 395 | 19 | 5675 |
| 6 | 10 | 2020 | 3 | 310 | 28 | 8745 |
| 7 | 8 | 1395 | 3 | 365 | 33 | 10275 |
| 8 | 9 | 1750 | 4 | 460 | 24 | 7405 |
| 9 | 12 | 2595 | 5 | 705 | 18 | 5575 |
| **Mean ± Std** | **9.2 ± 1.2** | **1830.5 ± 375.0** | **3.8 ± 0.8** | **474.0 ± 139.3** | **25.7 ± 6.8** | **7920.0 ± 2232.6** |

![Live Play Final Score per Seed](reports/figures/live_score_comparison.png)
*Figure 6: Live final score across seeds `0–9`. PPO outperforms both baselines on every single seed, averaging **`7,920`** points, **4.3×** the Human average (`1,831`) and **16.7×** the Dummy average (`474`), peaking at **`11,985`** points on Seed 2.*

![Live Play Waves Cleared per Seed](reports/figures/live_waves_comparison.png)
*Figure 7: Live waves cleared across seeds `0–9`. PPO clears **`25.7 ± 6.8`** waves on average (reaching **Wave 38** on Seed 2), compared to `9.2 ± 1.2` for Human and `3.8 ± 0.8` for Dummy.*

### 6.2 Aggregate Headless Evaluation (30 Unseen Test Seeds: `0–29`)
To measure generalization with larger sample size, `training/evaluate.py` was run across all 30 unseen test seeds (`0–29`) with `max_steps = 9000` (`5` minutes of simulated 30 FPS play):

| Agent | Final Score | Waves Cleared | Lives Lost |
|---|---|---|---|
| Dummy | 412.7 ± 198.8 (med 407.5, IQR 248.8) | 2.5 ± 1.0 (med 3.0, IQR 1.0) | 3.0 ± 0.0 (med 3.0, IQR 0.0) |
| **PPO** | **6079.5 ± 898.6 (med 6525.0, IQR 1081.2)** | **19.6 ± 2.5 (med 21.0, IQR 2.5)** | **1.9 ± 0.9 (med 2.0, IQR 2.0)** |

> Note: Because headless batch evaluation caps episodes at `9,000` steps (`5` minutes), PPO often finishes the full 5 minutes with lives remaining (`1.9 ± 0.9` lives lost vs. Dummy's `3.0 ± 0.0`). In uncapped live play (Section 6.1), PPO continues further and averages `7,920` points / `25.7` waves.

![30-Seed Headless Comparison: Dummy vs PPO](reports/figures/baseline_comparison.png)
*Figure 8: Score, waves cleared, and lives lost distributions across the 30 unseen test seeds (`0–29`). PPO exhibits tight medians (`6,525` score, `21.0` waves) and dramatically higher survival than the random baseline.*

### 6.3 Error Analysis and Conclusions
- **Strong two-phase training payoff:** Combining an initial exploration-heavy base run (`lr = 3e-4`, `ent_coef = 0.01`) with a lower-LR fine-tuning phase (`lr = 1e-4`, `ent_coef = 0.005`) resumed from the best checkpoint (`2.07M`) produced steady, collapse-free improvements in both validation reward (`393.8 → 433.7`) and waves cleared.
- **Clear real-time dominance:** With pure-NumPy MLP inference (`~0.12 ms/frame`) over the `BaseAgent`, PPO plays smoothly at 30 FPS, beating the human baseline by **4.3×** in score (`2.8×` in waves) and the Dummy baseline by **16.7×** across live runs, while surviving the full 5-minute window on the majority of the 30 unseen test seeds.
- **Where the agent fails:** In the 30-seed boxplot (`Figure 8`), two lower outliers appear around `3,800–4,000` points (Waves `13–17`, vs. median `6,525` / Wave `21`), and live runs also dip on Seeds `1` and `9` (`17–18` waves). Observing live episodes shows that most deaths occur when the agent is pushed near the left or right boundary (`x = 0` or `x = 10`) while facing simultaneous pincer double-dives combined with incoming enemy plasma bolts.

---

## 7. Limitations and Future Work
- **Engineered features and reward shaping:** Performance relies on the 63-dim feature representation and tuned `RewardConfig` rather than end-to-end learning from raw pixels. It would be good to make a version using the image to compare with this one.
- **Opportunistic UFO targeting:** Because survival dominates the reward signal, the agent shoots the Mystery UFO opportunistically rather than chasing it aggressively under diving threats.
- **Future work:** Add short **frame stacking** (`3–4` frames) or a recurrent policy (`RecurrentPPO` / LSTM) to capture enemy trajectories directly, and explore **Wave 10+ curriculum training** to extend late-game survival past Wave 35.

---

## 8. Use of AI
An AI coding assistant (**Antigravity / Gemini**) was used as a development partner throughout this project, guided by the author's instructions and design decisions:
- **Game adaptation and ideation:** Helped organize ideas and implement the expanded game mechanics (enemy archetypes, plasma fire, double-dives, UFO wave cap, and WebSocket mode switching) on top of the professor's base template.
- **Agent modeling and training pipeline:** Assisted in designing the 63-dim feature vector, Gymnasium environment (`RewardConfig`), two-phase PPO + MLP training setup, and pure-NumPy inference optimization.
- **Reporting and visualization:** Helped generate the evaluation/diagnostic plots and helped organize and write this report.

---

## 9. Setup and Running the Project

### 1. Prerequisites
- **Python 3.10+** installed on your host.

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install the base server/viewer dependencies:
```bash
pip install -e .
```
To run the **PPO agent**, training pipeline, TensorBoard, and evaluation scripts, install the `train` extras (CPU-only PyTorch is recommended and sufficient for MLP training/inference):
```bash
pip install -e ".[train]" --extra-index-url https://download.pytorch.org/whl/cpu
```

### 4. Run the Game Server
```bash
python3 -m server.server
```
Options (`python3 -m server.server --help`):

| Option | Default | Meaning |
|---|---|---|
| `--host`, `-H` | `0.0.0.0` | Address to bind |
| `--port`, `-p` | `8765` | Port of the web viewer and WebSocket (`/ws`) |
| `--seed`, `-s` | none | Fixed RNG seed (without it, uses system entropy) |
| `--fps`, `-f` | `30` | Simulation frames per second |

### 5. Open the Viewer and Select Controller
Navigate to `http://localhost:8765/` and choose the controller in the top bar:
- **Human:** Play directly in the browser (`A`/`←`, `D`/`→`, `Space`).
- **Dummy / PPO:** Automatically launched by the server as separate WebSocket agent subprocesses (`PPO` loads `models/best/best_model.zip`).

### 6. Run WebSocket Agents Directly From the Terminal
With `python3 -m server.server` running, you can also connect any agent from a second terminal (auto-starts the simulation):
```bash
# Trained PPO Agent
python3 -m agents.ppo_agent --model models/best/best_model.zip [--uri ws://localhost:8765/ws]

# Dummy Agent
python3 -m agents.dummy_agent [--seed N] [--uri ws://localhost:8765/ws]

# Manual Agent (Terminal A/D/Space control)
python3 -m agents.manual_agent
```

### 7. Train and Fine-Tune the PPO Agent
```bash
# Phase 1: Base training (2.5M steps, 12 parallel environments)
python3 -m training.train_ppo --timesteps 2500000 --n-envs 12

# Phase 2: Fine-tuning from the Phase 1 best checkpoint (+3M steps, lower LR and entropy)
python3 -m training.train_ppo \
  --resume models/best/best_model.zip \
  --timesteps 3000000 \
  --n-envs 12 \
  --lr 1e-4 \
  --ent-coef 0.005 \
  --output-dir models_cont \
  --log-dir reports_cont
```
*(Run `python3 -m training.train_ppo --help` to see all configurable architecture, PPO, and reward-shaping flags.)*

### 8. Monitor Training Live with TensorBoard
While training is running (or afterwards to inspect past runs), launch TensorBoard in another terminal:
```bash
source venv/bin/activate
tensorboard --logdir reports/tb
```
Open **`http://localhost:6006/`** in your browser to watch `game/mean_score`, `game/mean_waves_cleared`, `eval/mean_reward`, `train/explained_variance`, `train/entropy_loss`, and `train/approx_kl` live. Static PNG exports of all 18 TensorBoard scalar curves are also available in `reports/figures/tensorboard/`.

### 9. Evaluate and Run Tests
```bash
# Evaluate Dummy vs PPO across 30 unseen test seeds (0..29) and regenerate plots
python3 -m training.evaluate --seeds 30 --model models/best/best_model.zip

# Run all unit tests (game logic, WebSocket server, and PPO pipeline)
python3 -m unittest discover -s tests -v
```

### Project Structure
- `server/`: Game logic (`logic.py`), WebSocket server (`server.py`), and Canvas viewer (`viewer/`).
- `agents/`: `base_agent.py`, `ppo_agent.py` (63-dim features + fast NumPy inference), `dummy_agent.py`, and `manual_agent.py`.
- `training/`: Headless Gymnasium environment (`env.py`), PPO + MLP trainer (`train_ppo.py`), and evaluator (`evaluate.py`).
- `models/` and `reports/`: Best trained model (`models/best/best_model.zip`), training config (`models/train_config.json`), TensorBoard logs (`reports/tb/`), report figures (`reports/figures/`), and all 18 exported TensorBoard scalar PNGs (`reports/figures/tensorboard/`).
- `tests/`: Unit test suite (`test_logic.py`, `test_server.py`, `test_training.py`).
