# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> Space Invaders

A Space Invaders game implementation using the `ai-game-framework` (version 1.3.0 or newer).
Template for the student groups: fork this repository and develop your agent on top of it.
Documentation: <https://detiuaveiro.github.io/ai-space-invader-template/>

## Features
- Real-time backend server with in-browser controller selector (**Human**, **Dummy**, **Scripted**, **PPO**).
- All controllers communicate strictly via WebSockets (`/ws`) with latest-frame queue draining to prevent real-time lag buildup.
- Web-based viewer with Canvas API, live WebSocket agent badge, and Start/Pause/Reset controls.
- Staged progressive difficulty across waves: enemy plasma fire (Wave 3+), 2-HP armored invaders (Wave 5+), 1.5x speed fast invaders (Wave 7+), coordinated burst double-dives (Wave 10+), gradual squad sizes (`6 -> 20` max), and a bonus UFO every 2 waves.
- Reproducible runs with `--seed`.

## Game Rules and Difficulty
- The player moves one cell West or East per action and shoots a laser (0.5 s cooldown).
- A diving alien or enemy plasma bolt that touches the player costs a life and resets the score to the last checkpoint.
- A diving alien that reaches the bottom costs 10 points (never below the checkpoint).
- Clearing a wave gives 100 points, sets a checkpoint, and starts a harder wave.
- Enemy archetypes & bonus targets:
  - **Normal**: 1 HP, 1.0x speed, +10 points.
  - **Armored (Wave 5+)**: 2 HP, 0.9x speed, +10 on armor break and +20 on kill (+30 total).
  - **Fast (Wave 7+)**: 1 HP, 1.5x formation & dive speed, +20 points.
  - **Mystery UFO**: crosses the top at most once every 2 waves (Waves 2, 4, 6, …) for +75 bonus points.
- Staged difficulty progression across waves:
  - **Waves 1–2**: gentle start with normal invaders (`6 -> 8` aliens), `1` diver at a time, no enemy fire, no burst double-dives.
  - **Wave 3+**: `10 -> 12` aliens, calm enemy plasma shots unlocked (`1` to `3` max concurrent bolts), dive speed gently scaling from `6.5` up to `13.0`, dive cooldown from `3.4 s` down to `1.3 s`, and up to `2` simultaneous divers from Wave 4+.
  - **Wave 5+**: `12 -> 15` aliens, 2-HP **Armored** invaders introduced.
  - **Wave 7+**: `15 -> 18` aliens, 1.5x speed **Fast** invaders introduced, up to `3` simultaneous divers.
  - **Wave 10+**: `20` aliens maximum (`4 × 5`), coordinated burst double-dives (`0.18–0.42 s` apart) unlocked.

## Setup & Running the Game

### 1. Prerequisites
- Python 3.10+ installed on your host.

### 2. Create and Activate Virtual Environment
Create a virtual environment (`venv`) to isolate dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install the project and its dependencies (declared in `pyproject.toml`: `ai-game-framework`, `numpy`, `websockets`):
```bash
pip install -e .
```

### 4. Run the Game Server
Start the backend server (which also serves the frontend web viewer):
```bash
python3 -m server.server
```
Options (`python3 -m server.server --help`):

| Option | Default | Meaning |
|---|---|---|
| `--host`, `-H` | `0.0.0.0` | Address to bind |
| `--port`, `-p` | `8765` | Port of the viewer and of the WebSocket (`/ws`) |
| `--seed`, `-s` | none | Seed of the numpy random generator; without it the seed comes from system entropy |
| `--fps`, `-f` | `30` | Simulation frames per second |

With a seed, every reset replays the same alien dive sequence.

### 5. Open the Viewer
Open your web browser and navigate to:
```
http://localhost:8765/
```

### 6. Choose Controller or Run CLI WebSocket Agents
Inside the web viewer (`http://localhost:8765/`), select the controller directly at the top bar (**Human**, **Dummy**, **Scripted**, or **PPO**):
- **Human**: Plays directly from the browser (`A`/`←`, `D`/`→`, `Space`) over a dedicated WebSocket agent connection.
- **Dummy / Scripted / PPO**: Launched automatically by the server as separate WebSocket agent subprocesses.

You can also connect any agent directly from a separate terminal over WebSockets (when no browser-managed agent is active, it auto-starts the simulation):
- **Dummy Agent**:
  ```bash
  python3 -m agents.dummy_agent [--seed N] [--uri ws://localhost:8765/ws]
  ```
- **Scripted Agent**:
  ```bash
  python3 -m agents.scripted_agent [--uri ws://localhost:8765/ws]
  ```
- **PPO Agent**:
  ```bash
  python3 -m agents.ppo_agent [--model models/best/best_model.zip] [--uri ws://localhost:8765/ws]
  ```
- **Manual Agent (Terminal A/D/Space control)**:
  ```bash
  python3 -m agents.manual_agent
  ```

## Development
The project structure:
- `server/`: Game logic, server implementation, and visualizer assets (inside `server/viewer/`).
- `agents/`: Autonomous and manual agent implementations.
- `tests/`: Game unit tests.

## Group Identification
Fill in before submitting.

| Number | Name | E-mail |
|---|---|---|
| | | |
| | | |
| | | |

- Group number:
- Course and academic year:

## Agent Architecture
Fill in: describe the agent your group built. Keep each answer short and concrete.

### 1. Overview
- Type of agent (reactive, model-based, goal-based, utility-based, learning, hybrid) and why:

### 2. Perception
- Which fields of the state does the agent use (`player_x`, `aliens`, `lasers`, `valid_actions`, ...)?
- Derived features (distances, danger zones, predicted alien positions, ...):

### 3. Decision Making
- Algorithm (rules, search, heuristics, evolved controller, ...):
- Priorities when goals conflict (dodge, shoot, reposition):

### 4. Actions
- How the agent chooses between `move WEST`, `move EAST`, `shoot` and doing nothing:

### 5. Parameters and Training (if any)
- Tuned or learned parameters, method, seed used (`--seed`):

### 6. Results
| Seed | Waves cleared | Final score | Lives lost |
|---|---|---|---|
| | | | |

### 7. Limitations and Future Work
-

### 8. Run Instructions
```bash
python3 -m agents.<your_agent>
```
