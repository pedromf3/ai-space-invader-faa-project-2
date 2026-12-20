"""Evaluate Dummy and PPO agents across fixed test seeds and generate plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from stable_baselines3 import PPO

from agents.ppo_agent import (
    ACTION_EAST,
    ACTION_IDLE,
    ACTION_SHOOT,
    ACTION_WEST,
    extract_features,
    load_ppo_model,
)
from server.logic import SpaceInvaders


def run_episode(
    policy_fn: Callable[[dict], int],
    seed: int,
    fps: int = 30,
    max_steps: int = 9000,
) -> dict[str, int]:
    """Runs one headless episode of SpaceInvaders with a fixed seed."""
    game = SpaceInvaders(fps=fps, seed=seed)
    dt = 1.0 / float(fps)

    for _ in range(max_steps):
        if game.game_over:
            break
        state = game.get_state()
        action = policy_fn(state)
        if action == ACTION_WEST:
            game.move_player("WEST")
        elif action == ACTION_EAST:
            game.move_player("EAST")
        elif action == ACTION_SHOOT:
            game.shoot_laser()
        game.update(dt)

    return {
        "seed": seed,
        "score": int(game.score),
        "waves_cleared": int(game.wave - 1),
        "lives_lost": int(3 - game.lives),
        "ufos_destroyed": int(game.ufos_destroyed),
    }


def make_dummy_policy(rng_seed: int) -> Callable[[dict], int]:
    rng = np.random.default_rng(rng_seed)

    def _policy(state: dict) -> int:
        valid = state.get("valid_actions", [])
        choices: list[int] = [ACTION_IDLE]
        for a in valid:
            if a.get("action") == "move" and a.get("direction") == "WEST":
                choices.append(ACTION_WEST)
            elif a.get("action") == "move" and a.get("direction") == "EAST":
                choices.append(ACTION_EAST)
            elif a.get("action") == "shoot":
                choices.append(ACTION_SHOOT)
        return choices[int(rng.integers(len(choices)))]

    return _policy


def make_ppo_policy(model: PPO) -> Callable[[dict], int]:
    def _policy(state: dict) -> int:
        obs = extract_features(state)
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return _policy


def summarize(values: list[int]) -> str:
    arr = np.asarray(values, dtype=float)
    q25, q75 = np.percentile(arr, [25, 75])
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return f"{arr.mean():.1f} ± {std:.1f} (med {np.median(arr):.1f}, IQR {q75 - q25:.1f})"


def _detect_finetune_step(model_path: Path) -> int | None:
    """Looks up phase_2_finetune.start_timestep from train_config.json if available."""
    candidates = [
        model_path.parent.parent / "train_config.json",
        model_path.parent / "train_config.json",
        Path("models/train_config.json"),
    ]
    for cfg_path in candidates:
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                step = cfg.get("phase_2_finetune", {}).get("start_timestep")
                if isinstance(step, int) and step > 0:
                    return step
            except Exception:
                continue
    return None


def plot_learning_curve(
    log_path: Path,
    out_path: Path,
    finetune_step: int | None = None,
) -> None:
    if not log_path.exists():
        print(f"Skipping learning curve: {log_path} not found.")
        return

    timesteps, scores, rewards = [], [], []
    with log_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timesteps.append(int(row["timesteps"]))
            scores.append(float(row["score"]))
            rewards.append(float(row["reward"]))

    if len(timesteps) < 5:
        return

    ts = np.asarray(timesteps)
    sc = np.asarray(scores)
    window = max(10, len(sc) // 25)
    kernel = np.ones(window) / window
    smooth_sc = np.convolve(sc, kernel, mode="valid")
    smooth_ts = ts[window - 1:]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(ts, sc, alpha=0.20, color="#e07e00", label="Episode Score")
    ax.plot(smooth_ts, smooth_sc, color="#e07e00", linewidth=2.3, label=f"Moving Average (w={window})")

    if finetune_step is not None and ts.min() < finetune_step < ts.max():
        ax.axvspan(finetune_step, ts.max(), color="#e07e00", alpha=0.07, label="Phase 2: Fine-tuning (lr=1e-4)")
        ax.axvline(
            finetune_step,
            color="#b3391e",
            linestyle="--",
            linewidth=1.8,
            label=f"Fine-tuning start ({finetune_step / 1e6:.2f}M)",
        )

    if ts.max() >= 1_000_000:
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _pos: f"{x / 1e6:.1f}M" if x > 0 else "0"))

    ax.set_title("PPO Training Learning Curve (Episode Score)", fontweight="bold")
    ax.set_xlabel("Environment Timesteps")
    ax.set_ylabel("Episode Score")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_baseline_comparison(results: dict[str, list[dict[str, int]]], out_path: Path) -> None:
    names = list(results.keys())
    metrics = [
        ("score", "Final Score"),
        ("waves_cleared", "Waves Cleared"),
        ("lives_lost", "Lives Lost"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    colors = ["#7f7f7f", "#2ca02c"]

    for ax, (key, title) in zip(axes, metrics):
        data = [[r[key] for r in results[name]] for name in names]
        bp = ax.boxplot(data, tick_labels=names, patch_artist=True, showmeans=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Agent Comparison Across Test Seeds (Distribution & Spread)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(
    num_seeds: int = 30,
    model_path: Path = Path("models/best/best_model.zip"),
    log_path: Path = Path("reports/training_log.csv"),
    out_dir: Path = Path("reports/figures"),
    finetune_step: int | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    test_seeds = list(range(num_seeds))

    if not model_path.exists():
        model_path = Path("models/ppo_space_invaders.zip")

    agents: dict[str, Callable[[int], Callable[[dict], int]]] = {
        "Dummy": lambda s: make_dummy_policy(s),
    }
    if model_path.exists():
        ppo_model = load_ppo_model(model_path, device="cpu")
        agents["PPO"] = lambda _s: make_ppo_policy(ppo_model)
    else:
        print(f"Warning: PPO model not found at {model_path}; evaluating baselines only.")

    results: dict[str, list[dict[str, int]]] = {name: [] for name in agents}
    for name, factory in agents.items():
        for seed in test_seeds:
            ep = run_episode(factory(seed), seed=seed)
            results[name].append(ep)

    print(f"\n### Evaluation Results ({num_seeds} test seeds: 0..{num_seeds - 1})\n")
    print("| Agent | Score | Waves Cleared | Lives Lost | UFOs |")
    print("|---|---|---|---|---|")
    for name, eps in results.items():
        s_str = summarize([e["score"] for e in eps])
        w_str = summarize([e["waves_cleared"] for e in eps])
        l_str = summarize([e["lives_lost"] for e in eps])
        u_str = summarize([e["ufos_destroyed"] for e in eps])
        print(f"| {name} | {s_str} | {w_str} | {l_str} | {u_str} |")

    resolved_finetune = finetune_step if finetune_step is not None else _detect_finetune_step(model_path)
    plot_learning_curve(log_path, out_dir / "learning_curve.png", finetune_step=resolved_finetune)
    plot_baseline_comparison(results, out_dir / "baseline_comparison.png")
    print(f"\nSaved plots to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Space Invaders agents")
    parser.add_argument("--seeds", "-n", type=int, default=30, help="Number of test seeds (0..N-1)")
    parser.add_argument("--model", "-m", type=Path, default=Path("models/best/best_model.zip"))
    parser.add_argument("--log", type=Path, default=Path("reports/training_log.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument(
        "--finetune-step",
        type=int,
        default=None,
        help="Optional timestep to mark fine-tuning start on learning curve (auto-detected from train_config.json)",
    )
    args = parser.parse_args()

    evaluate(
        num_seeds=args.seeds,
        model_path=args.model,
        log_path=args.log,
        out_dir=args.out_dir,
        finetune_step=args.finetune_step,
    )

