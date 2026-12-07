"""Reproducible PPO training script for Space Invaders."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from training.env import SpaceInvadersEnv


class MetricsLoggerCallback(BaseCallback):
    """Logs episode metrics (score, waves_cleared, lives_lost, reward) to CSV."""

    def __init__(self, log_path: Path, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = None
        self._writer = None

    def _on_training_start(self) -> None:
        self._file = self.log_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["timesteps", "reward", "score", "waves_cleared", "lives_lost", "steps"])

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done and "episode" in info:
                ep = info["episode"]
                assert self._writer is not None
                self._writer.writerow([
                    self.num_timesteps,
                    round(float(ep["r"]), 4),
                    int(info.get("score", 0)),
                    int(info.get("waves_cleared", 0)),
                    int(info.get("lives_lost", 0)),
                    int(info.get("steps", 0)),
                ])
        return True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def make_env(rank: int, base_seed: int) -> Any:
    """Factory for creating a monitored SpaceInvadersEnv with a reproducible seed."""

    def _init() -> Monitor:
        env = SpaceInvadersEnv(fps=30, max_steps=9000, seed=None)
        env.reset(seed=base_seed + rank)
        return Monitor(env)

    return _init


def train(
    total_timesteps: int = 500_000,
    n_envs: int = 8,
    train_seed: int = 1000,
    output_dir: Path = Path("models"),
    log_dir: Path = Path("reports"),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(train_seed)

    env_fns = [make_env(i, train_seed) for i in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    # Disjoint validation seed (never in test seeds 0..29)
    eval_env = DummyVecEnv([make_env(0, 9999)])

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [128, 128]},
        seed=train_seed,
        verbose=1,
        device="cpu",
    )

    metrics_cb = MetricsLoggerCallback(log_dir / "training_log.csv")
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=max(10_000 // n_envs, 1000),
        n_eval_episodes=5,
        deterministic=True,
        verbose=0,
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=[metrics_cb, eval_cb])
    elapsed = time.perf_counter() - t0

    final_path = output_dir / "ppo_space_invaders"
    model.save(str(final_path))
    print(f"Training finished in {elapsed:.1f}s. Saved model to {final_path}.zip")

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO agent for Space Invaders")
    parser.add_argument("--timesteps", "-t", type=int, default=500_000, help="Total training timesteps")
    parser.add_argument("--n-envs", "-n", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--seed", "-s", type=int, default=1000, help="Base training seed")
    parser.add_argument("--output-dir", type=Path, default=Path("models"), help="Directory to save models")
    parser.add_argument("--log-dir", type=Path, default=Path("reports"), help="Directory to save training logs")
    args = parser.parse_args()

    train(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        train_seed=args.seed,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    )

