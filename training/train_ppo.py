"""Reproducible PPO + MLP training script for Space Invaders."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from training.env import RewardConfig, SpaceInvadersEnv

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "elu": nn.ELU,
}


def make_lr_schedule(
    initial_lr: float,
    schedule: str = "linear",
    end_factor: float = 0.1,
) -> float | Callable[[float], float]:
    """Returns either a constant LR or a linear decay schedule for SB3 PPO."""
    if schedule == "constant":
        return initial_lr

    clamped_end = max(0.0, min(1.0, end_factor))

    def _linear_schedule(progress_remaining: float) -> float:
        factor = clamped_end + (1.0 - clamped_end) * float(progress_remaining)
        return initial_lr * factor

    return _linear_schedule


def parse_net_arch(spec: str) -> list[int]:
    """Parses a comma-separated layer width specification such as '256,256'."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("net_arch must contain at least one positive integer (e.g. '256,256').")
    layers = [int(p) for p in parts]
    if any(width <= 0 for width in layers):
        raise ValueError(f"All layer widths must be positive, got: {layers}")
    return layers


class CyclicSeedSpaceInvadersEnv(SpaceInvadersEnv):
    """Evaluation environment that cycles deterministically through fixed validation seeds."""

    def __init__(
        self,
        seeds: list[int],
        fps: int = 30,
        max_steps: int = 9000,
        reward_config: RewardConfig | None = None,
    ) -> None:
        if not seeds:
            raise ValueError("seeds must be non-empty.")
        self._val_seeds = list(seeds)
        self._val_idx = 0
        super().__init__(fps=fps, max_steps=max_steps, seed=self._val_seeds[0], reward_config=reward_config)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._fixed_seed = self._val_seeds[self._val_idx % len(self._val_seeds)]
        self._val_idx += 1
        return super().reset(seed=None, options=options)


class MetricsLoggerCallback(BaseCallback):
    """Logs episode metrics (score, waves, lives lost, UFOs, reward) to CSV & SB3 logger."""

    def __init__(self, log_path: Path, window: int = 20, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = None
        self._writer = None
        self._scores: deque[int] = deque(maxlen=window)
        self._waves: deque[int] = deque(maxlen=window)
        self._lives_lost: deque[int] = deque(maxlen=window)
        self._ufos: deque[int] = deque(maxlen=window)

    def _on_training_start(self) -> None:
        self._file = self.log_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(
            ["timesteps", "reward", "score", "waves_cleared", "lives_lost", "ufos_destroyed", "steps"]
        )
        self._file.flush()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        wrote = False
        for done, info in zip(dones, infos):
            if done and "episode" in info:
                ep = info["episode"]
                score = int(info.get("score", 0))
                waves = int(info.get("waves_cleared", 0))
                lives_lost = int(info.get("lives_lost", 0))
                ufos = int(info.get("ufos_destroyed", 0))
                steps = int(info.get("steps", 0))

                self._scores.append(score)
                self._waves.append(waves)
                self._lives_lost.append(lives_lost)
                self._ufos.append(ufos)

                assert self._writer is not None
                self._writer.writerow([
                    self.num_timesteps,
                    round(float(ep["r"]), 4),
                    score,
                    waves,
                    lives_lost,
                    ufos,
                    steps,
                ])
                wrote = True

        if wrote and self._file is not None:
            self._file.flush()
            self.logger.record("game/mean_score", float(np.mean(self._scores)))
            self.logger.record("game/mean_waves_cleared", float(np.mean(self._waves)))
            self.logger.record("game/mean_lives_lost", float(np.mean(self._lives_lost)))
            self.logger.record("game/mean_ufos_destroyed", float(np.mean(self._ufos)))

        return True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def make_env(
    rank: int,
    base_seed: int,
    fps: int = 30,
    max_steps: int = 9000,
    reward_config: RewardConfig | None = None,
) -> Callable[[], Monitor]:
    """Factory for creating a monitored SpaceInvadersEnv with a reproducible seed."""

    def _init() -> Monitor:
        env = SpaceInvadersEnv(
            fps=fps,
            max_steps=max_steps,
            seed=None,
            reward_config=reward_config,
        )
        env.reset(seed=base_seed + rank)
        return Monitor(env)

    return _init


def make_eval_env(
    val_seeds: list[int],
    fps: int = 30,
    max_steps: int = 9000,
    reward_config: RewardConfig | None = None,
) -> Callable[[], Monitor]:
    """Factory for a deterministic multi-seed validation environment."""

    def _init() -> Monitor:
        env = CyclicSeedSpaceInvadersEnv(
            seeds=val_seeds,
            fps=fps,
            max_steps=max_steps,
            reward_config=reward_config,
        )
        return Monitor(env)

    return _init


def train(
    total_timesteps: int = 1_500_000,
    n_envs: int = 8,
    train_seed: int = 1000,
    output_dir: Path = Path("models"),
    log_dir: Path = Path("reports"),
    net_arch: list[int] | None = None,
    activation: str = "tanh",
    learning_rate: float = 3e-4,
    lr_schedule: str = "linear",
    lr_end_factor: float = 0.1,
    n_steps: int = 1024,
    batch_size: int = 256,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    target_kl: float | None = 0.03,
    fps: int = 30,
    max_steps: int = 9000,
    eval_freq: int = 25_000,
    eval_episodes: int = 10,
    checkpoint_freq: int = 150_000,
    tensorboard_log: Path | None = Path("reports/tb"),
    resume_path: Path | None = None,
    device: str = "cpu",
    reward_config: RewardConfig | None = None,
) -> Path:
    """Trains a PPO MLP policy for Space Invaders and saves best & final models."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    layers = net_arch if net_arch is not None else [256, 256]
    if activation not in ACTIVATIONS:
        raise ValueError(f"Unsupported activation '{activation}'. Choose from: {list(ACTIVATIONS)}")
    rc = reward_config or RewardConfig()

    # Avoid OpenMP/PyTorch thread contention when running parallel CPU environments
    if device == "cpu" and n_envs > 1:
        torch.set_num_threads(1)

    np.random.seed(train_seed)
    torch.manual_seed(train_seed)

    env_fns = [make_env(i, train_seed, fps=fps, max_steps=max_steps, reward_config=rc) for i in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    # Disjoint validation seeds (never in test seeds 0..29 or train seeds 1000..1099)
    val_seeds = [9990 + i for i in range(max(1, eval_episodes))]
    eval_env = DummyVecEnv([make_eval_env(val_seeds, fps=fps, max_steps=max_steps, reward_config=rc)])

    lr_param = make_lr_schedule(learning_rate, schedule=lr_schedule, end_factor=lr_end_factor)
    effective_target_kl = target_kl if (target_kl is not None and target_kl > 0.0) else None
    tb_dir = str(tensorboard_log) if tensorboard_log is not None else None

    if resume_path is not None:
        if not resume_path.exists():
            vec_env.close()
            eval_env.close()
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        print(f"Resuming PPO training from {resume_path} ...")
        model = PPO.load(
            str(resume_path),
            env=vec_env,
            device=device,
            custom_objects={
                "learning_rate": lr_param,
                "clip_range": clip_range,
            },
        )
        model.ent_coef = ent_coef
        model.vf_coef = vf_coef
        model.max_grad_norm = max_grad_norm
        model.target_kl = effective_target_kl
        if tb_dir is not None:
            model.tensorboard_log = tb_dir
    else:
        policy_kwargs: dict[str, Any] = {
            "net_arch": {"pi": list(layers), "vf": list(layers)},
            "activation_fn": ACTIVATIONS[activation],
            "ortho_init": True,
        }
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=lr_param,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            target_kl=effective_target_kl,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_dir,
            seed=train_seed,
            verbose=1,
            device=device,
        )

    config_snapshot = {
        "policy": "MlpPolicy",
        "net_arch": {"pi": list(layers), "vf": list(layers)},
        "activation": activation,
        "total_timesteps": total_timesteps,
        "n_envs": n_envs,
        "train_seed": train_seed,
        "val_seeds": val_seeds,
        "learning_rate": learning_rate,
        "lr_schedule": lr_schedule,
        "lr_end_factor": lr_end_factor,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": n_epochs,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_range": clip_range,
        "ent_coef": ent_coef,
        "vf_coef": vf_coef,
        "max_grad_norm": max_grad_norm,
        "target_kl": effective_target_kl,
        "fps": fps,
        "max_steps": max_steps,
        "eval_freq": eval_freq,
        "eval_episodes": eval_episodes,
        "checkpoint_freq": checkpoint_freq,
        "resume_path": str(resume_path) if resume_path else None,
        "device": device,
        "reward_config": asdict(rc),
    }
    config_path = output_dir / "train_config.json"
    config_path.write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")

    callbacks: list[BaseCallback] = [
        MetricsLoggerCallback(log_dir / "training_log.csv"),
        EvalCallback(
            eval_env,
            best_model_save_path=str(output_dir / "best"),
            log_path=str(log_dir / "eval"),
            eval_freq=max(eval_freq // max(1, n_envs), 1),
            n_eval_episodes=eval_episodes,
            deterministic=True,
            verbose=1,
        ),
    ]
    if checkpoint_freq > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=max(checkpoint_freq // max(1, n_envs), 1),
                save_path=str(output_dir / "checkpoints"),
                name_prefix="ppo_space_invaders",
            )
        )

    final_path = output_dir / "ppo_space_invaders"
    t0 = time.perf_counter()
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            reset_num_timesteps=(resume_path is None),
        )
        elapsed = time.perf_counter() - t0
        model.save(str(final_path))
        print(f"Training finished in {elapsed:.1f}s. Saved model to {final_path}.zip")
    except KeyboardInterrupt:
        elapsed = time.perf_counter() - t0
        interrupted_path = output_dir / "ppo_space_invaders_interrupted"
        model.save(str(interrupted_path))
        print(f"\nTraining interrupted after {elapsed:.1f}s. Saved model to {interrupted_path}.zip")
        final_path = interrupted_path
    finally:
        vec_env.close()
        eval_env.close()

    return final_path.with_suffix(".zip")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PPO + MLP agent for Space Invaders")
    # Training run & compute
    parser.add_argument("--timesteps", "-t", type=int, default=1_500_000, help="Total training timesteps")
    parser.add_argument("--n-envs", "-n", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--seed", "-s", type=int, default=1000, help="Base training seed")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "auto", "cuda"), help="PyTorch device")
    parser.add_argument("--output-dir", type=Path, default=Path("models"), help="Directory to save models")
    parser.add_argument("--log-dir", type=Path, default=Path("reports"), help="Directory to save logs/evals")
    parser.add_argument("--resume", type=Path, default=None, help="Path to existing .zip model to continue training")

    # MLP architecture
    parser.add_argument("--net-arch", type=str, default="256,256", help="Hidden MLP layer sizes (e.g. '256,256')")
    parser.add_argument(
        "--activation",
        type=str,
        default="tanh",
        choices=tuple(ACTIVATIONS.keys()),
        help="MLP activation function",
    )

    # PPO optimization hyperparameters
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate")
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="linear",
        choices=("linear", "constant"),
        help="Learning rate schedule",
    )
    parser.add_argument(
        "--lr-end-factor",
        type=float,
        default=0.1,
        help="Final LR multiplier when using linear schedule (e.g. 0.1 -> 10%% of initial LR)",
    )
    parser.add_argument("--n-steps", type=int, default=1024, help="Rollout steps per environment before update")
    parser.add_argument("--batch-size", type=int, default=256, help="Minibatch size for SGD updates")
    parser.add_argument("--n-epochs", type=int, default=10, help="Optimization epochs per rollout")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clipping parameter")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value function loss coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping norm")
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.03,
        help="Early-stop PPO epoch if approx KL exceeds 1.5*target_kl (<=0 disables)",
    )

    # Environment & reward shaping
    parser.add_argument("--fps", type=int, default=30, help="Simulation FPS")
    parser.add_argument("--max-steps", type=int, default=9000, help="Maximum steps per episode")
    parser.add_argument("--wave-clear-reward", type=float, default=10.0, help="Reward for clearing a wave")
    parser.add_argument("--alien-kill-reward", type=float, default=1.0, help="Reward per alien killed")
    parser.add_argument("--ufo-kill-reward", type=float, default=3.0, help="Reward for destroying a UFO")
    parser.add_argument("--life-lost-penalty", type=float, default=-10.0, help="Penalty when losing a life")
    parser.add_argument("--step-penalty", type=float, default=-0.001, help="Small per-step penalty against stalling")

    # Evaluation, checkpoints, TensorBoard
    parser.add_argument("--eval-freq", type=int, default=25_000, help="Total timesteps between validation runs")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Episodes per validation run")
    parser.add_argument("--checkpoint-freq", type=int, default=150_000, help="Timesteps between checkpoints (0=off)")
    parser.add_argument("--tensorboard-log", type=Path, default=Path("reports/tb"), help="TensorBoard log directory")
    parser.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard logging")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    reward_config = RewardConfig(
        alien_kill=args.alien_kill_reward,
        wave_clear=args.wave_clear_reward,
        ufo_kill=args.ufo_kill_reward,
        life_lost=args.life_lost_penalty,
        step_penalty=args.step_penalty,
    )

    train(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        train_seed=args.seed,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        net_arch=parse_net_arch(args.net_arch),
        activation=args.activation,
        learning_rate=args.lr,
        lr_schedule=args.lr_schedule,
        lr_end_factor=args.lr_end_factor,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        fps=args.fps,
        max_steps=args.max_steps,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        checkpoint_freq=args.checkpoint_freq,
        tensorboard_log=None if args.no_tensorboard else args.tensorboard_log,
        resume_path=args.resume,
        device=args.device,
        reward_config=reward_config,
    )


if __name__ == "__main__":
    main()
