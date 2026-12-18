"""Headless Gymnasium environment wrapping server.logic.SpaceInvaders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents.ppo_agent import (
    ACTION_EAST,
    ACTION_SHOOT,
    ACTION_WEST,
    NUM_ACTIONS,
    OBS_DIM,
    extract_features,
)
from server.logic import SpaceInvaders


@dataclass(frozen=True)
class RewardConfig:
    """Configurable reward shaping weights for SpaceInvadersEnv."""

    alien_kill: float = 1.0
    wave_clear: float = 10.0
    ufo_kill: float = 3.0
    armor_or_intercept: float = 0.3
    life_lost: float = -10.0
    diver_miss: float = -1.0
    aligned_shoot: float = 0.05
    invalid_action: float = -0.01
    danger_diver: float = -0.05
    danger_laser: float = -0.05
    step_penalty: float = -0.001


class SpaceInvadersEnv(gym.Env):
    """Fast headless Space Invaders environment for RL training."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        fps: int = 30,
        max_steps: int = 9000,
        seed: int | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        super().__init__()
        self.fps = fps
        self.dt = 1.0 / float(fps)
        self.max_steps = max_steps
        self._fixed_seed = seed
        self.reward_config = reward_config or RewardConfig()

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self.game = SpaceInvaders(fps=fps, seed=seed)
        self._episode_rng = np.random.default_rng(seed)
        self.steps = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._episode_rng = np.random.default_rng(seed)

        if self._fixed_seed is not None:
            effective_seed = self._fixed_seed
        else:
            effective_seed = int(self._episode_rng.integers(0, 2**31 - 1))

        self.game = SpaceInvaders(fps=self.fps, seed=effective_seed)
        self.steps = 0
        state = self.game.get_state()
        return extract_features(state), self._build_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        rc = self.reward_config

        prev_score = self.game.score
        prev_lives = self.game.lives
        prev_wave = self.game.wave
        prev_aliens = sum(1 for a in self.game.aliens if a.active)
        prev_ufos = self.game.ufos_destroyed
        prev_x = self.game.player_x
        can_shoot_before = self.game.time_since_last_shoot >= self.game.shoot_cooldown

        aligned_alien = any(a.active and abs(a.x - prev_x) < 0.8 for a in self.game.aliens)
        aligned_ufo = (
            self.game.ufo is not None
            and self.game.ufo.active
            and abs(self.game.ufo.x - prev_x) < 0.85
        )
        aligned_before = aligned_alien or aligned_ufo

        # Apply action
        invalid_action = False
        if action == ACTION_WEST:
            if prev_x <= 0.0:
                invalid_action = True
            self.game.move_player("WEST")
        elif action == ACTION_EAST:
            if prev_x >= self.game.width - 1.0:
                invalid_action = True
            self.game.move_player("EAST")
        elif action == ACTION_SHOOT:
            if not can_shoot_before:
                invalid_action = True
            self.game.shoot_laser()

        self.game.update(self.dt)

        # Compute shaped reward
        reward = rc.step_penalty
        wave_cleared = self.game.wave > prev_wave
        if wave_cleared:
            aliens_killed = prev_aliens
            reward += rc.wave_clear
        else:
            curr_aliens = sum(1 for a in self.game.aliens if a.active)
            aliens_killed = max(0, prev_aliens - curr_aliens)

        reward += rc.alien_kill * aliens_killed

        ufo_killed = self.game.ufos_destroyed > prev_ufos
        if ufo_killed:
            reward += rc.ufo_kill

        if self.game.lives < prev_lives:
            reward += rc.life_lost
        elif self.game.score < prev_score:
            # Diving alien reached bottom (-10 game points)
            reward += rc.diver_miss
        elif (
            not wave_cleared
            and aliens_killed == 0
            and not ufo_killed
            and self.game.score > prev_score
        ):
            # Reward armor damage (+10) or laser interception (+5) cleanly
            reward += rc.armor_or_intercept

        # Small dense guidance
        if invalid_action:
            reward += rc.invalid_action
        if action == ACTION_SHOOT and can_shoot_before and aligned_before:
            reward += rc.aligned_shoot

        # Penalize standing directly under a low diving alien or enemy laser
        for alien in self.game.aliens:
            if alien.active and alien.is_diving and alien.y < 4.5:
                if abs(alien.x - self.game.player_x) < 0.85:
                    reward += rc.danger_diver
                    break

        for elaser in self.game.enemy_lasers:
            if elaser.active and elaser.y < 3.5:
                if abs(elaser.x - self.game.player_x) < 0.75:
                    reward += rc.danger_laser
                    break

        terminated = self.game.game_over
        truncated = self.steps >= self.max_steps

        obs = extract_features(self.game.get_state())
        return obs, float(reward), terminated, truncated, self._build_info()

    def _build_info(self) -> dict[str, Any]:
        return {
            "score": self.game.score,
            "high_score": self.game.high_score,
            "wave": self.game.wave,
            "waves_cleared": self.game.wave - 1,
            "lives": self.game.lives,
            "lives_lost": 3 - self.game.lives,
            "ufos_destroyed": self.game.ufos_destroyed,
            "steps": self.steps,
        }
