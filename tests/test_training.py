"""Tests for SpaceInvadersEnv, PPO+MLP training pipeline, and model loading."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agents.ppo_agent import ACTION_IDLE, ACTION_SHOOT, OBS_DIM, PPOAgent, load_ppo_model
from server.logic import UFO, Laser
from training.env import RewardConfig, SpaceInvadersEnv
from training.train_ppo import make_lr_schedule, parse_net_arch, train


class TestPPOTrainingPipeline(unittest.TestCase):
    def test_env_reset_step_and_reward_config(self):
        rc = RewardConfig(step_penalty=-0.002, ufo_kill=4.0)
        env = SpaceInvadersEnv(fps=30, max_steps=100, seed=7, reward_config=rc)
        obs, info = env.reset()
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(info["wave"], 1)

        # Idle step with no threats should apply only step_penalty
        obs, reward, terminated, truncated, _ = env.step(ACTION_IDLE)
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, -0.002, places=6)

        # UFO kill should grant ufo_kill + step_penalty (and NOT double-count armor_or_intercept)
        env.game.ufo = UFO(x=5.0, y=9.8, vx=3.2)
        env.game.lasers = [Laser(x=5.0, y=9.2, speed=8.0)]
        _, ufo_reward, _, _, ufo_info = env.step(ACTION_IDLE)
        self.assertEqual(ufo_info["ufos_destroyed"], 1)
        self.assertAlmostEqual(ufo_reward, 4.0 - 0.002, places=6)

        # Shooting while aligned with UFO should earn aligned_shoot bonus
        env.game.ufo = UFO(x=env.game.player_x, y=9.8, vx=0.0)
        env.game.aliens = []
        env.game.time_since_last_shoot = env.game.shoot_cooldown
        # Keep one inactive-exempt alien out of alignment so wave does not clear immediately
        env.game._init_aliens()
        for a in env.game.aliens:
            a.x = 0.0
            a.base_x = 0.0
            a.amp_x = 0.0
        env.game.player_x = 5.0
        env.game.ufo.x = 5.0
        _, shoot_reward, _, _, _ = env.step(ACTION_SHOOT)
        self.assertAlmostEqual(shoot_reward, rc.aligned_shoot + rc.step_penalty, places=6)

    def test_helpers(self):
        self.assertEqual(parse_net_arch("256, 128"), [256, 128])
        with self.assertRaises(ValueError):
            parse_net_arch("0,64")

        self.assertEqual(make_lr_schedule(3e-4, schedule="constant"), 3e-4)
        sched = make_lr_schedule(3e-4, schedule="linear", end_factor=0.1)
        assert callable(sched)
        self.assertAlmostEqual(sched(1.0), 3e-4, places=9)
        self.assertAlmostEqual(sched(0.0), 3e-5, places=9)

    def test_ppo_mlp_train_save_and_reload_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "models"
            log_dir = tmp_path / "reports"

            saved_zip = train(
                total_timesteps=64,
                n_envs=2,
                train_seed=1234,
                output_dir=out_dir,
                log_dir=log_dir,
                net_arch=[64, 64],
                activation="tanh",
                n_steps=32,
                batch_size=32,
                n_epochs=2,
                eval_freq=64,
                eval_episodes=2,
                checkpoint_freq=0,
                tensorboard_log=None,
                max_steps=60,
            )

            self.assertTrue(saved_zip.is_file())
            self.assertTrue((out_dir / "best" / "best_model.zip").is_file())
            self.assertTrue((out_dir / "train_config.json").is_file())
            self.assertTrue((log_dir / "training_log.csv").is_file())

            cfg = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["net_arch"], {"pi": [64, 64], "vf": [64, 64]})

            # Verify safe inference loading and 63-dim detection in PPOAgent
            model = load_ppo_model(saved_zip, device="cpu")
            self.assertEqual(model.observation_space.shape, (OBS_DIM,))

            agent = PPOAgent(model_path=saved_zip)
            self.assertEqual(agent.agent_name, "PPO Agent")
            self.assertIsNotNone(agent._fast_actor)

            env = SpaceInvadersEnv(seed=0)
            obs, _ = env.reset()
            expected_action = int(model.predict(obs, deterministic=True)[0])
            self.assertEqual(agent._fast_actor(obs), expected_action)

            agent.current_state = env.game.get_state()
            action = asyncio.run(agent.deliberate())
            self.assertTrue(action is None or isinstance(action, dict))


if __name__ == "__main__":
    unittest.main()

