__author__ = "Mário Antunes"
__version__ = "1.0.0"
__email__ = "mario.antunes@ua.pt"
__status__ = "Development"

import unittest

from agents.features import LEGACY_OBS_DIM, OBS_DIM, extract_features, extract_legacy_features
from agents.scripted_agent import select_scripted_action
from server.logic import UFO, UFO_BONUS_SCORE, EnemyLaser, Laser, SpaceInvaders


class TestSpaceInvadersLogic(unittest.TestCase):
    game: SpaceInvaders = SpaceInvaders()

    def setUp(self):
        self.game = SpaceInvaders(width=11, height=11)

    def test_initial_state(self):
        self.assertEqual(self.game.player_x, 5.0)
        self.assertEqual(self.game.player_y, 0.0)
        self.assertEqual(self.game.lives, 3)
        self.assertEqual(self.game.score, 0)
        self.assertEqual(self.game.checkpoint_score, 0)
        self.assertFalse(self.game.game_over)
        self.assertEqual(len(self.game.aliens), 6)
        self.assertNotIn("bunkers", self.game.get_state())

    def test_move_bounds(self):
        for _ in range(10):
            self.game.move_player("WEST")
        self.assertEqual(self.game.player_x, 0.0)

        for _ in range(20):
            self.game.move_player("EAST")
        self.assertEqual(self.game.player_x, 10.0)

    def test_shoot_cooldown(self):
        self.game.shoot_laser()
        self.assertEqual(len(self.game.lasers), 1)

        self.game.shoot_laser()
        self.assertEqual(len(self.game.lasers), 1)

        self.game.update(0.6)
        self.game.shoot_laser()
        self.assertEqual(len(self.game.lasers), 2)

    def test_laser_alien_collision(self):
        self.game.lasers = [Laser(x=5.0, y=7.5)]

        for i, alien in enumerate(self.game.aliens):
            if i not in (0, 2):
                alien.active = False
            else:
                alien.active = True
                alien.amp_x = 0.0
                alien.amp_y = 0.0

        self.game.aliens[2].base_x = 5.0
        self.game.aliens[2].base_y = 8.3

        self.game.update(0.1)

        self.assertFalse(self.game.aliens[2].active)
        self.assertEqual(self.game.score, 10)
        self.assertEqual(len(self.game.lasers), 0)

    def test_diving_hit_death(self):
        self.game.score = 50
        self.game.checkpoint_score = 50

        alien = self.game.aliens[0]
        alien.active = True
        alien.start_dive(self.game.player_x, speed=5.0)
        alien.x = 5.0
        alien.y = 0.5

        self.game.update(0.1)

        self.assertEqual(self.game.lives, 2)
        self.assertEqual(self.game.score, 50)
        self.assertEqual(self.game.player_x, 5.0)
        self.assertFalse(alien.is_diving)

    def test_diving_miss_penalty(self):
        self.game.score = 30
        self.game.checkpoint_score = 0

        alien = self.game.aliens[0]
        alien.active = True
        alien.start_dive(self.game.player_x, speed=5.0)
        alien.x = 2.0
        alien.y = 0.05

        alien.update(0.05, 0.0)
        self.game.update(0.01)

        self.assertEqual(self.game.score, 20)
        self.assertFalse(alien.is_diving)

    def test_wave_cleared(self):
        for alien in self.game.aliens:
            alien.active = False

        self.game.update(0.1)

        self.assertEqual(self.game.score, 100)
        self.assertEqual(self.game.checkpoint_score, 100)
        self.assertEqual(self.game.wave, 2)
        self.assertEqual(len([a for a in self.game.aliens if a.active]), 8)

    def test_progressive_wave_alien_counts(self):
        expected = {1: 6, 2: 8, 3: 10, 4: 12, 5: 12, 6: 15, 7: 15, 8: 18, 9: 18, 10: 20, 12: 20}
        for wave_num, count in expected.items():
            self.game.wave = wave_num
            self.game._init_aliens()
            self.assertEqual(len(self.game.aliens), count, f"Wave {wave_num} count mismatch")

    def test_staged_wave_difficulty_unlocks(self):
        # Waves 1-2: only normal aliens, 1 diver max, 0 burst prob, 0 enemy lasers
        for wave_num in (1, 2):
            self.game.wave = wave_num
            self.game._init_aliens()
            self.assertTrue(all(a.alien_type == "normal" for a in self.game.aliens))
            self.assertEqual(self.game.max_divers(), 1)
            self.assertEqual(self.game.burst_dive_prob(), 0.0)
            self.assertEqual(self.game.max_enemy_lasers(), 0)
            self.game.time_since_last_enemy_shoot = 10.0
            self.game.update(0.05)
            self.assertEqual(len(self.game.enemy_lasers), 0)

        # Wave 3: unlocks enemy shooting (max 1), burst still 0 before Wave 10
        self.game.wave = 3
        self.game._init_aliens()
        self.assertTrue(all(a.alien_type == "normal" for a in self.game.aliens))
        self.assertEqual(self.game.burst_dive_prob(), 0.0)
        self.assertEqual(self.game.max_enemy_lasers(), 1)
        self.game.time_since_last_enemy_shoot = 10.0
        self.game.update(0.05)
        self.assertEqual(len(self.game.enemy_lasers), 1)

        # Wave 5: unlocks armored (2 HP), still no fast aliens, burst still 0
        self.game.wave = 5
        self.game._init_aliens()
        types_w5 = {a.alien_type for a in self.game.aliens}
        self.assertIn("armored", types_w5)
        self.assertNotIn("fast", types_w5)
        self.assertEqual(self.game.burst_dive_prob(), 0.0)

        # Wave 7: unlocks fast (1.5x speed), burst still 0 until Wave 10
        self.game.wave = 7
        self.game._init_aliens()
        types_w7 = {a.alien_type for a in self.game.aliens}
        self.assertIn("armored", types_w7)
        self.assertIn("fast", types_w7)
        self.assertEqual(self.game.burst_dive_prob(), 0.0)

        # Wave 10: unlocks coordinated burst dives and caps squad at 20
        self.game.wave = 10
        self.game._init_aliens()
        self.assertEqual(len(self.game.aliens), 20)
        self.assertGreater(self.game.burst_dive_prob(), 0.0)

    def test_fast_alien_speed_multiplier(self):
        self.game.wave = 7
        self.game._init_aliens()
        normal_alien = next(a for a in self.game.aliens if a.alien_type == "normal")
        fast_alien = next(a for a in self.game.aliens if a.alien_type == "fast")
        self.assertEqual(normal_alien.speed_mult, 1.0)
        self.assertEqual(fast_alien.speed_mult, 1.5)

        normal_alien.start_dive(5.0, speed=8.0)
        fast_alien.start_dive(5.0, speed=8.0)
        self.assertAlmostEqual(normal_alien.dive_speed, 8.0)
        self.assertAlmostEqual(fast_alien.dive_speed, 12.0)

        normal_alien.reset_dive()
        fast_alien.reset_dive()
        normal_alien.base_x, fast_alien.base_x = 5.0, 5.0
        normal_alien.base_y, fast_alien.base_y = 8.0, 8.0
        normal_alien.phase, fast_alien.phase = 0.0, 0.0
        normal_alien.freq, fast_alien.freq = 1.0, 1.0
        normal_alien.update(0.1, time_elapsed=1.0, difficulty_scale=1.0)
        fast_alien.update(0.1, time_elapsed=1.0, difficulty_scale=1.0)
        self.assertNotAlmostEqual(normal_alien.x, fast_alien.x)

    def test_armored_alien_two_hits_and_points(self):
        self.game.wave = 5
        self.game._init_aliens()
        armored = next(a for a in self.game.aliens if a.alien_type == "armored")
        self.assertEqual(armored.hp, 2)

        for a in self.game.aliens:
            a.amp_x = 0.0
            a.amp_y = 0.0
            if a is not armored:
                a.active = False
        other = next(a for a in self.game.aliens if a is not armored)
        other.active = True
        other.base_x = 0.0
        other.base_y = 9.5

        armored.base_x = 5.0
        armored.base_y = 8.3
        self.game.lasers = [Laser(x=5.0, y=7.5)]
        self.game.update(0.1)

        self.assertTrue(armored.active)
        self.assertEqual(armored.hp, 1)
        self.assertEqual(self.game.score, 10)

        self.game.lasers = [Laser(x=5.0, y=7.5)]
        self.game.update(0.1)
        self.assertFalse(armored.active)
        self.assertEqual(armored.hp, 0)
        self.assertEqual(self.game.score, 30)

    def test_burst_dive_probability_scales_and_launches_second_diver(self):
        game = SpaceInvaders(seed=42)
        game.wave = 10
        game._init_aliens()
        game.pending_burst_timer = 0.05
        game.aliens[0].start_dive(game.player_x, speed=6.5)
        game.update(0.1)
        divers = sum(1 for a in game.aliens if a.active and a.is_diving)
        self.assertEqual(divers, 2)

    def test_enemy_laser_interception_and_player_collision(self):
        # Player laser vs Enemy laser cancels both (+5 pts)
        self.game.lasers = [Laser(x=5.0, y=5.0, speed=8.0)]
        self.game.enemy_lasers = [EnemyLaser(x=5.0, y=5.2, speed=-5.5)]
        self.game.update(0.01)
        self.assertEqual(len(self.game.lasers), 0)
        self.assertEqual(len(self.game.enemy_lasers), 0)
        self.assertEqual(self.game.score, 5)

        # Enemy laser hitting player costs a life
        self.game.enemy_lasers = [EnemyLaser(x=self.game.player_x, y=0.2, speed=-5.5)]
        self.game.update(0.01)
        self.assertEqual(self.game.lives, 2)

    def test_ufo_movement_and_kill_bonus(self):
        self.game.ufo = UFO(x=5.0, y=9.8, vx=3.2)
        self.game.lasers = [Laser(x=5.0, y=9.2, speed=8.0)]
        self.game.update(0.05)

        self.assertIsNone(self.game.ufo)
        self.assertEqual(self.game.ufos_destroyed, 1)
        self.assertEqual(self.game.score, UFO_BONUS_SCORE)

        ufo = UFO(x=11.5, y=9.8, vx=3.2)
        ufo.update(0.1, 11)
        self.assertFalse(ufo.active)

    def test_ufo_spawns_once_every_two_waves(self):
        game = SpaceInvaders(seed=42)

        # Wave 1 (odd): no UFO should spawn even after waiting a long time
        for _ in range(250):
            game.aliens[0].is_diving = False
            game.update(0.1)
            game.lives = 3
            game.game_over = False
            self.assertIsNone(game.ufo)

        # Clear Wave 1 -> Wave 2 (even): exactly one UFO should spawn
        for a in game.aliens:
            a.active = False
        game.update(0.01)
        self.assertEqual(game.wave, 2)

        spawned_count = 0
        for _ in range(300):
            for a in game.aliens:
                a.is_diving = False
            game.update(0.1)
            if game.ufo is not None:
                spawned_count += 1
                # Destroy/remove UFO immediately to ensure it cannot respawn on the same wave
                game.ufo = None
        self.assertEqual(spawned_count, 1)

        # Clear Wave 2 -> Wave 3 (odd): no UFO should spawn
        for a in game.aliens:
            a.active = False
        game.update(0.01)
        self.assertEqual(game.wave, 3)

        for _ in range(200):
            for a in game.aliens:
                a.is_diving = False
            game.enemy_lasers = []
            game.update(0.1)
            self.assertIsNone(game.ufo)

        # Clear Wave 3 -> Wave 4 (even): one UFO should spawn again
        for a in game.aliens:
            a.active = False
        game.update(0.01)
        self.assertEqual(game.wave, 4)

        spawned_wave_4 = 0
        for _ in range(200):
            for a in game.aliens:
                a.is_diving = False
            game.enemy_lasers = []
            game.update(0.1)
            if game.ufo is not None:
                spawned_wave_4 += 1
                game.ufo = None
        self.assertEqual(spawned_wave_4, 1)

    def test_valid_actions(self):
        state = self.game.get_state()
        self.assertIn("valid_actions", state)
        self.assertEqual(len(state["valid_actions"]), 3)
        self.assertIn({"action": "move", "direction": "WEST"}, state["valid_actions"])
        self.assertIn({"action": "move", "direction": "EAST"}, state["valid_actions"])
        self.assertIn({"action": "shoot"}, state["valid_actions"])

        for _ in range(10):
            self.game.move_player("WEST")
        state = self.game.get_state()
        self.assertNotIn({"action": "move", "direction": "WEST"}, state["valid_actions"])
        self.assertIn({"action": "move", "direction": "EAST"}, state["valid_actions"])

        for _ in range(20):
            self.game.move_player("EAST")
        state = self.game.get_state()
        self.assertNotIn({"action": "move", "direction": "EAST"}, state["valid_actions"])
        self.assertIn({"action": "move", "direction": "WEST"}, state["valid_actions"])

        self.game.shoot_laser()
        state = self.game.get_state()
        self.assertNotIn({"action": "shoot"}, state["valid_actions"])

        self.game.game_over = True
        state = self.game.get_state()
        self.assertEqual(state["valid_actions"], [])

    def test_feature_dimensions_and_bounds(self):
        self.assertEqual(OBS_DIM, 63)
        self.assertEqual(LEGACY_OBS_DIM, 44)
        state = self.game.get_state()
        feats = extract_features(state)
        legacy = extract_legacy_features(state)
        self.assertEqual(feats.shape, (63,))
        self.assertEqual(legacy.shape, (44,))
        self.assertTrue((feats >= -1.0).all() and (feats <= 1.0).all())

        action_id = select_scripted_action(state)
        self.assertIn(action_id, (0, 1, 2, 3))

    def test_difficulty_scaling(self):
        self.game.score = 200
        self.game.update(0.1)

        alien = self.game.aliens[0]
        alien.active = True
        alien.is_diving = False
        alien.base_x = 5.0
        alien.base_y = 5.0
        alien.update(dt=0.1, time_elapsed=1.0, base_shift_x=0.0, player_x=5.0, difficulty_scale=1.0)
        x_1 = alien.x

        alien.x = 5.0
        alien.y = 5.0
        alien.update(dt=0.1, time_elapsed=1.0, base_shift_x=0.0, player_x=5.0, difficulty_scale=2.0)
        x_2 = alien.x

        self.assertNotEqual(x_1, x_2)

    def test_predictive_interception(self):
        alien = self.game.aliens[0]
        alien.active = True
        alien.x = 2.0
        alien.y = 10.0
        alien.start_dive(player_x=8.0, speed=10.0)

        alien.update(dt=0.1, time_elapsed=1.0, base_shift_x=0.0, player_x=8.0, difficulty_scale=1.0)
        self.assertAlmostEqual(alien.x, 2.6)
        self.assertAlmostEqual(alien.y, 9.0)

        alien.update(dt=0.1, time_elapsed=1.1, base_shift_x=0.0, player_x=100.0, difficulty_scale=1.0)
        self.assertAlmostEqual(alien.x, 4.1)

    def _dive_sequence(self, seed):
        game = SpaceInvaders(seed=seed)
        picked = []
        for _ in range(8):
            game.time_since_last_dive = 10.0
            game.update(0.0)
            picked.extend(a.index for a in game.aliens if a.is_diving)
            for a in game.aliens:
                a.reset_dive()
        return picked

    def test_seed_reproducible(self):
        self.assertEqual(self._dive_sequence(7), self._dive_sequence(7))

    def test_seed_replayed_on_reset(self):
        game = SpaceInvaders(seed=3)
        game.time_since_last_dive = 10.0
        game.update(0.0)
        first = [a.index for a in game.aliens if a.is_diving]
        game.reset_game()
        game.time_since_last_dive = 10.0
        game.update(0.0)
        self.assertEqual(first, [a.index for a in game.aliens if a.is_diving])

    def test_no_seed_uses_system_entropy(self):
        self.assertIsNone(SpaceInvaders().seed)
        sequences = {tuple(self._dive_sequence(None)) for _ in range(5)}
        self.assertGreater(len(sequences), 1)

    def test_difficulty_grows_with_wave(self):
        base = (self.game.dive_speed(), self.game.dive_cooldown_now(), self.game.max_divers())
        self.game.wave = 5
        harder = (self.game.dive_speed(), self.game.dive_cooldown_now(), self.game.max_divers())
        self.assertGreater(harder[0], base[0])
        self.assertLess(harder[1], base[1])
        self.assertGreater(harder[2], base[2])

    def test_wave_four_has_three_rows_and_wave_ten_caps_at_twenty(self):
        self.game.wave = 4
        self.game._init_aliens()
        self.assertEqual(len(self.game.aliens), 12)

        self.game.wave = 10
        self.game._init_aliens()
        self.assertEqual(len(self.game.aliens), 20)

        self.game.wave = 15
        self.game._init_aliens()
        self.assertEqual(len(self.game.aliens), 20)

    def test_simultaneous_divers_capped(self):
        for _ in range(10):
            self.game.time_since_last_dive = 10.0
            self.game.update(0.0)
        self.assertEqual(sum(a.is_diving for a in self.game.aliens), self.game.max_divers())


if __name__ == "__main__":
    unittest.main()
