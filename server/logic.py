__author__ = "Mário Antunes"
__version__ = "1.0.0"
__email__ = "mario.antunes@ua.pt"
__status__ = "Development"

import math
from typing import Any

import numpy as np

# Difficulty tuning (all values grow with the wave number and the score).
BASE_DIVE_SPEED = 6.5
MAX_DIVE_SPEED = 13.0
BASE_DIVE_COOLDOWN = 3.4
MIN_DIVE_COOLDOWN = 1.3
MAX_SIMULTANEOUS_DIVERS = 3

BASE_ENEMY_SHOOT_COOLDOWN = 4.0
MIN_ENEMY_SHOOT_COOLDOWN = 1.6
ENEMY_LASER_SPEED = -4.5

UFO_BONUS_SCORE = 75
UFO_WAVE_INTERVAL = 2
UFO_MIN_DELAY = 3.0
UFO_MAX_DELAY = 7.0
UFO_SPEED = 3.2
UFO_Y = 9.8

ALIEN_ARCHETYPES: dict[str, tuple[int, float, int]] = {
    # type: (max_hp, speed_mult, kill_points)
    "normal": (1, 1.0, 10),
    "fast": (1, 1.5, 20),
    "armored": (2, 0.9, 20),  # +10 on armor break +20 on kill = 30 total
}


class Laser:
    """Player laser projectile moving upward."""

    def __init__(self, x: float, y: float, speed: float = 8.0):
        self.x = x
        self.y = y
        self.speed = speed
        self.active = True

    def update(self, dt: float):
        self.y += self.speed * dt

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "speed": self.speed,
            "active": self.active,
        }


class EnemyLaser:
    """Enemy plasma bolt moving downward toward the player."""

    def __init__(self, x: float, y: float, speed: float = ENEMY_LASER_SPEED):
        self.x = x
        self.y = y
        self.speed = speed
        self.active = True

    def update(self, dt: float):
        self.y += self.speed * dt

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "speed": self.speed,
            "active": self.active,
        }


class UFO:
    """Classic mystery bonus saucer crossing the top of the screen."""

    def __init__(self, x: float, y: float = UFO_Y, vx: float = UFO_SPEED):
        self.x = x
        self.y = y
        self.vx = vx
        self.points = UFO_BONUS_SCORE
        self.active = True

    def update(self, dt: float, width: int):
        self.x += self.vx * dt
        if (self.vx > 0 and self.x > width + 0.6) or (self.vx < 0 and self.x < -0.6):
            self.active = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "vx": self.vx,
            "points": self.points,
            "active": self.active,
        }


class Alien:
    """Enemy invader with archetype-specific HP, speed multiplier, and dive tracking."""

    def __init__(self, index: int, base_x: float, base_y: float, alien_type: str = "normal"):
        self.index = index
        self.base_x = base_x
        self.base_y = base_y
        self.alien_type = alien_type if alien_type in ALIEN_ARCHETYPES else "normal"

        max_hp, speed_mult, kill_points = ALIEN_ARCHETYPES[self.alien_type]
        self.max_hp = max_hp
        self.hp = max_hp
        self.speed_mult = speed_mult
        self.kill_points = kill_points

        # Desynchronized horizontal figure-8 amplitudes, frequency and phase
        self.amp_x = 0.8 + 0.1 * (index % 3)
        self.amp_y = 0.5 + 0.05 * (index % 2)
        self.freq = 1.0 + 0.15 * (index % 4)
        self.phase = (2.0 * math.pi / 10.0) * index

        # Dynamic float positions
        self.x = base_x
        self.y = base_y

        # Diving state variables
        self.is_diving = False
        self.target_x = 0.0
        self.dive_speed = 5.0

        self.active = True

    def update(
        self,
        dt: float,
        time_elapsed: float,
        base_shift_x: float = 0.0,
        player_x: float | None = None,
        difficulty_scale: float = 1.0,
    ):
        if not self.active:
            return

        if not self.is_diving:
            # Figure-8 parametric motion + global shift (fast elites oscillate 1.5x faster)
            effective_scale = difficulty_scale * self.speed_mult
            self.x = (self.base_x + base_shift_x) + self.amp_x * math.sin(
                self.freq * effective_scale * time_elapsed + self.phase
            )
            self.y = self.base_y + self.amp_y * math.sin(
                2.0 * self.freq * effective_scale * time_elapsed + self.phase
            )
        else:
            # Homing tracking: if the alien is above y = 3.0, track the player's current x position
            if player_x is not None and self.y > 3.0:
                self.target_x = player_x

            # Constant downward speed
            vy = -self.dive_speed

            # Predictive Interception: Calculate horizontal velocity needed to hit target at y=0
            time_to_ground = max(0.1, self.y / self.dive_speed)
            vx = (self.target_x - self.x) / time_to_ground

            # Cap horizontal speed to 1.5x dive speed to prevent teleporting
            max_vx = self.dive_speed * 1.5
            vx = max(-max_vx, min(max_vx, vx))

            self.x += vx * dt
            self.y += vy * dt

    def start_dive(self, player_x: float, speed: float = 8.0):
        self.is_diving = True
        self.target_x = player_x
        self.dive_speed = speed * self.speed_mult

    def reset_dive(self):
        self.is_diving = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "x": self.x,
            "y": self.y,
            "is_diving": self.is_diving,
            "active": self.active,
            "alien_type": self.alien_type,
            "hp": self.hp,
            "max_hp": self.max_hp,
            "speed_mult": self.speed_mult,
        }


class SpaceInvaders:
    def __init__(self, width: int = 11, height: int = 11, fps: int = 30, seed: int | None = None):
        """Creates a game.

        Args:
            width: Number of columns.
            height: Number of rows.
            fps: Frames per second used by the server loop.
            seed: Seed of the numpy random generator. ``None`` draws the seed
                from the operating system entropy, so every game differs. With
                a seed, every reset replays the same alien dive sequence.
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.seed = seed
        self.high_score = 0
        self.reset_game()

    def reset_game(self):
        self.rng = np.random.default_rng(self.seed)
        self.wave = 1
        self.player_x: float = float(self.width // 2)
        self.player_y: float = 0.0
        self.lives = 3
        self.score = 0
        self.checkpoint_score = 0
        self.game_over = False

        self.aliens: list[Alien] = []
        self.lasers: list[Laser] = []
        self.enemy_lasers: list[EnemyLaser] = []
        self.ufo: UFO | None = None
        self.ufos_destroyed = 0
        self.ufo_spawned_this_wave = False

        self.time_elapsed = 0.0
        self.dive_cooldown = BASE_DIVE_COOLDOWN
        self.time_since_last_dive = 0.0
        self.pending_burst_timer = 0.0
        self._last_diver_x = float(self.width // 2)

        self.shoot_cooldown = 0.5
        self.time_since_last_shoot = self.shoot_cooldown
        self.time_since_last_enemy_shoot = 0.0
        self.time_until_ufo = float(self.rng.uniform(UFO_MIN_DELAY, UFO_MAX_DELAY))

        self._init_aliens()

    def _wave_layout(self) -> tuple[list[float], list[float]]:
        """Returns (rows, columns) for the current wave (6 up to 20 max at Wave 10+)."""
        if self.wave == 1:
            return [8.2, 9.2], [3.0, 5.0, 7.0]
        if self.wave == 2:
            return [8.2, 9.2], [round(float(x), 3) for x in np.linspace(2.5, 7.5, 4)]
        if self.wave == 3:
            return [8.2, 9.2], [2.0, 3.5, 5.0, 6.5, 8.0]
        if self.wave in (4, 5):
            return [7.2, 8.2, 9.2], [round(float(x), 3) for x in np.linspace(2.5, 7.5, 4)]
        if self.wave in (6, 7):
            return [7.2, 8.2, 9.2], [2.0, 3.5, 5.0, 6.5, 8.0]
        if self.wave in (8, 9):
            return [7.2, 8.2, 9.2], [round(float(x), 3) for x in np.linspace(1.75, 8.25, 6)]
        return [6.4, 7.4, 8.4, 9.4], [2.0, 3.5, 5.0, 6.5, 8.0]

    def _alien_type_for_slot(self, row_idx: int, num_rows: int, col_idx: int, num_cols: int) -> str:
        """Staged difficulty unlocks: normal (W1-4), armored 2HP (W5+), fast 1.5x (W7+)."""
        if self.wave < 5:
            return "normal"

        if self.wave < 7:
            if row_idx == num_rows - 1 and col_idx in (1, num_cols - 2):
                return "armored"
            return "normal"

        if self.wave < 10:
            if row_idx == num_rows - 1 and col_idx in (1, num_cols - 2):
                return "armored"
            if row_idx == 1 and col_idx in (0, num_cols - 1):
                return "fast"
            return "normal"

        # Wave 10+: modest elite mix (3 armored + 2 fast on top, 2 fast + 1 armored on row 2)
        if row_idx == num_rows - 1:
            return "armored" if col_idx % 2 == 0 else "fast"
        if row_idx == 2:
            if col_idx in (0, num_cols - 1):
                return "fast"
            if col_idx == num_cols // 2:
                return "armored"
        return "normal"

    def _init_aliens(self):
        self.aliens = []
        rows, columns = self._wave_layout()

        index = 0
        for row_idx, y_base in enumerate(rows):
            for col_idx, x_base in enumerate(columns):
                alien_type = self._alien_type_for_slot(row_idx, len(rows), col_idx, len(columns))
                self.aliens.append(Alien(index, x_base, y_base, alien_type=alien_type))
                index += 1

    def dive_speed(self) -> float:
        """Speed of newly diving aliens: grows gently with score and wave."""
        return min(MAX_DIVE_SPEED, BASE_DIVE_SPEED + 0.002 * self.score + 0.4 * (self.wave - 1))

    def dive_cooldown_now(self) -> float:
        """Seconds between dives: shrinks gently with score and wave."""
        return max(MIN_DIVE_COOLDOWN, self.dive_cooldown - 0.001 * self.score - 0.16 * (self.wave - 1))

    def max_divers(self) -> int:
        """Aliens allowed to dive at the same time: W1-3=1, W4-6=2, W7+=3."""
        return min(MAX_SIMULTANEOUS_DIVERS, 1 + (self.wave - 1) // 3)

    def burst_dive_prob(self) -> float:
        """Probability that a dive triggers a rapid staggered second dive (unlocked at Wave 10)."""
        if self.wave < 10:
            return 0.0
        return min(0.60, 0.12 * (self.wave - 9))

    def enemy_shoot_cooldown_now(self) -> float:
        """Seconds between enemy formation shots (unlocked at Wave 3)."""
        return max(
            MIN_ENEMY_SHOOT_COOLDOWN,
            BASE_ENEMY_SHOOT_COOLDOWN - 0.18 * max(0, self.wave - 3) - 0.0005 * self.score,
        )

    def max_enemy_lasers(self) -> int:
        """Maximum concurrent enemy projectiles in flight (0 before Wave 3, up to 3)."""
        if self.wave < 3:
            return 0
        return min(3, 1 + (self.wave - 3) // 3)

    def move_player(self, direction: str):
        if self.game_over:
            return

        if direction == "WEST":
            if self.player_x > 0.0:
                self.player_x -= 1.0
        elif direction == "EAST" and self.player_x < self.width - 1.0:
            self.player_x += 1.0

    def shoot_laser(self):
        if self.game_over:
            return

        if self.time_since_last_shoot >= self.shoot_cooldown:
            # Firing laser from the player's front
            self.lasers.append(Laser(self.player_x, 1.0, speed=8.0))
            self.time_since_last_shoot = 0.0

    def _die(self):
        self.lives -= 1
        self.score = self.checkpoint_score
        self.player_x = float(self.width // 2)
        self.lasers = []
        self.enemy_lasers = []
        self.pending_burst_timer = 0.0

        # Reset any diving alien
        for alien in self.aliens:
            alien.reset_dive()

        if self.lives <= 0:
            self.game_over = True

    def _pick_burst_diver(self, available_aliens: list[Alien]) -> Alien:
        """Prefers an alien on the opposite horizontal side of the last diver for pincer attacks."""
        last_side = self._last_diver_x - self.player_x
        opposite = [
            a
            for a in available_aliens
            if (a.x - self.player_x) * last_side <= 0.0 and abs(a.x - self._last_diver_x) > 1.0
        ]
        pool = opposite if opposite else available_aliens
        return pool[int(self.rng.integers(len(pool)))]

    def _schedule_enemy_shot(self):
        """Fires a projectile from the lowest active non-diving alien in a column."""
        if len(self.enemy_lasers) >= self.max_enemy_lasers():
            return

        bottom_by_col: dict[int, Alien] = {}
        for alien in self.aliens:
            if not alien.active or alien.is_diving:
                continue
            col_key = round(alien.base_x * 2.0)
            prev = bottom_by_col.get(col_key)
            if prev is None or alien.base_y < prev.base_y:
                bottom_by_col[col_key] = alien

        candidates = list(bottom_by_col.values())
        if not candidates:
            return

        if float(self.rng.random()) < 0.4:
            shooter = min(candidates, key=lambda a: abs(a.x - self.player_x))
        else:
            shooter = candidates[int(self.rng.integers(len(candidates)))]

        self.enemy_lasers.append(EnemyLaser(shooter.x, shooter.y - 0.4, speed=ENEMY_LASER_SPEED))

    def _spawn_ufo(self):
        from_left = int(self.rng.integers(2)) == 0
        start_x = -0.4 if from_left else float(self.width) - 0.6
        vx = UFO_SPEED if from_left else -UFO_SPEED
        self.ufo = UFO(start_x, UFO_Y, vx)
        self.ufo_spawned_this_wave = True

    def update(self, dt: float):
        if self.game_over:
            return

        self.time_elapsed += dt
        self.time_since_last_shoot += dt
        self.time_since_last_dive += dt

        # 1. Update Lasers (Player & Enemy) and UFO
        active_lasers: list[Laser] = []
        for laser in self.lasers:
            laser.update(dt)
            if laser.y < self.height:
                active_lasers.append(laser)
        self.lasers = active_lasers

        active_enemy_lasers: list[EnemyLaser] = []
        for elaser in self.enemy_lasers:
            elaser.update(dt)
            if elaser.y >= -0.3:
                active_enemy_lasers.append(elaser)
        self.enemy_lasers = active_enemy_lasers

        if self.ufo is not None:
            self.ufo.update(dt, self.width)
            if not self.ufo.active:
                self.ufo = None

        # 2. Update Aliens
        current_dive_speed = self.dive_speed()
        difficulty_scale = current_dive_speed / BASE_DIVE_SPEED

        sweep_offset = 1.5 * math.sin(1.2 * difficulty_scale * self.time_elapsed)
        for alien in self.aliens:
            alien.update(
                dt,
                self.time_elapsed,
                base_shift_x=sweep_offset,
                player_x=self.player_x,
                difficulty_scale=difficulty_scale,
            )

        # 3. Schedule Alien Dives (including wave-scaled rapid burst double dives from W3+)
        if self.pending_burst_timer > 0.0 and dt > 0.0:
            self.pending_burst_timer -= dt
            if self.pending_burst_timer <= 0.0:
                self.pending_burst_timer = 0.0
                divers = sum(1 for a in self.aliens if a.active and a.is_diving)
                available_aliens = [a for a in self.aliens if a.active and not a.is_diving]
                if available_aliens and divers < self.max_divers():
                    burst_alien = self._pick_burst_diver(available_aliens)
                    burst_alien.start_dive(self.player_x, speed=current_dive_speed)

        if self.time_since_last_dive >= self.dive_cooldown_now():
            divers = sum(1 for a in self.aliens if a.active and a.is_diving)
            available_aliens = [a for a in self.aliens if a.active and not a.is_diving]
            if available_aliens and divers < self.max_divers():
                diving_alien = available_aliens[int(self.rng.integers(len(available_aliens)))]
                diving_alien.start_dive(self.player_x, speed=current_dive_speed)
                self._last_diver_x = diving_alien.x
                if (
                    dt > 0.0
                    and (divers + 1) < self.max_divers()
                    and self.pending_burst_timer <= 0.0
                    and float(self.rng.random()) < self.burst_dive_prob()
                ):
                    self.pending_burst_timer = float(self.rng.uniform(0.18, 0.42))
            self.time_since_last_dive = 0.0

        # 3b. Enemy Formation Shots (Wave 3+) and UFO Spawns (skipped when dt == 0.0)
        if dt > 0.0:
            if self.wave >= 3:
                self.time_since_last_enemy_shoot += dt
                if self.time_since_last_enemy_shoot >= self.enemy_shoot_cooldown_now():
                    self._schedule_enemy_shot()
                    self.time_since_last_enemy_shoot = 0.0

            if (
                self.wave % UFO_WAVE_INTERVAL == 0
                and not self.ufo_spawned_this_wave
                and self.ufo is None
            ):
                self.time_until_ufo -= dt
                if self.time_until_ufo <= 0.0:
                    self._spawn_ufo()

        # 4a. Check Player Laser vs Enemy Laser Interception
        if self.lasers and self.enemy_lasers:
            for laser in self.lasers:
                if not laser.active:
                    continue
                for elaser in self.enemy_lasers:
                    if not elaser.active:
                        continue
                    dist = math.hypot(laser.x - elaser.x, laser.y - elaser.y)
                    if dist < 0.45:
                        laser.active = False
                        elaser.active = False
                        self.score += 5
                        self.high_score = max(self.high_score, self.score)
                        break
            self.lasers = [las for las in self.lasers if las.active]
            self.enemy_lasers = [elas for elas in self.enemy_lasers if elas.active]

        # 4b. Check Player Laser vs Mystery UFO
        if self.ufo is not None and self.ufo.active and self.lasers:
            for laser in self.lasers:
                if not laser.active:
                    continue
                if math.hypot(laser.x - self.ufo.x, laser.y - self.ufo.y) < 0.85:
                    laser.active = False
                    self.score += self.ufo.points
                    self.high_score = max(self.high_score, self.score)
                    self.ufos_destroyed += 1
                    self.ufo.active = False
                    self.ufo = None
                    break
            self.lasers = [las for las in self.lasers if las.active]

        # 4c. Check Laser-Alien Collisions (Distance < 0.8) using numpy
        if self.lasers and self.aliens:
            active_aliens = [a for a in self.aliens if a.active]
            if active_aliens:
                laser_coords = np.array([[las.x, las.y] for las in self.lasers])
                alien_coords = np.array([[a.x, a.y] for a in active_aliens])

                diff = laser_coords[:, np.newaxis, :] - alien_coords[np.newaxis, :, :]
                dists = np.sqrt(np.sum(diff**2, axis=-1))

                collisions = dists < 0.8
                laser_hit_idx, alien_hit_idx = np.where(collisions)

                hit_lasers = set()
                hit_aliens = set()
                for l_idx, a_idx in zip(laser_hit_idx, alien_hit_idx):
                    if l_idx not in hit_lasers and a_idx not in hit_aliens:
                        alien = active_aliens[a_idx]
                        self.lasers[l_idx].active = False
                        hit_lasers.add(l_idx)
                        hit_aliens.add(a_idx)

                        alien.hp -= 1
                        if alien.hp <= 0:
                            alien.active = False
                            alien.is_diving = False
                            self.score += alien.kill_points
                        else:
                            # Armor cracked on multi-HP alien
                            self.score += 10
                        self.high_score = max(self.high_score, self.score)
                self.lasers = [las for las in self.lasers if las.active]

        # 5a. Check Alien-Player Collisions (Distance < 0.8) and Alien-Bottom Misses using numpy
        diving_aliens = [a for a in self.aliens if a.active and a.is_diving]
        if diving_aliens:
            alien_coords = np.array([[a.x, a.y] for a in diving_aliens])
            player_coord = np.array([self.player_x, self.player_y])

            dists = np.sqrt(np.sum((alien_coords - player_coord) ** 2, axis=-1))
            if np.any(dists < 0.8):
                self._die()
                return

            for alien in diving_aliens:
                if alien.y <= 0.0:
                    alien.reset_dive()
                    self.score = max(self.checkpoint_score, self.score - 10)

        # 5b. Check EnemyLaser vs Player Collision
        if self.enemy_lasers:
            for elaser in self.enemy_lasers:
                if math.hypot(elaser.x - self.player_x, elaser.y - self.player_y) < 0.65:
                    self._die()
                    return

        # 6. Check Wave Cleared
        active_count = len([a for a in self.aliens if a.active])
        if active_count == 0:
            self.score += 100
            self.high_score = max(self.high_score, self.score)
            self.checkpoint_score = self.score
            self.enemy_lasers = []
            self.pending_burst_timer = 0.0
            self.time_since_last_enemy_shoot = 0.0
            # Respawn a harder wave
            self.wave += 1
            self.ufo_spawned_this_wave = False
            if self.wave % UFO_WAVE_INTERVAL == 0:
                self.time_until_ufo = float(self.rng.uniform(UFO_MIN_DELAY, UFO_MAX_DELAY))
            self._init_aliens()

    def get_state(self) -> dict[str, Any]:
        valid_actions = []
        if not self.game_over:
            if self.player_x > 0.0:
                valid_actions.append({"action": "move", "direction": "WEST"})
            if self.player_x < self.width - 1.0:
                valid_actions.append({"action": "move", "direction": "EAST"})
            if self.time_since_last_shoot >= self.shoot_cooldown:
                valid_actions.append({"action": "shoot"})

        return {
            "width": self.width,
            "height": self.height,
            "player_x": self.player_x,
            "player_y": self.player_y,
            "lives": self.lives,
            "wave": self.wave,
            "score": self.score,
            "high_score": self.high_score,
            "game_over": self.game_over,
            "lasers": [las.to_dict() for las in self.lasers],
            "enemy_lasers": [elas.to_dict() for elas in self.enemy_lasers],
            "ufo": self.ufo.to_dict() if (self.ufo is not None and self.ufo.active) else None,
            "ufos_destroyed": self.ufos_destroyed,
            "aliens": [a.to_dict() for a in self.aliens if a.active],
            "valid_actions": valid_actions,
        }
