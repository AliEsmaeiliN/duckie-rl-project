import gymnasium as gym
import numpy as np

# Lane-following rewards, selected with --reward-type through REWARDS below. In all of them d is
# the signed offset from the right-lane centre (m), angle the heading error to the lane tangent
# and v the speed (m/s, 0.56 at full throttle). An invalid pose (the simulator's -1000) ends the
# episode with -10 (adp: -20).


class UnifiedReward(gym.RewardWrapper):
    """
    `unf`, the thesis's best reward (SAC + unf drove 100% of the real-robot loops):
      speed     2 * v * dot_dir            ~1.1 at full speed
      centring  -4 * (|d| / 0.2)^2         0.04 at 2 cm, 0.16 at 4 cm, 1.0 at 10 cm
      survival  +1 when moving (> 0.05 m/s), -1 when stopped
    """
    def __init__(self, env, target_offset= -0.02):
        super().__init__(env)
        self.target_offset = 0
        self.wrong_lane_limit = 0.2
        self.max_expected_angle = 30.0

    def reward(self, reward):

        if reward == -1000:
            return -10

        sim = self.env.unwrapped
        try:
            lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
        except Exception:
            return -10.0

        v = sim.speed
        reward_speed = 2.0 * v * lp.dot_dir


        normalized = np.clip(np.abs(lp.dist - self.target_offset) / np.abs(self.wrong_lane_limit), 0.0, 1.0)
        reward_distance = -4 * normalized**2

        reward_survival = 1.0 if v > 0.05 else -1.0

        return reward_speed + reward_distance + reward_survival


class UnifiedAccuracyReward(gym.RewardWrapper):
    """
    `unfa`: unf with the speed term paid only for accurate driving, so lane accuracy and heading
    count for more than speed.

    unf charges only 0.04/step for driving 2 cm off-centre against 1.1/step for full speed, and
    nothing for heading beyond the cos(angle) in its speed term (3% at 15 deg), so the fastest
    line through a curve wins even when it drifts toward the lines. Here the speed term is
    scaled by

        accuracy = exp(-(d / lane_scale)^2) * exp(-(angle / heading_scale)^2)

    which is 1 when centred and aligned. With lane_scale 4 cm (the body reaches the yellow line
    ~3 cm and the white one ~4 cm off-centre) and heading_scale 15 deg, the speed term keeps 78%
    at 2 cm, 37% at 4 cm, 64% at 10 deg and 17% at 20 deg. Slowing down pays when it buys
    accuracy: centred and aligned at 70% speed earns 1.78/step, full speed 2 cm and 10 deg off
    1.51 (unf: 1.78 vs 2.06). Centring, survival and the crash return are unf's, and a centred,
    aligned lap scores as with unf, so the two compare directly.
    """
    def __init__(self, env, k_speed=2.0, lane_scale=0.04, heading_scale_deg=15.0):
        super().__init__(env)
        self.k_speed = k_speed
        self.lane_scale = lane_scale
        self.heading_scale_deg = heading_scale_deg
        self.wrong_lane_limit = 0.2

    def reward(self, reward):
        if reward == -1000:
            return -10.0

        sim = self.env.unwrapped
        try:
            lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
        except Exception:
            return -10.0

        v = sim.speed
        accuracy = np.exp(-(lp.dist / self.lane_scale) ** 2 - (lp.angle_deg / self.heading_scale_deg) ** 2)
        reward_speed = self.k_speed * v * lp.dot_dir * accuracy

        normalized = np.clip(np.abs(lp.dist) / self.wrong_lane_limit, 0.0, 1.0)
        reward_distance = -4 * normalized ** 2

        reward_survival = 1.0 if v > 0.05 else -1.0

        return reward_speed + reward_distance + reward_survival


class UnifiedRewardV1(gym.RewardWrapper):
    """
    `unf1`: unf with a linear centring penalty, -15 * |d| (0.3 at 2 cm, 1.5 at 10 cm).
    """
    def __init__(self, env):
        super().__init__(env)
        self.wrong_lane_limit = -0.2
        self.max_expected_angle = 30.0

    def reward(self, reward):

        if reward == -1000:
            return -10

        sim = self.env.unwrapped
        try:
            lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
        except Exception:
            return -10.0

        v = sim.speed
        reward_speed = 2.0 * v * lp.dot_dir


        reward_distance = -15.0 * np.abs(lp.dist)

        reward_survival = 1.0 if v > 0.05 else -1.0

        return reward_speed + reward_distance + reward_survival


class UnifiedRewardV2(gym.RewardWrapper):
    """
    `unf2`:
      progress  1.5 * v * dot_dir when moving, -0.5 when stopped
      centring  free within 2 cm, then -5 * (1 - exp(-5 e^2)), e = (|d| - 0.02) / 0.2
      heading   -2 * (1 - dot_dir)
      survival  +1
    """
    def __init__(self, env):
        super().__init__(env)
        self.deadzone = 0.02
        self.max_lane_deviation = 0.2

    def reward(self, reward):

        if reward == -1000:
            return -10

        sim = self.env.unwrapped
        try:
            lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
        except Exception:
            return -10.0

        v = sim.speed

        cross_track_error = np.abs(lp.dist)

        reward_progress = 1.5 * v * lp.dot_dir if v > 0.05 else -0.5


        if cross_track_error <= self.deadzone:
            reward_distance = 0.0
        else:
            effective_error = cross_track_error - self.deadzone
            normalized_error = np.clip(effective_error / self.max_lane_deviation, 0.0, 1.0)

            reward_distance = -5.0 * (1.0 - np.exp(-5.0 * (normalized_error ** 2)))

        reward_heading = -2.0 * (1.0 - lp.dot_dir)

        reward_survival = 1.0

        return reward_progress + reward_distance + reward_survival + reward_heading


class UnifiedRewardV3(gym.RewardWrapper):
    """
    `unf3`: progress, cross-track and heading.
      progress     1.5 * v * dot_dir when moving, -0.5 when stopped
      cross-track  free within 2 cm, then -2 * (1 - exp(-4 e^2)), e = (|d| - 0.02) / 0.18
      heading      -4 * (|angle| / 40 deg)^2
      survival     +1 when moving
    """
    def __init__(self, env,
                 k_speed=1.5,
                 k_dist=2.0,
                 k_heading=4.0,
                 deadzone=0.02,
                 max_dev=0.18,
                 max_expected_angle=40.0):
        super().__init__(env)
        self.k_speed   = k_speed
        self.k_dist    = k_dist
        self.k_heading = k_heading
        self.deadzone  = deadzone
        self.max_dev   = max_dev
        self.max_expected_angle = max_expected_angle

    def reward(self, reward):
        if reward == -1000:
            return -10.0

        sim = self.env.unwrapped
        try:
            lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
        except Exception:
            return -10.0

        v = sim.speed

        r_speed = self.k_speed * v * lp.dot_dir if v > 0.05 else -0.5

        eff_err  = max(abs(lp.dist) - self.deadzone, 0.0)
        norm_err = np.clip(eff_err / self.max_dev, 0.0, 1.0)
        r_dist   = -self.k_dist * (1.0 - np.exp(-4.0 * norm_err ** 2))

        norm_angle = np.clip(abs(lp.angle_deg) / self.max_expected_angle, 0.0, 1.0)
        r_heading  = -self.k_heading * norm_angle ** 2

        r_survival = 1.0 if v > 0.05 else 0.0

        return r_speed + r_dist + r_heading + r_survival


class AdaptiveRewardWrapper(gym.RewardWrapper):
    """
    `adp` (the thesis's r1): "race" weights on straights; in and before curves when driving CW,
    "stabilisation" weights with a 5 cm target offset and heavier centring. Speed, alignment,
    centring, heading and a +2 survival term. On the real robot it drove too close to the lane
    edges.
    """
    def __init__(self, env):
        super().__init__(env)
        self.WRONG_LANE_LIMIT = - 0.12

    def reward(self, reward):

        if reward == -1000:
            return -20

        # Get internal simulator state for custom math
        sim = self.env.unwrapped
        pos = sim.cur_pos
        angle = sim.cur_angle
        speed = sim.speed

        try:
            lp = sim.get_lane_pos2(pos, angle)
        except Exception:
            return -10.0


        # Asymmetric Logic
        coords = sim.get_grid_coords(pos) #
        tile = sim._get_tile(*coords) #
        tile_kind = tile["kind"] if tile else ""
        direction = sim.episode_dir

        # Lookahead Logic
        lookahead_dist = 0.1
        dir_vec = np.array([np.cos(angle), 0, -np.sin(angle)]) # Based on get_dir_vec
        lookahead_pos = pos + dir_vec * lookahead_dist

        look_coords = sim.get_grid_coords(lookahead_pos)
        look_tile = sim._get_tile(*look_coords)
        look_kind = look_tile["kind"] if look_tile else ""

        in_curve = "curve" in tile_kind
        approaching_curve = "curve" in look_kind
        in_danger_zone = (direction == "CW") and (approaching_curve or in_curve)



        if in_danger_zone:
            # Special "Stabilization" Values
            speed_coeff = 1.0
            dist_coeff = -15.0
            target_offset = 0.05
            alignment_k = 5.0
        else:
            # "Race Mode" for straights
            speed_coeff = 2.5
            dist_coeff = -10.0
            target_offset = 0.0
            alignment_k = 2.0

        if speed < 0.05:
            reward_speed = -1
        else:
            reward_speed = speed_coeff * speed * lp.dot_dir


        reward_alignment = 0.5 + np.exp(alignment_k * (lp.dot_dir - 1.0)) # tanh like behaviour to add a higher gradint near 1

        if lp.dist < self.WRONG_LANE_LIMIT:
            dist_coeff = -50

        reward_distance = dist_coeff * (lp.dist + target_offset) ** 2

        reward_angle = -0.03 * np.abs(lp.angle_deg)

        reward_survival = 2

        total_reward = reward_speed + reward_alignment + reward_distance + reward_angle  + reward_survival

        return total_reward


# --reward-type -> wrapper. The keys name the runs and checkpoints (sac_vr<key>s<seed>_BEST), so
# keep them stable: add a new key rather than change what an existing one computes.
REWARDS = {
    "unf": UnifiedReward,
    "unfa": UnifiedAccuracyReward,
    "unf1": UnifiedRewardV1,
    "unf2": UnifiedRewardV2,
    "unf3": UnifiedRewardV3,
    "adp": AdaptiveRewardWrapper,
}


class DtRewardWrapper(gym.RewardWrapper):
    """Legacy: clips the invalid-pose -1000 to -15. Not in REWARDS."""
    def __init__(self, env):
        super().__init__(env)

    def reward(self, reward):
        if reward == -1000:
            reward = -15.0

        return reward


class AdditiveJerkPenalty(gym.Wrapper):
    """
    Penalizes large changes between consecutive actions.
    Can be stacked on top of any existing RewardWrapper.
    """
    def __init__(self, env, v_jerk_coeff=-0.5, omega_jerk_coeff=-6):
        super().__init__(env)
        self.v_jerk_coeff = v_jerk_coeff
        self.omega_jerk_coeff = omega_jerk_coeff
        self.prev_action = np.zeros(env.action_space.shape)

    def step(self, action):

        v_curr, omega_curr = action
        v_prev, omega_prev = self.prev_action

        v_diff = np.abs(v_curr - v_prev)
        omega_diff = np.abs(omega_curr - omega_prev)

        jerk_penalty = (self.v_jerk_coeff * v_diff**2) + (self.omega_jerk_coeff * omega_diff**2)

        self.prev_action = action.copy()

        obs, reward, done, truncated, info = self.env.step(action)

        total_reward = reward + jerk_penalty

        return obs, total_reward, done, truncated, info

    def reset(self, **kwargs):

        self.prev_action = np.zeros(self.env.action_space.shape)
        return self.env.reset(**kwargs)


def compute_hybrid_eval_reward(sim, current_action, prev_action, return_components=False):
    """
    Hybrid Evaluation Matrix for Checkpoint Selection.
    Prioritizes Task Success (Progress + Survival) with a linear penalty landscape,
    using control smoothness strictly as a minor tie-breaker.
    """
    CATASTROPHIC_PENALTY = -2.0

    try:
        lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
        cte         = lp.dist
        dot_dir     = lp.dot_dir
        angle_deg   = lp.angle_deg
    except Exception:
        if return_components:
            return CATASTROPHIC_PENALTY, 0.0, 0.0, 0.0, 0.0
        return CATASTROPHIC_PENALTY

    max_achievable_speed = sim.robot_speed * 0.8
    normalized_speed = np.clip(sim.speed / max_achievable_speed, 0.0, 1.0)
    r_progress = normalized_speed * max(0.0, dot_dir)

    max_deviation = 0.20
    r_lane = 1.0 - np.clip(np.abs(cte) / max_deviation, 0.0, 1.0)

    max_expected_angle = 45.0
    r_heading = 1.0 - np.clip(np.abs(angle_deg) / max_expected_angle, 0.0, 1.0)

    delta_omega = current_action[1] - prev_action[1]
    max_delta_omega = 2.0
    r_smoothness = -(delta_omega / max_delta_omega) ** 2

    w_progress   = 0.45
    w_lane       = 0.30
    w_heading    = 0.15
    w_smoothness = 0.10

    total_score = (
        (w_progress * r_progress) +
        (w_lane * r_lane) +
        (w_heading * r_heading) +
        (w_smoothness * r_smoothness)
    )

    if return_components:
        return total_score, r_progress, r_lane, r_heading, r_smoothness
    return total_score
