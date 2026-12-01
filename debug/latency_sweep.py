"""
Latency robustness of trained actors.

Runs each checkpoint in DuckieOvalEnv with a fixed actuation delay and reports how lane
following degrades as the delay grows. The delay uses the Simulator's action_delay_ms,
the same model as the --action-delay-ms training flag. For reference, the real Duckiebot
measures about 50-60 ms. The Duckiematrix in realtime mode on the local machine acts on
frames about 150-200 ms old.

Everything else matches eval_perfect: no randomization, direction lock, margin_factor 0.1
and deterministic (mean) actions. Both directions run, with the same spawns at every delay.
`score` is the training evaluator's risk-adjusted hybrid score (mean - 0.5 std over
episodes). It is comparable to eval logs only at full episode length (no --max-steps).

    python debug/latency_sweep.py --models runs/sac_test14.cleanrl_model
    python debug/latency_sweep.py --models runs/a.cleanrl_model runs/b.cleanrl_model --delays-ms 0 60 120 --max-steps 400

Checkpoints don't store wrapper settings: pass --ema / --preprocessing if the run used them.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "matrix_eval"))
from policy import MatrixPolicy  # standalone actor loader: infers algorithm, grayscale/RGB and resolution
from utils.rl_env import DuckieOvalEnv
from utils.wrappers.reward_wrappers import compute_hybrid_eval_reward


def run_episodes(env, policy, delay_ms, episodes):
    sim = env.unwrapped
    sim.action_delay_ms = (delay_ms, delay_ms)
    results = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        prev = np.zeros(2, dtype=np.float32)
        score, hdg, dist, vel = 0.0, [], [], []
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy.act(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            score += compute_hybrid_eval_reward(sim, current_action=action, prev_action=prev)
            prev = action
            vel.append(action[0])
            try:
                lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
                hdg.append(abs(lp.angle_deg))
                dist.append(abs(lp.dist))
            except Exception:
                pass
        results.append(dict(success=truncated and not terminated, steps=len(vel), score=score,
                            hdg=hdg, dist=dist, stop=np.mean(np.array(vel) < 0.15)))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--delays-ms", nargs="+", type=float, default=[0, 50, 100, 150, 200])
    p.add_argument("--episodes", type=int, default=3, help="episodes per direction and delay")
    p.add_argument("--max-steps", type=int, default=None, help="policy steps per episode (default: the env's 1000)")
    p.add_argument("--ema", action="store_true")
    p.add_argument("--preprocessing", action="store_true")
    p.add_argument("--csv", default=None, help="also write the table to this file")
    a = p.parse_args()

    envs = {}
    for direction in ("ccw", "cw"):
        env = DuckieOvalEnv.create_wrapped(
            run_name="latency_sweep", is_eval=True, direction_lock=True, direction=direction,
            ema=a.ema, preprocessing=a.preprocessing, seed=0,
            domain_rand=False, camera_rand=False, dynamics_rand=False)
        env.unwrapped.margin_factor = 0.1
        if a.max_steps:
            env.unwrapped.max_steps = a.max_steps * env.unwrapped.frame_skip
        envs[direction] = env

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for model in a.models:
        policy = MatrixPolicy(model, preprocessing=a.preprocessing, device=device)
        print(f"\n{policy.describe()}")
        print(f"{'delay':>7} {'ccw':>5} {'cw':>5} {'score':>7} {'|hdg|':>7} {'p95 hdg':>8} {'|d|':>7} {'stop':>6} {'steps':>6}")
        for delay in a.delays_ms:
            res = {d: run_episodes(envs[d], policy, delay, a.episodes) for d in envs}
            eps = res["ccw"] + res["cw"]
            scores = np.array([e["score"] for e in eps])
            hdg = np.concatenate([e["hdg"] for e in eps])
            dist = np.concatenate([e["dist"] for e in eps])
            row = dict(
                model=policy.name, delay_ms=delay,
                ccw_success=sum(e["success"] for e in res["ccw"]), cw_success=sum(e["success"] for e in res["cw"]),
                episodes=a.episodes, score=scores.mean() - 0.5 * scores.std(),
                mean_abs_heading_deg=hdg.mean(), p95_abs_heading_deg=np.percentile(hdg, 95),
                mean_abs_lane_dist_cm=100 * dist.mean(), stop_frac=np.mean([e["stop"] for e in eps]),
                mean_steps=np.mean([e["steps"] for e in eps]))
            rows.append(row)
            print(f"{delay:5.0f}ms {row['ccw_success']:>3}/{a.episodes} {row['cw_success']:>3}/{a.episodes} "
                  f"{row['score']:7.1f} {row['mean_abs_heading_deg']:6.1f}° {row['p95_abs_heading_deg']:7.1f}° "
                  f"{row['mean_abs_lane_dist_cm']:5.1f}cm {100 * row['stop_frac']:5.1f}% {row['mean_steps']:6.0f}",
                  flush=True)

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")
    for env in envs.values():
        env.close()


if __name__ == "__main__":
    main()
