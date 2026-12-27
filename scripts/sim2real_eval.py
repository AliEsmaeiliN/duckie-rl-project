#!/usr/bin/env python3
"""
Sim2real proxy evaluation: ranks checkpoints by how well they should transfer to the robot.

Every model drives under the same deployment-like conditions, whatever it was trained with:
  - EMA alpha 0.8 on [v, omega], as the robot applies it (duckie-rl-deploy agent.py); --no-ema
    turns it off
  - actuation delays --delays-ms, with the Simulator's sub-frame delay model (the training's
    --action-delay-ms)
  - two conditions: "nominal" (no randomization, centred spawns) and "robust" (domain, camera and
    dynamics randomization, motion blur and perturbed spawns, see --robust-spawn-difficulty)
  - both directions, with the same seeded spawns and randomization draws for every model and
    delay; direction lock and margin_factor 0.1, like the training evaluators

Per episode it records: success (no invalid pose or wrong direction before --max-steps), the
training evaluator's hybrid score, mean |lane offset|, p95 |heading error|, mean speed, steering
jerk (mean |d omega| between policy outputs), and the share of steps with a wheel or the front
on the white / yellow line (LineContact below), a proxy for the lane violations counted on the
real track.

Ranking: robust-condition success rate averaged over --rank-delays-ms (default 50 100 150, the
measured robot latency). Ties go to fewer white-line steps, then a smaller lane offset. With a
sweep manifest the configs are also ranked, by the mean and spread over their seeds.

Usage (from the repo root):
  python scripts/sim2real_eval.py --manifest logs/sweep_1227_1830 --workers 4
  python scripts/sim2real_eval.py --models runs/sac_vrunfls1.cleanrl_model ~/workspace/rl_models/sac_vr2.cleanrl_model
  python scripts/sim2real_eval.py --manifest ... --episodes 1 --max-steps 300 --delays-ms 0 100   # quick look
  python scripts/sim2real_eval.py --manifest ... --kinds step --step-every 100000   # snapshots along training
Outputs go to logs/sim2real_eval/<timestamp>_<tag>/: episodes.csv, conditions.csv, models.csv, configs.csv.
Checkpoints don't store wrapper settings: pass --preprocessing if the models were trained with it.
"""
import argparse
import csv
import glob
import json
import multiprocessing
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "matrix_eval")]

CONDITIONS = {
    "nominal": dict(randomize=False, motion_blur=False, spawn_difficulty=0.0),
    # spawn difficulty 0.5: perturbed starts (up to 10 deg, 3 cm) but no 10-25 deg recovery spawns,
    # which test recovery rather than transfer (and would favour configs trained on them)
    "robust": dict(randomize=True, motion_blur=True, spawn_difficulty=0.5),
}
DIRECTIONS = ("ccw", "cw")
RUN_DIR_RE = re.compile(r"^(sac|td3)__Oval-(?P<config>.+?)(_RGB)?__(?P<reward>[^_]+)__(?P<seed>\d+)__")
STEP_RE = re.compile(r"__step(?P<step>\d+)$")  # snapshots: <run_name>__step<NNNNNNN>.cleanrl_model


# ---------------------------------------------------------------- which checkpoints

def keep_step(path, step_every):
    """With --step-every N, only the snapshots at multiples of N (num_envs > 1 lands a few steps past)."""
    m = STEP_RE.search(os.path.splitext(os.path.basename(path))[0])
    return m is not None and (not step_every or int(m["step"]) % step_every < 100)


def sweep_runs(path):
    """
    The run records of a sweep: manifest.json, written by a local scripts/sweep.py queue, and
    runs/<config>_s<seed>.json, one per SLURM array task. `path` is the sweep folder or its manifest.
    """
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    manifest = os.path.join(folder, "manifest.json") if os.path.isdir(path) else path
    runs = {}
    if os.path.exists(manifest):
        with open(manifest) as f:
            runs.update({(r["config"], r["seed"]): r for r in json.load(f)["runs"]})
    for record in sorted(glob.glob(os.path.join(folder, "runs", "*.json"))):
        with open(record) as f:
            r = json.load(f)
        runs[(r["config"], r["seed"])] = r
    return list(runs.values())


def models_from_manifest(path, kinds, step_every=0):
    models = []
    for run in sweep_runs(path):
        run_dir = run.get("run_dir")
        if run_dir and not os.path.isdir(run_dir):  # manifest written on another machine
            run_dir = os.path.join(REPO, "runs", os.path.basename(run_dir))
        if not run_dir or not os.path.isdir(run_dir):
            print(f"[skip] {run['config']} seed={run['seed']}: no run dir ({run.get('status')})")
            continue
        for kind in kinds:
            if kind == "step":
                ckpts = [c for c in glob.glob(os.path.join(run_dir, "models", "checkpoints", "*.cleanrl_model"))
                         if keep_step(c, step_every)]
            else:
                ckpts = glob.glob(os.path.join(run_dir, "models", f"*_{kind}.cleanrl_model"))
            for ckpt in sorted(ckpts):
                models.append(dict(path=ckpt, config=run["config"], seed=run["seed"], kind=kind))
    return models


def describe_path(path):
    """
    config / seed / kind of runs/<run_name>/models/<algo>_vr<reward>s<seed>_<kind>.cleanrl_model,
    or of a snapshot <run_name>__step<N>.cleanrl_model, which names its run wherever it is.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    step = STEP_RE.search(stem)
    if step:
        kind, run_name = "step", stem[:step.start()]
    else:
        kind = next((k for k in ("BEST", "Final") if stem.endswith(k)), "")
        run_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))
    m = RUN_DIR_RE.match(run_name + "__")
    if m:
        return dict(path=path, config=m["config"], seed=int(m["seed"]), kind=kind)
    return dict(path=path, config=run_name if step else stem, seed=None, kind=kind)


class LineContact:
    """
    How far (m) the robot is past the white / yellow line, at the points termination checks
    (_valid_pose): both wheels and the front. Rectangle corners would swing 2-3 cm further out
    with any heading error or on tight curves and flag normal centred driving.

    Line positions come from the road texture: on a 0.585 m tile the white line's inner edge sits
    0.114 m right of the lane centre, the yellow line's 0.104 m left.
    """
    WHITE_EDGE = 0.114
    YELLOW_EDGE = 0.104

    def __init__(self):
        self._polylines = {}  # (i, j, curve index) -> sampled lane points and normals

    def excess(self, sim):
        """(white, yellow) distances past the lines, <= 0 when clear. White is inf off the road."""
        from gym_duckietown.simulator import ROBOT_LENGTH, ROBOT_WIDTH, _actual_center, get_dir_vec, get_right_vec

        angle = sim.cur_angle
        center = _actual_center(sim.cur_pos, angle)
        f = 0.5 * ROBOT_LENGTH * get_dir_vec(angle)
        r = 0.5 * ROBOT_WIDTH * get_right_vec(angle)
        dir_vec = 2.0 * f / ROBOT_LENGTH
        white, yellow = -np.inf, -np.inf
        for p in (center - r, center + r, center + f):
            d = self._signed_lane_dist(sim, p, angle, dir_vec)
            if d is None:  # over a non-drivable tile: the white line is already crossed
                return np.inf, yellow
            white = max(white, d - self.WHITE_EDGE)
            yellow = max(yellow, -d - self.YELLOW_EDGE)
        return white, yellow

    def _signed_lane_dist(self, sim, p, angle, dir_vec):
        """
        Signed distance from p to the lane curve sim.closest_curve_point would pick, using a cached
        dense sampling of the curve (the recursive Bezier search is ~10x slower). Same sign as
        get_lane_pos2: positive is RIGHT of the lane, toward the white line, despite that
        function's comment. None when p is not on a drivable tile.
        """
        i, j = sim.get_grid_coords(p)
        tile = sim._get_tile(i, j)
        if tile is None or not tile["drivable"]:
            return None
        if tile["kind"] == "4way":  # direction-dependent curve choice, use the simulator's lookup
            point, tangent = sim.closest_curve_point(p, angle)
            return None if point is None else float(np.dot(p - point, np.cross(tangent, [0.0, 1.0, 0.0])))

        curves = tile["curves"]
        idx = int(np.argmax((curves[:, -1, :] - curves[:, 0, :]) @ dir_vec))
        key = (i, j, idx)
        if key not in self._polylines:
            from gym_duckietown.graphics import bezier_point, bezier_tangent
            ts = np.linspace(0.0, 1.0, 64)
            pts = np.array([bezier_point(curves[idx], t) for t in ts])
            normals = np.array([np.cross(bezier_tangent(curves[idx], t), [0.0, 1.0, 0.0]) for t in ts])
            self._polylines[key] = (pts, normals)
        pts, normals = self._polylines[key]
        k = int(np.argmin(((pts - p) ** 2).sum(axis=1)))
        return float(np.dot(p - pts[k], normals[k]))


# ---------------------------------------------------------------- evaluation (runs in the workers)

_ENVS = {}


def get_env(spec, condition, args):
    """One env per (resolution, colour, condition), reused for every model of a worker."""
    from utils.rl_env import DuckieOvalEnv

    key = (spec.resolution, spec.grayscale, condition)
    if key not in _ENVS:
        c = CONDITIONS[condition]
        env = DuckieOvalEnv.create_wrapped(
            run_name="sim2real_eval", is_eval=True, direction_lock=True, direction="ccw",
            ema=args.ema, motion_blur=c["motion_blur"], preprocessing=args.preprocessing,
            grayscale=spec.grayscale, downscaled=spec.resolution == 42, seed=args.seed,
            domain_rand=c["randomize"], camera_rand=c["randomize"], dynamics_rand=c["randomize"])
        sim = env.unwrapped
        sim.margin_factor = 0.1
        difficulty = args.robust_spawn_difficulty if condition == "robust" else c["spawn_difficulty"]
        sim.spawn_mode, sim.spawn_difficulty = "curriculum", difficulty
        if args.max_steps:
            sim.max_steps = args.max_steps * sim.frame_skip
        _ENVS[key] = (env, LineContact())
    return _ENVS[key]


def run_episode(env, line, policy, seed):
    from utils.wrappers.reward_wrappers import compute_hybrid_eval_reward

    sim = env.unwrapped
    obs, _ = env.reset(seed=seed)
    prev = np.zeros(2, dtype=np.float32)
    score, steps, white, yellow = 0.0, 0, 0, 0
    dist, hdg, speed, d_omega = [], [], [], []
    terminated = truncated = False
    info = {}
    while not (terminated or truncated):
        action = policy.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        score += compute_hybrid_eval_reward(sim, current_action=action, prev_action=prev)
        if steps:
            d_omega.append(abs(float(action[1] - prev[1])))
        prev = action
        steps += 1
        speed.append(float(sim.speed))
        try:
            lp = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
            dist.append(abs(lp.dist))
            hdg.append(abs(lp.angle_deg))
        except Exception:
            pass
        w, y = line.excess(sim)
        white += w > 0
        yellow += y > 0
    return dict(
        success=int(truncated and not terminated), steps=steps, score=score,
        done_code=info.get("Simulator", {}).get("done_code", ""),
        laps=info.get("tiles_passed", 0) / 10.0,
        lane_cm=100 * float(np.mean(dist)) if dist else float("nan"),
        p95_heading_deg=float(np.percentile(hdg, 95)) if hdg else float("nan"),
        speed=float(np.mean(speed)), steer_jerk=float(np.mean(d_omega)) if d_omega else 0.0,
        white_frac=white / steps, yellow_frac=yellow / steps)


def evaluate_model(model, args):
    """Every condition, delay, direction and episode for one checkpoint. Returns episode rows."""
    import torch
    from policy import MatrixPolicy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = MatrixPolicy(model["path"], preprocessing=args.preprocessing, ema=False, device=device)
    step = policy.spec.meta.get("global_step")
    t0, rows = time.time(), []
    for condition in args.conditions:
        env, line = get_env(policy.spec, condition, args)
        sim = env.unwrapped
        for delay in args.delays_ms:
            sim.action_delay_ms = (delay, delay)
            for d_idx, direction in enumerate(DIRECTIONS):
                sim.direction = direction
                for ep in range(args.episodes):
                    res = run_episode(env, line, policy, seed=args.seed + 1000 * d_idx + ep)
                    rows.append(dict(model=policy.name, config=model["config"], seed=model["seed"],
                                     kind=model["kind"], step=step, path=model["path"], condition=condition,
                                     delay_ms=delay, direction=direction, episode=ep, **res))
    print(f"[done] {model['config']} s{model['seed']} {model['kind']} ({policy.describe()}) "
          f"in {time.time() - t0:.0f} s", flush=True)
    return rows


# ---------------------------------------------------------------- aggregation

METRICS = ["success", "score", "laps", "lane_cm", "p95_heading_deg", "speed", "steer_jerk", "white_frac", "yellow_frac"]


def mean_of(rows, key):
    vals = [r[key] for r in rows if not (isinstance(r[key], float) and np.isnan(r[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def summarize(episodes, rank_delays):
    by_cond = defaultdict(list)
    for r in episodes:
        by_cond[(r["path"], r["condition"], r["delay_ms"])].append(r)
    conditions = []
    for (path, cond, delay), rows in sorted(by_cond.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        head = {k: rows[0][k] for k in ("model", "config", "seed", "kind", "step", "path")}
        conditions.append(dict(**head, condition=cond, delay_ms=delay, episodes=len(rows),
                               **{m: mean_of(rows, m) for m in METRICS}))

    by_model = defaultdict(list)
    for c in conditions:
        by_model[c["path"]].append(c)
    models = []
    for path, conds in by_model.items():
        robust = [c for c in conds if c["condition"] == "robust" and c["delay_ms"] in rank_delays]
        nominal = [c for c in conds if c["condition"] == "nominal"]
        rank_rows = robust or [c for c in conds if c["delay_ms"] in rank_delays] or conds
        row = {k: conds[0][k] for k in ("model", "config", "seed", "kind", "step", "path")}
        row.update(
            sim2real_success=mean_of(rank_rows, "success"),
            white_frac=mean_of(rank_rows, "white_frac"), lane_cm=mean_of(rank_rows, "lane_cm"),
            p95_heading_deg=mean_of(rank_rows, "p95_heading_deg"), speed=mean_of(rank_rows, "speed"),
            steer_jerk=mean_of(rank_rows, "steer_jerk"), score=mean_of(rank_rows, "score"),
            nominal_success=mean_of(nominal, "success") if nominal else float("nan"),
            worst_delay_success=min(c["success"] for c in conds if c["condition"] == "robust")
            if any(c["condition"] == "robust" for c in conds) else float("nan"))
        models.append(row)
    models.sort(key=lambda r: (-r["sim2real_success"], r["white_frac"], r["lane_cm"]))

    # BEST / Final pool their seeds per config; snapshots pool per config and training step
    by_config = defaultdict(list)
    for m in models:
        by_config[(m["config"], m["kind"], m["step"] if m["kind"] == "step" else "")].append(m)
    configs = []
    for (config, kind, step), ms in by_config.items():
        s = np.array([m["sim2real_success"] for m in ms])
        configs.append(dict(config=config, kind=kind, step=step, seeds=len(ms),
                            sim2real_success=float(s.mean()), success_std=float(s.std()),
                            worst_seed_success=float(s.min()),
                            **{k: mean_of(ms, k) for k in ("white_frac", "lane_cm", "p95_heading_deg",
                                                           "speed", "steer_jerk", "nominal_success")}))
    configs.sort(key=lambda r: (-r["sim2real_success"], r["white_frac"], r["lane_cm"]))
    return conditions, models, configs


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_table(title, rows, cols):
    print(f"\n{title}")
    print("  ".join(f"{c:>{w}}" for c, w, _ in cols))
    for r in rows:
        print("  ".join(f"{fmt(r[c]):>{w}}" for c, w, fmt in cols))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="a sweep of scripts/sweep.py: its folder logs/sweep_<group> (or its manifest.json)")
    src.add_argument("--models", nargs="+", help=".cleanrl_model checkpoints")
    p.add_argument("--kinds", nargs="+", default=["BEST", "Final"], choices=["BEST", "Final", "step"],
                   help="with --manifest: checkpoints to evaluate; step = the snapshots every --save-interval steps")
    p.add_argument("--step-every", type=int, default=0,
                   help="with --kinds step: only the snapshots at multiples of this many steps (0: all)")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--delays-ms", nargs="+", type=float, default=[0, 50, 100, 150, 200])
    p.add_argument("--rank-delays-ms", nargs="+", type=float, default=[50, 100, 150])
    p.add_argument("--episodes", type=int, default=3, help="episodes per direction, condition and delay")
    p.add_argument("--max-steps", type=int, default=None, help="policy steps per episode (default: the env's 1000)")
    p.add_argument("--no-ema", dest="ema", action="store_false", help="don't apply the robot's EMA 0.8")
    p.add_argument("--preprocessing", action="store_true", help="the models were trained with --preprocessing")
    p.add_argument("--robust-spawn-difficulty", type=float, default=0.5,
                   help="spawn noise of the robust condition; 1.0 adds the training eval's 10-25 deg recovery spawns")
    p.add_argument("--seed", type=int, default=0, help="first spawn seed (same spawns for every model)")
    p.add_argument("--workers", type=int, default=1, help="models evaluated in parallel processes")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    args.delays_ms = sorted(set(args.delays_ms) | set(args.rank_delays_ms))

    if args.manifest:
        models = models_from_manifest(args.manifest, args.kinds, args.step_every)
    else:
        models = [describe_path(m) for m in args.models]
    if not models:
        sys.exit("No checkpoints found")
    out_dir = os.path.join(REPO, "logs", "sim2real_eval",
                           datetime.now().strftime("%m%d_%H%M") + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out_dir, exist_ok=True)
    n_eps = len(args.conditions) * len(args.delays_ms) * len(DIRECTIONS) * args.episodes
    print(f"{len(models)} checkpoints x {n_eps} episodes, EMA {'on' if args.ema else 'off'}, "
          f"delays {args.delays_ms} ms -> {out_dir}")

    episodes = []
    if args.workers > 1:
        ctx = multiprocessing.get_context("spawn")  # each worker opens its own GL contexts
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            futures = {pool.submit(evaluate_model, m, args): m for m in models}
            for fut in as_completed(futures):
                try:
                    episodes += fut.result()
                except Exception as e:
                    print(f"[failed] {futures[fut]['path']}: {e!r}", flush=True)
                write_csv(os.path.join(out_dir, "episodes.csv"), episodes)
    else:
        for m in models:
            episodes += evaluate_model(m, args)
            write_csv(os.path.join(out_dir, "episodes.csv"), episodes)

    conditions, model_rows, config_rows = summarize(episodes, set(args.rank_delays_ms))
    write_csv(os.path.join(out_dir, "conditions.csv"), conditions)
    write_csv(os.path.join(out_dir, "models.csv"), model_rows)
    write_csv(os.path.join(out_dir, "configs.csv"), config_rows)

    pct = lambda v: f"{100 * v:.0f}%"
    f1 = lambda v: f"{v:.1f}"
    f2 = lambda v: f"{v:.2f}"
    step_txt = lambda v: "" if v in (None, "") else f"{int(v) / 1000:g}k"
    rank = "/".join(f"{d:g}" for d in sorted(args.rank_delays_ms))
    print_table(f"Models, robust condition at {rank} ms (sorted by success, then white-line share)", model_rows, [
        ("config", 10, str), ("seed", 4, str), ("kind", 5, str), ("step", 7, step_txt),
        ("sim2real_success", 16, pct), ("worst_delay_success", 19, pct), ("nominal_success", 15, pct), ("white_frac", 10, pct),
        ("lane_cm", 7, f1), ("p95_heading_deg", 15, f1), ("speed", 5, f2), ("steer_jerk", 10, f2)])
    if any(m["seed"] is not None for m in model_rows):
        print_table("Configs (mean over seeds)", config_rows, [
            ("config", 10, str), ("kind", 5, str), ("step", 7, step_txt), ("seeds", 5, str), ("sim2real_success", 16, pct),
            ("success_std", 11, pct), ("worst_seed_success", 18, pct), ("white_frac", 10, pct),
            ("lane_cm", 7, f1), ("speed", 5, f2), ("steer_jerk", 10, f2)])
    print(f"\nWrote {out_dir}/{{episodes,conditions,models,configs}}.csv")


if __name__ == "__main__":
    main()
