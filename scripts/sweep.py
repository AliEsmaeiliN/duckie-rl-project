#!/usr/bin/env python3
"""
Sim2real sweep: named training configs x seeds, run a few at a time.

Every config is BASE, the setup that matches the deployed robot pipeline, with one change.
Runs are named after their config through --env-id: the run name is
sac__Oval-<config>__<reward>__<seed>__<time>, and Oval-<config> is also a wandb tag. The runs
are grouped in wandb under --group. logs/sweep_<group>/manifest.json records each run's
command, log, run dir and exit code (array tasks: logs/sweep_<group>/runs/<config>_s<seed>.json).
scripts/sim2real_eval.py --manifest logs/sweep_<group> reads them to rank the checkpoints
under the same deployment-like conditions.

Usage (from the repo root):
  python scripts/sweep.py --list                                  # show the configs
  python scripts/sweep.py --dry-run                               # print the numbered commands
  python scripts/sweep.py --max-parallel 4 --track                # every config, seeds 1 2
  python scripts/sweep.py --configs base unfa --seeds 1 2 3 --max-parallel 2 --gpus 0 1 --track
  python scripts/sweep.py --group 1227 --resume --track           # rerun what didn't finish
  python scripts/sweep.py --max-parallel 2 -- --buffer-device cpu # args after -- go to every run
  python scripts/sweep.py --group 4711 --run-index 3 --track      # only run 3, in the foreground

On a SLURM cluster, scripts/sweep.slurm submits the runs as an array job, one run per task
(--run-index $SLURM_ARRAY_TASK_ID).

GPU memory: the replay buffer lives on the GPU by default, ~7 GB per 84x84 run at the
default 200k transitions (~1.8 GB at 42x42). Size --max-parallel to it, or pass
`-- --buffer-device cpu`, which uses host RAM instead.

Every run also saves an actor snapshot every 20k steps to runs/<run>/models/checkpoints/
(~200 MB per 1.5M-step run at 84x84), for evaluating the runs along their training in the
Duckiematrix (matrix_eval/README.md) or with scripts/sim2real_eval.py --kinds step.
"""
import argparse
import glob
import json
import os
import platform
import signal
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The deploy-matched setup (see ~/workspace/duckie-rl-deploy agent.py): EMA 0.8 on the actions
# as the robot applies it, no CLAHE preprocessing, actuation delay covering the measured
# 50-150 ms, plus what transferred in the thesis: SAC, jerk penalty, curriculum-gated
# domain/camera/dynamics randomization, mixed directions.
BASE = dict(
    reward_type="unf",
    jerk_penalty=True,
    ema=True,
    domain_rand=True,
    camera_rand=True,
    dynamics_rand=True,
    motion_blur=True,
    action_latency=False,
    action_delay_ms=(0.0, 150.0),
    recovery_spawn_max_deg=25.0,
    downscaled=False,
    direction="mixed",
    total_timesteps=1_500_000,
    # Evaluate (and so check the randomization gate) from 200k; unlock by 600k regardless
    start_evaluation=200_000,
    randomization_unlock_step=600_000,
    save_interval=20_000,
)

# name -> (changes to BASE, what the comparison tests)
CONFIGS = {
    "base": ({}, "deploy-matched baseline, unf reward"),
    "unfa": (dict(reward_type="unfa"), "reward: unf, but speed pays only when centred and aligned (accuracy over speed)"),
    "unf3": (dict(reward_type="unf3"), "reward: progress + deadzoned cross-track + heading penalty"),
    "nodelay": (dict(action_delay_ms=(0.0, 0.0)), "no actuation delay in training"),
    "steplat": (dict(action_delay_ms=(0.0, 0.0), action_latency=True),
                "thesis-era latency model: 0-1 step (0/100 ms) + 5% hold jitter instead of the sub-frame delay"),
    "delay250": (dict(action_delay_ms=(0.0, 250.0)), "longer delay range, covers the Duckiematrix 150-200 ms"),
    "hdg40": (dict(recovery_spawn_max_deg=40.0), "recovery spawns up to 40 deg heading error (default 25)"),
    "px42": (dict(downscaled=True), "42x42 observations (transferred best in the thesis)"),
    "noema": (dict(ema=False), "trained without EMA; the robot still applies it"),
}
DEFAULT_CONFIGS = ["base", "unfa", "unf3", "nodelay", "steplat", "hdg40", "px42", "noema"]


def settings_of(name):
    changes, _ = CONFIGS[name]
    unknown = set(changes) - set(BASE)
    assert not unknown, f"{name} changes unknown settings {unknown}"
    return {**BASE, **changes}


def to_cli(settings):
    """Training-script flags for a settings dict. Booleans are flags whose default is False."""
    out = []
    for key, value in settings.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                out.append(flag)
        elif isinstance(value, (tuple, list)):
            out += [flag, *[str(v) for v in value]]
        elif value is not None:
            out += [flag, str(value)]
    return out


def find_run_dir(algo, config, seed, since):
    """The run directory the training script created (runs/<run_name>), newest first."""
    pattern = os.path.join(REPO, "runs", f"{algo}__Oval-{config}*__*__{seed}__*")
    dirs = [d for d in glob.glob(pattern) if os.path.isdir(d) and os.path.getmtime(d) >= since - 5]
    # Oval-<config> followed by __ or _RGB__: don't let "base" match "base2"
    dirs = [d for d in dirs if os.path.basename(d).split("__")[1] in (f"Oval-{config}", f"Oval-{config}_RGB")]
    return max(dirs, key=os.path.getmtime) if dirs else None


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=list)
    os.replace(tmp, path)


def finished_runs(sweep_dir):
    """(config, seed) of the runs that exited 0: from manifest.json and the array tasks' records."""
    records = []
    manifest_path = os.path.join(sweep_dir, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            records += json.load(f)["runs"]
    for path in glob.glob(os.path.join(sweep_dir, "runs", "*.json")):
        with open(path) as f:
            records.append(json.load(f))
    return {(r["config"], r["seed"]) for r in records if r.get("exit_code") == 0}


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def run_one(run, sweep_dir, env, prefix):
    """
    One run in the foreground, for a SLURM array task. The training's output goes to this
    process's stdout (the job's log), its record to <sweep_dir>/runs/<config>_s<seed>.json:
    tasks running on different nodes never write the same file. Returns the exit code.
    """
    record_path = os.path.join(sweep_dir, "runs", f"{run['config']}_s{run['seed']}.json")
    os.makedirs(os.path.dirname(record_path), exist_ok=True)
    slurm = (os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID"))
    run.update(log=None, host=platform.node(), slurm_job="_".join(slurm) if all(slurm) else None,
               status="running", start=time.time())
    write_json(record_path, run)
    print(f"[start] run {run['index']}: {run['config']} seed={run['seed']}\n{subprocess.list2cmdline(run['cmd'])}\n",
          flush=True)
    # Unbuffered, so the job's log follows the training live
    proc = subprocess.Popen(prefix + run["cmd"], cwd=REPO, env=dict(env, PYTHONUNBUFFERED="1"))
    try:
        code = proc.wait()
        run["status"] = "done" if code == 0 else "failed"
    except KeyboardInterrupt:  # Ctrl-C, or SIGTERM from scancel / the time limit
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        code, run["status"] = 143, "interrupted"
    run["exit_code"], run["end"] = code, time.time()
    run["run_dir"] = find_run_dir(run["algo"], run["config"], run["seed"], run["start"])
    write_json(record_path, run)
    print(f"\n[{run['status']}] {run['config']} seed={run['seed']} exit={code} after "
          f"{(run['end'] - run['start']) / 3600:.1f} h, run dir {run['run_dir']}", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--algo", choices=["sac", "td3"], default="sac")
    parser.add_argument("--max-parallel", type=int, default=2, help="runs at the same time")
    parser.add_argument("--gpus", nargs="+", default=None,
                        help="GPU ids to spread the runs over (sets CUDA_VISIBLE_DEVICES per run)")
    parser.add_argument("--group", default=None, help="sweep name, wandb group sweep-<group> (default: MMDD_HHMM)")
    parser.add_argument("--track", action="store_true", help="log to wandb")
    parser.add_argument("--wandb-project", default="Duckie-RL-V2")
    parser.add_argument("--resume", action="store_true", help="skip runs the sweep's records show as finished")
    parser.add_argument("--run-index", type=int, default=None,
                        help="run only run N of the list (1-based, numbered as in --dry-run) in the foreground, "
                             "e.g. --run-index $SLURM_ARRAY_TASK_ID in an array job (scripts/sweep.slurm)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--list", action="store_true", help="print the configs and exit")
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]
    if any(a == "--seed" or a.startswith("--seed=") for a in extra):
        parser.error("use --seeds instead of --seed")

    if args.list:
        print("BASE: " + " ".join(to_cli(BASE)) + "\n")
        for name, (changes, what) in CONFIGS.items():
            mark = "*" if name in DEFAULT_CONFIGS else " "
            removed = [f"no --{k.replace('_', '-')}" for k, v in changes.items() if v is False and BASE.get(k) is True]
            shown = " ".join(to_cli(changes) + removed) or "(BASE)"
            print(f"{mark} {name:9s} {what}\n            {shown}")
        print("\n* = run by default")
        return

    # SIGTERM (scancel, the SLURM time limit) stops the runs like Ctrl-C, so their status is recorded
    signal.signal(signal.SIGTERM, _interrupt)

    group = args.group or datetime.now().strftime("%m%d_%H%M")
    sweep_dir = os.path.join(REPO, "logs", f"sweep_{group}")
    manifest_path = os.path.join(sweep_dir, "manifest.json")
    script = os.path.join(REPO, "rl", f"{args.algo}_continuous_action.py")

    # Every config x seed in a fixed order: --run-index and the --dry-run numbers index this list
    all_runs = []
    for config in args.configs:
        settings = settings_of(config)
        for seed in args.seeds:
            cmd = [sys.executable, script, "--seed", str(seed), "--env-id", f"Oval-{config}",
                   "--wandb-group", f"sweep-{group}", "--wandb-project-name", args.wandb_project,
                   "--run-notes", f"sweep {group} / {config}: {CONFIGS[config][1]}"]
            cmd += to_cli(settings) + (["--track"] if args.track else []) + extra
            all_runs.append(dict(index=len(all_runs) + 1, config=config, seed=seed, algo=args.algo,
                                 settings=settings, cmd=cmd, log=os.path.join(sweep_dir, f"{config}_s{seed}.log"),
                                 status="pending", exit_code=None, run_dir=None, start=None, end=None))

    finished = finished_runs(sweep_dir) if args.resume else set()
    selected = all_runs
    if args.run_index is not None:
        if not 1 <= args.run_index <= len(all_runs):
            parser.error(f"--run-index must be between 1 and {len(all_runs)}")
        selected = [all_runs[args.run_index - 1]]
    runs = []
    for run in selected:
        if (run["config"], run["seed"]) in finished:
            print(f"[skip] {run['config']} seed={run['seed']}: finished in a previous launch")
        else:
            runs.append(run)

    if args.dry_run:
        for run in runs:
            print(f"[{run['index']:2d}] {run['config']} seed={run['seed']}  {subprocess.list2cmdline(run['cmd'])}")
        if args.run_index is None:
            print(f"\n{len(runs)} runs, {args.max_parallel} at a time, manifest {manifest_path}")
        return

    env = os.environ.copy()
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    prefix = ["caffeinate", "-i"] if sys.platform == "darwin" else []

    if args.run_index is not None:
        sys.exit(run_one(runs[0], sweep_dir, env, prefix) if runs else 0)

    os.makedirs(sweep_dir, exist_ok=True)
    previous = []
    if args.resume and os.path.exists(manifest_path):
        with open(manifest_path) as f:
            previous = [r for r in json.load(f)["runs"] if (r["config"], r["seed"]) in finished]

    def save_manifest():
        write_json(manifest_path, dict(
            group=group, host=platform.node(), algo=args.algo, base=BASE,
            configs={c: dict(changes=CONFIGS[c][0], what=CONFIGS[c][1]) for c in args.configs},
            runs=previous + [{k: v for k, v in r.items() if k != "proc" and not k.startswith("_")} for r in runs]))

    pending, running = list(runs), []
    gpu_load = {g: 0 for g in (args.gpus or [])}
    print(f"Sweep {group}: {len(runs)} runs, {args.max_parallel} at a time. Logs and manifest in {sweep_dir}")
    save_manifest()
    try:
        while pending or running:
            while pending and len(running) < args.max_parallel:
                run = pending.pop(0)
                run_env = dict(env)
                if gpu_load:
                    run["gpu"] = min(gpu_load, key=gpu_load.get)
                    gpu_load[run["gpu"]] += 1
                    run_env["CUDA_VISIBLE_DEVICES"] = str(run["gpu"])
                log = open(run["log"], "w")
                run["proc"] = subprocess.Popen(prefix + run["cmd"], cwd=REPO, env=run_env,
                                               stdout=log, stderr=subprocess.STDOUT)
                run["_log"], run["status"], run["start"] = log, "running", time.time()
                running.append(run)
                print(f"[start] {run['config']} seed={run['seed']}" + (f" gpu={run['gpu']}" if gpu_load else "")
                      + f"  log={os.path.relpath(run['log'], REPO)}")
                save_manifest()
            time.sleep(10)
            for run in list(running):
                if run["run_dir"] is None:
                    run["run_dir"] = find_run_dir(run["algo"], run["config"], run["seed"], run["start"])
                code = run["proc"].poll()
                if code is None:
                    continue
                run["_log"].close()
                run["exit_code"], run["end"] = code, time.time()
                run["status"] = "done" if code == 0 else "failed"
                run["run_dir"] = run["run_dir"] or find_run_dir(run["algo"], run["config"], run["seed"], run["start"])
                if gpu_load:
                    gpu_load[run["gpu"]] -= 1
                running.remove(run)
                hours = (run["end"] - run["start"]) / 3600
                print(f"[{run['status']}] {run['config']} seed={run['seed']} exit={code} after {hours:.1f} h"
                      f"  ({len(pending)} pending, {len(running)} running)")
                save_manifest()
    except KeyboardInterrupt:
        print("\nInterrupted: stopping the running runs")
        for run in running:
            run["proc"].terminate()
            run["status"] = "interrupted"
        save_manifest()
        sys.exit(130)

    failed = [r for r in runs if r["exit_code"] != 0]
    print(f"\nSweep {group} done: {len(runs) - len(failed)} finished, {len(failed)} failed. Manifest: {manifest_path}")
    print(f"Rank them with: python scripts/sim2real_eval.py --manifest {os.path.relpath(sweep_dir, REPO)}")
    print("  (add --kinds step --step-every 100000 to also rank the 20k-step snapshots)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
