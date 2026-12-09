"""Submit run specifications to PBS on NAS as one job, from the activated environment on cghfe01 or cghfe02.

    python tools/submit.py runs/w39b_smc_retrieval/wasp39_test1.yaml [--resume] [--dry-run]
    python tools/submit.py runs/survey/hd189733b.yaml runs/survey/wasp39b.yaml [--resume] [--dry-run]

Each spec is one run on one GH200 node of the job, up to ``QUEUE_NODES`` specs; the nodes are charged until the longest
run ends. Every spec and its input files are checked here, so a bad file fails before anything is queued. The qsub line
asks gpu_long for one node per spec, charges $PBS_GROUP and sets the walltime ``JOB_HEADROOM_S`` past the longest
governor; an unset group or governor, or a walltime past the queue's limit, is refused. The job receives, per run, the
spec file, its digest (it refuses a spec or vulcan3 config edited after submission) and the output directory, and the
resume flag for all. A fresh submit into a directory holding a run is refused; ``--resume`` needs each run's checkpoint
and tally, and chains after every job still queued or running. Each submission is one line of every run's
``<out_dir>/jobs/jobs.txt``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

from retrieval_framework.constants import JOB_HEADROOM_S

REPO = Path(__file__).resolve().parents[1]
PBS_SCRIPT = REPO / "tools" / "run_nas.pbs"
# the NAS job every submission asks for; the allocation is the submitter's ($PBS_GROUP)
QUEUE, QUEUE_WALL_H = "gpu_long", 120
QUEUE_NODES = 8  # the queue's most nodes in one job
NODE = "ncpus=72:ngpus=1:mem=400gb:model=gh200"  # one GH200 node: one run
# infrastructure knobs the job script reads; passed through when set in the caller's shell
PASS_THROUGH = ("CONDA_ENV", "VULCAN_SCRATCH")
ACTIVE_STATES = {"Q", "R", "H", "W", "S", "E", "B"}


def _safe(value: str, what: str) -> str:
    if any(c in value for c in ",: '\"\\\n"):
        sys.exit(f"{what} {value!r} holds a character the job's variables cannot carry")
    return value


def _last_active_job(jobs_txt: Path) -> str | None:
    """Return the run's last job id while PBS still holds it, else None.

    A job PBS no longer knows is gone; any other qstat failure stops the submit. ``-x`` reads PBS's history too, where
    a finished job stays for a while and a plain qstat fails on it.
    """
    ids = [ln.split()[0] for ln in jobs_txt.read_text().splitlines() if ln.strip()] if jobs_txt.exists() else []
    if not ids:
        return None
    q = subprocess.run(["qstat", "-x", "-f", "-F", "json", ids[-1]], capture_output=True, text=True, check=False)
    if q.returncode != 0:
        if "Unknown Job Id" in q.stderr:
            return None
        sys.exit(f"qstat {ids[-1]} failed (exit {q.returncode}): {q.stderr.strip()}")
    jobs = json.loads(q.stdout).get("Jobs", {})
    states = [j.get("job_state") for j in jobs.values()]
    return ids[-1] if any(st in ACTIVE_STATES for st in states) else None


def _walltime(governor_s: float) -> str:
    """Return the job's HH:MM:SS walltime for a governor in seconds, refusing one past the queue's limit."""
    h, rest = divmod(math.ceil(governor_s + JOB_HEADROOM_S), 3600)
    walltime = f"{h:02d}:{rest // 60:02d}:{rest % 60:02d}"
    if h * 3600 + rest > QUEUE_WALL_H * 3600:
        sys.exit(
            f"walltime {walltime} (the governor + {JOB_HEADROOM_S} s) is past {QUEUE}'s "
            f"{QUEUE_WALL_H} h: lower config.walltime_seconds"
        )
    return walltime


def _qsub_command(name: str, nodes: int, walltime: str, jobs: Path, attrs: list[str], env: list[str]) -> list[str]:
    """Return the qsub command line."""
    return [
        "qsub",
        "-N",
        name,
        "-q",
        QUEUE,
        "-l",
        f"select={nodes}:{NODE}",
        "-l",
        f"walltime={walltime}",
        "-j",
        "oe",
        "-o",
        f"{jobs}/",
        "-W",
        ",".join(attrs),
        "-v",
        ",".join(env),
        str(PBS_SCRIPT),
    ]


def main(argv: list[str] | None = None) -> None:
    """Submit the specs on the command line as one job.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default ``sys.argv``.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path, nargs="+", help="runs/<case>/<name>.yaml, one per node")
    ap.add_argument("--resume", action="store_true", help="continue every run's checkpoint")
    ap.add_argument("--dry-run", action="store_true", help="print the qsub command, submit nothing")
    args = ap.parse_args(argv)

    from retrieval_framework import provenance
    from retrieval_framework.run_setup import check_inputs, check_run_dir, load_spec, spec_digest

    if len(args.spec) > QUEUE_NODES:
        sys.exit(f"{len(args.spec)} specs: a {QUEUE} job holds at most {QUEUE_NODES} nodes, so submit them in two jobs")
    specs = [load_spec(path.resolve()) for path in args.spec]
    os.chdir(REPO)  # the job's working directory: paths resolve as there
    group = _safe(os.environ.get("PBS_GROUP", ""), "PBS_GROUP")
    if not group:
        sys.exit("set PBS_GROUP to the allocation the job is charged to (qsub -W group_list)")
    outs = [spec.cfg.out_dir for spec in specs]
    for spec, out in zip(specs, outs, strict=True):
        if outs.count(out) > 1:
            sys.exit(f"{spec.path.name}: {out} is the output directory of two specs in this job: name each run once")
        try:
            check_inputs(spec.cfg)
        except (OSError, ValueError) as e:
            sys.exit(f"{spec.path.name}: {e}")
        if not spec.cfg.walltime_seconds > 0:
            sys.exit(
                f"{spec.path.name}: config.walltime_seconds is not set: a PBS run must checkpoint and exit before the"
                " wall"
            )
        try:
            check_run_dir(out, args.resume)  # the job's own check, before queueing
        except OSError as e:
            sys.exit(str(e))
    walltime = _walltime(max(spec.cfg.walltime_seconds for spec in specs))

    attrs = [f"group_list={group}"]
    held = [_last_active_job(out / "jobs" / "jobs.txt") for out in outs] if args.resume else []
    prev = sorted({job for job in held if job})
    if prev:
        attrs.append("depend=afterany:" + ":".join(prev))
    digests = [spec_digest(spec) for spec in specs]
    # one entry per run, joined as PATH is: the job gives the i-th entries to its i-th node
    env = [
        "VR_SPEC=" + ":".join(_safe(str(spec.path), "spec path") for spec in specs),
        "VR_SPEC_DIGEST=" + ":".join(digests),
        "VR_OUT=" + ":".join(_safe(str(out), "output directory") for out in outs),
        f"VR_RESUME={int(args.resume)}",
    ]
    env += [f"{k}={_safe(os.environ[k], k)}" for k in PASS_THROUGH if k in os.environ]
    name = specs[0].name if len(specs) == 1 else f"{specs[0].name}_and_{len(specs) - 1}_more"
    cmd = _qsub_command(name, len(specs), walltime, outs[0] / "jobs", attrs, env)
    print(shlex.join(cmd))
    if args.dry_run:
        return
    for out in outs:
        (out / "jobs").mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False)  # PBS_O_WORKDIR = REPO
    if r.returncode:
        sys.exit(r.stderr.strip() or f"qsub exited {r.returncode}")
    jobid = r.stdout.strip()
    rev = provenance._git(REPO, "rev-parse", "--short", "HEAD") or "?"
    for out, digest in zip(outs, digests, strict=True):
        with (out / "jobs" / "jobs.txt").open("a") as f:
            f.write(f"{jobid} resume={int(args.resume)} git={rev} spec={digest} {shlex.join(cmd)}\n")
    print(jobid)


if __name__ == "__main__":
    main()
