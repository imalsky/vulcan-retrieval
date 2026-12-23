"""Submit run specifications to PBS on NAS as one job, from the activated environment on cghfe01 or cghfe02.

    python tools/submit.py runs/w39b_smc_retrieval/wasp39_test1.yaml [--queue gpu_normal] [--resume] [--dry-run]
    python tools/submit.py runs/survey/a.yaml runs/survey/b.yaml runs/survey/c.yaml --nodes 2 [--resume] [--dry-run]

One job holds ``--nodes`` GH200 nodes (1 unless given, at most ``QUEUE_NODES``), each with one GPU. A node runs one spec
at a time: the i-th spec goes to node i modulo the node count, and a node's specs run in the order given. Every node is
charged until the job ends, so give the nodes loads of similar length. Every spec and its input files are checked before
anything is queued. The qsub line charges $PBS_GROUP and sets the walltime to the longest node's sum of each governor
plus ``JOB_HEADROOM_S``; an unset group or governor, or a walltime past the queue's ``QUEUE_WALL_H`` (``--queue``,
gpu_long unless given), is refused. The job receives, per run, the spec file, its digest (it refuses a spec or vulcan3
config edited after submission) and the output directory, and the resume flag for all. A fresh submit into a directory
that holds a run, or that a job still queued or running writes to, is refused; ``--resume`` needs each run's checkpoint
and tally, and chains after that job. Each submission is one line of every run's ``<out_dir>/jobs/jobs.txt``.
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
from typing import TYPE_CHECKING

from retrieval_framework.constants import JOB_HEADROOM_S

if TYPE_CHECKING:
    from retrieval_framework.run_setup import Spec

REPO = Path(__file__).resolve().parents[1]
PBS_SCRIPT = REPO / "tools" / "run_nas.pbs"
# the NAS job every submission asks for; the allocation is the submitter's ($PBS_GROUP)
QUEUE_WALL_H = {"gpu_long": 72, "gpu_normal": 24}  # longest walltime a job asks for, h (gpu_long itself allows 120)
QUEUE_NODES = 8  # the queue's most nodes in one job
NODE = "ncpus=72:ngpus=1:mem=400gb:model=gh200"  # one GH200 node: one run
# infrastructure knobs the job script reads; passed through when set in the caller's shell
PASS_THROUGH = ("CONDA_ENV", "VULCAN_SCRATCH", "NVCC", "NVCC_ARCH")
ACTIVE_STATES = {"Q", "R", "H", "W", "S", "E", "B"}
# the survey's cloud priors, the same for every planet; the Mie cloud is in the fits with MIRI
SURVEY_SPECS = REPO / "runs" / "survey"
SURVEY_CLOUD = {
    "cloud_model": "powerlaw",
    "infer_cloud_fraction": False,
    "prior_log10kappa_cloud": (-7.0, 1.0),
    "prior_cloud_alpha": (0.0, 12.0),
}
SURVEY_MIE_CLOUD = SURVEY_CLOUD | {
    "cloud_model": "powerlaw_mie",
    "mie_ln_sigma": 0.5,
    "prior_log10X_mie": (-11.0, 0.0),
    "prior_log10r_mie": (-3.0, 1.0),
}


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


def _walltime(governors_s: list[list[float]], queue: str) -> str:
    """Return the job's HH:MM:SS walltime, refusing one past the queue's limit.

    ``governors_s`` holds, per node, the governors in seconds of the runs that node makes in turn.
    """
    wall_s = max(sum(governor + JOB_HEADROOM_S for governor in node) for node in governors_s)
    h, rest = divmod(math.ceil(wall_s), 3600)
    walltime = f"{h:02d}:{rest // 60:02d}:{rest % 60:02d}"
    if h * 3600 + rest > QUEUE_WALL_H[queue] * 3600:
        remedy = "lower config.walltime_seconds"
        if any(len(node) > 1 for node in governors_s):
            remedy = f"use more nodes (--nodes, at most {QUEUE_NODES}) or " + remedy
        sys.exit(
            f"walltime {walltime} (each run's governor + {JOB_HEADROOM_S} s, summed over a node's runs) is past "
            f"{queue}'s {QUEUE_WALL_H[queue]} h: {remedy}"
        )
    return walltime


def _qsub_command(
    name: str, queue: str, nodes: int, walltime: str, jobs: Path, attrs: list[str], env: list[str]
) -> list[str]:
    """Return the qsub command line."""
    return [
        "qsub",
        "-N",
        name,
        "-q",
        queue,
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


def _check_aerosol_table(spec: Spec) -> None:
    """Refuse a Mie cloud whose condensate table is not under the job's data root (validate_env's check, early)."""
    from retrieval_framework import config_schema as C

    if not C.has_mie(spec.cfg):
        return
    from vulcan_forward import aerosol, paths

    paths.set_data_root(REPO / "data")  # the job's data root (validate_env)
    species, width = C.need(spec.cfg.mie_species, "mie_species"), C.need(spec.cfg.mie_ln_sigma, "mie_ln_sigma")
    if not aerosol.table_path(species).is_file():
        sys.exit(
            f"{spec.path.name}: missing condensate table {aerosol.table_path(species)}, which the Mie cloud reads. "
            f"Build it once with: python -m vulcan_forward.fetch_aerosol --species {species} --ln-sigma {width}"
        )


def _check_survey_cloud(folder: Path) -> None:
    """Refuse a survey launch unless every spec of the folder has the survey's cloud priors."""
    from retrieval_framework.run_setup import load_spec

    wrong = []
    for path in sorted(folder.glob("*.yaml")):
        cfg = load_spec(path).cfg
        want = SURVEY_MIE_CLOUD if "MIRI" in (cfg.combo or ()) else SURVEY_CLOUD
        wrong += [f"{path.name}: {k} {getattr(cfg, k)}, not {v}" for k, v in want.items() if getattr(cfg, k) != v]
    if wrong:
        sys.exit("the survey's planets share one set of cloud priors (SURVEY_CLOUD):\n  " + "\n  ".join(wrong))


def _check_run(spec: Spec, outs: list[Path], resume: bool) -> None:
    """Refuse a spec whose run the job would refuse: its inputs, its governor and its output directory."""
    from retrieval_framework.run_setup import check_inputs, check_run_dir

    out = spec.cfg.out_dir
    if outs.count(out) > 1:
        sys.exit(f"{spec.path.name}: {out} is the output directory of two specs in this job: name each run once")
    try:
        check_inputs(spec.cfg)
    except (OSError, ValueError) as e:
        sys.exit(f"{spec.path.name}: {e}")
    _check_aerosol_table(spec)
    if not spec.cfg.walltime_seconds > 0:
        sys.exit(
            f"{spec.path.name}: config.walltime_seconds is not set: a PBS run must checkpoint and exit before the wall"
        )
    try:
        # the job's own check, before queueing
        check_run_dir(out, resume, spec.sampler.warm_starts, spec.cfg.integrate_nuisance)
    except OSError as e:
        sys.exit(str(e))


def main(argv: list[str] | None = None) -> None:
    """Submit the specs on the command line as one job.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default ``sys.argv``.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path, nargs="+", help="runs/<case>/<name>.yaml")
    ap.add_argument("--nodes", type=int, default=1, help="GH200 nodes the job holds, one run at a time on each")
    ap.add_argument("--resume", action="store_true", help="continue every run's checkpoint")
    ap.add_argument("--queue", choices=sorted(QUEUE_WALL_H), default="gpu_long", help="the GH200 queue")
    ap.add_argument("--dry-run", action="store_true", help="print the qsub command, submit nothing")
    args = ap.parse_args(argv)

    from retrieval_framework import provenance
    from retrieval_framework.run_setup import load_spec, spec_digest

    if not 1 <= args.nodes <= QUEUE_NODES:
        sys.exit(f"--nodes {args.nodes}: a job holds 1 to {QUEUE_NODES} nodes")
    if args.nodes > len(args.spec):
        sys.exit(f"--nodes {args.nodes} for {len(args.spec)} spec(s): a node with no run is charged for nothing")
    paths = [path.resolve() for path in args.spec]
    os.chdir(REPO)  # the job's working directory: the spec's case-config path resolves as there
    specs = [load_spec(path) for path in paths]
    group = _safe(os.environ.get("PBS_GROUP", ""), "PBS_GROUP")
    if not group:
        sys.exit("set PBS_GROUP to the allocation the job is charged to (qsub -W group_list)")
    outs = [spec.cfg.out_dir for spec in specs]
    for spec in specs:
        _check_run(spec, outs, args.resume)
    if any(path.parent == SURVEY_SPECS for path in paths):
        _check_survey_cloud(SURVEY_SPECS)
    # the job script deals the runs the same way: the i-th to node i modulo the node count
    per_node = [specs[node :: args.nodes] for node in range(args.nodes)]
    walltime = _walltime([[spec.cfg.walltime_seconds for spec in node] for node in per_node], args.queue)
    if len(specs) > 1:
        for number, node in enumerate(per_node, start=1):
            hours = sum(spec.cfg.walltime_seconds + JOB_HEADROOM_S for spec in node) / 3600
            print(f"node {number} (up to {hours:.0f} h): " + ", then ".join(spec.name for spec in node))

    attrs = [f"group_list={group}"]
    held = [_last_active_job(out / "jobs" / "jobs.txt") for out in outs]
    busy = [f"{out} (job {job})" for out, job in zip(outs, held, strict=True) if job]
    if busy and not args.resume:
        # before its first checkpoint a run's directory looks empty, so check_run_dir cannot see the earlier job
        sys.exit(
            f"a job PBS still holds writes to {', '.join(busy)}: wait for it or qdel it, or copy the spec to a new "
            "name for a second run"
        )
    prev = sorted({job for job in held if job})
    if prev:
        attrs.append("depend=afterany:" + ":".join(prev))
    digests = [spec_digest(spec) for spec in specs]
    # one entry per run, joined as PATH is
    env = [
        "VR_SPEC=" + ":".join(_safe(str(spec.path), "spec path") for spec in specs),
        "VR_SPEC_DIGEST=" + ":".join(digests),
        "VR_OUT=" + ":".join(_safe(str(out), "output directory") for out in outs),
        f"VR_RESUME={int(args.resume)}",
    ]
    env += [f"{k}={_safe(os.environ[k], k)}" for k in PASS_THROUGH if k in os.environ]
    name = specs[0].name if len(specs) == 1 else f"{specs[0].name}_and_{len(specs) - 1}_more"
    cmd = _qsub_command(name, args.queue, args.nodes, walltime, outs[0] / "jobs", attrs, env)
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
