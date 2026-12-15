"""Nested sampling with stock nautilus-sampler on the retrieval's likelihood.

    python -m retrieval_framework.run_nautilus runs/<case>/<name>.yaml [--resume] [--dry-run]

Every likelihood call goes through the pipeline's batched chemistry and RT on the lane queue. A non-finite forward, a
T-P draw outside the window, and a solve that does not certify (count_max exhausted or stalled) get log L = -inf, so
the evidence is a zero-filled box evidence, ``logZ_box``, which depends on the solver settings. Every solve starts
cold by default. With the experimental ``sampler.warm_starts`` each solve continues from its nearest certified
column, so the posterior and evidence are approximate. A warm run's guard on its tally and its end-of-run cold
spot-check end it with an error when either does not pass (``warm_checks``). docs/method.md describes the output
files, the sampler settings, the startup check and the lanes.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from retrieval_framework import config_schema as C, constants, hardware, provenance, warm_checks
from retrieval_framework.anchors import Anchors, atomic_savez
from retrieval_framework.batch_profiler import BatchProfiler
from retrieval_framework.chunks import Rejections, cold_log_l, pad, verdict
from retrieval_framework.run_setup import (
    TALLY_FILE,
    check_run_dir,
    export_runtime,
    load_spec,
    lock_run_dir,
    set_observations,
    setup_logging,
    spec_digest,
    write_run_identity,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import nautilus
    from jax.typing import ArrayLike

    from retrieval_framework.pipeline import Pipeline
    from retrieval_framework.run_setup import Spec

__all__ = [
    "NautilusSettings",
    "lanes_and_batch",
    "main",
    "make_loglike",
    "make_sampler",
    "nautilus_settings",
    "startup_check",
]

log = logging.getLogger("retrieval")


def startup_check(log10_kzz: ArrayLike, in_window: np.ndarray, kept: np.ndarray, counts: dict) -> list[str]:
    """Return the first chunk's verdict: one line per decade of ``log10_kzz`` with its in-window and kept draws.

    Parameters
    ----------
    log10_kzz : array-like [n]
        log10 Kzz of each draw at the reference pressure.
    in_window : array of bool [n]
        The draws whose T-P is in the window.
    kept : array of bool [n]
        The draws with a certified, finite log L.
    counts : dict
        The chunk's rejection classes, for the message.

    Returns
    -------
    list of str
        The lines for the log.

    Raises
    ------
    RuntimeError
        If nothing was kept, or a decade with ``constants.STARTUP_MIN_DRAWS`` or more in-window draws kept none: the
        posterior there would be cut by the solver, not by the data.
    """
    dec = np.floor(np.asarray(log10_kzz, np.float64)[in_window]).astype(int)
    ok = np.asarray(kept, bool)[in_window]
    lines, cut = [], []
    for d in np.unique(dec):
        n, k = int((dec == d).sum()), int(ok[dec == d].sum())
        thin = " (too few to judge)" if n < constants.STARTUP_MIN_DRAWS else ""
        lines.append(f"startup: log10 Kzz [{d}, {d + 1}): {n} in window, {k} kept{thin}")
        if n >= constants.STARTUP_MIN_DRAWS and k == 0:
            cut.append(f"[{d}, {d + 1})")
    if not ok.any():
        raise RuntimeError(
            "startup check: no draw of the first chunk was kept "
            f"({', '.join(f'{v} {c}' for c, v in counts.items())}); the run cannot start. " + " | ".join(lines)
        )
    if cut:
        raise RuntimeError(
            f"startup check: no in-window cold draw certified in log10 Kzz {', '.join(cut)} "
            f"(>= {constants.STARTUP_MIN_DRAWS} draws each): the posterior there would be cut by the "
            "solver, not the data. Narrow prior_lnKzz to exclude it, or measure the "
            "count_max that certifies it before raising the cap. " + " | ".join(lines)
        )
    return lines


class _ChunkLogs:
    """What a run keeps per chunk: the tally, the batch log, and the rejected and nuisance files."""

    def __init__(
        self, tally: dict, batch_log: Path | None, rejects: Path | None, nuisance: Path | None, lanes: int | None = None
    ) -> None:
        self.tally, self.batch_log, self.rejects, self.nuisance = tally, batch_log, rejects, nuisance
        self.n_rej = self.n_nui = 0
        # The slow-chunk report: the best seconds per solver iteration of each mode, from this run's earlier chunks too.
        self.lanes = lanes
        self.best: dict[str, float] = {}
        self.compiled: set[str] = set()
        if lanes and batch_log is not None and batch_log.is_file():
            for row in map(json.loads, batch_log.read_text().splitlines()):
                if rate := _iteration_seconds(row["t"], np.asarray(row["acc"]), lanes):
                    self.best[row["mode"]] = min(self.best.get(row["mode"], rate), rate)
        if rejects is not None:
            rejects.mkdir(parents=True, exist_ok=True)
            self.n_rej = len(list(rejects.glob("rejected_*.npz")))
        if nuisance is not None:
            nuisance.mkdir(parents=True, exist_ok=True)
            self.n_nui = len(list(nuisance.glob("nuisance_*.npz")))

    def write(
        self, z: np.ndarray, log_l: np.ndarray, rej: Rejections, acc: np.ndarray, warm: bool, t: float, nuis: Any
    ) -> None:
        """Log one chunk of ``len(z)`` rows; ``nuis`` holds the evaluator's group statistics, one row per input row."""
        dead = rej.dead
        mode = "warm" if warm else "cold"
        if self.batch_log is not None:
            with self.batch_log.open("a") as fh:
                fh.write(json.dumps({"t": round(t, 2), "mode": mode, "acc": acc.tolist()}) + "\n")
        if self.lanes and (rate := _iteration_seconds(t, acc, self.lanes)):
            self._report_if_slow(mode, rate)
        if self.rejects is not None and dead.any():
            atomic_savez(
                self.rejects / f"rejected_{self.n_rej:05d}.npz",
                z=z[dead],
                cls=rej.code()[dead].astype(np.int8),
                acc=acc[dead].astype(np.int64),
                warm=np.int8(warm),
            )
            self.n_rej += 1
        if self.nuisance is not None and not dead.all():
            stats = np.asarray(nuis, np.float64)[: len(z)]
            atomic_savez(
                self.nuisance / f"nuisance_{self.n_nui:05d}.npz", z=z[~dead], log_l=log_l[~dead], stats=stats[~dead]
            )
            self.n_nui += 1
        for key, v in (
            ("n_eval", len(z)),
            *((name, mask.sum()) for name, mask in rej._asdict().items()),
            (f"n_{mode}", len(z)),
            (f"{mode}_certified", (~dead).sum()),
            (f"{mode}_steps_certified", acc[~dead].sum()),
        ):
            self.tally[key] = self.tally.get(key, 0) + int(v)
        if warm:  # the no-start guard's denominator (warm_checks.guards)
            self.tally["warm_in_window"] = self.tally.get("warm_in_window", 0) + int((~rej.tp_out).sum())

    def _report_if_slow(self, mode: str, rate: float) -> None:
        """Warn when a chunk is far slower per solver iteration than this run's best of its mode.

        A mode's first chunk in a process also pays the compile, so it is not judged.
        """
        best = self.best.get(mode)
        if best is not None and mode in self.compiled and rate > constants.SLOW_CHUNK_FACTOR * best:
            log.warning(
                "nautilus: a %s chunk took %.3g s per solver iteration, %.1f times this run's best (%.3g). On a CPU "
                "another job on this run's cores does this: pin the run to free cores, or start it with "
                "OMP_NUM_THREADS=1.",
                mode,
                rate,
                rate / best,
                best,
            )
            self.tally["slow_chunks"] = self.tally.get("slow_chunks", 0) + 1
        self.compiled.add(mode)
        self.best[mode] = rate if best is None else min(best, rate)


def _iteration_seconds(t: float, acc: np.ndarray, lanes: int) -> float | None:
    """Return a chunk's wall seconds per solver iteration, or None when no row was solved.

    The batched loop runs until its last lane ends: at least the longest solve, and at least the total over the lanes.
    """
    n = max(int(acc.max(initial=0)), -(-int(acc.sum()) // lanes))
    return t / n if n else None


def make_loglike(
    pipe: Pipeline,
    n_batch: int,
    tally: dict,
    anchors: Anchors | None = None,
    batch_log: Path | None = None,
    prof: BatchProfiler | None = None,
    rejects: Path | None = None,
    nuisance: Path | None = None,
    startup_kzz: Callable[[np.ndarray], np.ndarray] | None = None,
    slow_lanes: int | None = None,
    cold: Callable[..., Any] | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build the batched log-likelihood of unit-cube points, -inf on every rejection class.

    Calls a jitted evaluator at one fixed width: a short last chunk is padded with masked copies of its last row, and
    those and the T-P-invalid rows take no chemistry step and no RT.

    Parameters
    ----------
    pipe : pipeline.Pipeline
        The pipeline.
    n_batch : int
        The evaluator's width.
    tally : dict
        Receives this call's counts.
    anchors : Anchors, optional
        A chunk starts from the nearest certified column once one exists, and every certified column becomes an
        anchor.
    batch_log : pathlib.Path, optional
        Each chunk appends its wall time, mode and accepted step counts here.
    prof : BatchProfiler, optional
        The profiling hook.
    rejects : pathlib.Path, optional
        Each chunk writes its rejected rows here as one npz.
    nuisance : pathlib.Path, optional
        With integrated nuisances, each chunk writes its certified rows' ``z``, ``log_l`` and ``stats`` here before
        nautilus sees them.
    startup_kzz : callable, optional
        From theta rows [n, n_dim] to log10 Kzz (cm^2/s) at the report's reference pressure, in the case's Kzz mode;
        the first chunk is then the run's startup check.
    slow_lanes : int, optional
        The chemistry queue's lane count. Given, a chunk ``constants.SLOW_CHUNK_FACTOR`` times slower per solver
        iteration than the run's best is reported in the log and counted in ``tally["slow_chunks"]``.
    cold : callable, optional
        The jitted cold evaluator, ``pipe.fwd.rt.jit(pipe._make_batch_eval("cold"))``; built here if not given. A
        caller that solves more rows cold later (``chunks.cold_log_l``) passes its own, so it compiles once.

    Returns
    -------
    callable
        ``loglike(Z)``, from [n, n_dim] to [n].
    """
    import jax
    import jax.numpy as jnp

    from retrieval_framework import pipeline as P

    Y0, refs0 = P._blank_state(pipe, n_batch)
    k = int(pipe.n_chem_tp)
    logs = _ChunkLogs(tally, batch_log, rejects, nuisance, slow_lanes)
    fns = {"cold": cold or pipe.fwd.rt.jit(pipe._make_batch_eval("cold"))}
    if anchors is not None:
        fns["warm"] = pipe.fwd.rt.jit(pipe._make_batch_eval("warm"))

    def loglike(Z: np.ndarray) -> np.ndarray:
        """Evaluate unit-cube points in chunks of ``n_batch``."""
        nonlocal startup_kzz  # cleared once the first chunk has passed the startup check
        Z = np.atleast_2d(np.asarray(Z, np.float64))
        out = np.empty(len(Z))
        for i in range(0, len(Z), n_batch):
            m = min(n_batch, len(Z) - i)
            Zc, Uj, tp_in, act = pad(pipe, Z[i : i + m], n_batch)
            if prof is not None:
                prof.batch_begin()
            t0 = time.perf_counter()
            warm = False
            if anchors is not None and len(anchors) > 0:
                warm = True
                # A guess built from another draw's column can be no physical state for this draw, which the solve
                # ends at step zero: the start is the nearest anchor that gives one (notes "Warm starts").
                ok = partial(pipe.warm_start_ok_batch, Uj)
                idx, dist, rank = anchors.nearest_physical(Zc[:, :k], ok, constants.WARM_START_TRIES, np.asarray(act))
                for key, n in (("warm_start_moved", rank > 0), ("warm_start_none", rank < 0)):
                    tally[key] = tally.get(key, 0) + int(n[:m].sum())
                Yw, rw = anchors.columns(idx)
                L, Ynew, rnew, st = fns["warm"](Uj, jnp.asarray(Yw, pipe.dtype), jnp.asarray(rw, pipe.dtype), act)
                # A warm start that froze at dt_min is re-solved cold, alone; a cold freeze still stops the run.
                fz = act & (st.reason == constants.TERM_DT_MIN_FROZEN)
                if n_fz := int(fz.sum()):
                    L, Ynew, rnew, st = P.take_rows(fz, (L, Ynew, rnew, st), fns["cold"](Uj, Y0, refs0, fz))
                    tally["warm_frozen_resolved_cold"] = tally.get("warm_frozen_resolved_cold", 0) + n_fz
            else:
                L, Ynew, rnew, st = fns["cold"](Uj, Y0, refs0, act)
            L, acc, rej = verdict(pipe, Zc, m, tp_in, L, st)
            dead = rej.dead
            out[i : i + m] = np.where(dead, -np.inf, L)
            if startup_kzz is not None:
                th = np.asarray(jax.device_get(pipe.theta_batch(Uj)), np.float64)[:m]
                counts = {
                    "T-P out": rej.tp_out.sum(),
                    "exhausted": rej.exhausted.sum(),
                    "stalled": rej.stalled.sum(),
                    "non-finite": rej.nonfinite.sum(),
                }
                for line in startup_check(startup_kzz(th), ~rej.tp_out, ~dead, counts):
                    log.info(line)
                startup_kzz = None
            logs.write(Zc[:m], out[i : i + m], rej, acc, warm, time.perf_counter() - t0, st.nuis if nuisance else None)
            if warm:
                tally["warm_anchor_dist_sum"] = tally.get("warm_anchor_dist_sum", 0.0) + float(dist[:m].sum())
            if anchors is not None:
                alive = ~dead
                anchors.add(
                    Zc[:m][alive][:, :k],
                    np.asarray(jax.device_get(Ynew), np.float64)[:m][alive],
                    np.asarray(jax.device_get(rnew), np.float64)[:m][alive],
                )
        return out

    return loglike


class NautilusSettings(NamedTuple):
    """A run's nautilus settings, built once from its specification and the fixed choices in ``constants``.

    Attributes
    ----------
    n_live, n_update, n_batch, n_eff : int
        Live points, live points per bound update, points per batch, and the effective samples nautilus stops at.
    warm : bool
        Whether solves continue from the nearest certified column.
    seed : int
        The sampler's seed.
    """

    n_live: int
    n_update: int
    n_batch: int
    n_eff: int
    warm: bool
    seed: int

    def identity(self) -> str:
        """Return the part of the checkpoint identity that the settings fix; nautilus restores none of them."""
        return (
            f"|{'warm' if self.warm else 'cold'}"
            f"|n_batch={self.n_batch}|n_live={self.n_live}|n_update={self.n_update}|f_live={constants.F_LIVE}"
            f"|enlarge_per_dim={constants.ENLARGE_PER_DIM}|networks={constants.N_NETWORKS}xrelu|stock"
        )

    def record(self) -> dict[str, Any]:
        """Return the settings as the run's log and summary state them."""
        return {
            "n_live": self.n_live,
            "n_batch": self.n_batch,
            "n_update": self.n_update,
            "f_live": constants.F_LIVE,
            "enlarge_per_dim": constants.ENLARGE_PER_DIM,
            "networks": f"{constants.N_NETWORKS}x relu (nautilus default)",
            "discard_exploration": constants.DISCARD_EXPLORATION,
        }


def nautilus_settings(spec: Spec) -> NautilusSettings:
    """Return a specification's nautilus settings.

    Parameters
    ----------
    spec : run_setup.Spec
        The specification.

    Returns
    -------
    NautilusSettings
        The settings; n_update is ``n_live // constants.N_LIVE_PER_UPDATE``.
    """
    n_live = int(spec.sampler.n_live)
    return NautilusSettings(
        n_live=n_live,
        n_update=n_live // constants.N_LIVE_PER_UPDATE,
        n_batch=lanes_and_batch(spec)[1],
        n_eff=int(spec.sampler.n_eff),
        warm=bool(spec.sampler.warm_starts),
        seed=int(C.need(spec.cfg.seed, "seed")),
    )


def make_sampler(
    loglike: Callable[[np.ndarray], np.ndarray],
    n_dim: int,
    settings: NautilusSettings,
    filepath: str | None = None,
    resume: bool = False,
) -> nautilus.Sampler:
    """Return the stock nautilus sampler with a run's settings.

    The prior is the identity on the unit cube, since the pipeline maps u = logit(z) to theta; ``loglike`` is
    vectorized.

    Parameters
    ----------
    loglike : callable
        From [n, n_dim] to [n].
    n_dim : int
        The dimension.
    settings : NautilusSettings
        Live points, update, batch and seed.
    filepath : str, optional
        The checkpoint.
    resume : bool, optional
        Continue the checkpoint.

    Returns
    -------
    nautilus.Sampler
        The sampler.
    """
    import nautilus

    return nautilus.Sampler(
        lambda z: z,
        loglike,
        n_dim=n_dim,
        n_live=settings.n_live,
        n_update=settings.n_update,
        enlarge_per_dim=constants.ENLARGE_PER_DIM,
        n_networks=constants.N_NETWORKS,
        n_batch=settings.n_batch,
        vectorized=True,
        pass_dict=False,
        seed=settings.seed,
        filepath=filepath,
        resume=resume,
    )


def _differing(old: Any, new: Any, path: str = "") -> list[str]:
    """Return the dotted keys whose values differ between two manifests."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [d for k in sorted(set(old) | set(new)) for d in _differing(old.get(k), new.get(k), f"{path}{k}.")]
    return [] if old == new else [path.rstrip(".")]


def _check_resume(digest_path: Path, want: str, ckpt_name: str, manifest: dict[str, Any]) -> None:
    """Refuse a resume whose run directory holds another target's identity, or none, naming what differs."""
    have = digest_path.read_text().strip() if digest_path.exists() else ""
    if have == want:
        return
    archived = digest_path.parent / provenance.MANIFEST_FILE
    if archived.is_file():
        # the canonical forms: what the digest covers, with tuples as JSON lists
        old = json.loads(provenance._canonical(json.loads(archived.read_text())))
        what = ", ".join(_differing(old, json.loads(provenance._canonical(manifest)))) or "no manifest key"
    else:
        what = f"unknown: no {archived.name} to compare"
    if have.partition("|")[2] != want.partition("|")[2]:
        what += "; the start policy or sampler settings"
    raise RuntimeError(
        f"nautilus resume refused: {ckpt_name} belongs to a different "
        f"target ({have or '<absent>'} vs this run's {want}); it differs in {what}. Restore "
        "the original target and settings or use a fresh output "
        "directory."
    )


def _starts(warm: bool) -> str:
    """Name the start policy."""
    return "anchored warm (growing)" if warm else "cold"


def _log_settings(spec: Any, cfg: C.Config, settings: NautilusSettings) -> None:
    """Log the run's sampler settings and the resolved Config."""
    log.info("spec=%s out_dir=%s", spec.path, cfg.out_dir)
    log.info(
        "nautilus: %s n_eff=%s cold_lanes=%s seed=%s starts=%s",
        " ".join(f"{k}={v}" for k, v in settings.record().items()),
        settings.n_eff,
        cfg.cold_lanes,
        settings.seed,
        _starts(settings.warm),
    )
    log.info(C.describe_config(cfg, spec.name))


def _saved_loglike(
    pipe: Pipeline, cfg: C.Config, out: Path, n_batch: int, warm: bool, resume: bool, tally: dict
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[..., Any]]:
    """Return the run's log-likelihood, which saves the tally after each call, atomically, and its cold evaluator."""
    import jax

    from retrieval_framework.nautilus_report import log10_kzz_at_report_level

    anchors = Anchors(out / "anchors", int(pipe.n_chem_tp)) if warm else None
    if anchors is not None:
        log.info("nautilus: %s anchor column(s) loaded", len(anchors))
    names = list(pipe.names)

    def startup_kzz(th: np.ndarray) -> np.ndarray:
        """Return log10 Kzz at the report's reference pressure of theta rows."""
        return log10_kzz_at_report_level(C.need(cfg.vulcan_cfg_name, "vulcan_cfg_name"), th[:, names.index("lnKzz")])

    cold = pipe.fwd.rt.jit(pipe._make_batch_eval("cold"))
    like = make_loglike(
        pipe,
        n_batch,
        tally,
        anchors,
        out / "batches.jsonl",
        BatchProfiler(),
        rejects=out / "rejected",
        nuisance=out / "nuisance" if pipe.nuisance is not None else None,
        startup_kzz=None if resume else startup_kzz,
        # Only on a CPU, where another job on the run's cores is the known cause.
        slow_lanes=min(int(C.need(cfg.cold_lanes, "cold_lanes")), n_batch) if jax.default_backend() == "cpu" else None,
        cold=cold,
    )
    tally_path = out / TALLY_FILE

    def loglike_saved(Z: np.ndarray) -> np.ndarray:
        """Evaluate and save the tally."""
        L = like(Z)
        tmp = tally_path.with_name(f".{tally_path.name}.part")
        tmp.write_text(json.dumps(tally, indent=2) + "\n")
        tmp.replace(tally_path)
        return L

    return loglike_saved, cold


def _log_box_prior(pipe: Pipeline, theta: np.ndarray) -> np.ndarray:
    """Return the stated (box) prior's log density at each row of theta [n, n_dim], per unit theta.

    The sampled prior is this box inside the T-P window; a population model reweights the posterior by its ratio to it.
    """
    lo, hi = pipe.param_prior_lo, pipe.param_prior_hi
    out = np.zeros(theta.shape[0])
    for k, kind in enumerate(pipe.prior_types):
        if kind == "uniform":
            out -= np.log(hi[k] - lo[k])
        elif kind == "log10_uniform":
            out -= np.log(theta[:, k] * np.log(10.0) * (np.log10(hi[k]) - np.log10(lo[k])))
        elif kind == "exp_uniform":  # e^theta uniform: density e^theta / (e^hi - e^lo)
            out += theta[:, k] - lo[k] - np.log(np.expm1(hi[k] - lo[k]))
        elif kind == "gaussian":  # lo is the mean, hi the sigma
            out -= 0.5 * ((theta[:, k] - lo[k]) / hi[k]) ** 2 + np.log(hi[k] * np.sqrt(2.0 * np.pi))
        else:
            raise ValueError(f"prior type {kind!r} of parameter {k} has no density here: add its branch")
    return out


def _write_posterior(sampler: nautilus.Sampler, pipe: Pipeline, out: Path, want: str, seed: int) -> None:
    """Write nautilus_posterior.npz: the posterior points, the stated prior's density at each, and any nuisances."""
    from retrieval_framework import pipeline as P

    z, log_w, log_l = sampler.posterior()
    z_eq, _, log_l_eq = sampler.posterior(equal_weight=True)
    extra = {}
    if pipe.nuisance is not None:
        from retrieval_framework.nuisance import nuisance_posterior

        nu, nu_eq = nuisance_posterior(
            pipe, out / "nuisance", [(z, log_l), (z_eq, log_l_eq)], np.random.default_rng(seed + 2)
        )
        extra = {
            "nuisance_names": np.asarray(pipe.nuisance.names, dtype="<U64"),
            "nuisance": nu,
            "samples_nuisance": nu_eq,
        }
    u = np.log(z) - np.log1p(-z)
    theta = np.asarray(pipe.theta_batch(u), np.float64)
    theta_eq = np.asarray(pipe.theta_batch(np.log(z_eq) - np.log1p(-z_eq)), np.float64)
    P.save_npz(
        out / "nautilus_posterior.npz",
        param_names=np.asarray(pipe.names, dtype="<U64"),
        prior_type=np.asarray(pipe.prior_types, dtype="<U16"),
        prior_lo=pipe.param_prior_lo,
        prior_hi=pipe.param_prior_hi,
        log_prior=_log_box_prior(pipe, theta),
        target_digest=np.asarray(want),
        theta=theta,
        log_w=log_w,
        log_l=log_l,
        samples=theta_eq,
        u=u,
        logZ_box=np.asarray(sampler.log_z),
        n_like=np.asarray(sampler.n_like),
        **extra,
    )


def _write_summary(
    sampler: nautilus.Sampler,
    pipe: Pipeline,
    spec: Any,
    out: Path,
    settings: NautilusSettings,
    tally: dict,
    done: bool,
    warm_record: dict,
) -> None:
    """Write nautilus_summary.json; ``done`` is False for a run the wall budget stopped short of its ``n_eff``.

    ``warm_record`` holds a warm run's guard and spot-check, and is empty for a cold run.
    """
    import nautilus

    warm = settings.warm
    summary = {
        "logZ_box": float(sampler.log_z),
        "n_like": int(sampler.n_like),
        "n_eff": float(sampler.n_eff),
        "n_eff_target": settings.n_eff,
        "finished": bool(done),
        **settings.record(),
        "nautilus": f"{nautilus.__version__} (stock)",
        "starts": _starts(warm),
        "rejections_and_starts": tally,
        "spec": spec.name,
        "seed": settings.seed,
        "chem_rtol": pipe.fwd.chem_rtol,
        "evidence_note": "zero-filled box evidence (log L = -inf on every rejection)"
        + (
            "; APPROXIMATE: warm starts move the likelihood and which draws "
            "are rejected (warm_starts: false for an evidence claim)"
            if warm
            else ""
        ),
        **warm_record,
    }
    (out / "nautilus_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def _log_versions() -> None:
    """Log the backend, the sampler and the hardware; the first import of jax, so after the runtime export."""
    import jax
    import nautilus

    log.info(
        "jax backend=%s devices=%s nautilus %s (stock, %s)",
        jax.default_backend(),
        jax.devices(),
        nautilus.__version__,
        nautilus.__file__,
    )
    log.info("hardware: %s", hardware.hardware_profile())


def _copy_specs(spec: Any, out: Path) -> None:
    """Keep the run's spec and its vulcan3 config in the run directory."""
    shutil.copy(spec.path, out / "spec.yaml")
    shutil.copy(provenance.case_config(spec.cfg.vulcan_cfg_name)[0], out / provenance.CASE_FILE)


def _sample(sampler: nautilus.Sampler, settings: NautilusSettings, timeout: float, tally: dict) -> bool:
    """Run the sampler to its stopping rule or the timeout, and log where it ended; True if it finished."""
    log.info("nautilus: starting at n_like=%s; timeout %.2f h", sampler.n_like, timeout / 3600)
    t0 = time.perf_counter()
    done = sampler.run(
        f_live=constants.F_LIVE,
        n_eff=settings.n_eff,
        discard_exploration=constants.DISCARD_EXPLORATION,
        timeout=timeout,
        verbose=True,
    )
    log.info(
        "nautilus: %s after %.2f h | n_like=%s | log_z=%.3f | n_eff=%.0f | tally=%s",
        "finished" if done else "stopped at the wall budget",
        (time.perf_counter() - t0) / 3600,
        sampler.n_like,
        sampler.log_z,
        sampler.n_eff,
        tally,
    )
    return bool(done)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="nautilus nested sampling of one run specification")
    ap.add_argument("spec", help="the run specification, runs/<case>/<name>.yaml")
    ap.add_argument("--resume", action="store_true", help="continue the checkpoint in the run's output directory")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved settings and exit without importing jax")
    return ap.parse_args(argv)


def lanes_and_batch(spec: Spec) -> tuple[int, int]:
    """Return the lanes that run, ``cold_lanes``, and the batch width, ``sampler.n_batch``."""
    return int(C.need(spec.cfg.cold_lanes, "cold_lanes")), int(spec.sampler.n_batch)


def main(argv: list[str] | None = None) -> None:
    """Run one specification, from the runtime export to the certificate.

    Refuses a resume across a change of target or sampler settings.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default ``sys.argv``. A warm run whose guard or cold spot-check did not pass ends with
        ``warm_checks.WarmCheckError``, once its files are written.

    Raises
    ------
    RuntimeError
        If another run holds the run directory, or the spec or its vulcan3 config changed while the run was starting.
    """
    t_start = time.time()
    args = _parse_args(argv)
    spec = load_spec(args.spec)
    files_at_load = spec_digest(spec)
    cfg = spec.cfg
    lanes, n_batch = lanes_and_batch(spec)
    settings = nautilus_settings(spec)
    if args.dry_run:
        print(C.describe_config(cfg, spec.name))
        print(f"sampler: {spec.sampler}\nruntime: {spec.runtime}\nout_dir: {cfg.out_dir}")
        print(f"lanes: {lanes}   batch: {n_batch} points")
        return
    export_runtime(spec.runtime)
    C.export_network(cfg)
    out: Path = cfg.out_dir  # type: ignore[assignment]  # load_spec sets it
    ckpt = out / "nautilus_checkpoint.hdf5"
    resume = bool(args.resume)
    check_run_dir(out, resume, spec.sampler.warm_starts, cfg.integrate_nuisance)
    out.mkdir(parents=True, exist_ok=True)
    with lock_run_dir(out):  # before the run's first write, held to its end
        setup_logging(out / "run.log")
        _log_settings(spec, cfg, settings)
        _log_versions()

        from retrieval_framework import pipeline as P

        t0 = time.perf_counter()
        pipe = P.build_pipeline(cfg)
        log.info("Built pipeline in %.1fs | n_dim=%s: %s", time.perf_counter() - t0, pipe.n_dim, pipe.names)
        obs_save = set_observations(cfg, pipe, P)

        # Before anything in the run directory is written. The start policy, the batch width and the sampler settings
        # (nautilus restores none of them) are part of the target, so a resume cannot switch them.
        digest_path = out / "target_digest.txt"
        want = pipe.target_digest + settings.identity()
        if resume:
            _check_resume(digest_path, want, ckpt.name, pipe.target_manifest)
        if spec_digest(spec) != files_at_load:
            raise RuntimeError(
                f"{spec.path} or its vulcan3 config changed while the run was starting, so the model that was built is "
                "not the one the files now state. Start the run again."
            )
        write_run_identity(cfg, pipe, spec, obs_save)
        _copy_specs(spec, out)
        digest_path.write_text(want + "\n")

        tally = json.loads((out / TALLY_FILE).read_text()) if resume else {}
        like, cold = _saved_loglike(pipe, cfg, out, n_batch, settings.warm, resume, tally)
        sampler = make_sampler(like, pipe.n_dim, settings, filepath=str(ckpt), resume=resume)
        budget = float(cfg.walltime_seconds)
        timeout = max(budget - (time.time() - t_start), 60.0) if budget > 0 else float("inf")
        done = _sample(sampler, settings, timeout, tally)
        warm_record = {"warm_start_guards": warm_checks.guards(tally)} if settings.warm else {}
        if not done:
            log.warning("nautilus did not finish: resubmit with --resume (the checkpoint is %s).", ckpt)
            # The posterior discards the exploration phase, and nautilus then refills its shells one at a time: until
            # each holds points again the posterior is missing whole shells.
            if not (sampler.explored and np.all(sampler.shell_n > 0)):
                log.warning(
                    "It stopped before every shell was sampled again after exploration: no posterior is written."
                )
                return
            log.warning(
                "Writing the posterior at n_eff %.0f of the %s asked for; the summary records finished: false.",
                sampler.n_eff,
                settings.n_eff,
            )

        _write_posterior(sampler, pipe, out, want, settings.seed)
        if settings.warm:
            # The job's wall is the governor plus JOB_HEADROOM_S (tools/submit.py): the check may use half of that.
            left = budget + constants.JOB_HEADROOM_S / 2 - (time.time() - t_start) if budget > 0 else float("inf")
            solve = partial(cold_log_l, pipe, cold, n_batch)
            warm_record["spot_check"] = warm_checks.spot_check(out, solve, settings.seed, n_batch, left)
        _write_summary(sampler, pipe, spec, out, settings, tally, done, warm_record)
        log.info("wrote %s and nautilus_summary.json", out / "nautilus_posterior.npz")
        from retrieval_framework.nautilus_report import write_certificate

        log.info("wrote %s", write_certificate(out))
        warm_checks.raise_if_failed({**warm_record, "finished": done}, out)


if __name__ == "__main__":
    main()
