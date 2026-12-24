"""One chunk of unit-cube points through a batched chemistry evaluator, as ``run_nautilus`` evaluates it.

The padding to the evaluator's width and the active mask, the host-side verdict with its rejection classes, and the cold
solves of extra rows that the end-of-run spot-check uses, at the run's step cap and at its second one. docs/method.md
"Sampler" states the padding rule.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from retrieval_framework import constants

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from retrieval_framework.pipeline import Pipeline

__all__ = ["Rejections", "classify", "cold_log_l", "cold_log_l_at_cap", "differing_keys", "pad", "verdict"]


class Rejections(NamedTuple):
    """A chunk's rejected rows, one mask per class."""

    tp_out: np.ndarray
    exhausted: np.ndarray
    stalled: np.ndarray
    nonfinite: np.ndarray

    @property
    def dead(self) -> np.ndarray:
        """Return the rows of any class."""
        return self.tp_out | self.exhausted | self.stalled | self.nonfinite

    def code(self) -> np.ndarray:
        """Return each row's class: 0 T-P out, 1 exhausted, 2 stalled, 3 otherwise."""
        return np.where(self.tp_out, 0, np.where(self.exhausted, 1, np.where(self.stalled, 2, 3)))


def classify(
    tp_in: np.ndarray, conv: np.ndarray, acc: np.ndarray, L: np.ndarray, count_max: int, reject_below: float
) -> Rejections:
    """Sort a chunk's rows into the rejection classes.

    Solver state first: the warm evaluator already floors L on a stalled or exhausted exit, which is not a non-finite
    forward. A solve certified at cap or cap + 1 is kept.

    Parameters
    ----------
    tp_in : numpy.ndarray of bool [n]
        The rows whose T-P profile is in the window.
    conv : numpy.ndarray of bool [n]
        The rows the solver certified.
    acc : numpy.ndarray of int [n]
        Accepted solver steps.
    L : numpy.ndarray [n]
        log L.
    count_max : int
        The step cap.
    reject_below : float
        log L at or below this is a rejection.

    Returns
    -------
    Rejections
        One mask per class.
    """
    tp_out = ~tp_in
    exhausted = ~tp_out & ~conv & (acc >= count_max)
    stalled = ~tp_out & ~exhausted & ~conv
    nonfinite = ~tp_out & ~exhausted & conv & (~np.isfinite(L) | (L <= reject_below))
    return Rejections(tp_out, exhausted, stalled, nonfinite)


def pad(pipe: Pipeline, Zc: np.ndarray, n_batch: int) -> tuple[np.ndarray, Any, np.ndarray, Any]:
    """Pad a chunk with copies of its last row to the evaluator's width.

    Parameters
    ----------
    pipe : pipeline.Pipeline
        The pipeline.
    Zc : numpy.ndarray [m, n_dim]
        Unit-cube points, m <= ``n_batch``.
    n_batch : int
        The evaluator's width.

    Returns
    -------
    tuple
        The padded points [n_batch, n_dim], their u on the device, the T-P window mask [n_batch] and the active mask
        on the device [n_batch]: the real rows in the window.
    """
    import jax
    import jax.numpy as jnp

    m = len(Zc)
    if m < n_batch:
        Zc = np.concatenate([Zc, np.repeat(Zc[-1:], n_batch - m, axis=0)])
    Uj = jnp.asarray(np.log(Zc) - np.log1p(-Zc), pipe.dtype)
    # Not bitwise for the kept rows: fewer jobs on the lane queue shift the shared refresh cadence.
    tp_in = np.asarray(jax.device_get(pipe.tp_valid_batch(Uj)), bool)
    return Zc, Uj, tp_in, jnp.asarray((np.arange(n_batch) < m) & tp_in)


def verdict(
    pipe: Pipeline, Zc: np.ndarray, m: int, tp_in: np.ndarray, L: Any, st: Any, *, abort_on_frozen: bool = True
) -> tuple[np.ndarray, np.ndarray, Rejections]:
    """Stop on a column frozen at dt_min, then bring a chunk's first ``m`` rows to the host and classify them.

    Parameters
    ----------
    pipe : pipeline.Pipeline
        The pipeline.
    Zc : numpy.ndarray [n_batch, n_dim]
        The padded points.
    m : int
        The real rows.
    tp_in : numpy.ndarray of bool [n_batch]
        The T-P window mask.
    L : array [n_batch]
        The evaluator's log L.
    st : stats
        The evaluator's solver statistics (``acc``, ``conv_ok``, ``reason``, ``last_delta``).
    abort_on_frozen : bool
        False only for the spot-check's cold solve, which counts a frozen row instead (``cold_log_l``).

    Returns
    -------
    tuple
        log L [m], accepted steps [m] and the rejection classes.
    """
    import jax

    from retrieval_framework import pipeline as P

    if abort_on_frozen:
        P._abort_if_frozen(st.reason, st.last_delta, Zc[:m], pipe.fwd.chem_rtol)
    L = np.asarray(jax.device_get(L), np.float64)[:m]
    acc = np.asarray(jax.device_get(st.acc), np.int64)[:m]
    conv = np.asarray(jax.device_get(st.conv_ok), bool)[:m]
    return L, acc, classify(tp_in[:m], conv, acc, L, int(pipe.fwd.chem.count_max), constants.REJECT_BELOW)


def cold_log_l(pipe: Pipeline, cold: Callable[..., Any], n_batch: int, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the log-likelihood of unit-cube points solved cold, as the run's cold chunks are; nothing is logged.

    Unlike a run's chunk, a column frozen at dt_min stops nothing here: the end-of-run spot-check counts it as a row
    that does not certify.

    Parameters
    ----------
    pipe : pipeline.Pipeline
        The run's pipeline.
    cold : callable
        The run's jitted cold evaluator (``run_nautilus.make_loglike``'s ``cold``), so nothing compiles again.
    n_batch : int
        The evaluator's width: the points go through in padded chunks of it.
    Z : numpy.ndarray [n, n_dim]
        Unit-cube points.

    Returns
    -------
    tuple of numpy.ndarray
        log L [n], -inf on every rejection class and every frozen row, and the rows frozen at dt_min [n] (bool).
    """
    import jax

    from retrieval_framework import pipeline as P

    Y0, refs0 = P._blank_state(pipe, n_batch)
    out = np.empty(len(Z))
    frozen = np.zeros(len(Z), bool)
    for i in range(0, len(Z), n_batch):
        m = min(n_batch, len(Z) - i)
        Zc, Uj, tp_in, act = pad(pipe, Z[i : i + m], n_batch)
        L, _, _, st = cold(Uj, Y0, refs0, act)
        L, _, rej = verdict(pipe, Zc, m, tp_in, L, st, abort_on_frozen=False)
        frozen[i : i + m] = np.asarray(jax.device_get(st.reason))[:m] == constants.TERM_DT_MIN_FROZEN
        out[i : i + m] = np.where(rej.dead | frozen[i : i + m], -np.inf, L)
    return out, frozen


def cold_log_l_at_cap(
    pipe: Pipeline, n_batch: int, out: Path, count_max: int
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return ``cold_log_l`` on a second build of a finished run's pipeline, at another step cap and a looser floor.

    Both are constants of a build, so the end-of-run spot-check's second cold solve needs one. Its vulcan3 config is
    the run's copy with ``count_max`` and ``atol`` (``constants.SPOT_CHECK_SECOND_ATOL``) changed, written to ``out``;
    the run's own observations go in as they are, so the build differs from the run's in those two alone. The run's
    network is the same, which one process allows.

    Parameters
    ----------
    pipe : pipeline.Pipeline
        The run's pipeline, with its observations set.
    n_batch : int
        The evaluator's width.
    out : pathlib.Path
        The run's output directory, holding its vulcan3 config as ``provenance.CASE_FILE``.
    count_max : int
        The second build's step cap.

    Returns
    -------
    callable
        ``cold_log_l`` on the second build: from unit-cube points [n, n_dim] to log L [n] and the frozen rows [n].

    Raises
    ------
    RuntimeError
        If the run's pipeline has no observations, a case file is not the one the run solved with, the second config
        differs from the run's copy beyond the two keys or is not the file the build loaded, the second build did not
        take the cap, or its target differs from the run's beyond the config's name and bytes.
    """
    import hashlib
    from dataclasses import replace

    from retrieval_framework import pipeline as P, provenance
    from retrieval_framework.warm_checks import SPOT_CASE_FILE

    if pipe.obs_depth is None or pipe.obs_sigma is None:
        raise RuntimeError("the run's pipeline has no observations: set them before building its second evaluator")
    provenance.check_case_file(out, pipe.cfg.vulcan_cfg_name)  # the files the run solved with, by its manifest
    changes = {"count_max": count_max, "atol": constants.SPOT_CHECK_SECOND_ATOL}
    want = {**provenance.case_config(str(out / provenance.CASE_FILE))[1], **changes}
    case = provenance.write_case_variant(str(out / provenance.CASE_FILE), out / SPOT_CASE_FILE, **changes)
    sha = hashlib.sha256(case.read_bytes()).hexdigest()
    got = provenance.case_config(str(case))[1]
    if got != want:
        keys = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
        raise RuntimeError(
            f"the spot-check's second config {case} differs from the run's copy in {keys}, not in "
            f"{sorted(changes)} alone: provenance.write_case_variant must change only the keys it is given"
        )
    second = P.build_pipeline(replace(pipe.cfg, vulcan_cfg_name=str(case)))
    if int(second.fwd.chem.count_max) != int(count_max):
        raise RuntimeError(f"the spot-check's second build has step cap {second.fwd.chem.count_max}, not {count_max}")
    second.set_observations(pipe.obs_depth, pipe.obs_sigma)
    loaded = second.target_manifest["case_inputs"]["config"]["sha256"]
    if loaded != sha:  # the bytes checked above are the bytes the build loaded
        raise RuntimeError(
            f"{case} changed between its check and the second build (sha256 {loaded[:12]}, checked {sha[:12]}): "
            "nothing may write to the run directory while the check runs. Resume the run to make the check again."
        )
    # Every input of the second build is the run's but its vulcan3 config's name and bytes. The code state stays in:
    # it binds the data files packaged under a repository's src/, which the second build reads again.
    ordinary = {"config.vulcan_cfg_name", "case_inputs.config.path", "case_inputs.config.sha256"}
    changed = [k for k in differing_keys(pipe.target_manifest, second.target_manifest) if k not in ordinary]
    if changed:
        raise RuntimeError(
            f"the spot-check's second build differs from the run in {changed}, beyond its vulcan3 config: a file the "
            "run read, data or source under a repository's src/, has changed since it started. Restore it, then resume "
            "the run to make the check again."
        )
    return partial(cold_log_l, second, second.fwd.rt.jit(second._make_batch_eval("cold")), n_batch)


def differing_keys(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Return the dotted keys whose values differ between two target manifests, in the canonical form hashed."""
    import json

    from retrieval_framework import provenance

    def walk(a: Any, b: Any, path: str) -> list[str]:
        if isinstance(a, dict) and isinstance(b, dict):
            return [d for k in sorted(set(a) | set(b)) for d in walk(a.get(k), b.get(k), f"{path}{k}.")]
        return [] if a == b else [path.rstrip(".")]

    return walk(json.loads(provenance._canonical(old)), json.loads(provenance._canonical(new)), "")
