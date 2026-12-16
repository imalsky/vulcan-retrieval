"""A warm-started run's own checks: the guard on its tally and the spot-check at its end, and the caveat they give.

Neither changes the likelihood. A guard past its limit, or a spot-check that crashed, passed a limit or was skipped by
a finished run, ends the run and its report with an error, once their files are written. docs/method.md "Warm starts"
states them; notes.md "Warm starts" holds the measurements behind their limits.
"""

from __future__ import annotations

import json
import logging
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from retrieval_framework import constants

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

__all__ = ["SPOT_CHECK_FILE", "SPOT_ROWS_FILE", "WarmCheckError", "caveat", "guards", "raise_if_failed", "spot_check"]

log = logging.getLogger("retrieval")

SPOT_CHECK_FILE = "spot_check.json"
SPOT_ROWS_FILE = "spot_check_rows.npz"  # each row the spot-check solved, so a failed check can be traced to its rows


class WarmCheckError(RuntimeError):
    """A warm run's guard or its cold spot-check did not pass, so the run is not reportable."""


def raise_if_failed(summ: dict, out: Path) -> None:
    """Raise unless a warm run's checks passed; call it once the run's or the report's files are written.

    Parameters
    ----------
    summ : dict
        The run's summary (``nautilus_summary.json``): its ``warm_start_guards`` and ``spot_check``, where a check
        with no record is not judged, and ``finished``. A run the governor stopped is resumed anyway, and its resume
        makes the check again, so a check it had no time for is not an error.
    out : pathlib.Path
        The run's output directory, named in the error.

    Raises
    ------
    WarmCheckError
        If the guard holds a warning, or the spot-check crashed, holds a warning, or was skipped by a finished run.
    """
    found = list((summ.get("warm_start_guards") or {}).get("warnings", []))
    spot = summ.get("spot_check")
    if spot is not None and spot["status"] == "skipped":
        if summ["finished"]:
            found.append(
                f"The spot-check was skipped: {spot['reason']}. Resume the run: a finished run's resume only "
                "makes the check again, with the whole wall budget."
            )
    elif spot is not None and spot["status"] == "failed":
        found.append(f"The spot-check crashed: {spot['error']}.")
    elif spot is not None:
        found += spot["warnings"]
    if found:
        raise WarmCheckError(
            f"{out}: the warm-start checks did not pass, so this run is not reportable. "
            + " ".join(found)
            + " Its files are written. Where a limit was passed, find why the warm and cold solves differ before any "
            "resume. Never raise a limit to pass a run."
        )


def guards(tally: dict) -> dict[str, Any]:
    """Return a warm run's guard on its tally: the numbers, and a warning if its limit is passed.

    Parameters
    ----------
    tally : dict
        The run's tally (``nautilus_tally.json``), summed over its jobs.

    Returns
    -------
    dict
        ``warm_start_none_frac``: the share of the in-window warm rows with no physical start among the anchors tried;
        ``skipped``: the guard, if it could not be computed, and why; ``warnings``: the limit passed.
    """
    warm_in = tally.get("warm_in_window", 0)
    out: dict[str, Any] = {"warm_in_window": warm_in, "skipped": [], "warnings": []}
    if warm_in:
        none = out["warm_start_none_frac"] = tally.get("warm_start_none", 0) / warm_in
        if none > constants.WARM_NONE_WARN_FRAC:
            out["warnings"].append(
                f"{none:.2%} of the in-window warm rows had no physical start among the {constants.WARM_START_TRIES} "
                f"nearest anchors and were rejected at step zero (limit {constants.WARM_NONE_WARN_FRAC:.1%})."
            )
    else:
        out["skipped"].append("no-start guard: no in-window warm row")
    for w in out["warnings"]:
        log.warning("warm-start guard: %s", w)
    return out


def _first_cold_batch_seconds(batch_log: Path) -> float | None:
    """Return the wall time of the run's first cold batch, or None when the batch log holds none."""
    if not batch_log.is_file():
        return None
    for row in map(json.loads, batch_log.read_text().splitlines()):
        if row["mode"] == "cold":
            return float(row["t"])
    return None


def _rejected_at_cap(rejects: Path, n_dim: int) -> np.ndarray:
    """Return the unit-cube points of every warm row the run rejected at the step cap, [n, n_dim]."""
    rows = [np.zeros((0, n_dim))]
    for f in sorted(rejects.glob("rejected_*.npz")):
        with np.load(f) as d:
            if int(d["warm"]):
                rows.append(np.asarray(d["z"], np.float64)[d["cls"] == 1])  # class 1: exhausted (chunks.Rejections)
    return np.concatenate(rows)


def _spot_check(
    out: Path,
    cold_log_l: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    seed: int,
    n_batch: int,
    seconds_left: float,
) -> dict[str, Any]:
    """Run the spot-check; ``spot_check`` holds the contract."""
    from retrieval_framework.nautilus_report import _wquant, weights

    with np.load(out / "nautilus_posterior.npz") as post:
        u, log_l, theta = (np.asarray(post[k], np.float64) for k in ("u", "log_l", "theta"))
        w, names = weights(post["log_w"]), [str(n) for n in post["param_names"]]
    rng = np.random.default_rng(seed + 3)  # seed + 1 and + 2 draw the report's spectra and the nuisance posterior
    capped = _rejected_at_cap(out / "rejected", u.shape[1])
    n_capped = min(constants.SPOT_CHECK_REJECTED_ROWS, len(capped))
    # The posterior rows fill the rest of one cold batch: the batch costs the same, and the shift's sampling error
    # falls with the rows (notes "Warm starts").
    idx = rng.choice(len(w), size=max(constants.SPOT_CHECK_POSTERIOR_ROWS, n_batch - n_capped), p=w)
    capped = capped[rng.choice(len(capped), size=n_capped, replace=False)]
    # NaN passes every limit below, so a drawn row must hold numbers.
    bad = np.unique(idx[np.logical_not(np.isfinite(log_l[idx]) & np.isfinite(theta[idx]).all(axis=1))])
    if bad.size:
        raise ValueError(
            f"nautilus_posterior.npz: the log L or a parameter is not finite in {bad.size} of the posterior rows "
            f"drawn (first index {bad[0]}), so no shift can be judged. Resume the run: its resume writes the posterior "
            "file again from the sampler's checkpoint."
        )
    first_cold = _first_cold_batch_seconds(out / "batches.jsonl")
    if first_cold is None:
        return {"status": "skipped", "reason": "batches.jsonl holds no cold batch to estimate its cost from"}
    estimate = first_cold * math.ceil((len(idx) + len(capped)) / n_batch)
    if not estimate < seconds_left:
        return {
            "status": "skipped",
            "reason": f"it needs about {estimate:.0f} s (the run's first cold batch per batch of rows) and "
            f"{max(seconds_left, 0.0):.0f} s are left before half the job's headroom",
        }
    L, frozen = cold_log_l(np.concatenate([1.0 / (1.0 + np.exp(-u[idx])), capped]))
    l_cold, l_run, l_capped = L[: len(idx)], log_l[idx], L[len(idx) :]
    np.savez(
        out / SPOT_ROWS_FILE,
        posterior_index=idx,
        log_l_run=l_run,
        log_l_cold=l_cold,
        frozen=frozen[: len(idx)],
        rejected_z=capped,
        rejected_log_l_cold=l_capped,
    )
    # Every posterior row certified warm. The shift compares only the rows that also certified cold, the same rows
    # on both sides: a row lost cold would shift the quantiles by its absence alone (notes "Warm starts"), so
    # it is counted apart.
    ok = np.isfinite(l_cold)
    dl = l_cold[ok] - l_run[ok]
    rew = np.exp(dl - dl.max()) if ok.any() else dl
    dl = np.abs(dl)
    th = theta[idx][ok]
    mean = w @ theta
    sd = np.sqrt(w @ (theta - mean) ** 2)
    shifts = {
        f"{name} q{round(100 * q)}": (new - ref) / sd[j]
        for j, name in enumerate(names)
        if sd[j] > 0 and ok.any()
        for q, ref, new in zip(
            (0.16, 0.5, 0.84), _wquant(th[:, j], np.ones(len(th))), _wquant(th[:, j], rew), strict=True
        )
    }
    worst = max(shifts, key=lambda k: abs(shifts[k])) if shifts else None
    # Judged: the shift of each chemistry parameter's mean. A percentile of weighted points jumps to the next point
    # when one row gains weight, so the largest of 3 x n_dim percentile shifts is mostly noise (notes "Warm starts").
    judged = [j for j, name in enumerate(names) if name in constants.SPOT_CHECK_SHIFT_PARAMS and sd[j] > 0]
    if not judged:
        raise ValueError(
            f"the posterior samples none of {constants.SPOT_CHECK_SHIFT_PARAMS} (it holds {names}), so the "
            "spot-check has no shift to judge"
        )
    mean_shifts = {names[j]: float((rew @ th[:, j] / rew.sum() - th[:, j].mean()) / sd[j]) for j in judged if ok.any()}
    worst_mean = max(mean_shifts, key=lambda k: abs(mean_shifts[k])) if mean_shifts else None
    ess_frac = float(rew.sum() ** 2 / (rew**2).sum() / len(rew)) if ok.any() else None
    fin = np.isfinite(log_l)
    low = _wquant(log_l[fin], w[fin], (0.01,))[0]  # the posterior's 1% log-L point
    rec: dict[str, Any] = {
        "status": "done",
        "estimate_seconds": round(estimate, 1),
        "posterior_rows": len(idx),
        "posterior_certified_cold": int(ok.sum()),
        "posterior_not_certified_cold": int((~ok).sum()),
        # Drawn by weight with replacement, each row carries 1 / posterior_rows of the posterior: an estimate.
        "posterior_not_certified_cold_weight_frac": float((~ok).mean()),
        "frozen_rows": int(frozen.sum()),
        "median_abs_dlog_l": float(np.median(dl)) if dl.size else None,
        "max_abs_dlog_l": float(dl.max()) if dl.size else None,
        "worst_mean": worst_mean,
        "worst_mean_shift_sigma": None if worst_mean is None else mean_shifts[worst_mean],
        # the share of the certified rows the reweighting effectively keeps
        "reweight_ess_frac": ess_frac,
        "worst": worst,
        "worst_shift_sigma": None if worst is None else float(shifts[worst]),
        "rejected_rows": len(capped),
        "rejected_certified_cold": int(np.isfinite(l_capped).sum()),
        "rejected_above_posterior_1pct": int((l_capped > low).sum()),
        "warnings": [],
    }
    if worst is None:
        rec["warnings"].append(f"none of the {len(idx)} posterior rows certified cold: no shift could be measured.")
    elif (~ok).mean() > constants.SPOT_CHECK_LOST_WARN_FRAC:
        rec["warnings"].append(
            f"the shift was measured on only {int(ok.sum())} of {len(idx)} posterior rows: ~{(~ok).mean():.1%} of the "
            f"posterior weight (estimated) did not certify cold (limit {constants.SPOT_CHECK_LOST_WARN_FRAC:.0%})."
        )
    if worst_mean is not None and abs(mean_shifts[worst_mean]) > constants.SPOT_CHECK_SHIFT_SIGMA:
        rec["warnings"].append(
            f"reweighted by the cold likelihood, the {int(ok.sum())} posterior rows certified cold move the mean of "
            f"{worst_mean} by {mean_shifts[worst_mean]:+.3f} sigma (limit {constants.SPOT_CHECK_SHIFT_SIGMA})."
        )
    if ess_frac is not None and ess_frac < constants.SPOT_CHECK_MIN_ESS_FRAC:
        rec["warnings"].append(
            f"reweighted by the cold likelihood, the {int(ok.sum())} posterior rows certified cold count as "
            f"{ess_frac * ok.sum():.1f} effective rows, a share of {ess_frac:.3f} (limit "
            f"{constants.SPOT_CHECK_MIN_ESS_FRAC}): a few rows carry the comparison."
        )
    return rec


def spot_check(
    out: Path,
    cold_log_l: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    seed: int,
    n_batch: int,
    seconds_left: float,
) -> dict[str, Any]:
    """Solve a sample of a finished warm run's rows cold, and write what it finds to ``spot_check.json`` in ``out``.

    Each solved row goes to ``spot_check_rows.npz``: the posterior rows' indices in ``nautilus_posterior.npz``, their
    run and cold log L and whether they froze, and the rejected rows' unit-cube points and cold log L.

    Up to ``constants.SPOT_CHECK_REJECTED_ROWS`` rows drawn uniformly from the warm rows the run rejected at the step
    cap, and posterior rows drawn by weight to fill the rest of one batch (at least
    ``constants.SPOT_CHECK_POSTERIOR_ROWS``), are solved together through ``cold_log_l``. Over the posterior rows that
    certify cold, they give |L_cold - L_run| and, when those rows are reweighted by exp(L_cold - L_run), the largest
    shift of the mean of a chemistry parameter (``constants.SPOT_CHECK_SHIFT_PARAMS``), in posterior sigma, which is
    judged, and the largest shift of a 16th, 50th or 84th percentile of any parameter, which is reported. The share
    of those rows that the reweighting effectively keeps is judged against ``constants.SPOT_CHECK_MIN_ESS_FRAC``. The
    rows that do not certify cold are counted apart, with their estimated share of the posterior weight.
    The rejected rows give how many certify cold and how many land above the posterior's 1 % log-L point. A row frozen
    at dt_min does not certify, and is counted. It runs only when the run's first cold batch time, per ``n_batch``
    rows, fits in ``seconds_left``. It never raises: ``raise_if_failed`` turns a check that did not pass into the run's
    error.

    Parameters
    ----------
    out : pathlib.Path
        The run's output directory, holding ``nautilus_posterior.npz``, ``batches.jsonl`` and ``rejected/``.
    cold_log_l : callable
        From unit-cube points [n, n_dim] to log L [n], -inf on every rejection, and the rows frozen at dt_min [n]
        (``chunks.cold_log_l``): the run's own cold evaluator.
    seed : int
        The run's seed.
    n_batch : int
        The run's batch width.
    seconds_left : float
        Seconds the check may take.

    Returns
    -------
    dict
        ``status`` "done" with the measurements and ``warnings``, "skipped" with a ``reason``, or "failed" with the
        ``error``.
    """
    t0 = time.perf_counter()
    try:
        rec = _spot_check(out, cold_log_l, seed, n_batch, seconds_left)
    except Exception as e:  # recorded, so the run's files are written before raise_if_failed ends it
        log.exception("spot-check crashed")
        rec = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
    if rec["status"] == "done":
        rec["seconds"] = round(time.perf_counter() - t0, 1)
        log.info("spot-check: %s", {k: v for k, v in rec.items() if k != "warnings"})
        for w in rec["warnings"]:
            log.warning("spot-check: %s", w)
    elif rec["status"] == "skipped":
        log.warning("spot-check skipped: %s", rec["reason"])
    (out / SPOT_CHECK_FILE).write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def _spot_line(spot: dict | None) -> str:
    """Return the caveat's sentence on the spot-check."""
    if spot is None:
        return "The run's summary records no end-of-run spot-check."
    if spot["status"] == "skipped":
        return f"The end-of-run spot-check was skipped: {spot['reason']}."
    if spot["status"] == "failed":
        return f"The end-of-run spot-check crashed: {spot['error']}."

    def num(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.3g}"

    shift = (
        "no row certified cold"
        if spot["worst"] is None
        else f"{spot['worst_shift_sigma']:+.3f} sigma ({spot['worst']})"
    )
    if spot.get("worst_mean") is not None:  # a record made before the mean shift was judged holds only percentiles
        shift += f", and the worst shift of a chemistry mean (the judged one) is {spot['worst_mean_shift_sigma']:+.3f}"
        shift += f" sigma ({spot['worst_mean']})"
    return (
        f"Spot-check: {spot['posterior_certified_cold']} of {spot['posterior_rows']} weighted posterior rows certified "
        f"cold; {spot['posterior_not_certified_cold']} did not "
        f"(~{spot['posterior_not_certified_cold_weight_frac']:.1%} of the posterior weight, estimated from "
        f"{spot['posterior_rows']} draws). Over the rows certified "
        f"cold, |L_cold - L_run| median {num(spot['median_abs_dlog_l'])} and max {num(spot['max_abs_dlog_l'])}; "
        f"reweighted by the cold likelihood, the worst 16th, 50th or 84th percentile shift is {shift}. Of "
        f"{spot['rejected_rows']} draws rejected at the step cap, {spot['rejected_certified_cold']} certified cold, "
        f"{spot['rejected_above_posterior_1pct']} above the posterior's 1% log L. {spot['frozen_rows']} of the rows "
        "solved cold froze at dt_min and count as not certified." + "".join(f" Warning: {w}" for w in spot["warnings"])
    )


def caveat(summ: dict) -> str:
    """Return the report's caveat of a warm run: what warm starts do, the stated limit, the guard and the spot-check.

    Parameters
    ----------
    summ : dict
        The run's summary (``nautilus_summary.json``).

    Returns
    -------
    str
        The caveat.
    """
    g = summ.get("warm_start_guards")
    found = (
        ["The run's summary records no warm-start guards."]
        if g is None
        else [f"Warning: {w}" for w in g["warnings"]] + [f"Not computed: {s}." for s in g["skipped"]]
    )
    how = (
        "Warm starts: each solve continued from the nearest certified column whose start is physical, so the "
        "likelihood and which draws were rejected depend on the evaluation order; logZ_box is approximate, and an "
        "evidence claim needs a cold run (warm_starts: false in the spec). Of the draws rejected at the step cap, "
        f"the spot-check solves up to {constants.SPOT_CHECK_REJECTED_ROWS} cold; their measured effect on earlier runs "
        'is in notes.md "Warm starts".'
    )
    return " ".join([how, *found, _spot_line(summ.get("spot_check"))])
