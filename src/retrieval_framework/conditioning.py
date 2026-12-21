"""Where a run's rejected draws sit in its prior box: the certificate's conditioning map.

Read from the files a warm run keeps (``anchors/``, ``rejected/``, the posterior). docs/method.md "Report" says how
to read it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from retrieval_framework import constants

__all__ = ["caveats", "conditioning_map"]

# The first batch is mapped for the parameters the chemistry rejects on.
_PRIOR_PARAMS = ("lnKzz", "s_o", "lnZ", "c_o")


def _counts(files: list[Path], j: int, bins: int, in_window_rejections: bool) -> np.ndarray:
    """Return the unit-cube histogram of parameter ``j`` over ``files``, [bins]."""
    n = np.zeros(bins, int)
    for f in files:
        with np.load(f) as d:
            z = d["z"][d["cls"] > 0] if in_window_rejections else d["z"]
        n += np.histogram(z[:, j], np.linspace(0.0, 1.0, bins + 1))[0]
    return n


def _fractions(n_bad: np.ndarray, n: np.ndarray) -> list[float | None]:
    """Return the rejected fraction of each bin, None for an empty one."""
    return [float(b / t) if t else None for b, t in zip(n_bad, n, strict=True)]


def conditioning_map(out_dir: str | Path) -> dict[str, Any] | None:
    """Return where the rejections sit, one parameter of ``constants.COND_PARAMS`` at a time.

    Per parameter, ``constants.COND_BINS`` equal-prior bins with the in-window proposals evaluated, the rejected
    fraction and the posterior weight. These count evaluated proposals, which nautilus concentrates where the
    likelihood is high. ``prior_batch`` holds the same count over the first batch alone, in fifths of the prior, for
    lnKzz, s_o, lnZ and c_o: nautilus draws that batch from the prior, so its rejected fraction is the share of the
    prior the chemistry removes there. It is None when the run did not keep both of that batch's files. A batch
    redrawn after a resume counts twice.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        The run's output directory.

    Returns
    -------
    dict or None
        The map; None without ``anchors/`` (a cold run keeps no certified points) or ``rejected/``.

    Raises
    ------
    ValueError
        If a mapped parameter has a prior type with no unit-cube edges here.
    """
    out = Path(out_dir).resolve()
    ok = sorted((out / "anchors").glob("anchors_*.npz"))
    bad = sorted((out / "rejected").glob("rejected_*.npz"))
    if not (ok and (out / "rejected").is_dir() and (out / "nautilus_posterior.npz").exists()):
        return None
    cfgj = json.loads((out / "config.json").read_text())
    post = np.load(out / "nautilus_posterior.npz")
    names = [str(s) for s in post["param_names"]]
    theta, log_w = np.asarray(post["theta"], np.float64), np.asarray(post["log_w"], np.float64)
    w = np.exp(log_w - log_w.max())
    edges_z = np.linspace(0.0, 1.0, constants.COND_BINS + 1)
    n_ok, n_bad = int(_counts(ok, 0, 1, False)[0]), int(_counts(bad, 0, 1, True)[0])
    m: dict[str, Any] = {
        "rejected_of_in_window": n_bad / (n_ok + n_bad) if n_ok + n_bad else None,
        "rejected_in_log": n_bad,
    }
    first_ok, first_bad = ([f for f in files if int(f.stem.rsplit("_", 1)[1]) == 0] for files in (ok, bad))
    m["prior_batch"] = {} if first_ok and first_bad else None
    # One batch holds few draws (n_batch, about half of them in the T-P window): pairs of the map's bins keep the
    # counting error of a rejected fraction to a few percent.
    prior_bins = constants.COND_BINS // 2
    for name in constants.COND_PARAMS:
        if name not in names:
            continue
        j = names.index(name)  # the anchors keep the chemistry block, which holds j
        lo, hi = cfgj[f"prior_{name}"]
        kind = str(post["prior_type"][j])
        if kind == "uniform":
            edges = lo + (hi - lo) * edges_z
        elif kind == "exp_uniform":  # the unit cube is uniform in e^theta (C/O uniform in the ratio)
            edges = lo + np.log1p(np.expm1(hi - lo) * edges_z)
        else:
            raise ValueError(f"conditioning map: no z-to-theta edges for prior type {kind!r} of {name}")
        c_bad = _counts(bad, j, constants.COND_BINS, True)
        n = _counts(ok, j, constants.COND_BINS, False) + c_bad
        m[name] = {
            "edges": edges.tolist(),
            "n_in_window": n.tolist(),
            "rejected_frac": _fractions(c_bad, n),
            "posterior_weight": (np.histogram(theta[:, j], edges, weights=w)[0] / w.sum()).tolist(),
        }
    for name in _PRIOR_PARAMS:
        if m["prior_batch"] is None or name not in names:
            continue
        j = names.index(name)
        p_bad = _counts(first_bad, j, prior_bins, True)
        p_n = _counts(first_ok, j, prior_bins, False) + p_bad
        m["prior_batch"][name] = {"n_in_window": p_n.tolist(), "rejected_frac": _fractions(p_bad, p_n)}
    return m


def _percent(f: float | None) -> str:
    """Return a fraction as a percentage, or the word for an empty bin."""
    return "no draws" if f is None else f"{f:.0%}"


def caveats(cond: dict[str, Any] | None, n_rejected_tally: int) -> list[str]:
    """Return the certificate's caveats on where the rejections sit.

    Parameters
    ----------
    cond : dict or None
        ``conditioning_map``'s result.
    n_rejected_tally : int
        The in-window rejections in the run's tally, shown against the rejected log's count.

    Returns
    -------
    list of str
        The caveats.
    """
    if cond is None:
        return ["No conditioning map: the run kept no anchors/ or no rejected/ log."]
    out = []
    if "lnKzz" in cond:
        k = cond["lnKzz"]
        f0 = k["rejected_frac"][0]
        out.append(
            f"Rejections by Kzz: {'no' if f0 is None else f'{f0:.1%} of the'} in-window "
            f"draws in the lowest bin (lnKzz {k['edges'][0]:.2f} to {k['edges'][1]:.2f}) "
            f"{'were evaluated' if f0 is None else 'were rejected'}, against "
            f"{cond['rejected_of_in_window']:.1%} overall; that bin holds "
            f"{k['posterior_weight'][0]:.3f} of the posterior weight (evaluated proposals; "
            f"{cond['rejected_in_log']} in the rejected log against {n_rejected_tally} in the tally)."
        )
    shares = [
        f"{name} {_percent(pb['rejected_frac'][0])} lowest, {_percent(pb['rejected_frac'][-1])} highest"
        for name, pb in (cond["prior_batch"] or {}).items()
    ]
    if shares:
        out.append(
            "Share of the prior the chemistry removes (the first batch, which is drawn from the prior; in-window "
            f"draws rejected in the lowest and highest fifth of each prior): {'; '.join(shares)}. The prior the "
            "posterior was drawn against is thinner there than the stated box, so a deficit of posterior weight in "
            "such a fifth is not a measurement by itself (every fifth is in the conditioning block's prior_batch)."
        )
    return out
