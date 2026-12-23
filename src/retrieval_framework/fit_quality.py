"""The fit's chi-square at the quoted errors, from the group statistics a run logged.

docs/method.md "Report" states what the certificate carries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import chi2

from retrieval_framework import constants

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import ArrayLike

__all__ = ["WARN_P", "best_chi2", "caveat"]

# The certificate warns when a chi-square's probability is under this, the conventional 1 % level. It marks a report
# and enters no likelihood, so it stays outside constants.py and the run target.
WARN_P = 0.01


def best_chi2(
    folder: Path,
    sigma0: ArrayLike,
    group_per_bin: ArrayLike,
    groups: list[str],
    offset_ppm: tuple[float, float] | None,
    correlation: ArrayLike | None,
) -> dict[str, Any]:
    """Return the smallest chi-square at the quoted errors among a run's logged evaluations.

    Each certified evaluation logged R_g = sum r / s0^2 and S_g = sum r^2 / s0^2 per group, with r the data minus the
    model before any offset (``nuisance.make_nuisance_marginal``). With no inflation and group g's offset o_g at its
    best value inside its prior, chi2_g = S_g - 2 o_g R_g + o_g^2 W_g, where W_g = sum 1 / s0^2. The evaluation with
    the smallest sum over the groups is reported. Each probability takes the bin count as the degrees of freedom: no
    fitted parameter is subtracted, which can only raise it.

    Parameters
    ----------
    folder : pathlib.Path
        The run's nuisance/ directory.
    sigma0 : array-like [n_bin]
        The quoted errors, transit depth.
    group_per_bin : array-like [n_bin]
        Each bin's group.
    groups : list of str
        The groups in the fit's order, the order of the logged statistics (config.json's ``instrument_groups``); the
        first is the reference and has no offset.
    offset_ppm : tuple of float, optional
        The edges of the offset prior, ppm; None for a run that fitted no offsets.
    correlation : array-like [n_bin, n_bin], optional
        The bins' error correlation the run fitted with; None for independent bins.

    Returns
    -------
    dict
        ``log_l`` of the evaluation, ``groups`` (per group ``n_bin``, ``chi2``, ``p_value`` and ``offset_ppm``),
        ``all`` (``n_bin``, ``chi2`` and ``p_value`` over every bin), ``warn_p`` and ``warnings``.

    Raises
    ------
    RuntimeError
        If the folder holds no statistics, or they do not match the groups or are not finite, or ``groups`` are not
        the bins' groups.
    """
    group = np.asarray(group_per_bin).astype(str)
    if sorted(groups) != sorted(set(group.tolist())):
        raise RuntimeError(f"the fit's groups {groups} are not the groups of the bins {sorted(set(group.tolist()))}")
    s0 = np.asarray(sigma0, np.float64)
    n = np.array([np.count_nonzero(group == g) for g in groups])
    whiten = np.eye(len(s0)) if correlation is None else np.linalg.inv(np.linalg.cholesky(np.asarray(correlation)))
    W = np.array([np.sum((whiten @ ((group == g) / s0)) ** 2) for g in groups])
    files = sorted(folder.glob("nuisance_*.npz"))
    if not files:
        raise RuntimeError(f"{folder} holds no nuisance_*.npz: the fit's chi-square needs the run's logged statistics")
    st_parts, log_l_parts = [], []
    for f in files:
        with np.load(f) as d:
            st_parts.append(np.asarray(d["stats"], np.float64))
            log_l_parts.append(d["log_l"])
    st, log_l = np.concatenate(st_parts), np.concatenate(log_l_parts)
    G = len(groups)
    if st.shape[1] != 2 * G or not np.isfinite(st).all():
        raise RuntimeError(
            f"{folder}: statistics of shape {st.shape} with {np.count_nonzero(~np.isfinite(st))} non-finite values "
            f"do not match the {G} groups {groups} of observations.npz; the folder belongs to another run or is damaged"
        )
    R, S = st[:, :G], st[:, G:]
    o = np.zeros_like(R)
    if offset_ppm is not None:
        lo, hi = (float(v) * constants.PPM for v in offset_ppm)
        o[:, 1:] = np.clip(R[:, 1:] / W[1:], lo, hi)
    c = S - 2.0 * o * R + o**2 * W
    i = int(np.argmin(c.sum(axis=1)))

    def entry(n_bin: int, x: float) -> dict[str, Any]:
        """Return one chi-square with its bin count and probability."""
        return {"n_bin": int(n_bin), "chi2": float(x), "p_value": float(chi2.sf(x, n_bin))}

    per = {
        g: {**entry(n[k], c[i, k]), "offset_ppm": float(o[i, k] / constants.PPM) if offset_ppm and k else None}
        for k, g in enumerate(groups)
    }
    total = entry(n.sum(), c[i].sum())
    low = [name for name, e in [*per.items(), ("all bins", total)] if e["p_value"] < WARN_P]
    warnings = []
    if low:
        warnings.append(
            f"the chi-square of {', '.join(low)} has a probability under {WARN_P:g}: the model does not fit these "
            "data at their quoted errors."
        )
    return {"log_l": float(log_l[i]), "groups": per, "all": total, "warn_p": WARN_P, "warnings": warnings}


def caveat(fit: dict[str, Any] | None) -> str:
    """Return the report's caveat on the fit at the quoted errors, from ``best_chi2``'s result or None."""
    if fit is None:
        return "Fit at the quoted errors: not computed, the run logged no group statistics (integrate_nuisance off)."
    parts = [f"{g} {e['chi2']:.1f} for {e['n_bin']} bins (p {e['p_value']:.2g})" for g, e in fit["groups"].items()]
    a = fit["all"]
    text = (
        "Fit at the quoted errors (no noise inflation, each offset at its best value in its prior), the smallest "
        f"chi-square among the logged evaluations: {', '.join(parts)}; all {a['chi2']:.1f} for {a['n_bin']} "
        f"(p {a['p_value']:.2g}). The bin count is the degrees of freedom: no fitted parameter is subtracted."
    )
    return " ".join([text, *[f"Warning: {w}" for w in fit["warnings"]]])
