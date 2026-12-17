"""Certificate and figures for a run_nautilus output directory.

    python -m retrieval_framework.nautilus_report <out_dir> [--spectra N]

Writes ``nautilus_certificate.json`` (provenance, sampler settings, logZ_box, the rejection tally, plain-English
caveats, the derived quantities, the conditioning map) and ``plots/`` (corner, T-P band, spectrum fit). There is no
pass/fail verdict. ``--spectra N`` re-solves N weighted posterior draws cold on the run's own pipeline, rebuilt from
config.json; a warm run certified its columns from other starts, so these spectra agree with the run's at the
convergence scale. docs/method.md lists the derived quantities.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from vulcan_forward.constants import BAR_CGS, KZZ_P_REF_BAR

from retrieval_framework import config_schema as C, constants, fit_quality, hardware, provenance, warm_checks

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike

__all__ = [
    "CERT_FILE",
    "certificate",
    "config_from_json",
    "derived_quantities",
    "kzz_at_ref",
    "log10_kzz_at_report_level",
    "main",
    "read_json",
    "tp_curve",
    "weights",
    "write_certificate",
]

log = logging.getLogger("retrieval")

CERT_FILE = "nautilus_certificate.json"
_SCIENCE_DATA_KEYS = ("opacity_sha256", "cia_sha256", "aerosol_sha256", "stellar_grid_sha256")  # target manifest keys


def read_json(out: Path, name: str) -> Any:
    """Read one JSON file of the run."""
    return json.loads((out / name).read_text())


def weights(log_w: ArrayLike) -> np.ndarray:
    """Return the normalized weights from log weights."""
    w = np.exp(np.asarray(log_w, np.float64) - np.max(log_w))
    return w / w.sum()


def _wquant(x: ArrayLike, w: np.ndarray, qs: tuple[float, ...] = (0.16, 0.5, 0.84)) -> list[float]:
    """Return weighted quantiles of ``x``, interpolated on the cumulative weight."""
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw = (cw - 0.5 * w[o]) / cw[-1]
    return np.interp(qs, cw, np.asarray(x, np.float64)[o]).tolist()


# Keys with no default that a run written before they were Config keys does not record, and the line that restores the
# value it ran with, the engine's default of then. Any other missing key with no default is refused for its own value.
_ARCHIVED_LINES = {
    "art_pbtm_bar": '"art_pbtm_bar": 7.0',
}
# Chemistry settings a run's config.json held when the run file set them. The vulcan3 config is their only source,
# so a run that recorded one is reported at the last commit that read it from config.json.
_MOVED_TO_CASE_FILE = frozenset(
    {"network", "atom_list", "nz", "use_photo", "yconv_cri", "art_ptop_bar", "count_min", "count_max", "dt_max"}
    | {"cfg_overrides"}
)
_LAST_COMMIT_WITH_THEM = "9e9c310"
# Removed options and the value that matches today's model; a run that set another value used a model this tree no
# longer builds, so its report must be written at the last commit that had the option.
_RETIRED_OPTIONS = {
    "tp_adiabat": (False, "5ab15f2"),
    "kzz_mode": ("scale", "5ab15f2"),
    "omit_core_molecules": ([], "3f26135"),
}


def _tp_params(t: np.ndarray, names: list[str], cfgj: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return (Tirr, kappa, gamma, Tint) of one posterior row; Tint follows from a retrieved deep temperature.

    This and ``tp_curve`` are numpy twins of ``tp_profile``'s evaluator, so the report reads a finished run's rows
    without building the model; tests/test_nautilus_report.py holds them to it on every option.
    """
    g = float(cfgj["tp_gravity_cgs"])
    Tirr = float(t[names.index("Tirr")])
    kappa = 10.0 ** float(t[names.index("log10kappa")])
    gamma = 10.0 ** float(t[names.index("log10gamma")]) if "log10gamma" in names else float(cfgj["tp_gamma_fixed"])
    if "T1bar" in names:
        from retrieval_framework.tp_profile import tint_from_deep

        T_deep, p_deep = float(t[names.index("T1bar")]), float(cfgj["tp_deep_p_bar"])
        Tint = float(np.asarray(tint_from_deep(T_deep, Tirr, kappa, gamma, g, constants.GUILLOT_F, p_deep)))
    elif "Tint" in names:
        Tint = float(t[names.index("Tint")])
    else:
        Tint = float(cfgj["tp_Tint_K"])
    return Tirr, kappa, gamma, Tint


def tp_curve(t: np.ndarray, names: list[str], cfgj: dict[str, Any], p_bar: ArrayLike) -> np.ndarray:
    """Return T(p_bar), K, of one posterior row: the Guillot profile."""
    Tirr, kappa, gamma, Tint = _tp_params(t, names, cfgj)
    return _guillot_T(p_bar, float(cfgj["tp_gravity_cgs"]), kappa, gamma, Tint, Tirr, constants.GUILLOT_F)


def kzz_at_ref(vulcan_cfg_name: str, p_bar: float = KZZ_P_REF_BAR) -> float:
    """Return the case's base Kzz at a pressure, the value e^lnKzz scales.

    vulcan3's ``const_Kzz``, or its atm file's Kzz column interpolated linearly in pressure, as the case's
    ``Kzz_prof`` says.

    Parameters
    ----------
    vulcan_cfg_name : str
        The case's vulcan3 config name or path.
    p_bar : float, optional
        The pressure, bar; by default ``KZZ_P_REF_BAR``.

    Returns
    -------
    float
        Kzz, cm^2/s.

    Raises
    ------
    ValueError
        If the profile is neither ``const`` nor ``file``, or the file does not span ``p_bar``.
    """
    _, case = provenance.case_config(vulcan_cfg_name)
    prof = case["Kzz_prof"]
    if prof == "const":
        return float(case["const_Kzz"])
    if prof != "file":
        raise ValueError(f"Kzz_prof {prof!r}: the report reads only 'file' or 'const'")
    atm = provenance.case_data_file(case["atm_file"])
    t = np.genfromtxt(atm, names=True, dtype=None, skip_header=1)
    p = np.asarray(t["Pressure"], np.float64) / BAR_CGS
    if not p.min() <= p_bar <= p.max():
        raise ValueError(f"{atm} does not span {p_bar} bar")
    o = np.argsort(p)
    return float(np.interp(p_bar, p[o], np.asarray(t["Kzz"], np.float64)[o]))


def log10_kzz_at_report_level(vulcan_cfg_name: str, lnkzz: np.ndarray) -> np.ndarray:
    """Return log10 Kzz at ``KZZ_P_REF_BAR`` of each row: the case's profile there, scaled by e^lnKzz.

    Parameters
    ----------
    vulcan_cfg_name : str
        The case's vulcan3 config name or path.
    lnkzz : numpy.ndarray [n]
        Each row's lnKzz.

    Returns
    -------
    numpy.ndarray [n]
        log10 Kzz, cm^2/s.
    """
    return np.log10(kzz_at_ref(vulcan_cfg_name) * np.exp(lnkzz))


def _contraction(x: np.ndarray, w: np.ndarray, prior: list[float], kind: str) -> float:
    """Return the variance contraction, 1 - posterior / prior variance, of a uniform-prior parameter (Betancourt 2018).

    0: the posterior is as wide as the prior; near 1: the value is pinned. Negative when the posterior piles at
    both edges. Rejected draws narrow the posterior too, without data.
    """
    if kind != "uniform":
        raise ValueError(f"posterior contraction needs a uniform prior, not {kind!r}")
    mean = np.sum(w * x)
    return float(1.0 - np.sum(w * (x - mean) ** 2) / ((prior[1] - prior[0]) ** 2 / 12.0))


def derived_quantities(out_dir: str | Path) -> dict[str, Any] | None:
    """Return weighted 16/50/84% quantiles of the quantities the paper quotes.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        The run's output directory.

    Returns
    -------
    dict or None
        See docs/method.md; None before the run finishes.
    """
    out = Path(out_dir).resolve()
    if not (out / "nautilus_posterior.npz").exists():
        return None
    cfgj = read_json(out, "config.json")
    post = np.load(out / "nautilus_posterior.npz")
    names = [str(s) for s in post["param_names"]]
    theta = np.asarray(post["theta"], np.float64)
    w = weights(post["log_w"])

    def col(n: str) -> np.ndarray:
        """Return one parameter's column of theta."""
        return theta[:, names.index(n)]

    base = float(cfgj["baseline_metallicity_solar"])
    eps = {k: 10.0 ** (v - 12.0) for k, v in constants.LODDERS2020_LOG_EPS.items()}
    lnZ, c_o = col("lnZ"), col("c_o")
    s_o = col("s_o") if "s_o" in names else np.zeros_like(lnZ)
    c_to_o = provenance.baseline_c_to_o(cfgj["vulcan_cfg_name"])
    z_o = base * np.exp(lnZ)
    tot = eps["O"] + eps["N"] + eps["S"] * np.exp(s_o) + eps["C"] * np.exp(c_o)
    kzz = np.exp(col("lnKzz"))
    floor = float(np.exp(cfgj["prior_lnKzz"][0]))
    d = {
        "quantiles": [0.16, 0.5, 0.84],
        "metallicity_O_H_solar": _wquant(z_o, w),
        "metallicity_total_solar": _wquant(z_o * tot / sum(eps.values()), w),
        "C_to_O": _wquant(c_to_o * np.exp(c_o), w),
        "S_to_O_solar": _wquant(np.exp(s_o), w) if "s_o" in names else None,
        "kzz_factor": _wquant(kzz, w),
        "kzz_ref_p_bar": KZZ_P_REF_BAR,
        "log10_kzz_ref_cgs": _wquant(log10_kzz_at_report_level(cfgj["vulcan_cfg_name"], col("lnKzz")), w),
        "kzz_prior_floor_factor": floor,
        **{f"kzz_weight_below_{m:g}x_floor": float(w[kzz < m * floor].sum()) for m in constants.KZZ_FLOOR_MULTIPLES},
        "lnKzz_contraction": _contraction(
            col("lnKzz"), w, cfgj["prior_lnKzz"], str(post["prior_type"][names.index("lnKzz")])
        ),
    }
    if "report_kzz_ceiling_x" not in cfgj:
        log.info("config.json has no report_kzz_ceiling_x (written before the key): no truncated Kzz block")
    ceil = cfgj.get("report_kzz_ceiling_x")
    keep = kzz <= (np.inf if ceil is None else ceil)
    if ceil is not None and keep.any():
        wt = w[keep] / w[keep].sum()
        d[f"kzz_weight_above_x{ceil:g}"] = float(w[~keep].sum())
        d[f"truncated_kzz_le_x{ceil:g}"] = {
            "weight": float(w[keep].sum()),
            "metallicity_O_H_solar": _wquant(z_o[keep], wt),
            "C_to_O": _wquant(c_to_o * np.exp(c_o[keep]), wt),
            "kzz_factor": _wquant(kzz[keep], wt),
        }
    if "Tirr" in names:
        p_b = float(provenance.case_config(cfgj["vulcan_cfg_name"])[1]["P_b"]) / BAR_CGS
        p = np.array([float(cfgj["tp_deep_p_bar"]), p_b])  # the report's deep level, the chemistry bottom
        T = np.asarray([tp_curve(t, names, cfgj, p) for t in theta])
        Tint = np.asarray([_tp_params(t, names, cfgj)[3] for t in theta])
        d.update(T_deep_p_bar=float(p[0]), T_deep_K=_wquant(T[:, 0], w), Tint_K=_wquant(Tint, w), T_bottom_p_bar=p_b)
        d[f"weight_T_bottom_below_{constants.COLD_BOTTOM_T_K:g}K"] = float(w[T[:, 1] < constants.COLD_BOTTOM_T_K].sum())
    if "nuisance" in post.files:
        # integrated offsets (ppm) and inflations: one conditional draw per row, NaN on a rejected (zero-weight) row
        nu = np.asarray(post["nuisance"], np.float64)
        ok = np.isfinite(nu).all(axis=1)
        d["nuisance"] = {str(n): _wquant(nu[ok, j], w[ok] / w[ok].sum()) for j, n in enumerate(post["nuisance_names"])}
    return d


def _conditioning_map(out_dir: str | Path) -> dict[str, Any] | None:
    """Return where the rejections sit, for lnKzz, the T-P parameters, lnZ and C/O, one at a time.

    ``constants.COND_BINS`` equal bins over the prior box, each with the in-window proposals evaluated, the rejected
    fraction and the posterior weight. A batch redrawn after a resume counts twice. None without anchors/ (a cold run
    keeps no certified points) or rejected/.
    """
    out = Path(out_dir).resolve()
    afiles = sorted((out / "anchors").glob("anchors_*.npz"))
    if not (afiles and (out / "rejected").is_dir() and (out / "nautilus_posterior.npz").exists()):
        return None
    cfgj = read_json(out, "config.json")
    post = np.load(out / "nautilus_posterior.npz")
    names = [str(s) for s in post["param_names"]]
    theta, w = np.asarray(post["theta"], np.float64), weights(post["log_w"])

    def z_of(files: list[Path], keep: Callable[[Any], Any]) -> list[np.ndarray]:
        """Return the kept unit-cube points of each file."""
        zs = []
        for f in files:
            with np.load(f) as d:
                zs.append(d["z"][keep(d)])
        return zs

    ok = z_of(afiles, lambda _d: slice(None))
    bad = z_of(sorted((out / "rejected").glob("rejected_*.npz")), lambda d: d["cls"] > 0)
    edges_z = np.linspace(0.0, 1.0, constants.COND_BINS + 1)
    n_ok, n_bad = sum(len(z) for z in ok), sum(len(z) for z in bad)
    m: dict[str, Any] = {
        "rejected_of_in_window": n_bad / (n_ok + n_bad) if n_ok + n_bad else None,
        "rejected_in_log": n_bad,
    }
    for name in constants.COND_PARAMS:
        if name not in names:
            continue
        j = names.index(name)  # the anchors keep the chemistry block, which holds j
        lo, hi = cfgj[f"prior_{name}"]
        c_ok = sum(np.histogram(z[:, j], edges_z)[0] for z in ok)
        c_bad = sum((np.histogram(z[:, j], edges_z)[0] for z in bad), np.zeros(constants.COND_BINS, int))
        kind = str(post["prior_type"][j])
        if kind == "uniform":
            edges = lo + (hi - lo) * edges_z
        elif kind == "exp_uniform":  # the unit cube is uniform in e^theta (C/O uniform in the ratio)
            edges = lo + np.log1p(np.expm1(hi - lo) * edges_z)
        else:
            raise ValueError(f"conditioning map: no z-to-theta edges for prior type {kind!r} of {name}")
        n = c_ok + c_bad
        m[name] = {
            "edges": edges.tolist(),
            "n_in_window": n.tolist(),
            "rejected_frac": [float(b / t) if t else None for b, t in zip(c_bad, n, strict=True)],
            "posterior_weight": np.histogram(theta[:, j], edges, weights=w)[0].tolist(),
        }
    return m


def _rejection_fractions(tally: dict) -> dict[str, Any]:
    """Return the certificate's rejection block from the tally."""

    def frac(key: str, denom: int | None) -> float | None:
        """Return one tally count over ``denom``, or None with no denominator."""
        return tally.get(key, 0) / denom if denom else None

    n = tally.get("n_eval", 0)
    in_window = n - tally.get("tp_out", 0)
    return {
        "n_eval": n,
        "tp_out_of_n_eval": frac("tp_out", n),
        "rejected_of_in_window": _n_rejected(tally) / in_window if in_window else None,
        "exhausted_of_in_window": frac("exhausted", in_window),
        "stalled_of_in_window": frac("stalled", in_window),
        "nonfinite_of_in_window": frac("nonfinite", in_window),
        "cold_certified_of_cold": frac("cold_certified", tally.get("n_cold")),
        "warm_certified_of_warm": frac("warm_certified", tally.get("n_warm")),
    }


def _n_rejected(tally: dict) -> int:
    """Return the in-window rejections in the tally."""
    return sum(tally.get(k, 0) for k in ("exhausted", "stalled", "nonfinite"))


def _model_caveats(
    cfg: dict, summ: dict, tally: dict, rejections: dict, cond: dict | None, warm_caveat: str | None
) -> list[str]:
    """Return the caveats on what the run's numbers mean, from its settings, tally and conditioning map."""
    rejected = _n_rejected(tally)
    caveats = [
        (
            f"{rejections['rejected_of_in_window'] or 0.0:.1%} of the draws with a T-P "
            "profile in the window were rejected (chemistry not certified within its cap, "
            "or a non-finite forward). Rejected draws have zero likelihood, so logZ_box is "
            "the box-prior evidence with those regions removed and depends on count_max "
            "and the rtol."
        ),
        "nautilus reports no logZ error: quote the spread over independent seeds.",
    ]
    if warm_caveat:
        caveats.append(warm_caveat)
    if not summ["finished"]:
        caveats.append(
            f"Stopped at the wall budget at n_eff {summ['n_eff']:.0f} of the {summ['n_eff_target']} asked for: the "
            "posterior is the sampler's at that point. Resume the run to reach the target."
        )
    if cond is None:
        caveats.append("No conditioning map: the run kept no anchors/ or no rejected/ log.")
    elif "lnKzz" in cond:
        k = cond["lnKzz"]
        f0 = k["rejected_frac"][0]
        caveats.append(
            f"Rejections by Kzz: {'no' if f0 is None else f'{f0:.1%} of the'} in-window "
            f"draws in the lowest bin (lnKzz {k['edges'][0]:.2f} to {k['edges'][1]:.2f}) "
            f"{'were evaluated' if f0 is None else 'were rejected'}, against "
            f"{cond['rejected_of_in_window']:.1%} overall; that bin holds "
            f"{k['posterior_weight'][0]:.3f} of the posterior weight (evaluated proposals; "
            f"{cond['rejected_in_log']} in the rejected log against {rejected} in the tally)."
        )
    if cfg["integrate_nuisance"]:
        caveats.append(
            "The offsets and noise inflations were integrated out of the likelihood "
            "(the evidence and the other parameters' posterior are those of the sampled "
            "model); their posteriors are one conditional draw per row from the statistics "
            "the run logged, on the log10-b quadrature grid."
        )
    if cfg["infer_lnM"]:
        caveats.append("lnM scales GM in the chemistry and the RT, at different radius anchors; the T-P keeps M0.")
    if int(cfg["cold_lanes"]) > 0:
        caveats.append(
            "Lane queue: a draw that starts in a freed lane starts at that tick, so its "
            "column and likelihood move with its batch at the convergence scale."
        )
    n = tally.get("n_eval", 0)
    if n > int(summ["n_like"]):
        caveats.append(
            f"The tally counts {n - int(summ['n_like'])} more evaluations than nautilus "
            "(n_like): a batch redrawn after a resume is counted twice, so the fractions "
            "are approximate."
        )
    return caveats


def _spectra_current(out: Path) -> bool:
    """Say whether ``nautilus_spectra.npz`` was drawn from the posterior file now in ``out``."""
    path = out / "nautilus_spectra.npz"
    if not path.is_file():
        return False
    with np.load(path) as z:  # a file with no hash is from before it was written
        return str(z.get("posterior_sha256")) == provenance._sha256(out / "nautilus_posterior.npz")


def _unmodeled_caveat(out: Path) -> str:
    """Return the caveat on network species with no opacity table, from the draws the report re-solved."""
    path = out / "nautilus_spectra.npz"
    if not path.is_file():
        return (
            "Species with no opacity table were not checked: no posterior draw was re-solved (nautilus_report "
            "--spectra N re-solves N)."
        )
    with np.load(path) as z:
        if "unmodeled_species" not in z.files or not _spectra_current(out):
            return f"Species with no opacity table were not checked: {path.name} is not from this run's posterior."
        n_ok, n = int(np.sum(z["certified"])), len(z["certified"])
        not_run = str(z["unmodeled_not_performed"]) if "unmodeled_not_performed" in z.files else ""
        found = dict(zip(z["unmodeled_species"].tolist(), z["unmodeled_vmr"].tolist(), strict=True))
    where = (
        f"in the transmission photosphere ({constants.PHOTOSPHERE_BAR[0]:g}-{constants.PHOTOSPHERE_BAR[1]:g} bar) "
        f"of the {n_ok} of {n} re-solved draws that certified"
    )
    if not_run:
        return f"Species with no opacity table: the check was not performed ({not_run}, of {n} re-solved draws)."
    if not found:
        return f"No species without an opacity table reaches a mean VMR of {constants.UNMODELED_VMR:g} {where}."
    return (
        "Species with no opacity table, so absent from the RT: "
        + ", ".join(f"{sp} at mean VMR up to {v:.2e}" for sp, v in found.items())
        + f" {where}. The spectrum omits their absorption, an error of unknown sign."
    )


def _identity_caveats(manifest: dict, manifest_digest: str | None, digest: str, code_now: dict) -> list[str]:
    """Return the caveats on whether the identity files and the code are the run's."""
    caveats = []
    run_code, params = manifest.get("code") or {}, manifest.get("params") or {}
    if "lnM" in params.get("names", ()) and "exp_gaussian" not in params["prior_types"]:
        raise ValueError("the run's lnM moved the RT's mass only, an earlier model: report it at the run's commit")
    if manifest_digest != digest.split("|", maxsplit=1)[0]:
        caveats.append(
            "target_manifest.json does not hash to this run's target digest: the identity "
            "files in this directory belong to a different run."
        )
    dirty = sorted(r for r, s in run_code.items() if (s or {}).get("dirty") is not False)  # None: git could not run
    if dirty:
        caveats.append(f"The run's {', '.join(dirty)} tree(s) had uncommitted changes, or git could not say.")
    moved = sorted(r for r, s in run_code.items() if (s or {}).get("commit") != (code_now.get(r) or {}).get("commit"))
    if moved:
        caveats.append(
            f"code_now differs from the run's code for {', '.join(moved)}: "
            "this certificate was written at another commit."
        )
    return caveats


def certificate(out_dir: str | Path) -> dict[str, Any]:
    """Return the certificate of the finished run in ``out_dir``.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        The run's output directory.

    Returns
    -------
    dict
        The certificate.
    """
    out = Path(out_dir).resolve()
    cfg = read_json(out, "config.json")
    case = provenance.run_case(str(out / provenance.CASE_FILE))
    summ = read_json(out, "nautilus_summary.json")
    tally = read_json(out, "nautilus_tally.json")
    manifest = read_json(out, provenance.MANIFEST_FILE)
    digest = (out / "target_digest.txt").read_text().strip()
    manifest_digest = provenance.archived_manifest_digest(out)
    run_code = manifest.get("code") or {}
    code_now = provenance._repo_states()

    n = tally.get("n_eval", 0)
    warm = summ["starts"] != "cold"
    rejections = _rejection_fractions(tally)
    cond = _conditioning_map(out)
    caveats = _model_caveats(cfg, summ, tally, rejections, cond, warm_checks.caveat(summ) if warm else None)
    fit = None
    if cfg["integrate_nuisance"]:
        with np.load(out / "observations.npz") as obs:
            offsets = cfg["prior_offset_ppm"] if cfg["infer_offsets"] else None
            fit = fit_quality.best_chi2(out / "nuisance", obs["sigma"], obs["group"], cfg["instrument_groups"], offsets)
    caveats += [fit_quality.caveat(fit), _unmodeled_caveat(out)]
    caveats += _identity_caveats(manifest, manifest_digest, digest, code_now)

    return {
        "certificate_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out),
        "provenance": {
            "target_digest": digest,
            "target_manifest_digest": manifest_digest,
            "run_code": run_code,
            "run_versions": manifest.get("versions"),
            "vulcan3_solver": manifest.get("vulcan3_solver"),
            "science_data": {k: manifest.get(k) for k in _SCIENCE_DATA_KEYS},
            "data": provenance._data_identity(out, cfg),
            "code_now": code_now,
            "versions_now": provenance._versions(),
        },
        "sampler": {
            k: summ.get(k)
            for k in (
                "nautilus",
                "n_live",
                "n_update",
                "n_batch",
                "f_live",
                "enlarge_per_dim",
                "networks",
                "discard_exploration",
                "seed",
                "spec",
            )
        },
        "result": {
            "logZ_box": summ["logZ_box"],
            "logZ_err": None,
            "n_eff": summ["n_eff"],
            "n_eff_target": summ["n_eff_target"],
            "finished": summ["finished"],
            "n_like": summ["n_like"],
        },
        "starts": {
            "mode": "warm" if warm else "cold",
            "warm_of_n_eval": tally.get("n_warm", 0) / n if n else None,
            "cold_of_n_eval": tally.get("n_cold", 0) / n if n else None,
            # Such a row stays in n_warm and warm_certified, by its cold verdict.
            "warm_frozen_resolved_cold": tally.get("warm_frozen_resolved_cold", 0),
            # Warm rows started from another anchor than the nearest, whose start was not physical, and rows with no
            # physical start among the anchors tried.
            "warm_start_moved": tally.get("warm_start_moved", 0),
            "warm_start_none": tally.get("warm_start_none", 0),
            # A warm run's guard on its tally and its end-of-run spot-check (warm_checks); None for a cold run.
            "warm_start_guards": summ.get("warm_start_guards"),
            "spot_check": summ.get("spot_check"),
        },
        "rejections": rejections,
        "chemistry": {
            "rtol": summ.get("chem_rtol"),
            # A presolve-chain run: its certifying rtol and cap.
            **({"chem_retry": summ["chem_retry"]} if "chem_retry" in summ else {}),
            # The run's own copy of its vulcan3 config, not the live file.
            **{k: case[k] for k in ("count_max", "yconv_cri", "dt_max", "nz")},
            "cold_lanes": cfg["cold_lanes"],
            "vulcan_cfg": cfg["vulcan_cfg_name"],
        },
        "derived": derived_quantities(out),
        "fit_quality": fit,
        "conditioning": cond,
        "caveats": caveats,
    }


def write_certificate(out_dir: str | Path) -> Path:
    """Write ``nautilus_certificate.json`` into ``out_dir``.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        The run's output directory.

    Returns
    -------
    pathlib.Path
        The file.
    """
    path = Path(out_dir) / CERT_FILE
    path.write_text(json.dumps(certificate(out_dir), indent=2, default=str) + "\n")
    return path


def _guillot_T(
    p_bar: ArrayLike, gravity: float, kappa: float, gamma: float, Tint: float, Tirr: float, f: float
) -> np.ndarray:
    """Return Guillot (2010) Eq. 29, the numpy twin of ``exojax.atm.atmprof.atmprof_Guillot``."""
    tau = np.asarray(p_bar) * BAR_CGS * kappa / gravity
    invsq3 = 1.0 / np.sqrt(3.0)
    fac = 2.0 / 3.0 + invsq3 * (1.0 / gamma + (gamma - 1.0 / gamma) * np.exp(-gamma * tau / invsq3))
    return (0.75 * Tint**4 * (2.0 / 3.0 + tau) + 0.75 * Tirr**4 * f * fac) ** 0.25


def config_from_json(path: Path) -> C.Config:
    """Return the run's Config from its config.json, validated.

    A key the run records that is no longer a field is dropped and logged; a key it lacks is refused, naming the line
    to add. The vulcan3 config the run names must still be the file the run solved with.

    Parameters
    ----------
    path : pathlib.Path
        The run's config.json.

    Returns
    -------
    config_schema.Config
        The run's configuration.

    Raises
    ------
    RuntimeError
        If the run solved with a second program, set a removed option to a model this tree no longer builds, or
        recorded its chemistry settings in config.json; or if its vulcan3 config changed since the run.
    ValueError
        If it lacks a key with no default, or ``validate_config`` refuses it.
    """
    from retrieval_framework import case_keys

    d = json.loads(Path(path).read_text())
    if d.get("chem_presolve") or d.get("chem_retry"):
        raise RuntimeError(
            f"{path} ran the presolve chain or its retry pass, a second program this tree no longer builds: re-solve "
            "its draws at vulcan-retrieval 0a2dbf3"
        )
    retired = {k: d[k] for k, (today, _) in _RETIRED_OPTIONS.items() if k in d and d[k] != today}
    if retired:
        raise RuntimeError(
            f"{path} ran {retired}, options this tree no longer builds: write its report at vulcan-retrieval "
            + ", ".join(sorted({_RETIRED_OPTIONS[k][1] for k in retired}))
        )
    moved = sorted(set(d) & _MOVED_TO_CASE_FILE)
    if moved:
        raise RuntimeError(
            f"{path} records {moved}, chemistry settings that its run file set. This tree reads them only from the "
            f"vulcan3 config: write its report at vulcan-retrieval {_LAST_COMMIT_WITH_THEM}"
        )
    names = {f.name for f in fields(C.Config)}
    kw: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in names}
    missing = sorted(case_keys.CASE_KEYS - set(kw))
    if missing:
        raise ValueError(
            f"{path} names no {missing}, which have no default. A run written before they were Config keys ran on the "
            "engine's defaults of then: add "
            + ", ".join(_ARCHIVED_LINES.get(k, f'"{k}": <the value that run used>') for k in missing)
            + " to it"
        )
    log.info("%s: not Config fields, not read: %s", path.name, sorted(set(d) - names))
    for k in ("out_dir", "obs_dir"):
        if kw.get(k) is not None:
            kw[k] = Path(kw[k])
    cfg = C.Config(**kw)
    C.validate_config(cfg)
    provenance.check_case_file(path.parent, cfg.vulcan_cfg_name)
    return cfg


def _model_spectra(
    out_dir: str | Path, cfg: C.Config, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Re-solve ``n`` weighted posterior draws cold.

    With integrated nuisances the depth carries each row's drawn offsets and the multiplier its drawn inflations;
    otherwise theta holds both and the multiplier is None.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        The run's output directory.
    cfg : config_schema.Config
        The run's configuration (``config_from_json``).
    n : int
        The draws.

    Returns
    -------
    tuple
        ``(theta [n, n_dim], model depth [n, n_bin], certified [n], sigma multiplier [n, n_bin] or None)``.

    Raises
    ------
    ValueError
        If the rebuilt pipeline's parameters are not the posterior's.
    """
    out = Path(out_dir).resolve()
    C.export_network(cfg)  # before vulcan3 is imported
    from retrieval_framework import pipeline as P

    post, posterior_sha256 = provenance._read_npz_hashed(out / "nautilus_posterior.npz")  # one read, as hashed
    rng = np.random.default_rng(int(C.need(cfg.seed, "seed")) + 1)
    theta = np.asarray(post["theta"], np.float64)
    idx = rng.choice(len(theta), size=int(n), p=weights(post["log_w"]))
    theta = theta[idx]
    log.info("solver: %s", hardware.choose_solver())  # before vulcan3 is imported
    pipe = P.build_pipeline(cfg)
    if list(pipe.names) != [str(s) for s in post["param_names"]]:
        raise ValueError(
            f"the rebuilt pipeline's parameters {pipe.names} are not the posterior's {list(post['param_names'])}"
        )
    with np.load(out / "observations.npz") as z:  # the same files give the same bins bit for bit
        for key in ("wl", "wl_lo", "wl_hi", "group"):  # the edges build the binning matrix, the groups the nuisance
            if not np.array_equal(z[key], pipe.obs[key]):
                raise ValueError(f"{cfg.obs_dir}: data files' bins are not those the run fitted ({key}): restore them")
    t0 = time.perf_counter()
    Y, mu, ok = pipe.solve_cold(theta)
    log.info("model spectra: %s/%s draws certified cold in %.0f s", int(ok.sum()), len(ok), time.perf_counter() - t0)
    unmodeled, not_run = _unmodeled_absorbers(pipe, np.asarray(Y)[ok])
    mult = None
    if pipe.nuisance is not None:
        mu, mult = pipe.nuisance.apply(mu, np.asarray(post["nuisance"], np.float64)[idx])
    P.save_npz(
        out / "nautilus_spectra.npz",
        theta=theta,
        model=mu,
        certified=ok,
        posterior_sha256=np.asarray(posterior_sha256),
        unmodeled_species=np.asarray(list(unmodeled), dtype="<U16"),
        unmodeled_vmr=np.asarray(list(unmodeled.values()), np.float64),
        unmodeled_not_performed=np.asarray(not_run),
        **({} if mult is None else {"sigma_multiplier": mult}),
    )
    return theta, mu, ok, mult


def _unmodeled_absorbers(pipe: Any, Y: np.ndarray) -> tuple[dict[str, float], str]:
    """Return the network species with no opacity table that are abundant in the observable layers of columns ``Y``.

    The rule of jwst-transit-authority's ``certify.unmodeled_absorbers``: a species' mean gas VMR over
    ``constants.PHOTOSPHERE_BAR``, its largest over the columns, above ``constants.UNMODELED_VMR``; most abundant first.
    The mixing ratio is over the gas only (the RT's gas mask), so a condensed reservoir neither dilutes it nor counts.
    The second item is why the check could not run, or empty when it ran.
    """
    from vulcan_forward.constants import MOLECULES

    tabled = {v["vulcan"] for k, v in MOLECULES.items() if k not in constants.NO_OPACITY_TABLE}
    skip = tabled | set(constants.NOT_A_TABLE_ABSORBER)
    sidx = pipe.fwd.chem.sidx
    p = np.asarray(pipe.fwd.p_chem_bar)
    band = (p >= constants.PHOTOSPHERE_BAR[0]) & (p <= constants.PHOTOSPHERE_BAR[1])
    if not len(Y):
        return {}, "no re-solved draw certified"
    if not band.any():
        return {}, f"no chemistry layer lies in {constants.PHOTOSPHERE_BAR[0]:g}-{constants.PHOTOSPHERE_BAR[1]:g} bar"
    gas = np.asarray(pipe.fwd.gas_mask, np.float64)
    y_gas = Y * gas[None, None, :]
    vmr = y_gas / y_gas.sum(axis=2, keepdims=True)
    peak = vmr[:, band, :].mean(axis=1).max(axis=0)
    out = {
        sp: float(peak[i])
        for sp, i in sidx.items()
        if gas[i] > 0.0 and sp not in skip and peak[i] > constants.UNMODELED_VMR
    }
    return dict(sorted(out.items(), key=lambda kv: -kv[1])), ""


def main(argv: list[str] | None = None) -> None:
    """Run the command line.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default ``sys.argv``.
    """
    from retrieval_framework.report_figures import plot
    from retrieval_framework.run_setup import setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="a run_nautilus output directory")
    ap.add_argument(
        "--spectra",
        type=int,
        default=32,
        help="posterior draws to re-solve for the spectrum figure (0: no forward model, no spectrum figure; "
        "a draw frozen at dt_min stops the report, and 0 still gives the certificate and the other figures)",
    )
    args = ap.parse_args(argv)
    setup_logging()
    out = Path(args.out_dir).resolve()
    cfg = config_from_json(out / "config.json")  # refuses an archived config.json before any figure
    # the forward build comes first: the certificate's version record imports exojax, which must not precede vulcan_chem
    spectra = _model_spectra(out, cfg, args.spectra) if args.spectra > 0 else None
    if spectra is None and not _spectra_current(out):  # the figure belongs to an earlier posterior
        (out / "plots" / "spectrum_fit.png").unlink(missing_ok=True)
    log.info("wrote %s", write_certificate(out))
    for p in plot(out, spectra):
        log.info("wrote %s", p)
    warm_checks.raise_if_failed(json.loads((out / "nautilus_summary.json").read_text()), out)


if __name__ == "__main__":
    main()
