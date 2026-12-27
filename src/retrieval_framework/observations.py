"""Observed spectra: read the product CSVs and build the linear operators the likelihood needs.

``B`` [n_bin, n_native] is the d(lambda)-weighted trapezoidal bin average, so a binned depth's JVP is exact. ``O``
[n_bin, G-1] gives each non-reference group a flat offset; ``N`` [n_bin, G] is the group indicator behind per-group
noise.

A product CSV follows the Carter & May (2024) convention: one header line, then ``index, wave, wave_low, wave_hig,
rp/rs, rp/rs_err_low, rp/rs_err_hih``. depth = (rp/rs)^2 and sigma = 2 (rp/rs) sigma_rprs, the two errors averaged. A
synthetic constant-R grid is built only for a synthetic run that names no data source.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from retrieval_framework import config_schema as C, constants

if TYPE_CHECKING:
    from collections.abc import Iterable

    from jax.typing import ArrayLike


__all__ = [
    "build_binning_matrix",
    "build_group_design",
    "build_offset_design",
    "get_observation_grid",
    "load_correlation",
    "load_real_observations",
    "noise_map",
    "noise_scale_per_bin",
    "read_rprs_csv",
    "restrict_to_model_band",
]

logger = logging.getLogger(__name__)

# The scalar noise-inflation parameter's name; the per-group ones are f"{_NOISE_PREFIX}_{group}".
_NOISE_PREFIX = "noise_inflation"


def _validated_model_wavelengths(wl_model_um: np.ndarray) -> np.ndarray:
    """Return a finite, positive, duplicate-free 1-D model grid, or raise."""
    wl = np.asarray(wl_model_um, float)
    if wl.ndim != 1 or wl.size < 2:
        raise ValueError("model wavelength grid must be 1-D with at least two points")
    if not np.all(np.isfinite(wl)) or np.any(wl <= 0.0):
        raise ValueError("model wavelength grid must be finite and positive")
    if np.unique(wl).size != wl.size:
        raise ValueError("model wavelength grid contains duplicate coordinates")
    return wl


def read_rprs_csv(path: Path) -> tuple[np.ndarray, ...]:
    """Read one (Rp/Rs)-format product CSV.

    Scoped to raw upstream products: rows with non-finite wl or sigma, or sigma <= 0, are dropped (published products
    carry padding rows), and swapped wl_lo/wl_hi edges are repaired. Everything downstream validates.

    Parameters
    ----------
    path : pathlib.Path
        The CSV.

    Returns
    -------
    tuple of numpy.ndarray
        ``(wl, wl_lo, wl_hi, depth, sigma)``: um, and fractional (Rp/Rs)^2.

    Raises
    ------
    ValueError
        Naming the file, if it has fewer than two data rows or seven columns.
    """
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    if a.ndim != 2 or a.shape[1] < 7:  # one data row reads as 1-D, a header-only file as empty
        raise ValueError(
            f"{path}: expected a header and at least two rows of 7 columns, got an array of shape {a.shape}"
        )
    wl, wlo, whi, rprs, el, eh = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    sig_rprs = 0.5 * (np.abs(el) + np.abs(eh))
    depth = rprs**2
    sigma = 2.0 * rprs * sig_rprs
    lo = np.minimum(wlo, whi)
    hi = np.maximum(wlo, whi)
    good = np.isfinite(wl) & np.isfinite(sigma) & (sigma > 0) & (hi > lo)
    swapped = int(np.sum(good & (wlo > whi)))
    if swapped or not good.all():
        logger.info(
            "%s: dropped %d of %d rows, repaired %d swapped wl edges", path, int((~good).sum()), good.size, swapped
        )
    return wl[good], lo[good], hi[good], depth[good], sigma[good]


def load_correlation(path: Path, obs: dict[str, Any]) -> np.ndarray:
    """Read the bins' error correlation and check it against the observations it belongs to.

    Parameters
    ----------
    path : pathlib.Path
        An npz with ``correlation`` [n_bin, n_bin], and ``wl_lo``, ``wl_hi`` (um), ``sigma`` (the depth errors it
        belongs to) and ``group`` of its rows, in the order of ``obs``.
    obs : dict
        The observations, sorted.

    Returns
    -------
    numpy.ndarray [n_bin, n_bin]
        The correlation matrix.

    Raises
    ------
    ValueError
        If the bins or their errors are not the observations', or the matrix is not a correlation matrix, is not
        positive definite, or correlates two groups.
    """
    with np.load(path) as f:
        rho, group = np.asarray(f["correlation"], np.float64), f["group"].astype(str)
        lo, hi, sigma = f["wl_lo"], f["wl_hi"], f["sigma"]
    n = len(obs["wl"])
    if rho.shape != (n, n) or any(x.shape != (n,) for x in (lo, hi, sigma, group)):
        raise ValueError(f"{path}: a correlation of shape {rho.shape} for {n} fitted bins")
    if np.any(group != np.asarray(obs["group"]).astype(str)) or not (
        np.allclose(lo, obs["wl_lo"], rtol=0, atol=1e-6) and np.allclose(hi, obs["wl_hi"], rtol=0, atol=1e-6)
    ):
        raise ValueError(f"{path}: its bins are not the fitted bins, in their order: rebuild it for these products")
    # an added error is each bin's own, so the correlation of the same bins depends on which errors the products hold
    if not np.allclose(sigma, obs["sigma"], rtol=1e-6, atol=0):
        raise ValueError(f"{path}: it belongs to other errors of these bins: rebuild it for these products")
    if not (np.allclose(rho, rho.T, rtol=0, atol=1e-12) and np.allclose(np.diag(rho), 1.0, rtol=0, atol=1e-12)):
        raise ValueError(f"{path}: not a correlation matrix: it must be symmetric with a unit diagonal")
    if np.any(rho[group[:, None] != group[None, :]] != 0.0):
        raise ValueError(f"{path}: it correlates bins of different groups, which the likelihood multiplies")
    smallest = float(np.linalg.eigvalsh(rho)[0])
    if not smallest > 0.0:
        raise ValueError(f"{path}: not positive definite (smallest eigenvalue {smallest:.3g})")
    return rho


def load_real_observations(cfg: C.Config) -> dict[str, Any]:
    """Concatenate the case's product CSVs into one spectrum, clipped to the fit window.

    Parameters
    ----------
    cfg : config_schema.Config
        Reads ``obs_dir``, ``obs_products``, ``combo``, ``obs_wl_lo``, ``obs_wl_hi``, ``obs_max_bin_R``.

    Returns
    -------
    dict
        Per-bin arrays sorted by wavelength: ``wl``, ``wl_lo``, ``wl_hi`` (um), ``depth``, ``sigma`` (fractional),
        ``group``, and ``groups``, the unique labels in wavelength order, with ``offset_reference`` first when
        offsets are inferred; the reference is ``groups[0]``. With ``obs_correlation``, ``correlation`` [n, n].

    Raises
    ------
    ValueError
        If ``obs_dir`` is unset, or ``combo`` names a group not in ``obs_products``.
    """
    if cfg.obs_dir is None:
        raise ValueError("load_real_observations needs obs_dir: this Config has none")
    obs_dir = Path(cfg.obs_dir)
    products = dict(C.need(cfg.obs_products, "obs_products"))
    missing = [g for g in C.need(cfg.combo, "combo") if g not in products]
    if missing:
        raise ValueError(f"combo groups {missing} not in obs_products (known: {sorted(products)})")
    rows = []
    for grp in C.need(cfg.combo, "combo"):
        for fname in products[grp]:
            cols = read_rprs_csv(obs_dir / fname)
            rows.append((*cols, np.array([grp] * len(cols[0]))))
    wl, lo, hi, depth, sigma, group = map(np.concatenate, zip(*rows, strict=True))
    sel = (wl >= float(C.need(cfg.obs_wl_lo, "obs_wl_lo"))) & (wl <= float(C.need(cfg.obs_wl_hi, "obs_wl_hi")))
    r_max = float(C.need(cfg.obs_max_bin_R, "obs_max_bin_R"))
    if r_max > 0.0:
        drop = sel & (0.5 * (lo + hi) / (hi - lo) > r_max)
        if drop.any():
            logger.warning(
                "obs_max_bin_R=%g drops %d truncation-remnant bin(s) at wl %s um",
                r_max,
                int(drop.sum()),
                np.round(wl[drop], 5).tolist(),
            )
        sel &= ~drop
    wl, lo, hi, depth, sigma, group = (wl[sel], lo[sel], hi[sel], depth[sel], sigma[sel], group[sel])
    # stable: two visits of one mode share their bins, and the default sort orders ties differently on each processor
    o = np.argsort(wl, kind="stable")
    groups = list(dict.fromkeys(group[o].tolist()))  # ordered-unique by wavelength
    if cfg.infer_offsets and groups:  # the reference first: groups[0] gets no offset; no bins is refused later
        ref = C.need(cfg.offset_reference, "offset_reference")
        if ref not in groups:
            raise ValueError(f"offset_reference {ref!r} has no bin inside the fit window: groups {groups}")
        groups = [ref, *(g for g in groups if g != ref)]
    obs = {
        "wl": wl[o],
        "wl_lo": lo[o],
        "wl_hi": hi[o],
        "depth": depth[o],
        "sigma": sigma[o],
        "group": group[o],
        "groups": groups,
    }
    if cfg.obs_correlation is not None:
        obs["correlation"] = load_correlation(obs_dir / cfg.obs_correlation, obs)
    return obs


def _synthetic_bin_grid(
    wl_lo: float, wl_hi: float, R: int = constants.SYNTH_R, sigma_ppm: float = constants.SYNTH_SIGMA_PPM
) -> dict[str, Any]:
    """Return a constant-R bin grid across [wl_lo, wl_hi], one instrument group, for a synthetic run."""
    edge_list = [wl_lo]
    while edge_list[-1] < wl_hi:
        edge_list.append(edge_list[-1] * (1.0 + 1.0 / R))
    edges = np.asarray(edge_list)
    lo, hi = edges[:-1], edges[1:]
    wl = 0.5 * (lo + hi)
    n = wl.size
    return {
        "wl": wl,
        "wl_lo": lo,
        "wl_hi": hi,
        "depth": np.full(n, np.nan),
        "sigma": np.full(n, sigma_ppm * constants.PPM),
        "group": np.array(["SYNTH"] * n),
        "groups": ["SYNTH"],
    }


def restrict_to_model_band(obs: dict[str, Any], wl_model_um: np.ndarray) -> dict[str, Any]:
    """Keep the observed bins whose [lo, hi] sits inside the model wavelength span.

    The binning operator is undefined outside it.

    Parameters
    ----------
    obs : dict
        The observations.
    wl_model_um : numpy.ndarray
        The model wavelengths, um.

    Returns
    -------
    dict
        The observations, cut, with ``groups`` recomputed.

    Raises
    ------
    ValueError
        If the cut drops every bin of the reference group.
    """
    wl = np.asarray(wl_model_um, float)
    wmin, wmax = float(wl.min()), float(wl.max())
    lo, hi = np.asarray(obs["wl_lo"], float), np.asarray(obs["wl_hi"], float)
    keep = (lo >= wmin) & (hi <= wmax) & (hi > lo)
    out = {
        k: (np.asarray(v)[keep] if isinstance(v, np.ndarray) and np.asarray(v).shape == lo.shape else v)
        for k, v in obs.items()
    }
    if "group" in out and np.asarray(out["group"]).size:
        left = set(np.asarray(out["group"]).tolist())
        if obs["groups"][0] not in left:
            raise ValueError(f"the model band drops every bin of the reference group {obs['groups'][0]!r}")
        out["groups"] = [g for g in obs["groups"] if g in left]  # keeps the reference first
    return out


def get_observation_grid(cfg: C.Config, wl_model_um: np.ndarray) -> tuple[dict[str, Any], bool]:
    """Return the observed or synthetic bins inside the model band.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.
    wl_model_um : numpy.ndarray
        The model wavelengths, um.

    Returns
    -------
    tuple
        ``(obs, real_bins)``; ``real_bins`` is False for a synthetic grid.

    Raises
    ------
    ValueError
        If a named data source has too few bins in the model band, in any mode, or a real-data run names no source.
    """
    wl = np.asarray(wl_model_um, float)
    synthetic = bool(cfg.generate_synthetic_data)
    have_source = bool(cfg.obs_dir) and bool(cfg.obs_products)

    if have_source:
        real = load_real_observations(cfg)
        n_window = int(np.asarray(real["wl"]).size)
        real = restrict_to_model_band(real, wl)
        n_real = int(np.asarray(real["wl"]).size)
        if n_real < n_window:
            raise ValueError(
                f"{n_window - n_real} of the {n_window} data bins in the data window [{cfg.obs_wl_lo:g}, "
                f"{cfg.obs_wl_hi:g}] um lie outside the model band [{wl.min():.4f}, {wl.max():.4f}] um. Narrow "
                "obs_wl_lo/obs_wl_hi or widen nu_min/nu_max: a bin is never dropped without the spec saying so."
            )
        if n_real < constants.MIN_REAL_BINS:
            raise ValueError(
                f"only {n_real} of the configured observed bins fall inside the model "
                f"band [{wl.min():.3f}, {wl.max():.3f}] um (need >={constants.MIN_REAL_BINS}): the model band "
                "does not overlap the data. Fix obs_wl_lo/hi or nu_min/nu_max, or, for a synthetic run on the "
                "synthetic grid, name no data source (obs_dir: null)."
            )
        return real, True
    if not synthetic:
        raise ValueError(
            "no observation source configured (obs_dir is null) and generate_synthetic_data=False -- nothing to fit"
        )

    pad = constants.SYNTH_BAND_PAD_FRAC
    grid = _synthetic_bin_grid(float(wl.min()) * (1 + pad), float(wl.max()) * (1 - pad))
    return restrict_to_model_band(grid, wl), False


def _refuse_unresolved_products(wl_model_um: np.ndarray, obs: dict[str, Any]) -> None:
    """Refuse data bins fine enough that the missing LSF matters."""
    lo = np.asarray(obs["wl_lo"], float)
    hi = np.asarray(obs["wl_hi"], float)
    inside = (lo > 0) & (hi > lo)
    if not inside.any():
        return
    r_data = 0.5 * (lo[inside] + hi[inside]) / (hi[inside] - lo[inside])
    wl_s = np.sort(np.asarray(wl_model_um, float))
    r_model = float(np.median(0.5 * (wl_s[1:] + wl_s[:-1]) / np.diff(wl_s)))
    limit = r_model / constants.LSF_R_SAFETY
    bad = int(np.sum(r_data > limit))
    if bad:
        raise ValueError(
            f"{bad} of {r_data.size} data bins have R up to {r_data.max():.0f}, "
            f"within a factor {constants.LSF_R_SAFETY:g} of the model band R "
            f"({r_model:.0f}). The binning operator is a pure cell average with "
            "no instrument line-spread function, so it would model those bins "
            "wrong. Bin the product down, or add an LSF before the cell average."
        )


def build_binning_matrix(
    wl_model_um: np.ndarray, obs: dict[str, Any], band_weight: np.ndarray | None = None
) -> np.ndarray:
    """Return the bin-averaging matrix for bins already inside the model span.

    Its rows dotted with the native depth give the d(lambda)-weighted trapezoidal bin average. No instrument line-spread
    function is applied: that is defensible only while each bin spans at least ``constants.LSF_R_SAFETY`` model bands,
    and a product approaching the model's own R is refused.

    Parameters
    ----------
    wl_model_um : numpy.ndarray [n_native]
        The model wavelengths, um.
    obs : dict
        Reads ``wl_lo`` and ``wl_hi``.
    band_weight : numpy.ndarray [n_native], optional
        The weight of each model wavelength in a bin's average: an eclipse's stellar photons per um. None is even.

    Returns
    -------
    numpy.ndarray [n_bin, n_native]
        The matrix.

    Raises
    ------
    ValueError
        If a bin lies outside the model span, or is too fine for the missing line-spread function.
    """
    wl = _validated_model_wavelengths(wl_model_um)
    _refuse_unresolved_products(wl, obs)
    order = np.argsort(wl)
    wl_s = wl[order]
    n_native = wl.size
    lo_all = np.asarray(obs["wl_lo"], float)
    hi_all = np.asarray(obs["wl_hi"], float)
    nb = lo_all.size
    out = ~((wl_s[0] <= lo_all) & (lo_all < hi_all) & (hi_all <= wl_s[-1]))
    if out.any():
        raise ValueError(
            f"{int(out.sum())} bin(s) at wl_lo {lo_all[out].tolist()} um are not inside the "
            f"model span [{wl_s[0]:g}, {wl_s[-1]:g}] um: restrict_to_model_band first"
        )

    rows = []
    for b in range(nb):
        lo, hi = lo_all[b], hi_all[b]
        inside = np.where((wl_s > lo) & (wl_s < hi))[0]
        x = np.concatenate([[lo], wl_s[inside], [hi]])
        dx = np.diff(x)
        wnode = np.zeros(x.size)
        wnode[:-1] += 0.5 * dx
        wnode[1:] += 0.5 * dx
        wnode /= hi - lo  # bin average
        row = np.zeros(n_native)
        for k, j in enumerate(inside):
            row[order[j]] += wnode[1 + k]
        # The endpoints are linear interpolations of the bracketing native points.
        for xend, wend in ((x[0], wnode[0]), (x[-1], wnode[-1])):
            jj = int(np.clip(np.searchsorted(wl_s, xend), 1, n_native - 1))
            xl, xr = wl_s[jj - 1], wl_s[jj]
            t = (xend - xl) / (xr - xl)
            row[order[jj - 1]] += wend * (1.0 - t)
            row[order[jj]] += wend * t
        rows.append(row)
    if not rows:
        return np.zeros((0, n_native))
    B = np.asarray(rows)
    if band_weight is None:
        return B
    B = B * band_weight
    return B / B.sum(axis=1, keepdims=True)


def build_offset_design(obs: dict[str, Any]) -> np.ndarray:
    """Return the offset design: column k is 1 for the bins of ``groups[k + 1]``.

    Parameters
    ----------
    obs : dict
        Reads ``groups`` and ``group``.

    Returns
    -------
    numpy.ndarray [n_bin, G-1]
        The design; empty with fewer than two groups.
    """
    groups = list(obs["groups"])
    group_per_bin = np.asarray(obs["group"])
    if len(groups) <= 1:
        return np.zeros((group_per_bin.size, 0))
    cols = [(group_per_bin == g).astype(float) for g in groups[1:]]
    return np.column_stack(cols)


def build_group_design(obs: dict[str, Any]) -> np.ndarray:
    """Return the indicator matrix over every group: column k is 1 for the bins of ``groups[k]``.

    Parameters
    ----------
    obs : dict
        Reads ``groups`` and ``group``.

    Returns
    -------
    numpy.ndarray [n_bin, G]
        The indicator, so N @ b gives every bin its group's noise inflation.

    Raises
    ------
    ValueError
        If a bin's group is not listed.
    """
    groups = list(obs["groups"])
    group_per_bin = np.asarray(obs["group"]).astype(str)
    N = (
        np.column_stack([(group_per_bin == g).astype(float) for g in groups])
        if groups
        else np.zeros((group_per_bin.size, 0))
    )
    if not np.all(N.sum(axis=1) == 1.0):
        raise ValueError(f"bins of groups {sorted(set(group_per_bin) - set(groups))} are not in groups={groups}")
    return N


def noise_map(names: Iterable[str], group_per_bin: ArrayLike) -> tuple[int, np.ndarray | None] | None:
    """Say where theta's noise inflation sits and which bins each entry scales, by parameter name.

    The one map the likelihood (``pipeline.make_noise_model``) and the predictive band (``noise_scale_per_bin``)
    apply.

    Parameters
    ----------
    names : sequence of str
        The parameter names.
    group_per_bin : array-like [n_bin]
        Each bin's group.

    Returns
    -------
    tuple or None
        None with no noise parameter; ``(i, None)`` for the scalar at theta[i]; ``(lo, N)`` for one per group,
        contiguous from theta[lo], with N [n_bin, G] the bins' group indicator.

    Raises
    ------
    ValueError
        If the per-group parameters are not contiguous, or a bin's group has none.
    """
    names = list(names)
    if _NOISE_PREFIX in names:
        return names.index(_NOISE_PREFIX), None
    per = [(i, n[len(_NOISE_PREFIX) + 1 :]) for i, n in enumerate(names) if n.startswith(_NOISE_PREFIX + "_")]
    if not per:
        return None
    idx = [i for i, _ in per]
    if idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError(f"per-group noise parameters {[names[i] for i in idx]} at {idx} are not contiguous in theta")
    return idx[0], build_group_design({"groups": [g for _, g in per], "group": group_per_bin})


def noise_scale_per_bin(theta: ArrayLike, names: Iterable[str], group_per_bin: ArrayLike) -> np.ndarray:
    """Return the likelihood's per-bin sigma multiplier for parameter vectors, in numpy, for the posterior predictive.

    Parameters
    ----------
    theta : array-like [..., n_dim]
        The parameter vectors.
    names : sequence of str
        The parameter names.
    group_per_bin : array-like [n_bin]
        Each bin's group.

    Returns
    -------
    numpy.ndarray [..., n_bin]
        The multiplier.
    """
    theta = np.asarray(theta, dtype=float)
    out = np.ones((*theta.shape[:-1], np.asarray(group_per_bin).size))
    m = noise_map(names, group_per_bin)
    if m is None:
        return out
    lo, N = m
    if N is None:
        return out * theta[..., lo, None]
    return theta[..., lo + N.argmax(axis=1)]  # each bin's own group entry
