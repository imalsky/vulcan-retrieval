"""Unocculted stellar heterogeneity: the transit light source factor and the stellar model grid it reads.

A fraction ``f_het`` of the stellar disk, outside the transit chord, is at ``T_het``; the rest is at ``T_phot``. The
observed depth is the planet's depth times eps = 1 / (1 - f_het (1 - S_het / S_phot)) (Rackham et al. 2018, eq. 1),
with S the stellar surface flux in each band. f_het = 0 is the unspotted star. S comes from the BT-Settl PHOENIX grid
of the STScI reference atlases (Allard et al. 2012; the ``phoenix`` catalogue of pysynphot), solar metallicity,
interpolated in log g at build and in T, in log S, per draw. Method and sources: docs/method.md, "Stellar
heterogeneity". Build the grid once with ``python -m retrieval_framework.stellar --cdbs <phoenix dir>``.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from retrieval_framework import constants

__all__ = ["StellarGrid", "band_flux", "band_log_flux", "build_grid", "grid_path", "load_grid", "tls_factor"]

GRID_NAME = "phoenix_bt_settl_m00.npz"


@dataclass(frozen=True)
class StellarGrid:
    """The stellar surface flux on a temperature and gravity grid.

    Attributes
    ----------
    teff_k : numpy.ndarray [nT]
        Effective temperatures, K, evenly spaced.
    logg : numpy.ndarray [ng]
        log10 surface gravity, cgs, increasing.
    wl_um : numpy.ndarray [nw]
        Wavelengths, um, increasing.
    flux : numpy.ndarray [nT, ng, nw]
        Surface flux per unit wavelength, erg s^-1 cm^-2 A^-1.
    """

    teff_k: np.ndarray
    logg: np.ndarray
    wl_um: np.ndarray
    flux: np.ndarray


def grid_path() -> Path:
    """Return where the run reads the stellar grid: ``data/stellar/`` of the data tree, outside git."""
    from retrieval_framework.forward.config import DATA_DIR

    return DATA_DIR / "stellar" / GRID_NAME


def load_grid(path: Path) -> StellarGrid:
    """Load a grid ``build_grid`` wrote; an absent file raises with the command that builds it."""
    if not path.is_file():
        raise FileNotFoundError(
            f"stellar grid {path} is missing, which stellar_contamination and eclipse read. Build it once with: "
            "python -m retrieval_framework.stellar --cdbs <the reference atlases' grid/phoenix folder>"
        )
    with np.load(path) as z:
        return StellarGrid(z["teff_k"], z["logg"], z["wl_um"], z["flux"])


def band_log_flux(grid: StellarGrid, nu_edges_cm: np.ndarray, logg: float) -> np.ndarray:
    """Return log S, the mean surface flux in each band, at the host's gravity.

    Parameters
    ----------
    grid : StellarGrid
        The model grid.
    nu_edges_cm : numpy.ndarray [nband + 1]
        Band edges, cm^-1, monotonic.
    logg : float
        The host's log10 gravity, cgs, inside the grid.

    Returns
    -------
    numpy.ndarray [nT, nband]
        ln of the band-mean flux, in the order of ``nu_edges_cm``'s bands.

    Raises
    ------
    ValueError
        On a gravity or a band outside the grid, or a band with no flux.
    """
    if not grid.logg[0] <= logg <= grid.logg[-1]:
        raise ValueError(f"star_logg_cgs={logg} is outside the stellar grid's [{grid.logg[0]}, {grid.logg[-1]}]")
    edges_um = 1.0e4 / np.asarray(nu_edges_cm, np.float64)
    if edges_um.min() < grid.wl_um[0] or edges_um.max() > grid.wl_um[-1]:
        raise ValueError(f"the RT bands span {edges_um.min():.3f}-{edges_um.max():.3f} um, outside the stellar grid")
    k = int(np.clip(np.searchsorted(grid.logg, logg) - 1, 0, grid.logg.size - 2))
    w = (logg - grid.logg[k]) / (grid.logg[k + 1] - grid.logg[k])
    flux = (1.0 - w) * grid.flux[:, k] + w * grid.flux[:, k + 1]  # [nT, nw]
    # band means from the cumulative trapezoid integral in wavelength
    cum = np.concatenate(
        [np.zeros((flux.shape[0], 1)), np.cumsum(0.5 * (flux[:, 1:] + flux[:, :-1]) * np.diff(grid.wl_um), axis=1)],
        axis=1,
    )
    at = np.stack([np.interp(edges_um, grid.wl_um, row) for row in cum])
    mean = np.abs(np.diff(at, axis=1)) / np.abs(np.diff(edges_um))
    if not np.all(mean > 0.0):
        raise ValueError("the stellar grid has a band with no flux: rebuild it on a finer wavelength grid")
    return np.log(mean)


def band_flux(grid: StellarGrid, nu_edges_cm: np.ndarray, teff_k: float, logg: float) -> np.ndarray:
    """Return the host's surface flux in each band, in the units of the engine's emission flux.

    Parameters
    ----------
    grid : StellarGrid
        The model grid.
    nu_edges_cm : numpy.ndarray [nband + 1]
        Band edges, cm^-1, monotonic.
    teff_k : float
        The host's effective temperature, K, inside the grid.
    logg : float
        Its log10 gravity, cgs, inside the grid.

    Returns
    -------
    numpy.ndarray [nband]
        erg s^-1 cm^-2 per cm^-1.
    """
    log_s = band_log_flux(grid, nu_edges_cm, logg)
    at = np.array([np.interp(teff_k, grid.teff_k, col) for col in log_s.T])
    edges_cm = 1.0 / np.asarray(nu_edges_cm, np.float64)
    # the band's energy per angstrom times its width in angstrom, over its width in cm^-1
    return np.exp(at) * np.abs(np.diff(edges_cm)) * constants.ANGSTROM_PER_CM / np.abs(np.diff(nu_edges_cm))


def tls_factor(f_het: Any, t_het: Any, t_phot: Any, teff_k: Any, log_s: Any) -> Any:
    """Return the transit light source factor eps per band, NaN where a temperature leaves the grid.

    Parameters
    ----------
    f_het : float
        Covering fraction of the unocculted heterogeneity.
    t_het : float
        Heterogeneity temperature, K.
    t_phot : float
        Photosphere temperature, K.
    teff_k : jax.Array [nT]
        The grid's temperatures, K, evenly spaced.
    log_s : jax.Array [nT, nband]
        ``band_log_flux``.

    Returns
    -------
    jax.Array [nband]
        eps = 1 / (1 - f_het (1 - S_het / S_phot)).
    """
    import jax.numpy as jnp

    def log_s_at(t: Any) -> Any:
        x = (t - teff_k[0]) / (teff_k[1] - teff_k[0])
        i = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, teff_k.shape[0] - 2)
        w = jnp.clip(x - i, 0.0, 1.0)
        return (1.0 - w) * log_s[i] + w * log_s[i + 1]

    def inside(t: Any) -> Any:
        return (t >= teff_k[0]) & (t <= teff_k[-1])

    eps = 1.0 / (1.0 - f_het * (1.0 - jnp.exp(log_s_at(t_het) - log_s_at(t_phot))))
    # the NaN is set last: XLA's CPU exp clamps its argument and would turn a NaN input into a finite number
    return jnp.where(inside(t_het) & inside(t_phot), eps, jnp.nan)


def build_grid(cdbs_dir: Path, out: Path) -> None:
    """Write the grid: solar metallicity, ``constants.STELLAR_GRID_*`` ranges, binned to constant resolution.

    Parameters
    ----------
    cdbs_dir : pathlib.Path
        The reference atlases' ``grid/phoenix`` folder (its ``phoenixm00/phoenixm00_<T>.fits`` files).
    out : pathlib.Path
        The .npz to write.
    """
    from astropy.io import fits

    teff = np.arange(constants.STELLAR_GRID_TEFF_K[0], constants.STELLAR_GRID_TEFF_K[1] + 1, 100, dtype=np.float64)
    logg = np.arange(constants.STELLAR_GRID_LOGG[0], constants.STELLAR_GRID_LOGG[1] + 0.01, 0.5)
    lo, hi = constants.STELLAR_GRID_WL_UM
    n = math.ceil(constants.STELLAR_GRID_R * math.log(hi / lo))
    edges = lo * np.exp(np.arange(n + 1) / constants.STELLAR_GRID_R)
    centres = np.sqrt(edges[1:] * edges[:-1])

    def binned(t: int) -> np.ndarray:  # [ng, nw]
        with fits.open(cdbs_dir / "phoenixm00" / f"phoenixm00_{t}.fits") as hdul:
            data = hdul[1].data
            wl = np.asarray(data["WAVELENGTH"], np.float64) * 1.0e-4  # A to um
            rows = []
            for g in logg:
                f = np.asarray(data[f"g{round(10 * g):02d}"], np.float64)
                if not np.any(f > 0.0):
                    raise ValueError(f"the phoenix grid has no model at {t} K, log g {g}")
                cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(wl))])
                rows.append(np.diff(np.interp(edges, wl, cum)) / np.diff(edges))
            return np.stack(rows)

    flux = np.empty((teff.size, logg.size, centres.size))
    for i, t in enumerate(teff.astype(int)):
        top = constants.STELLAR_ATLAS_100K_TOP_K
        if t > top and (t - top) % 200:  # the log-mean of the two neighbours
            flux[i] = np.sqrt(binned(t - 100) * binned(t + 100))
        else:  # a file the atlas must hold: a missing one raises
            flux[i] = binned(t)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, teff_k=teff, logg=logg, wl_um=centres, flux=flux)


def main(argv: list[str] | None = None) -> None:
    """Build the stellar grid into the data tree (or ``--out``)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cdbs", type=Path, required=True, help="the reference atlases' grid/phoenix folder")
    ap.add_argument("--out", type=Path, default=None, help="default: data/stellar/ of the data tree")
    args = ap.parse_args(argv)
    out = args.out if args.out is not None else grid_path()
    build_grid(args.cdbs, out)
    print(f"wrote {out}")  # noqa: T201  # a command-line tool reports its output path


if __name__ == "__main__":
    main()
