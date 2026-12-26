"""The stellar grid's band means and the refusals of a heterogeneity prior the grid cannot hold."""

from __future__ import annotations

import numpy as np
import pytest

from retrieval_framework import config_schema as C
from retrieval_framework import constants
from retrieval_framework import stellar
from conftest import case_config


def test_band_means_are_the_flux_averaged_over_each_band_at_the_hosts_gravity():
    """A flux linear in wavelength has its band mean at the band's centre; gravity interpolates linearly."""
    wl = np.linspace(1.0, 10.0, 9001)
    flux = np.stack([np.stack([wl, 3.0 * wl])] * 2)  # [nT=2, ng=2, nw]: log g 4 gives wl, log g 5 gives 3 wl
    grid = stellar.StellarGrid(np.asarray([4000.0, 4100.0]), np.asarray([4.0, 5.0]), wl, flux)
    edges_um = np.asarray([2.0, 3.0, 5.0])
    log_s = stellar.band_log_flux(grid, 1.0e4 / edges_um, 4.5)  # in the order of the edges given
    np.testing.assert_allclose(np.exp(log_s[0]), 2.0 * np.asarray([2.5, 4.0]), rtol=1e-9)
    with pytest.raises(ValueError, match="outside the stellar grid"):
        stellar.band_log_flux(grid, 1.0e4 / edges_um, 5.5)


def test_the_band_flux_of_a_black_body_is_pi_b_per_wavenumber():
    """The eclipse divides the engine's flux, per cm^-1, by it: a black-body grid gives pi B_nu at the host's T."""
    h, c, k = 6.62607015e-27, 2.99792458e10, 1.380649e-16  # cgs
    wl_cm = np.linspace(1.0, 10.0, 90001) * 1.0e-4
    teff = np.asarray([4900.0, 5000.0, 5100.0])
    lam = np.pi * 2 * h * c**2 / wl_cm**5 / np.expm1(h * c / (wl_cm * k * teff[:, None])) * 1.0e-8  # per angstrom
    grid = stellar.StellarGrid(teff, np.asarray([4.0, 5.0]), wl_cm * 1.0e4, np.stack([lam, lam], axis=1))
    nu_edges = np.asarray([2000.0, 2002.0, 4000.0, 4004.0])
    nu = np.asarray([2001.0, 4002.0])
    want = np.pi * 2 * h * c**2 * nu**3 / np.expm1(h * c * nu / (k * 5050.0))
    np.testing.assert_allclose(stellar.band_flux(grid, nu_edges, 5050.0, 4.5)[[0, 2]], want, rtol=2e-4)


ECLIPSE = {"eclipse": True, "star_teff_k": 5000.0, "star_logg_cgs": 4.5, "infer_lnM": False}


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"eclipse": False}, "leave the key out"),
        ({"infer_lnM": True}, "infer_lnM"),
        ({"cloud_model": "mie"}, "cloud_model: mie"),
        ({"star_teff_k": 9000.0}, "outside the stellar grid"),
        ({"star_logg_cgs": 5.5}, "star_logg_cgs"),
    ],
)
def test_an_eclipse_fit_refuses_what_only_the_transit_model_has(over, match):
    C.validate_config(case_config(**ECLIPSE))
    with pytest.raises(ValueError, match=match):
        C.validate_config(case_config(**{**ECLIPSE, **over}))


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"prior_f_het": (0.0, 1.0)}, "covering fraction"),
        ({"prior_T_het": (2000.0, 6000.0)}, "prior_T_het"),
        ({"star_teff_k": 7900.0}, "leaves the stellar grid"),
        ({"star_logg_cgs": 5.5}, "star_logg_cgs"),
        ({"star_teff_k": None}, "star_teff_k"),
        ({"het_visits": (("SYNTH",), ("X",))}, "every fitted group"),
        ({"het_visits": ((), ("SYNTH",))}, "an empty visit"),
        ({"prior_delta_T_phot": -100.0}, "prior_delta_T_phot=-100.0: a Gaussian prior's sigma"),
    ],
)
def test_a_heterogeneity_prior_outside_the_grid_is_refused(over, match):
    cfg = case_config(
        stellar_contamination=True,
        star_teff_k=5000.0,
        star_logg_cgs=4.5,
        prior_f_het=(0.0, 0.5),
        prior_T_het=(2500.0, 6000.0),
        prior_delta_T_phot=100.0,
        het_visits=(("SYNTH",),),
    )
    C.validate_config(cfg)
    with pytest.raises(ValueError, match=match):
        C.validate_config(case_config(**{**cfg.__dict__, **over}))


def test_a_temperature_outside_the_grid_gives_nan_under_jit():
    """A draw outside the grid must reach the likelihood as NaN, so it is rejected: under jit on the CPU, a NaN fed into
    exp comes back finite, so the factor sets its NaN after the exp.
    """
    import jax
    import jax.numpy as jnp

    teff = jnp.arange(3000.0, 7001.0, 100.0)
    log_s = 4.0 * jnp.log(teff / 5000.0)[:, None] + jnp.zeros((1, 50))
    eps = jax.jit(lambda t_het, t_phot: stellar.tls_factor(0.2, t_het, t_phot, teff, log_s))
    assert np.isnan(np.asarray(eps(7500.0, 5000.0))).all()
    assert np.isnan(np.asarray(eps(4000.0, 2500.0))).all()
    np.testing.assert_allclose(np.asarray(eps(4000.0, 5000.0)), 1.0 / (1.0 - 0.2 * (1.0 - 0.8**4)), rtol=1e-12)


def _write_atlas(folder, temperatures):
    """A fake atlas: each file's flux is its temperature, flat in wavelength and gravity."""
    from astropy.io import fits

    (folder / "phoenixm00").mkdir(parents=True)
    wl_angstrom = np.linspace(8000.0, 13000.0, 50)
    for t in temperatures:
        cols = [fits.Column(name="WAVELENGTH", format="D", array=wl_angstrom)]
        cols += [fits.Column(name=f"g{g}", format="D", array=np.full(50, float(t))) for g in ("35", "40", "45", "50")]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(
            folder / "phoenixm00" / f"phoenixm00_{t}.fits"
        )


def test_the_grid_build_interpolates_only_the_hundreds_the_atlas_skips(tmp_path, monkeypatch):
    """Above 7000 K the atlas holds every 200 K, so 7100 and 7300 are interpolated; a lost file below it is an error."""
    pytest.importorskip("astropy")
    monkeypatch.setattr(constants, "STELLAR_GRID_TEFF_K", (6900, 7300))
    monkeypatch.setattr(constants, "STELLAR_GRID_WL_UM", (1.0, 1.1))
    monkeypatch.setattr(constants, "STELLAR_GRID_R", 30.0)
    _write_atlas(tmp_path / "whole", [6900, 7000, 7200, 7400])
    stellar.build_grid(tmp_path / "whole", tmp_path / "grid.npz")
    with np.load(tmp_path / "grid.npz") as grid:
        flux = grid["flux"][:, 0, 0]
    np.testing.assert_allclose(flux, [6900, 7000, np.sqrt(7000 * 7200), 7200, np.sqrt(7200 * 7400)], rtol=1e-9)
    monkeypatch.setattr(constants, "STELLAR_GRID_TEFF_K", (6800, 7000))
    _write_atlas(tmp_path / "lost", [6800, 7000])  # 6900 K is missing, with both neighbours present
    with pytest.raises(FileNotFoundError, match="phoenixm00_6900"):
        stellar.build_grid(tmp_path / "lost", tmp_path / "lost.npz")
