"""The binning MATRIX must reproduce the d(lambda)-weighted trapezoidal bin average
exactly -- that equivalence is what makes the binned
depth's jvp exact and free.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from retrieval_framework import observations as OBS

# np.trapz is np.trapezoid from NumPy 2.0; support both.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # noqa: NPY201  # the fallback for NumPy 1

BIN_RTOL, BIN_ATOL = 1e-12, 1e-14  # matrix vs direct trapezoid: round-off only
ROW_SUM_ATOL = 1e-10  # each averaging row sums to 1


def _reference_bin(wl_model, y, lo_all, hi_all):
    """Trapezoidal bin average, computed directly."""
    order = np.argsort(wl_model)
    wl = wl_model[order]
    Y = y[order]
    out = np.full(lo_all.size, np.nan)
    for b in range(lo_all.size):
        lo, hi = lo_all[b], hi_all[b]
        if not (wl[0] <= lo < hi <= wl[-1]):
            continue
        inside = (wl > lo) & (wl < hi)
        x = np.concatenate([[lo], wl[inside], [hi]])
        yy = np.interp(x, wl, Y)
        out[b] = _trapezoid(yy, x) / (hi - lo)
    return out


def test_binning_matrix_matches_trapezoid_reference():
    rng = np.random.default_rng(7)
    wl_model = np.sort(rng.uniform(2.0, 5.2, size=800))
    # smooth + wiggly test spectra
    specs = [
        np.sin(3.0 * wl_model) + 0.2 * wl_model,
        np.exp(-0.5 * ((wl_model - 3.3) / 0.05) ** 2),
        rng.standard_normal(wl_model.size).cumsum() * 1e-3,
    ]
    # observed-like bins, mixed widths, some outside the model span
    lo = np.array([1.8, 2.05, 2.5, 3.29, 3.301, 4.0, 5.15, 5.25])
    hi = np.array([2.1, 2.10, 2.9, 3.31, 3.309, 4.4, 5.19, 5.40])
    obs = {"wl": 0.5 * (lo + hi), "wl_lo": lo, "wl_hi": hi}

    # bins crossing the model edge are dropped by the band filter, and refused
    # by the binning operator
    with pytest.raises(ValueError, match="restrict_to_model_band"):
        OBS.build_binning_matrix(wl_model, obs)
    inband = OBS.restrict_to_model_band(obs, wl_model)
    assert np.array_equal(inband["wl_lo"], lo[1:-1])
    B = OBS.build_binning_matrix(wl_model, inband)

    for y in specs:
        ref = _reference_bin(wl_model, y, lo, hi)
        got = B @ y
        assert np.allclose(got, ref[1:-1], rtol=BIN_RTOL, atol=BIN_ATOL)


def test_binning_matrix_refuses_duplicate_model_coordinates():
    obs = {"wl_lo": np.array([2.1]), "wl_hi": np.array([2.9])}
    with pytest.raises(ValueError):
        OBS.build_binning_matrix(np.array([2.0, 2.5, 2.5, 3.0]), obs)


def test_binning_matrix_on_real_cm24_bins():
    """Same equivalence on the actual Carter & May NIRISS+G395H bins, loaded through
    the framework's config-driven product loader (repo data/cm24_wasp39b).
    """
    from retrieval_framework.forward import config as fwd_config

    cm24 = fwd_config.DATA_DIR / "cm24_wasp39b"
    cfg = SimpleNamespace(
        obs_dir=cm24,
        obs_products={
            "NIRISS": ("NIRISS_O1_R100.csv", "NIRISS_O2_R100.csv"),
            "G395H": ("G395H_NRS1_R100.csv", "G395H_NRS2_R100.csv"),
        },
        combo=("NIRISS", "G395H"),
        infer_offsets=False,
        obs_max_bin_R=0.0,
        obs_correlation=None,
        obs_wl_lo=2.02,
        obs_wl_hi=5.24,
    )
    wl_model = np.linspace(2.0, 5.26, 6000)
    obs = OBS.restrict_to_model_band(OBS.load_real_observations(cfg), wl_model)
    y = 0.021 + 1e-3 * np.sin(4.0 * wl_model)
    B = OBS.build_binning_matrix(wl_model, obs)
    # both instrument groups must survive the band cut (29 NIRISS + 59 G395H bins):
    # NIRISS is the reference group and G395H carries the inter-instrument offset
    g = np.asarray(obs["group"])
    assert (g == "NIRISS").sum() >= 20
    assert (g == "G395H").sum() >= 50
    ref = _reference_bin(wl_model, y, np.asarray(obs["wl_lo"]), np.asarray(obs["wl_hi"]))
    assert np.allclose(B @ y, ref, rtol=BIN_RTOL, atol=BIN_ATOL)
    # row weights of a bin average must sum to 1
    assert np.allclose(B.sum(axis=1), 1.0, atol=ROW_SUM_ATOL)


def test_binning_matrix_refuses_a_product_near_the_model_resolution():
    """No LSF is applied, so a bin narrower than two model bands is refused; one
    about three bands wide (Welbanks+2024's native 0.015 um NIRCam bins, R up to
    336 on the R1000 k-table grid) is admitted.

    A pure cell average is only faithful while the model is smooth across a bin;
    the sibling jwst tool applies an instrument response and this one does not.
    """
    wl_model = np.exp(np.arange(np.log(2.0), np.log(5.5), 1.0e-3))  # R 1000
    fine = np.exp(np.arange(np.log(3.0), np.log(4.0), 1.7e-3))  # 1.7 bands per bin
    obs = {"wl_lo": fine[:-1], "wl_hi": fine[1:]}
    with pytest.raises(ValueError, match="line-spread"):
        OBS.build_binning_matrix(wl_model, obs)

    lo = 2.45 + 0.015 * np.arange(173)  # R 164-336
    OBS.build_binning_matrix(wl_model, {"wl_lo": lo, "wl_hi": lo + 0.015})


def test_offset_design_groups():
    obs = {"group": np.array(["NIRISS", "NIRISS", "G395H", "G395H", "G395H"]), "groups": ["NIRISS", "G395H"]}
    design = OBS.build_offset_design(obs)
    assert design.shape == (5, 1)
    assert np.array_equal(design[:, 0], [0.0, 0.0, 1.0, 1.0, 1.0])


def test_rprs_products_propagate_to_depth(tmp_path):
    """A product row in (Rp/Rs) with errors -e/+e becomes depth (Rp/Rs)^2 with
    sigma 2 (Rp/Rs) e, first-order propagation; a padding row is dropped.
    """
    from retrieval_framework.observations import read_rprs_csv

    f = tmp_path / "p.csv"
    f.write_text("i,wl,wl_lo,wl_hi,rprs,el,eh\n0,1.0,0.99,1.01,0.1,-0.001,0.003\n1,nan,1.01,1.03,0.1,0.001,0.001\n")
    wl, _lo, _hi, depth, sigma = read_rprs_csv(f)
    assert wl.tolist() == [1.0]
    np.testing.assert_allclose(depth, [0.01], rtol=1e-15)
    np.testing.assert_allclose(sigma, [2.0 * 0.1 * 0.002], rtol=1e-15)


def test_bins_narrower_than_the_resolving_cap_are_dropped(monkeypatch):
    """A truncation remnant would be fitted as if a cell average could resolve it; 0 turns the cap off."""
    wl = np.array([3.0, 3.5, 4.0])
    half = np.array([0.015, 0.002, 0.02])  # R 100, 875, 100
    monkeypatch.setattr(OBS, "read_rprs_csv", lambda _f: (wl, wl - half, wl + half, 0.02 + 0 * wl, 1e-4 + 0 * wl))
    cfg = SimpleNamespace(
        obs_dir="x",
        obs_products={"G": ("f.csv",)},
        combo=("G",),
        infer_offsets=False,
        obs_wl_lo=1.0,
        obs_wl_hi=9.0,
        obs_max_bin_R=200.0,
        obs_correlation=None,
    )
    assert OBS.load_real_observations(cfg)["wl"].tolist() == [3.0, 4.0]
    assert (
        OBS.load_real_observations(SimpleNamespace(**{**vars(cfg), "obs_max_bin_R": 0.0}))["wl"].tolist() == wl.tolist()
    )


@pytest.mark.filterwarnings("ignore:genfromtxt")  # numpy's own warning on the header-only file
@pytest.mark.parametrize("rows", ["", "0,3.0,2.99,3.01,0.1,1e-4,1e-4\n"])
def test_a_product_with_fewer_than_two_rows_names_its_file(tmp_path, rows):
    """Genfromtxt returns one row as a 1-D array and a header-only file as empty: the refusal names the file."""
    f = tmp_path / "p.csv"
    f.write_text("i,wl,lo,hi,rprs,el,eh\n" + rows)
    with pytest.raises(ValueError, match=f"{f}: expected a header and at least two rows"):
        OBS.read_rprs_csv(f)


def test_a_product_file_says_what_it_lost(tmp_path, caplog):
    """Padding rows are dropped and swapped edges repaired, by count and file name; a clean file says nothing."""
    f = tmp_path / "p.csv"
    f.write_text(
        "i,wl,lo,hi,rprs,el,eh\n"
        "0,3.0,2.99,3.01,0.1,1e-4,1e-4\n"
        "1,3.5,3.51,3.49,0.1,1e-4,1e-4\n"  # swapped edges
        "2,4.0,3.99,4.01,0.1,nan,nan\n"  # a padding row
    )
    with caplog.at_level("INFO", logger=OBS.logger.name):
        wl, lo, hi, *_ = OBS.read_rprs_csv(f)
    assert wl.tolist() == [3.0, 3.5]
    assert lo[1] < hi[1]
    assert f"{f}: dropped 1 of 3 rows, repaired 1 swapped wl edges" in caplog.text
    caplog.clear()
    f.write_text("i,wl,lo,hi,rprs,el,eh\n0,3.0,2.99,3.01,0.1,1e-4,1e-4\n1,3.5,3.49,3.51,0.1,1e-4,1e-4\n")
    with caplog.at_level("INFO", logger=OBS.logger.name):
        OBS.read_rprs_csv(f)
    assert caplog.text == ""


def _correlated_case(tmp_path, **change):
    """A two-group case with a correlation file; ``change`` replaces arrays of that file."""
    lo = np.array([3.0, 3.1, 4.0, 4.1])
    group = np.array(["A", "A", "B", "B"])
    for g in "AB":
        rows = [f"{i},{a + 0.05},{a},{a + 0.1},0.1,1e-4,1e-4" for i, a in enumerate(lo[group == g])]
        (tmp_path / f"{g}.csv").write_text("i,wl,lo,hi,rprs,el,eh\n" + "\n".join(rows) + "\n")
    rho = np.where(group[:, None] == group[None, :], 0.5, 0.0) + 0.5 * np.eye(4)
    file = {"correlation": rho, "wl_lo": lo, "wl_hi": lo + 0.1, "sigma": np.full(4, 2 * 0.1 * 1e-4), "group": group}
    np.savez(tmp_path / "c.npz", **{**file, **change})
    return rho, SimpleNamespace(
        obs_dir=tmp_path,
        obs_products={"A": ("A.csv",), "B": ("B.csv",)},
        combo=("A", "B"),
        infer_offsets=False,
        obs_max_bin_R=0.0,
        obs_correlation="c.npz",
        obs_wl_lo=1.0,
        obs_wl_hi=9.0,
    )


def test_two_visits_with_the_same_bins_load_in_the_order_of_combo(tmp_path):
    """On every processor: numpy's default sort gives tied bins an order that depends on its vector instructions."""
    _, cfg = _correlated_case(tmp_path)
    cfg.obs_correlation = None
    rows = "\n".join(f"{i},{3 + 0.01 * i},{2.995 + 0.01 * i},{3.005 + 0.01 * i},0.1,1e-4,1e-4" for i in range(40))
    for g in "AB":
        (tmp_path / f"{g}.csv").write_text(f"i,wl,lo,hi,rprs,el,eh\n{rows}\n")
    assert OBS.load_real_observations(cfg)["group"].tolist() == ["A", "B"] * 40


def _rho(*entries):
    """The case's correlation with ``(row, column, value)`` entries changed."""
    rho = np.array([[1.0, 0.5, 0, 0], [0.5, 1.0, 0, 0], [0, 0, 1.0, 0.5], [0, 0, 0.5, 1.0]])
    for i, j, x in entries:
        rho[i, j] = x
    return rho


def test_a_correlation_loads_with_its_observations(tmp_path):
    rho, cfg = _correlated_case(tmp_path)
    np.testing.assert_array_equal(OBS.load_real_observations(cfg)["correlation"], rho)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"correlation": np.eye(3)}, "shape"),
        ({"wl_lo": np.array([3.0, 3.1, 4.0, 4.11])}, "not the fitted bins"),
        ({"group": np.array(["A", "B", "A", "B"])}, "not the fitted bins"),
        ({"sigma": np.full(4, 1.01 * 2e-5)}, "other errors"),
        ({"correlation": _rho((0, 1, 0.4))}, "symmetric"),
        ({"correlation": _rho((0, 0, 1.1))}, "unit diagonal"),
        ({"correlation": _rho((0, 2, 0.1), (2, 0, 0.1))}, "different groups"),
        ({"correlation": _rho((0, 1, 1.2), (1, 0, 1.2))}, "positive definite"),
        ({"correlation": _rho((0, 1, np.nan), (1, 0, np.nan))}, "symmetric"),
    ],
)
def test_a_correlation_of_other_bins_or_no_correlation_is_refused(tmp_path, change, match):
    _, cfg = _correlated_case(tmp_path, **change)
    with pytest.raises(ValueError, match=match):
        OBS.load_real_observations(cfg)


def test_an_eclipse_bin_is_the_ratio_of_the_summed_photons():
    """With the star's photons as weights, a bin of the depth is sum(planet) / sum(star)."""
    wl = np.linspace(2.0, 3.0, 2001)
    obs = {"wl_lo": np.array([2.2, 2.5]), "wl_hi": np.array([2.4, 2.8])}
    star, depth = np.exp(-3.0 * wl), wl**2
    even = OBS.build_binning_matrix(wl, obs)
    np.testing.assert_allclose(
        OBS.build_binning_matrix(wl, obs, star) @ depth, (even @ (star * depth)) / (even @ star), rtol=1e-12
    )
    np.testing.assert_allclose(OBS.build_binning_matrix(wl, obs, np.full(wl.size, 7.0)), even, rtol=1e-12)
