"""build_pipeline's gates on a stub forward, with no chemistry: the certificate, the T-P window on both grids, the
rejected row's baseline pin, the exact Gaussian log L and the refusal of an uncertified synthetic truth.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import trapezoid

jax.config.update("jax_enable_x64", True)

import retrieval_framework
from retrieval_framework import config_schema as C
from retrieval_framework import constants
from retrieval_framework import observations as OBS
from retrieval_framework import pipeline as P
from retrieval_framework import provenance, run_setup
from conftest import case_config

NZ, NI = 4, 3
P_ART = np.geomspace(1e-5, 1.0, 6)
P_CHEM = np.geomspace(1e-5, 10.0, NZ)  # reaches below the RT bottom, as the real chemistry grid does
T_MIN, T_MAX = 100.0, 2000.0
DT_PER_DEX = 100.0  # the stub T-P: Tirr + DT_PER_DEX log10(p / bar)
LNZ_UNCERTIFIED = 0.5  # the stub solver certifies below this lnZ
LNZ_NAN_DEPTH = -0.5  # and the stub RT is non-finite below this one
BASE_DEPTH = 0.02
Y_BASELINE = np.full((NZ, NI), 7.0)


class _Diag(NamedTuple):
    conv_normal: jnp.ndarray
    accept_count: jnp.ndarray
    termination_reason: jnp.ndarray
    last_delta: jnp.ndarray


def _diag(C_):
    n = C_.shape[0]
    return _Diag(
        (C_[:, 0] < LNZ_UNCERTIFIED).astype(jnp.float64), jnp.full(n, 11), jnp.zeros(n, int), jnp.full(n, 0.01)
    )


def _column(C_):
    return jnp.broadcast_to((C_[:, 0] + 10.0)[:, None, None], (C_.shape[0], NZ, NI))


def _stub_forward(n_tp, n_chem):
    def rt_depth(aux, lnR0, _cloud, _lnM):
        wl = 1e4 / jnp.linspace(1923.0, 3450.0, 400)
        depth = BASE_DEPTH * jnp.exp(2.0 * lnR0) * (1.0 + 0.01 * wl)
        return jnp.where(aux > 10.0 + LNZ_NAN_DEPTH, depth, jnp.nan)

    def native_depth_aux(chem_theta, lnR0, cloud):
        aux = chem_theta[0] + 10.0
        return rt_depth(aux, lnR0, cloud, 0.0), aux, (chem_theta[0] < LNZ_UNCERTIFIED).astype(jnp.float64)

    return SimpleNamespace(
        wl_um=1e4 / np.linspace(1923.0, 3450.0, 400),
        nu_edges=np.linspace(1923.0, 3450.0, 401),  # cm^-1: edges of the stub's bands, as the RT reports them
        band_weight=None,  # a transit bin averages its bands evenly
        n_tp=n_tp,
        n_chem=n_chem,
        p_art_bar=P_ART,
        p_chem_bar=P_CHEM,
        tp_model=SimpleNamespace(
            eval=lambda tp, p: tp[0] + DT_PER_DEX * jnp.log10(p),
            T_min=T_MIN,
            T_max=T_MAX,
        ),
        y_baseline=Y_BASELINE,
        rt_depth=rt_depth,
        aux_from_y=lambda y, _theta: y[0, 0],
        native_depth_aux=native_depth_aux,
        chem_solve_cold_diag_batch=lambda C_, **_kw: (_column(C_), _diag(C_)),
        chem_solve_warm_diag_full_batch=lambda C_, Y, r0, *_refs, **_kw: (Y + r0[:, None, None], _diag(C_)),
        chem=SimpleNamespace(count_max=50, nz=1),
        rt=SimpleNamespace(jit=jax.jit),
    )


def _build(monkeypatch, **over):
    cfg = case_config(
        **{
            "rp_cm": 1.0,
            "rstar_cm": 10.0,
            "p_ref_bar": 1.0e-3,
            "art_pbtm_bar": 7.0,
            "cold_lanes": 8,
            "generate_synthetic_data": True,
            "infer_offsets": True,
            "infer_noise_inflation": True,
            "prior_lnZ": (-1.0, 1.0),
            "prior_Tirr": (1000.0, 2500.0),
            "smc_rt_chunk": 2,  # the needed-first reorder of the RT chunks
            **over,
        }
    )
    n_tp = sum(s.kind == "tp" for s in C.specs_from_config(cfg))
    stub = SimpleNamespace(build_retrieval_forward=lambda _cfg: _stub_forward(n_tp, 3 + len(C.chem_extras(cfg))))
    monkeypatch.setitem(sys.modules, "retrieval_framework.retrieval_forward", stub)
    monkeypatch.setattr(retrieval_framework, "retrieval_forward", stub, raising=False)
    monkeypatch.setattr(provenance, "target_manifest", lambda _cfg, _pipe: {"stub": True})
    monkeypatch.setattr(C, "export_network", lambda _cfg: None)  # a stub forward: no engine to hand it to
    grid = OBS.get_observation_grid

    def two_groups(cfg_, wl_um):
        """The synthetic grid split in two instrument groups: the second gets an offset parameter."""
        obs, real = grid(cfg_, wl_um)
        n = obs["wl"].size
        return {**obs, "group": np.asarray(["A"] * (n // 2) + ["B"] * (n - n // 2)), "groups": ["A", "B"]}, real

    if cfg.obs_dir is None:
        monkeypatch.setattr(OBS, "get_observation_grid", two_groups)
    return P.build_pipeline(cfg)


def _u(pipe, **theta):
    """Return u with each named parameter at its value and every other at its prior's middle."""
    u = np.zeros(pipe.n_dim)
    for name, value in theta.items():
        i = pipe.names.index(name)
        z = (value - pipe.param_prior_lo[i]) / (pipe.param_prior_hi[i] - pipe.param_prior_lo[i])
        u[i] = np.log(z) - np.log1p(-z)
    return u


def test_tp_window_opacity_on_art_grid_thermo_on_chemistry_grid(monkeypatch):
    # the opacity window binds only on the ART grid (bottom 1 bar, T = Tirr); the chemistry grid (bottom 10 bar,
    # T = Tirr + DT_PER_DEX) has its own ceiling, set here between the two so each side can fail alone
    monkeypatch.setattr(constants, "T_CHEM_MAX_K", T_MAX + 0.4 * DT_PER_DEX)
    pipe = _build(monkeypatch)

    def valid(tirr):
        return bool(pipe.tp_valid(pipe.theta_from_u(jnp.asarray(_u(pipe, Tirr=tirr)))))

    assert valid(T_MAX - 0.7 * DT_PER_DEX)  # above the opacity window only below the RT bottom: kept
    assert not valid(T_MAX - 0.5 * DT_PER_DEX)  # chemistry bottom above its ceiling
    assert not valid(T_MAX + 0.2 * DT_PER_DEX)  # ART bottom above the opacity window
    # the sampled prior is the box inside both limits: an off-window draw is redrawn, never kept
    tirr = jax.vmap(pipe.theta_from_u)(pipe.sample_prior_u(jax.random.PRNGKey(0), 32))[:, pipe.names.index("Tirr")]
    assert float(tirr.max()) <= T_MAX - 0.6 * DT_PER_DEX


def test_cold_evaluator_gates_and_exact_log_l(monkeypatch):
    pipe = _build(monkeypatch)
    n_bin = pipe.n_bin
    depth_obs = np.full(n_bin, BASE_DEPTH) + 1e-4 * np.sin(np.arange(n_bin))
    sigma = np.full(n_bin, 2e-4) * (1.0 + 0.1 * np.cos(np.arange(n_bin)))
    pipe.set_observations(depth_obs, sigma)

    offsets = {n: 30.0 * (i + 1) for i, n in enumerate(n for n in pipe.names if n.startswith("offset_"))}
    kept = _u(pipe, lnZ=-0.2, Tirr=1500.0, noise_inflation=1.3, lnR0=0.01, **offsets)
    uncertified = _u(pipe, lnZ=0.8, Tirr=1500.0)
    out_of_window = _u(pipe, lnZ=-0.2, Tirr=2200.0)
    padding = _u(pipe, lnZ=-0.2, Tirr=1500.0)
    nan_depth = _u(pipe, lnZ=-0.8, Tirr=1500.0)
    U = jnp.asarray(np.stack([kept, uncertified, out_of_window, padding, nan_depth]))
    active = jnp.asarray([True, True, True, False, True])
    Y0, refs0 = P._blank_state(pipe, 5)
    L, Ynew, refs, st = pipe._make_batch_eval("cold")(U, Y0, refs0, active)
    L, Ynew, refs = np.asarray(L), np.asarray(Ynew), np.asarray(refs)

    # the kept row's log L, by hand from the data, the design matrices and the Gaussian
    theta = np.asarray(pipe.theta_from_u(U[0]))
    native = BASE_DEPTH * np.exp(2.0 * theta[pipe.names.index("lnR0")]) * (1.0 + 0.01 * np.asarray(pipe.fwd.wl_um))
    design = OBS.build_offset_design(pipe.obs)
    off = np.array([theta[pipe.names.index(n)] for n in offsets])
    assert off.size > 0, "the synthetic grid must carry an offset group"
    mu = pipe.B @ native + design @ (off * 1e-6)
    sig = sigma * theta[pipe.names.index("noise_inflation")]
    want = -0.5 * np.sum(((depth_obs - mu) / sig) ** 2) - np.sum(np.log(sig)) - 0.5 * n_bin * math.log(2.0 * math.pi)
    assert L[0] == pytest.approx(want, rel=1e-12)

    # every other row is the reject sentinel, for its own reason
    assert np.all(L[1:] == constants.REJECT_LOGL)
    assert np.asarray(st.conv_ok).tolist() == [True, False, True, True, True]
    assert np.all(np.asarray(st.acc) == 11)

    # a kept column is carried with its composition; a rejected one is pinned to the baseline with references 0
    np.testing.assert_allclose(Ynew[0], -0.2 + 10.0, rtol=1e-12)
    assert refs[0].tolist() == pytest.approx([-0.2, theta[1], 0.0], rel=1e-12)
    for row in (1, 2, 3):
        assert np.array_equal(Ynew[row], Y_BASELINE), row
        assert np.array_equal(refs[row], np.zeros(3)), row

    # the forward checks' cold re-solve keeps exactly the active rows the likelihood keeps, the T-P window included
    pipe.fwd.chem_rtol = 0.05  # named by the frozen-column check, which no stub row trips
    _, _, ok = pipe.solve_cold(np.asarray(jax.vmap(pipe.theta_from_u)(U[np.array([0, 1, 2, 4])])))
    assert ok.tolist() == [True, False, False, False]


def test_the_chemistry_and_the_rt_take_the_same_sampled_mass(monkeypatch):
    """With infer_lnM the chemistry block ends in lnM, and the RT reads that same entry: the stub chemistry writes the
    lnM it was given into its column, and the stub RT gives a finite depth only at that lnM.
    """
    pipe = _build(monkeypatch, infer_lnM=True)
    k = pipe.n_chem - 1
    assert (pipe.n_chem, pipe.names[k], pipe.lnM_idx) == (4, "lnM", k)
    pipe.set_observations(np.full(pipe.n_bin, BASE_DEPTH), np.full(pipe.n_bin, 2e-4))
    fwd = pipe.fwd
    solve, rt = fwd.chem_solve_cold_diag_batch, fwd.rt_depth

    def solve_with_mass(C_, **kw):
        Y, cd = solve(C_, **kw)
        return Y.at[:, 1, 0].set(C_[:, k]), cd

    fwd.chem_solve_cold_diag_batch = solve_with_mass
    fwd.aux_from_y = lambda y, _theta: (y[0, 0], y[1, 0])
    fwd.rt_depth = lambda aux, lnR0, cloud, lnM: jnp.where(aux[1] == lnM, rt(aux[0], lnR0, cloud, lnM), jnp.nan)
    U = np.stack([_u(pipe, lnZ=-0.2, Tirr=1500.0, noise_inflation=1.3)] * 2)
    U[:, k] = [1.3, -0.9]  # two masses away from M0
    theta = np.asarray(jax.vmap(pipe.theta_from_u)(jnp.asarray(U)))
    assert np.all(np.abs(theta[:, k]) > 0.05)
    L, _Y, _refs, st = pipe._make_batch_eval("cold")(jnp.asarray(U), *P._blank_state(pipe, 2), jnp.ones(2, bool))
    assert np.all(np.asarray(st.conv_ok))
    assert np.all(np.asarray(L) > constants.REJECT_BELOW), np.asarray(L)


def test_warm_evaluator_hands_each_row_its_own_references(monkeypatch):
    pipe = _build(monkeypatch)
    pipe.set_observations(np.full(pipe.n_bin, BASE_DEPTH), np.full(pipe.n_bin, 2e-4))
    U = jnp.asarray(np.stack([_u(pipe, lnZ=-0.2, Tirr=1500.0), _u(pipe, lnZ=-0.1, Tirr=1500.0)]))
    Y = jnp.full((2, NZ, NI), 20.0)
    refs = jnp.asarray([[0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    _, Ynew, _, _ = pipe._make_batch_eval("warm")(U, Y, refs, jnp.ones(2, bool))
    assert np.asarray(Ynew)[:, 0, 0].tolist() == [20.25, 20.5]


def test_a_clear_atmosphere_has_no_cloud_block(monkeypatch):
    """cloud_model "none": no cloud parameter, and the RT gets an empty cloud block."""
    pipe = _build(monkeypatch, cloud_model="none")
    assert pipe.n_cloud == 0
    assert "cloud" not in pipe.kinds
    assert pipe.rt_args(pipe.theta_truth)[1].shape == (0,)


def test_the_injected_noise_carries_the_truth_inflation(monkeypatch):
    """truth_noise_inflation scales the injected noise, and the sigma handed to the fit stays the per-bin sigma."""
    noise = {}
    for b in (1.0, 2.5):
        pipe = _build(monkeypatch, truth_lnZ=0.0, truth_Tirr=1500.0, truth_noise_inflation=b)
        o = P.generate_observations(pipe, seed=1)
        noise[b] = o["depth"] - o["flux_true"]
        np.testing.assert_array_equal(pipe.obs_sigma, np.asarray(pipe.obs["sigma"]))
    # depth - flux_true rounds at the depth's scale (1e-2 x 1e-16): far below the 1e-4 noise
    np.testing.assert_allclose(noise[2.5], 2.5 * noise[1.0], rtol=0, atol=1e-15)


@pytest.mark.parametrize(("truth_lnZ", "refused"), [(0.8, True), (0.0, False)])
def test_synthetic_truth_must_certify(monkeypatch, truth_lnZ, refused):
    pipe = _build(monkeypatch, truth_lnZ=truth_lnZ, truth_Tirr=1500.0)
    if refused:
        with pytest.raises(RuntimeError, match="does not certify"):
            P.generate_observations(pipe, seed=1)
        assert pipe.obs_depth is None
    else:
        P.generate_observations(pipe, seed=1)
        assert np.all(np.isfinite(pipe.obs_depth))


@pytest.mark.parametrize(
    ("over", "msg"),
    [
        ({"truth_lnZ": 1.5, "truth_Tirr": 1500.0}, r"lnZ truth 1\.5 not in its prior"),  # the sampler never visits it
        ({"truth_lnZ": 0.0, "truth_Tirr": 2400.0}, "leaves the opacity window"),  # inside the prior, above T_MAX
    ],
)
def test_a_truth_the_sampler_cannot_reach_is_refused_at_injection(monkeypatch, over, msg):
    pipe = _build(monkeypatch, **over)
    with pytest.raises(ValueError, match=msg):
        P.generate_observations(pipe, seed=1)
    assert pipe.obs_depth is None


def test_a_data_bin_outside_the_model_band_is_refused(monkeypatch):
    """Every bin of the data window is fitted or the run stops: the band cut drops none."""
    from pathlib import Path

    lo = 3.0 + 0.1 * np.arange(20)
    obs = {
        "wl": lo + 0.05,
        "wl_lo": lo,
        "wl_hi": lo + 0.1,
        "depth": np.full(20, 0.02),
        "sigma": np.full(20, 1.0e-4),
        "group": np.array(["A"] * 20),
        "groups": ["A"],
    }
    monkeypatch.setattr(OBS, "load_real_observations", lambda _cfg: dict(obs))
    cfg = case_config(obs_dir=Path("data"), obs_products={"A": ("a.csv",)})
    real, is_real = OBS.get_observation_grid(cfg, np.linspace(2.9, 5.1, 400))
    assert is_real
    assert real["wl"].size == 20
    with pytest.raises(ValueError, match="3 of the 20 data bins"):
        OBS.get_observation_grid(cfg, np.linspace(2.9, 4.75, 400))
    # A named source with too few bins is refused in a synthetic run too: the synthetic grid is only for a spec that
    # names no source.
    thin = {k: (v[:2] if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
    monkeypatch.setattr(OBS, "load_real_observations", lambda _cfg: dict(thin))
    with pytest.raises(ValueError, match="name no data source"):
        OBS.get_observation_grid(dataclasses.replace(cfg, generate_synthetic_data=True), np.linspace(2.9, 5.1, 400))


def _toy_stellar_grid(tmp_path, monkeypatch):
    """A grid whose band flux is (T / 5000 K)^4 at every wavelength: S_het / S_phot is then analytic."""
    from retrieval_framework import stellar

    teff = np.arange(3000.0, 7001.0, 100.0)
    wl = np.geomspace(0.5, 15.0, 2000)
    flux = np.broadcast_to(((teff / 5000.0) ** 4)[:, None, None], (teff.size, 2, wl.size)).copy()
    path = tmp_path / "grid.npz"
    np.savez(path, teff_k=teff, logg=np.asarray([4.0, 5.0]), wl_um=wl, flux=flux)
    monkeypatch.setattr(stellar, "grid_path", lambda: path)


STAR = {
    "stellar_contamination": True,
    "star_teff_k": 5000.0,
    "star_logg_cgs": 4.5,
    "prior_f_het": (0.0, 0.5),
    "prior_T_het": (3000.0, 6000.0),
    "prior_delta_T_phot": 100.0,
    "truth_f_het": 0.0,
    "truth_T_het": 4000.0,
    "truth_delta_T_phot": 0.0,
    "het_visits": (("SYNTH",),),
}


def test_the_heterogeneity_term_is_the_rackham_factor_per_visit_and_vanishes_with_no_coverage(tmp_path, monkeypatch):
    """f_het = 0 reproduces the unspotted binned depth bit for bit; f_het = 0.2 at 4000 K over 5000 K on visit A
    multiplies A's bins by 1 / (1 - 0.2 (1 - 0.8^4)) and leaves B's; a heterogeneity hotter than the grid is rejected
    as non-finite.
    """
    _toy_stellar_grid(tmp_path, monkeypatch)
    bare = {"truth_lnZ": 0.0, "truth_Tirr": 1500.0, "infer_offsets": False, "infer_noise_inflation": False}
    plain = _build(monkeypatch, **bare)
    # the stub splits the synthetic grid into groups A and B, which the spec-level partition check cannot see
    monkeypatch.setattr(C, "_check_stellar", lambda _cfg: None)
    spotted = _build(monkeypatch, **bare, **{**STAR, "het_visits": (("A",), ("B",))})
    names = ("f_het_A", "f_het_B", "T_het", "delta_T_phot")
    assert [spotted.kinds[spotted.names.index(n)] for n in names] == ["star"] * 4

    def mu(f_a, t_het):
        th = np.asarray(spotted.theta_truth).copy()
        th[spotted.names.index("f_het_A")], th[spotted.names.index("T_het")] = f_a, t_het
        return np.asarray(spotted.binned_ok_jit(jnp.asarray(th))[0])

    mu_plain = np.asarray(plain.binned_ok_jit(plain.theta_truth)[0])
    np.testing.assert_array_equal(mu(0.0, 4000.0), mu_plain)
    in_a = np.asarray(spotted.obs["group"]) == "A"
    in_b = np.logical_not(in_a)
    np.testing.assert_allclose(mu(0.2, 4000.0)[in_a], mu_plain[in_a] / (1.0 - 0.2 * (1.0 - 0.8**4)), rtol=1e-12)
    np.testing.assert_array_equal(mu(0.2, 4000.0)[in_b], mu_plain[in_b])
    assert not np.isfinite(mu(0.2, 7500.0)).any()


def test_save_npz_leaves_the_old_file_when_the_write_is_cut_short(tmp_path, monkeypatch):
    """A run killed while it writes nautilus_posterior.npz must not leave a truncated zip for the report."""
    path = tmp_path / "nautilus_posterior.npz"
    P.save_npz(path, theta=np.arange(3.0))

    def cut_short(target, **_arrays):
        with target if hasattr(target, "write") else open(target, "wb") as fh:
            fh.write(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez", cut_short)
    with pytest.raises(KeyboardInterrupt):
        P.save_npz(path, theta=np.zeros(3))
    monkeypatch.undo()
    with np.load(path) as z:
        np.testing.assert_array_equal(z["theta"], np.arange(3.0))


def test_a_correlation_file_reaches_the_likelihood_and_the_saved_run(monkeypatch, tmp_path):
    """The log L of a run with ``obs_correlation`` is the dense Gaussian's, averaged over the offset prior."""
    lo, group = np.linspace(3.0, 4.8, 10), np.repeat(["A", "B"], 5)
    sigma = 2 * 0.14 * 5e-4
    for g in "AB":
        rows = [f"{i},{a + 0.05},{a},{a + 0.1},0.14,5e-4,5e-4" for i, a in enumerate(lo[group == g])]
        (tmp_path / f"{g}.csv").write_text("i,wl,lo,hi,rprs,el,eh\n" + "\n".join(rows) + "\n")
    rho = np.where(np.eye(10, dtype=bool), 1.0, 0.6 * (group[:, None] == group))
    np.savez(tmp_path / "c.npz", correlation=rho, wl_lo=lo, wl_hi=lo + 0.1, sigma=np.full(10, sigma), group=group)
    pipe = _build(
        monkeypatch,
        generate_synthetic_data=False,
        obs_dir=str(tmp_path),
        obs_products={"A": ("A.csv",), "B": ("B.csv",)},
        combo=("A", "B"),
        offset_reference="A",
        obs_wl_lo=2.9,
        obs_wl_hi=5.2,
        obs_correlation="c.npz",
        integrate_nuisance=True,
        infer_noise_inflation=False,
    )
    saved = run_setup.set_observations(pipe.cfg, pipe, P)
    assert np.array_equal(saved["correlation"], rho)
    u = jnp.asarray(_u(pipe, lnZ=-0.2, Tirr=1500.0, lnR0=0.0))[None]
    log_l = float(pipe._make_batch_eval("cold")(u, *P._blank_state(pipe, 1), jnp.ones(1, bool))[0][0])

    residual = pipe.obs["depth"] - pipe.B @ (BASE_DEPTH * (1.0 + 0.01 * np.asarray(pipe.fwd.wl_um)))
    offsets = np.linspace(*pipe.cfg.prior_offset_ppm, 20001) * constants.PPM
    r = residual - offsets[:, None] * (group == "B")
    chi2 = np.einsum("ki,ij,kj->k", r, np.linalg.inv(rho * sigma**2), r)
    norm = np.linalg.slogdet(2.0 * math.pi * rho * sigma**2)[1]
    want = np.log(trapezoid(np.exp(-0.5 * (chi2 - chi2.min())), offsets) / np.ptp(offsets)) - 0.5 * (chi2.min() + norm)
    assert log_l == pytest.approx(want, abs=1e-6)
