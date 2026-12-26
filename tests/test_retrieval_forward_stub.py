"""build_retrieval_forward on stub engines, with no chemistry: stage 1 runs at baseline composition, stage 2 from its
column at the proposal's, and the condensed reservoirs are not gas.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

# Import order: vulcan_chem must precede exojax, so check availability with find_spec.
if importlib.util.find_spec("exojax") is None:
    pytest.skip("chemistry/RT stack (exojax) not installed", allow_module_level=True)

import jax.numpy as jnp

from retrieval_framework import retrieval_forward as RF
from conftest import case_config

LANES = 2
SIDX = {"H2": 0, "He": 1, "H2O": 2, "S8_l_s": 3}
MASSES = np.array([2.0, 4.0, 18.0, 256.0])
P_GRID = np.geomspace(1e-5, 1.0, 5)


def _diag(n, **fields):
    """A real ConvDiag of ``n`` rows, zero but for ``fields``; each tree's own field list."""
    zero = {f: jnp.zeros(n) for f in RF.vulcan_chem.ConvDiag._fields}
    return RF.vulcan_chem.ConvDiag(**{**zero, **fields})


def _forward(monkeypatch, stage_diag=None, **over):
    """Return the forward on stub engines and the list of its calls; ``stage_diag(n, k)`` is call k's diag."""
    calls = []
    diags = stage_diag or (lambda n, _k: _diag(n))

    def converged_y(theta, **kw):
        calls.append(("solo", np.asarray(theta), kw))
        y = jnp.ones((5, 4)) * (float(len(calls)))
        return (y, _diag(1)) if kw.get("return_conv_diag") else y

    def converged_y_queue(thetas, n_lanes, **kw):
        calls.append(("queue", np.asarray(thetas), {"n_lanes": n_lanes, **kw}))
        return jnp.ones((thetas.shape[0], 5, 4)) * float(len(calls)), diags(thetas.shape[0], len(calls))

    chem = SimpleNamespace(
        converged_y=converged_y,
        converged_y_queue=converged_y_queue,
        conden_spec=None,
        p_bar=P_GRID,
        sidx=SIDX,
        species_masses=jnp.asarray(MASSES),
        y0=np.ones((5, 4)),
        _integ=SimpleNamespace(statics=SimpleNamespace(rtol_accept=0.05)),
    )
    table = SimpleNamespace(name="SiO2_alpha", log10_r_um=np.array([-2.0, 0.5]))  # narrower than the engine's range
    rt = SimpleNamespace(
        molecules=("H2O",),
        p_art_bar=P_GRID,
        wl_um=np.array([3.0, 4.0]),
        nu_edges=np.array([3800.0, 2900.0, 2200.0]),
        aerosol=table,
    )

    def build_chem_model(*_a, **kw):
        chem.build_kw = kw  # what the forward asked the engine for
        return chem

    monkeypatch.setattr(RF.vulcan_chem, "build_chem_model", build_chem_model)
    monkeypatch.setattr(RF.exojax_rt, "build_rt_model", lambda _profile: rt)
    monkeypatch.setattr(
        RF.tp_profile,
        "build_tp_model",
        lambda _cfg: SimpleNamespace(n_params=1, eval=lambda tp, p: jnp.full_like(p, tp[0])),
    )
    cfg = case_config(
        rp_cm=1.0,
        rstar_cm=10.0,
        p_ref_bar=1.0e-3,
        art_pbtm_bar=7.0,
        infer_s_o=True,
        cold_lanes=LANES,
        **over,
    )
    return RF.build_retrieval_forward(cfg), calls


THETA = jnp.asarray([0.4, -0.3, 1.2, 0.7, 1500.0])  # lnZ, c_o, lnKzz, s_o, the stub's one T-P entry


def test_cold_solve_runs_stage_1_at_baseline_composition(monkeypatch):
    fwd, calls = _forward(monkeypatch)
    assert fwd.chem_rtol == 0.05
    y, _ = fwd.chem_solve_cold_diag(THETA)
    assert [c[0] for c in calls] == ["solo", "solo"]
    # stage 1: every composition knob at 0, lnKzz and the T-P as drawn
    assert calls[0][1].tolist() == [0.0, 0.0, 1.2, 0.0, 1500.0]
    assert "warm_y" not in calls[0][2]
    # stage 2: the proposal, continuing stage 1's column from the baseline references
    assert calls[1][1].tolist() == pytest.approx(np.asarray(THETA).tolist())
    stage1_y = np.ones((5, 4))
    np.testing.assert_array_equal(np.asarray(calls[1][2]["warm_y"]), stage1_y)
    assert (calls[1][2]["lnZ_ref"], calls[1][2]["c_o_ref"], calls[1][2]["s_o_ref"]) == (0.0, 0.0, 0.0)
    assert float(y[0, 0]) == 2.0


def test_the_mass_reaches_both_stages_in_the_engines_layout(monkeypatch):
    """With infer_lnM the chemistry is built with the extras in the engine's order, and both stages take the drawn lnM:
    stage 1 zeroes only the composition knobs, so its column already has the drawn gravity.
    """
    fwd, calls = _forward(monkeypatch, infer_lnM=True)
    assert fwd.chem.build_kw["chem_extras"] == tuple(RF.vulcan_chem.CHEM_EXTRAS) == ("s_o", "lnM")
    assert fwd.n_chem == 5
    theta = jnp.asarray([0.4, -0.3, 1.2, 0.7, -0.15, 1500.0])  # lnZ, c_o, lnKzz, s_o, lnM, the stub's T-P entry
    fwd.chem_solve_cold_diag(theta)
    assert calls[0][1].tolist() == pytest.approx([0.0, 0.0, 1.2, 0.0, -0.15, 1500.0])
    assert calls[1][1].tolist() == pytest.approx(np.asarray(theta).tolist())
    calls.clear()
    fwd.chem_solve_cold_diag_batch(jnp.stack([theta, theta]))
    assert [c[0] for c in calls] == ["queue", "queue"]
    assert calls[0][1][:, 4].tolist() == calls[1][1][:, 4].tolist() == pytest.approx([-0.15, -0.15])
    # the full chain has one mass: its RT takes the chemistry's lnM
    seen = []
    monkeypatch.setattr(fwd, "aux_from_y", lambda _y, _theta: None)
    monkeypatch.setattr(fwd, "rt_depth", lambda _aux, _r0, _cloud, lnM: seen.append(float(lnM)) or jnp.zeros(1))
    fwd.native_depth_aux(theta, 0.0)
    assert seen == [pytest.approx(-0.15)]


def test_batched_solves_share_one_route_at_the_lane_cap(monkeypatch):
    fwd, calls = _forward(monkeypatch)
    stack = jnp.stack([THETA, THETA, THETA])
    fwd.chem_solve_cold_diag_batch(stack)
    assert [c[0] for c in calls] == ["queue", "queue"]
    assert np.all(calls[0][1][:, [0, 1, 3]] == 0.0)
    assert calls[0][1][0, 2] == pytest.approx(1.2)
    assert calls[1][1][0, 3] == pytest.approx(0.7)
    assert calls[0][2]["n_lanes"] == LANES
    calls.clear()
    fwd.chem_solve_cold_diag_batch(stack[:1])  # narrower than the lanes: every draw has its own
    assert calls[0][2]["n_lanes"] == 1


def test_condensed_reservoirs_are_not_gas(monkeypatch):
    """S8_l_s carries 256 g/mol: counted as gas it would dilute every VMR and inflate the mean molecular weight."""
    fwd, _ = _forward(monkeypatch)
    y = jnp.ones((5, 4)) * jnp.asarray([8.0, 1.0, 1.0, 90.0])
    vmr, vmr_h2, vmr_he, T_art, mmw = fwd.aux_from_y(y, THETA)
    np.testing.assert_allclose(np.asarray(vmr["H2O"]), 0.1, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(vmr_h2), 0.8, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(vmr_he), 0.1, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(mmw), 0.8 * 2.0 + 0.1 * 4.0 + 0.1 * 18.0, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(T_art), 1500.0)


MIE = {"cloud_model": "mie", "prior_log10r_mie": (-2.0, 0.5)}


@pytest.mark.parametrize(
    ("over", "key"),
    [({"cloud_model": "deck"}, "deck"), ({}, "cloud"), (MIE, "aerosol"), ({"cloud_model": "none"}, None)],
)
def test_the_rt_keywords_route_the_cloud_block_by_the_cloud_model(monkeypatch, over, key):
    """What the likelihood's RT and the leave-one-out screen both pass; "none" passes no cloud term."""
    fwd, _ = _forward(monkeypatch, **over)
    kw = fwd.rt_kwargs(jnp.asarray([-2.0, 0.5]), 0.3)
    assert set(kw) == {"lnM"} | ({key} if key else set())
    assert float(kw["lnM"]) == 0.3
    if key:
        assert float(jnp.ravel(kw[key])[0]) == -2.0


def test_the_combined_cloud_sends_the_power_law_and_the_condensate_each_its_own_pair(monkeypatch):
    """powerlaw_mie: the block's first two entries are the power law's, the last two the condensate's."""
    fwd, _ = _forward(monkeypatch, cloud_model="powerlaw_mie", prior_log10r_mie=(-2.0, 0.5))
    kw = fwd.rt_kwargs(jnp.asarray([-2.0, 0.5, -9.0, -1.0]), 0.0)
    assert set(kw) == {"lnM", "cloud", "aerosol"}
    np.testing.assert_array_equal(np.asarray(kw["cloud"]), [-2.0, 0.5])
    np.testing.assert_array_equal(np.asarray(kw["aerosol"]), [-9.0, -1.0])
    assert case_config(cloud_model="powerlaw_mie").profile()["aerosol"] == "SiO2_alpha"


def test_a_patchy_cloud_mixes_the_cloudy_and_the_clear_depth(monkeypatch):
    """Depth = phi D(cloud) + (1 - phi) D(clear); the fraction is the block's last entry."""
    over = {"infer_cloud_fraction": True, "prior_cloud_fraction": (0.0, 1.0)}
    fwd, _ = _forward(monkeypatch, **over)

    def depth_r(*_args, cloud=None, **_kw):
        return jnp.full(3, 1.0 + (10.0 if cloud is not None else 0.0))

    fwd.rt = SimpleNamespace(transmission_depth_r=depth_r)
    aux = (None, None, None, None, None)
    d = fwd.rt_depth(aux, 0.0, jnp.asarray([-2.0, 0.5, 0.3]), 0.0)
    np.testing.assert_allclose(np.asarray(d), 0.3 * 11.0 + 0.7 * 1.0)
    from retrieval_framework import config_schema as C

    with pytest.raises(ValueError, match="needs a cloud"):
        C.validate_config(case_config(cloud_model="none", **over))


def test_an_eclipse_depth_is_the_planets_flux_over_the_stars_times_the_area_ratio(monkeypatch):
    """D = F_p / F_star (R_em / R_star)^2, with the cloud passed on; lnR0 scales the area alone."""
    seen = {}

    def eclipse_flux_tau(*_profiles, vmr_he, cloud):
        seen.update(vmr_he=vmr_he, cloud=cloud)
        return jnp.asarray([6.0, 8.0]), None

    emis = SimpleNamespace(eclipse_flux_tau=eclipse_flux_tau, emission_radius=lambda _t, _mmw: 2.0)
    monkeypatch.setattr(RF.exojax_rt, "build_emis_model", lambda _rt, _profile: emis)
    monkeypatch.setattr(RF.stellar, "load_grid", lambda _path: None)
    monkeypatch.setattr(RF.stellar, "band_flux", lambda *_args: np.asarray([3.0, 2.0]))
    fwd, _ = _forward(monkeypatch, eclipse=True, star_teff_k=5000.0, star_logg_cgs=4.5, infer_lnM=False)
    d = fwd.rt_depth((None, None, "he", None, None), 0.5, jnp.asarray([-2.0, 0.5]), 0.0)
    np.testing.assert_allclose(np.asarray(d), np.asarray([2.0, 4.0]) * 0.2**2 * np.e, rtol=1e-12)
    assert seen["vmr_he"] == "he"
    np.testing.assert_allclose(fwd.band_weight, [3.0 / 3.0, 2.0 / 4.0])  # the star's photons per um
    np.testing.assert_array_equal(np.asarray(seen["cloud"]), [-2.0, 0.5])


def test_a_radius_prior_wider_than_the_installed_table_is_refused(monkeypatch):
    """The RT gives NaN outside the table, so a prior that reaches there would lose draws silently.

    The engine builds the table from the profile's two aerosol keys, which only the Mie cloud sends.
    """
    mie = case_config(**MIE).profile()
    assert (mie["aerosol"], mie["aerosol_ln_sigma"]) == ("SiO2_alpha", 0.5)
    assert not {"aerosol", "aerosol_ln_sigma"} & set(case_config().profile())
    with pytest.raises(ValueError, match="leaves the installed SiO2_alpha table"):
        _forward(monkeypatch, cloud_model="mie", prior_log10r_mie=(-3.0, 0.5))


def test_a_freeze_in_either_stage_reaches_the_batch_diag(monkeypatch):
    """Stage 1 is not gated, and its diag would be dropped: a freeze there must still read as frozen."""
    frozen = RF.TERM_DT_MIN_FROZEN

    def stage_diag(n, k):
        if k == 1:  # stage 1 freezes row 0
            return _diag(n, termination_reason=jnp.array([frozen, 1, 1]), last_delta=jnp.array([0.08, 0.1, 0.1]))
        return _diag(n, termination_reason=jnp.array([1, frozen, 1]), last_delta=jnp.array([0.01, 0.09, 0.01]))

    fwd, _ = _forward(monkeypatch, stage_diag=stage_diag)
    _, cd = fwd.chem_solve_cold_diag_batch(jnp.stack([THETA, THETA, THETA]))
    assert np.asarray(cd.termination_reason).tolist() == [frozen, frozen, 1]
    np.testing.assert_allclose(np.asarray(cd.last_delta), [0.08, 0.09, 0.01])
