"""nautilus_report on a tiny synthetic run_nautilus output directory (no
chemistry): the certificate's fractions and caveats follow from the tally, the
summary and the identity files, and the CLI writes the weighted corner and T-P
figures; given model spectra, the spectrum fit too.
"""

import importlib.util
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from retrieval_framework import config_schema as C
from retrieval_framework import constants
from retrieval_framework import hardware
from retrieval_framework import nautilus_report as NR
from retrieval_framework import provenance
from retrieval_framework import report_figures
from retrieval_framework import warm_checks
from retrieval_framework.nuisance import make_nuisance_marginal
from conftest import SMOKE_CASE, case_config


@pytest.fixture(autouse=True)
def _float64():
    """The report runs in float64 (vulcan3 turns it on at import); a worker that has not imported vulcan3 must too."""
    import jax

    jax.config.update("jax_enable_x64", True)


NAMES = ["lnZ", "c_o", "lnKzz", "Tirr", "log10kappa", "log10gamma", "lnR0", "noise_inflation"]
MEAN = np.array([0.2, -0.5, 0.0, 1000.0, -1.0, -1.0, 0.03, 1.2])
SD = np.array([0.1, 0.1, 0.5, 50.0, 0.2, 0.2, 0.005, 0.05])
# 1000 draws: 100 off-window, 45 of the 900 in-window rejected, 855 certified
TALLY = {
    "n_eval": 1000,
    "tp_out": 100,
    "exhausted": 40,
    "stalled": 5,
    "nonfinite": 0,
    "n_cold": 8,
    "cold_certified": 6,
    "n_warm": 992,
    "warm_certified": 849,
}


def _run_dir(out):
    rng = np.random.default_rng(0)
    cfg = asdict(case_config(report_kzz_ceiling_x=10.0))
    cfg.update(
        inferred_param_names=NAMES,
        inferred_param_labels=NAMES,
        inferred_param_truth=[float("nan")] * len(NAMES),
        instrument_groups=["NIRISS", "G395H"],
    )
    (out / "config.json").write_text(json.dumps(cfg, default=str))
    shutil.copy(SMOKE_CASE, out / provenance.CASE_FILE)
    manifest = {"manifest_version": 2, "code": {}, "case_inputs": provenance.case_inputs(SMOKE_CASE)}
    manifest["aerosol_sha256"] = {"SiO2_alpha": "ab"}
    manifest["stellar_grid_sha256"] = "cd"
    (out / provenance.MANIFEST_FILE).write_text(json.dumps(manifest))
    digest = provenance.archived_manifest_digest(out)
    (out / "target_digest.txt").write_text(f"{digest}|warm|n_batch=8\n")
    (out / "nautilus_tally.json").write_text(json.dumps(TALLY))
    (out / "nautilus_summary.json").write_text(
        json.dumps(
            {
                "logZ_box": -12.3,
                "n_like": 990,
                "n_eff": 1234.0,
                "n_eff_target": 1000,
                "finished": True,
                "n_live": 100,
                "n_batch": 8,
                "n_update": 50,
                "f_live": 0.03,
                "enlarge_per_dim": 1.3,
                "starts": "anchored warm (growing)",
                "rejections_and_starts": TALLY,
                "seed": 1,
                "chem_rtol": 0.2,
            }
        )
    )
    theta = MEAN + SD * rng.normal(size=(400, len(NAMES)))
    log_w = rng.normal(size=400)
    np.savez(
        out / "nautilus_posterior.npz",
        param_names=np.asarray(NAMES),
        prior_type=np.asarray(["uniform"] * len(NAMES)),
        theta=theta,
        log_w=log_w - np.log(np.exp(log_w).sum()),
    )
    # the conditioning map's inputs: 90 certified columns, 9 per lnKzz bin (the anchors
    # keep the first 6 dims), and 10 in-window rejections in the lowest bin beside 5
    # T-P-out rows (class 0, not in the map)
    (out / "anchors").mkdir()
    za = np.full((90, 6), 0.5)
    za[:, 2] = (np.arange(90) % 10 + 0.5) / 10
    np.savez(out / "anchors" / "anchors_00000.npz", z=za, Y=np.zeros((90, 1)), refs=np.zeros((90, 3)))
    (out / "rejected").mkdir()
    zr = np.full((15, len(NAMES)), 0.5)
    zr[:10, 2], zr[10:, 2] = 0.05, 0.95
    np.savez(
        out / "rejected" / "rejected_00000.npz",
        z=zr,
        cls=np.r_[[1] * 10, [0] * 5],
        acc=np.zeros(15, int),
        warm=np.int8(1),
    )
    wl = np.linspace(3.0, 5.0, 20)
    np.savez(
        out / "observations.npz",
        wl=wl,
        wl_lo=wl - 0.05,
        wl_hi=wl + 0.05,
        depth=0.02 + 1e-4 * np.sin(wl),
        sigma=np.full(20, 1e-4),
        group=np.asarray(["NIRISS"] * 8 + ["G395H"] * 12),
    )
    return theta, 0.02 + 1e-4 * np.sin(wl)


@pytest.mark.parametrize(
    "key",
    ["baseline_metallicity_solar", "vulcan_cfg_name", "integrate_nuisance", "cold_lanes"],
)
def test_a_config_without_a_key_the_report_reads_is_refused(tmp_path, monkeypatch, key):
    """A run's config.json holds every Config field, so a missing one must not be read as today's default."""
    _run_dir(tmp_path)
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    cfgj = json.loads((tmp_path / "config.json").read_text())
    del cfgj[key]
    (tmp_path / "config.json").write_text(json.dumps(cfgj))
    with pytest.raises(KeyError, match=key):
        NR.certificate(tmp_path)


@pytest.mark.parametrize(("key", "value"), [("count_max", 5000), ("cfg_overrides", {}), ("network", "thermo/n.txt")])
def test_a_run_that_set_its_chemistry_in_the_run_file_is_refused(tmp_path, key, value):
    """Its config.json holds a chemistry setting, which this tree reads only from the vulcan3 config: re-solving it
    here would use the file's value, so the report names the commit that read the recorded one.
    """
    _run_dir(tmp_path)
    cfgj = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfgj, key: value}))
    with pytest.raises(RuntimeError, match=f"records \\['{key}'\\].*9e9c310"):
        NR.config_from_json(tmp_path / "config.json")


def test_a_vulcan3_config_edited_since_the_run_is_refused(tmp_path):
    """A finished run is re-solved only on the vulcan3 config it solved with, which the manifest binds."""
    _run_dir(tmp_path)
    case = provenance.write_case_variant(SMOKE_CASE, tmp_path / "case.yaml")
    cfgj = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfgj, "vulcan_cfg_name": str(case)}))
    manifest = json.loads((tmp_path / provenance.MANIFEST_FILE).read_text())
    manifest["case_inputs"] = provenance.case_inputs(str(case))
    (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps(manifest))
    shutil.copy(case, tmp_path / provenance.CASE_FILE)
    NR.config_from_json(tmp_path / "config.json")
    provenance.write_case_variant(SMOKE_CASE, case, count_max=40000)
    with pytest.raises(RuntimeError, match="is not the vulcan3 config the run"):
        NR.config_from_json(tmp_path / "config.json")
    # the run's own copy is bound too, so the certificate cannot report an edited one
    shutil.copy(tmp_path / provenance.CASE_FILE, case)
    provenance.write_case_variant(SMOKE_CASE, tmp_path / provenance.CASE_FILE, count_max=1)
    with pytest.raises(RuntimeError, match="is not the vulcan3 config the run"):
        NR.config_from_json(tmp_path / "config.json")
    # so is the atmosphere file the config names
    shutil.copy(case, tmp_path / provenance.CASE_FILE)
    manifest["case_inputs"]["atm_file"]["sha256"] = "0" * 64
    (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="is not the atmosphere file the run"):
        NR.config_from_json(tmp_path / "config.json")


@pytest.mark.parametrize("key", ["chem_presolve", "chem_retry"])
def test_a_second_program_run_is_refused_rather_than_re_solved_without_it(tmp_path, key):
    _run_dir(tmp_path)
    cfgj = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfgj, key: True}))
    with pytest.raises(RuntimeError, match="0a2dbf3"):
        NR.config_from_json(tmp_path / "config.json")


@pytest.mark.parametrize(
    ("key", "value", "refused"),
    [
        ("tp_adiabat", True, True),
        ("kzz_mode", "powerlaw", True),
        ("tp_adiabat", False, False),
        ("kzz_mode", "scale", False),
    ],
)
def test_a_run_on_a_removed_option_is_refused_and_its_default_is_read(tmp_path, key, value, refused):
    """A removed option at its old default reads as today's model; any other value names the commit to report it at."""
    _run_dir(tmp_path)
    cfgj = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfgj, key: value}))
    if refused:
        with pytest.raises(RuntimeError, match="5ab15f2"):
            NR.config_from_json(tmp_path / "config.json")
    else:
        NR.config_from_json(tmp_path / "config.json")


def test_an_archived_config_is_rebuilt_with_a_drop_logged_and_no_key_filled(tmp_path, caplog):
    """An old config.json keeps working: a retired key is dropped and logged. A key the old run did not record is
    refused, with the line that restores the value it ran with where that value is known: none is filled.
    """
    _run_dir(tmp_path)
    cfgj = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfgj, "opacity_mode": "exomolop"}))
    with caplog.at_level("INFO", logger="retrieval"):
        NR.config_from_json(tmp_path / "config.json")
    assert "'opacity_mode'" in caplog.text
    for key, line in (("art_pbtm_bar", '"art_pbtm_bar": 7.0'), ("rt_integration", '"rt_integration": <the value')):
        (tmp_path / "config.json").write_text(json.dumps({k: v for k, v in cfgj.items() if k != key}))
        with pytest.raises(ValueError, match=f"add {line}"):
            NR.config_from_json(tmp_path / "config.json")


def test_an_abundant_species_with_no_opacity_in_the_run_is_reported(tmp_path):
    """The rule of jwst-transit-authority's certify.unmodeled_absorbers: mean gas VMR over 1e-5..1e-2 bar above 1e-4,
    for a network species outside the run's molecules; atoms, H2, He, the run's molecules and condensed reservoirs are
    not reported, a condensate does not dilute the gas, and a check that could not run says so.
    """
    sidx = {"H2": 0, "He": 1, "H2O": 2, "CS2": 3, "C2H6": 4, "S2": 5, "S8_l_s": 6}
    gas = np.array([1, 1, 1, 1, 1, 1, 0], float)
    p_bar = np.array([1e-7, 1e-4, 1e-3, 1.0])
    y = np.zeros((2, 4, 7))
    y[:, :, 0], y[:, :, 1], y[:, :, 2] = 0.84, 0.15, 5e-3
    y[0, 1:3, 3] = 3e-4  # CS2 in the photosphere of one draw: reported at its largest
    y[:, 3, 4] = 5e-2  # C2H6 only below the photosphere: not reported
    y[:, 1:3, 5] = 1e-2  # S2: homonuclear, never reported
    y[:, :, 6] = 10.0  # a condensed reservoir, ten times the gas: neither diluting CS2 nor reported
    fwd = SimpleNamespace(chem=SimpleNamespace(sidx=sidx), p_chem_bar=p_bar, gas_mask=gas)
    pipe = SimpleNamespace(fwd=fwd, cfg=SimpleNamespace(molecules=("H2O",)))
    got, not_run = NR._unmodeled_absorbers(pipe, y)
    assert (list(got), not_run) == (["CS2"], "")
    assert got["CS2"] == pytest.approx(3e-4 / y[0, 1, :6].sum(), rel=1e-12)
    with_cs2 = SimpleNamespace(fwd=fwd, cfg=SimpleNamespace(molecules=("H2O", "CS2")))
    assert NR._unmodeled_absorbers(with_cs2, y) == ({}, "")
    assert NR._unmodeled_absorbers(pipe, y[:0])[1] == "no re-solved draw certified"
    _run_dir(tmp_path)
    assert "not checked" in NR._unmodeled_caveat(tmp_path)
    sha = np.asarray(provenance._sha256(tmp_path / "nautilus_posterior.npz"))
    spectra = {"certified": np.array([True, True]), "unmodeled_species": np.asarray(list(got)), "posterior_sha256": sha}
    np.savez(tmp_path / "nautilus_spectra.npz", **spectra, unmodeled_vmr=np.asarray(list(got.values())))
    assert "CS2 at mean VMR up to" in NR._unmodeled_caveat(tmp_path)
    np.savez(
        tmp_path / "nautilus_spectra.npz",
        posterior_sha256=sha,
        certified=np.array([False, False]),
        unmodeled_species=np.asarray([], dtype="<U16"),
        unmodeled_vmr=np.asarray([]),
        unmodeled_not_performed=np.asarray("no re-solved draw certified"),
    )
    assert "not performed (no re-solved draw certified" in NR._unmodeled_caveat(tmp_path)


def test_spectra_of_another_posterior_are_neither_reported_nor_drawn(tmp_path, monkeypatch):
    """A resume rewrites the posterior: the saved re-solve then says nothing about it, and its figure goes."""
    pytest.importorskip("corner")
    _run_dir(tmp_path)
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    np.savez(
        tmp_path / "nautilus_spectra.npz",
        certified=np.array([True, True]),
        unmodeled_species=np.asarray(["CS2"]),
        unmodeled_vmr=np.asarray([3e-4]),
        posterior_sha256=np.asarray(provenance._sha256(tmp_path / "nautilus_posterior.npz")),
    )
    assert "CS2 at mean VMR up to" in NR._unmodeled_caveat(tmp_path)
    with (tmp_path / "nautilus_posterior.npz").open("ab") as fh:
        fh.write(b"\0")  # any change to the file: the posterior is another one
    assert "is not from this run's posterior" in NR._unmodeled_caveat(tmp_path)
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "spectrum_fit.png").write_bytes(b"old")
    NR.main([str(tmp_path), "--spectra", "0"])
    assert not (tmp_path / "plots" / "spectrum_fit.png").exists()


@pytest.mark.parametrize("key", ["wl", "wl_lo", "wl_hi", "group"])
def test_a_changed_data_folder_stops_the_cold_re_solve(tmp_path, monkeypatch, key):
    """The re-solve rebuilds the bins from the data files: bins, edges or groups that moved are not the saved fit's."""
    from retrieval_framework import pipeline as P

    _run_dir(tmp_path)
    with np.load(tmp_path / "observations.npz") as z:
        obs = {k: z[k] for k in ("wl", "wl_lo", "wl_hi", "group")}
    obs[key] = obs[key] + 0.01 if key != "group" else np.roll(obs[key], 1)  # the same count, moved
    pipe = SimpleNamespace(names=NAMES, obs=obs)
    monkeypatch.setattr(C, "export_network", lambda _cfg: None)
    monkeypatch.setattr(hardware, "choose_solver", lambda: "fast")
    monkeypatch.setattr(P, "build_pipeline", lambda _cfg: pipe)
    with pytest.raises(ValueError, match=rf"data files' bins are not those the run fitted \({key}\)"):
        NR._model_spectra(tmp_path, NR.config_from_json(tmp_path / "config.json"), 2)


def test_a_frozen_draw_stops_the_report_naming_the_row(tmp_path, monkeypatch):
    """A column frozen at dt_min is a solver failure on a finished run too: not one more uncertified spectrum."""
    from vulcan_forward import vulcan_chem  # noqa: F401  # before vulcan3

    import jax.numpy as jnp
    import vulcan3

    from retrieval_framework import pipeline as P

    _run_dir(tmp_path)
    n = 2

    class Diag(NamedTuple):
        conv_normal: jnp.ndarray
        accept_count: jnp.ndarray
        termination_reason: jnp.ndarray
        last_delta: jnp.ndarray

    def solve(_th):
        reason = jnp.zeros(n, int).at[1].set(constants.TERM_DT_MIN_FROZEN)
        return jnp.zeros((n, 1)), Diag(jnp.ones(n), jnp.ones(n, int), reason, jnp.full(n, 0.08))

    pipe = SimpleNamespace(
        names=NAMES,
        obs=dict(np.load(tmp_path / "observations.npz")),
        dtype=jnp.float64,
        n_chem_tp=6,
        nuisance=None,
        observed_depth_from_y_jit=lambda *_a: pytest.fail("the RT ran after a frozen solve"),
        _solve_cold_batch=solve,
        fwd=SimpleNamespace(chem_rtol=0.05),
    )
    pipe.solve_cold = lambda th: P.Pipeline.solve_cold(pipe, th)
    monkeypatch.setattr(C, "export_network", lambda _cfg: None)
    monkeypatch.setattr(hardware, "choose_solver", lambda: "fast")
    monkeypatch.setattr(P, "build_pipeline", lambda _cfg: pipe)
    with pytest.raises(vulcan3.DtMinFrozenError, match=r"at rows \[1\] of this batch"):
        NR._model_spectra(tmp_path, NR.config_from_json(tmp_path / "config.json"), n)
    assert not (tmp_path / "nautilus_spectra.npz").exists()


GUARD_WARNING = "1.00% of the in-window warm rows had no physical start among the 8 nearest anchors"
SPOT_WARNING = (
    "reweighted by the cold likelihood, the 196 posterior rows certified cold move the mean of lnKzz by -0.140 sigma "
    "(limit 0.125)."
)
SPOT = {
    "status": "done",
    "posterior_rows": 200,
    "posterior_certified_cold": 196,
    "posterior_not_certified_cold": 4,
    "posterior_not_certified_cold_weight_frac": 0.02,
    "frozen_rows": 1,
    "median_abs_dlog_l": 0.002,
    "max_abs_dlog_l": 0.31,
    "worst_mean": "lnKzz",
    "worst_mean_shift_sigma": -0.14,
    "reweight_ess_frac": 0.5,
    "worst": "lnKzz q16",
    "worst_shift_sigma": -0.16,
    "rejected_rows": 100,
    "rejected_certified_cold": 61,
    "rejected_above_posterior_1pct": 9,
    "second_count_max": 30000,
    "second_atol": 1.0e4,
    "second_rows_sent": 7,
    "second_rows_certified": 3,
    "second_median_dlog_l": -0.04,
    "second_max_abs_dlog_l": 0.31,
    "second_frozen_rows": 2,
    "warnings": [SPOT_WARNING],
}
_BEFORE_SECOND_SOLVE = tuple(k for k in SPOT if k.startswith("second_"))
_WITH_THE_FLOOR = ("second_atol", "second_median_dlog_l", "second_max_abs_dlog_l")


@pytest.mark.parametrize(
    ("record", "says"),
    [
        (
            {"warm_start_guards": {"warnings": [GUARD_WARNING], "skipped": []}, "spot_check": SPOT},
            [
                f"Warning: {GUARD_WARNING}",
                "Spot-check: 196 of 200",
                "4 did not (~2.0% of the posterior weight, estimated from 200 draws)",
                "61 certified cold, 9 above",
                (
                    "Of the 7 posterior rows that did not certify cold at the run's step cap, 3 certified in a second "
                    "cold solve at 30000 steps, gases below 10000 cm^-3 left out of the step control and the "
                    "certificate, and count above as certified cold, in the shift; their log L is -0.04 from the "
                    "run's at the median and 0.31 at most; 2 froze at dt_min."
                ),
                "1 of the rows solved cold at the run's step cap froze at dt_min",
                "percentile shift is -0.160 sigma (lnKzz q16), and the worst shift of a chemistry mean",
                "(the judged one) is -0.140 sigma (lnKzz)",
                SPOT_WARNING,
            ],
        ),
        (  # a record made before the mean shift was judged, or the second solve, holds neither
            {
                "spot_check": {
                    k: v
                    for k, v in SPOT.items()
                    if k not in ("worst_mean", "worst_mean_shift_sigma", *_BEFORE_SECOND_SOLVE)
                }
            },
            ["percentile shift is -0.160 sigma (lnKzz q16). Of 100 draws", "200 draws). Over the rows certified"],
        ),
        (  # a record made before the second solve's looser floor
            {"spot_check": {k: v for k, v in SPOT.items() if k not in _WITH_THE_FLOOR}},
            ["3 certified in a second cold solve at 30000 steps and count above as certified cold, in the shift; 2"],
        ),
        (  # no row lost at the run's step cap, so no second solve
            {
                "spot_check": SPOT
                | {"posterior_certified_cold": 200, "posterior_not_certified_cold": 0}
                | {"posterior_not_certified_cold_weight_frac": 0.0, "second_rows_sent": 0, "second_rows_certified": 0}
                | {"second_frozen_rows": 0}
            },
            ["0 did not (~0.0% of the posterior weight, estimated from 200 draws). Over the rows certified"],
        ),
        (
            {
                "warm_start_guards": {"warnings": [], "skipped": ["no-start guard: no in-window warm row"]},
                "spot_check": {"status": "skipped", "reason": "it needs about 900 s"},
            },
            ["Not computed: no-start guard", "spot-check was skipped: it needs about 900 s"],
        ),
        ({}, ["records no warm-start guards", "records no end-of-run spot-check"]),
    ],
)
def test_a_warm_run_is_reported_with_its_own_guards_and_spot_check(tmp_path, monkeypatch, record, says):
    """No check after the run: the certificate carries the run's guards and spot-check, and the warm caveat states the
    order dependence and the step-cap limit, then what the guards and the spot-check found, or that they are missing.
    """
    _run_dir(tmp_path)
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    summ = json.loads((tmp_path / "nautilus_summary.json").read_text())
    (tmp_path / "nautilus_summary.json").write_text(json.dumps({**summ, **record}))
    cert = NR.certificate(tmp_path)
    assert "quotable" not in cert
    assert cert["starts"]["warm_start_guards"] == record.get("warm_start_guards")
    assert cert["starts"]["spot_check"] == record.get("spot_check")
    (warm,) = [c for c in cert["caveats"] if c.startswith("Warm starts")]
    assert "evaluation order" in warm
    assert "logZ_box is approximate" in warm
    assert f"the spot-check solves up to {constants.SPOT_CHECK_REJECTED_ROWS} cold" in warm
    for text in says:
        assert text in warm


def test_a_run_whose_mass_moved_the_rt_only_is_refused(tmp_path, monkeypatch):
    """A run whose manifest holds lnM under another prior than exp_gaussian was made before the mass entered the
    chemistry: it is not described as the current model.
    """
    _run_dir(tmp_path)
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    cfg = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "infer_lnM": True}))
    manifest = json.loads((tmp_path / provenance.MANIFEST_FILE).read_text())
    for kind in ("gaussian", "exp_gaussian"):
        params = {"names": ["lnZ", "lnM"], "prior_types": ["uniform", kind]}
        (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps({**manifest, "params": params}))
        if kind == "gaussian":
            with pytest.raises(ValueError, match="earlier model"):
                NR.certificate(tmp_path)
    assert any(c.startswith("lnM scales GM in the chemistry") for c in NR.certificate(tmp_path)["caveats"])


def test_a_cold_run_has_no_warm_caveat(tmp_path, monkeypatch):
    _run_dir(tmp_path)
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    summ = json.loads((tmp_path / "nautilus_summary.json").read_text())
    (tmp_path / "nautilus_summary.json").write_text(json.dumps({**summ, "starts": "cold"}))
    cert = NR.certificate(tmp_path)
    assert (cert["starts"]["warm_start_guards"], cert["starts"]["spot_check"]) == (None, None)
    assert not any("Warm starts" in c for c in cert["caveats"])


@pytest.mark.parametrize("reference", ["NIRISS", "G395H"])
@pytest.mark.parametrize("rho", [0.0, 0.4])
def test_the_certificate_states_the_best_chi_square_at_the_quoted_errors(tmp_path, monkeypatch, reference, rho):
    """The fit-quality block is the brute-force chi-square of the best logged evaluation: no inflation, the offset
    minimised inside its prior (a row that fits only with an offset past the edge must not win), each group against
    its bin count. The caveat warns for what lies under the limit and for nothing else, and a run with no logged
    statistics says so. The statistics are in the fit's group order, the reference first, also when the reference
    is not the bluest group (the WASP-94Ab survey spec). ``rho`` is the correlation between a group's bins.
    """
    _run_dir(tmp_path)
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    cert = NR.certificate(tmp_path)
    assert cert["fit_quality"] is None
    assert any(c.startswith("Fit at the quoted errors: not computed") for c in cert["caveats"])

    cfgj = json.loads((tmp_path / "config.json").read_text())
    groups = [reference, *({"NIRISS", "G395H"} - {reference})]
    cfgj.update(integrate_nuisance=True, infer_offsets=True, prior_offset_ppm=[-800.0, 800.0], instrument_groups=groups)
    (tmp_path / "config.json").write_text(json.dumps(cfgj))
    obs = dict(np.load(tmp_path / "observations.npz"))
    sigma, group, depth = obs["sigma"], obs["group"], obs["depth"]
    first, off = group == groups[0], group == groups[1]
    correlation = np.where(np.eye(group.size, dtype=bool), 1.0, rho * (group[:, None] == group))
    np.savez(tmp_path / "observations.npz", **obs, **({"correlation": correlation} if rho else {}))
    inverse = np.linalg.inv(correlation * np.outer(sigma, sigma))  # zero between the groups
    noise = sigma * (np.random.default_rng(3).standard_normal((3, group.size)) @ np.linalg.cholesky(correlation).T)
    noise[:, ~off] *= 2.5  # the reference group is misfitted in every row
    resid = np.stack(
        [
            noise[0] + 300e-6 * off,  # an offset inside the prior: fitted away
            0.3 * noise[1] + 2000e-6 * off,  # the smallest scatter, but only with an offset past the 800 ppm edge
            3.0 * noise[2],
        ]
    )
    nm = make_nuisance_marginal(case_config(integrate_nuisance=True), groups, group, correlation)
    (tmp_path / "nuisance").mkdir()
    np.savez(
        tmp_path / "nuisance" / "nuisance_00000.npz",
        z=np.zeros((3, 2)),
        log_l=np.array([-5.0, -1.0, -9.0]),
        stats=np.stack([np.asarray(nm.stats(depth - r, depth, sigma)) for r in resid]),
    )

    def brute(r):
        """Return the reference group's chi-square, the other group's minimised over its offset, and that offset."""
        fit = minimize_scalar(
            lambda o: ((r - o) * off) @ inverse @ ((r - o) * off),
            bounds=(-800e-6, 800e-6),
            method="bounded",
            options={"xatol": 1e-13},
        )
        return float((r * first) @ inverse @ (r * first)), float(fit.fun), float(fit.x)

    # The tolerances are those of statistics logged in float32, jax's default in this file; a run logs them in fp64.
    by_row = [brute(r) for r in resid]
    assert int(np.argmin([b[0] + b[1] for b in by_row])) == 0  # the row an unbounded offset would not pick
    ref, other, o_best = by_row[0]
    cert = NR.certificate(tmp_path)
    fit = cert["fit_quality"]
    assert fit["log_l"] == -5.0
    n_ref, n_other = int(np.count_nonzero(group == groups[0])), int(off.sum())
    assert list(fit["groups"]) == groups
    assert fit["groups"][groups[0]] == {
        "n_bin": n_ref,
        "chi2": pytest.approx(ref, rel=1e-6),
        "p_value": pytest.approx(chi2.sf(ref, n_ref), rel=1e-3),
        "offset_ppm": None,
    }
    assert fit["groups"][groups[1]] == {
        "n_bin": n_other,
        "chi2": pytest.approx(other, rel=1e-6),
        "p_value": pytest.approx(chi2.sf(other, n_other), rel=1e-3),
        "offset_ppm": pytest.approx(o_best / constants.PPM, abs=1e-3),
    }
    assert fit["all"] == {
        "n_bin": 20,
        "chi2": pytest.approx(ref + other, rel=1e-6),
        "p_value": pytest.approx(chi2.sf(ref + other, 20), rel=1e-3),
    }
    assert fit["groups"][groups[1]]["p_value"] > fit["warn_p"] > fit["groups"][groups[0]]["p_value"]
    (line,) = [c for c in cert["caveats"] if c.startswith("Fit at the quoted errors")]
    assert f"Warning: the chi-square of {reference}, all bins has a probability under 0.01" in line


SKIPPED = {"status": "skipped", "reason": "it needs about 900 s"}


@pytest.mark.parametrize(
    ("record", "says"),
    [
        ({"spot_check": SPOT}, SPOT_WARNING),
        ({"warm_start_guards": {"warnings": [GUARD_WARNING], "skipped": []}}, GUARD_WARNING),
        ({"spot_check": SKIPPED}, "skipped: it needs about 900 s"),
        ({"spot_check": SKIPPED, "finished": False}, None),
    ],
)
def test_the_report_of_a_run_whose_checks_did_not_pass_ends_with_an_error_after_its_files(
    tmp_path, monkeypatch, record, says
):
    """A check with no time is an error for a finished run only: an unfinished run is resumed, and checked then."""
    pytest.importorskip("corner")
    _run_dir(tmp_path)
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    summ = json.loads((tmp_path / "nautilus_summary.json").read_text())
    assert summ["finished"]
    (tmp_path / "nautilus_summary.json").write_text(json.dumps({**summ, **record}))
    if says is None:
        NR.main([str(tmp_path), "--spectra", "0"])
    else:
        with pytest.raises(warm_checks.WarmCheckError, match="not reportable") as err:
            NR.main([str(tmp_path), "--spectra", "0"])
        assert says in str(err.value)
    assert (tmp_path / NR.CERT_FILE).exists()
    assert (tmp_path / "plots" / "corner.png").exists()


def test_certificate_and_figures(tmp_path, monkeypatch):
    pytest.importorskip("corner")
    theta, depth = _run_dir(tmp_path)  # a warm run, reported with no check beside it
    # the version record imports exojax, which must not precede vulcan_chem in a worker
    monkeypatch.setattr(provenance, "_versions", lambda: {"jax": "0.6.2"})
    NR.main([str(tmp_path), "--spectra", "0"])

    cert = json.loads((tmp_path / NR.CERT_FILE).read_text())
    rej = cert["rejections"]
    assert rej["tp_out_of_n_eval"] == pytest.approx(0.1)
    assert rej["rejected_of_in_window"] == pytest.approx(45 / 900)
    assert rej["exhausted_of_in_window"] == pytest.approx(40 / 900)
    assert rej["warm_certified_of_warm"] == pytest.approx(849 / 992)
    assert cert["result"] == {
        "logZ_box": -12.3,
        "logZ_err": None,
        "n_eff": 1234.0,
        "n_eff_target": 1000,
        "finished": True,
        "n_like": 990,
    }
    assert cert["starts"]["mode"] == "warm"
    assert cert["provenance"]["science_data"]["aerosol_sha256"] == {"SiO2_alpha": "ab"}  # the condensate table's hash
    assert cert["provenance"]["science_data"]["stellar_grid_sha256"] == "cd"  # the stellar grid's hash
    assert cert["chemistry"]["rtol"] == 0.2
    # the cap and the grid are those of the run directory's own copy of its vulcan3 config
    assert (cert["chemistry"]["count_max"], cert["chemistry"]["nz"]) == (30000, 30)
    # the derived quantities: weighted 16/50/84% of what the paper quotes
    der = cert["derived"]
    z_o = der["metallicity_O_H_solar"]
    assert len(z_o) == 3
    assert z_o[0] < z_o[1] < z_o[2]
    assert abs(z_o[1] - 10.0 * np.exp(MEAN[0])) < 0.5  # the baseline is 10x solar
    assert der["metallicity_total_solar"][1] < z_o[1]  # C/O below solar lowers total metals
    assert der["S_to_O_solar"] is None  # sulfur was not freed in this run
    # the Kzz block: weights at multiples of the prior floor, the absolute Kzz on the
    # case's own profile, and the x10 ceiling the spec states; a constant-Kzz case
    # (1e9) shifts the absolute Kzz by its base, and one with no ceiling has no truncated block
    assert der["truncated_kzz_le_x10"]["weight"] == pytest.approx(1.0 - der["kzz_weight_above_x10"])
    assert der["kzz_weight_below_1.5x_floor"] <= der["kzz_weight_below_2x_floor"]
    assert 0.0 < der["lnKzz_contraction"] < 1.0
    cfgj = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(
        json.dumps({**cfgj, "vulcan_cfg_name": "data/survey/w96b/w96b_survey.yaml", "report_kzz_ceiling_x": None})
    )
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    d96 = NR.derived_quantities(tmp_path)
    assert not any("x10" in k for k in d96)
    np.testing.assert_allclose(
        np.subtract(d96["log10_kzz_ref_cgs"], der["log10_kzz_ref_cgs"]),
        9.0 - np.log10(NR.kzz_at_ref("W39b")),
        rtol=0,
        atol=1e-12,
    )
    assert len(der["Tint_K"]) == 3
    assert "T_deep_K" not in der  # only a run that samples T1bar quotes a temperature at that level
    # the chemistry bottom of the packaged W39b case (P_b 7.6 bar), and the weight of the rows colder than 1450 K there
    post = np.load(tmp_path / "nautilus_posterior.npz")
    names, w = [str(s) for s in post["param_names"]], NR.weights(post["log_w"])
    T_bottom = np.asarray([NR.tp_curve(t, names, cfgj, np.array([7.6]))[0] for t in post["theta"]])
    assert der["T_bottom_p_bar"] == pytest.approx(7.6)
    assert der["weight_T_bottom_below_1450K"] == pytest.approx(w[T_bottom < 1450.0].sum(), abs=1e-12)
    assert 0.0 < der["weight_T_bottom_below_1450K"] < 1.0  # the limit cuts through this posterior, so the test can fail
    cond = cert["conditioning"]
    assert cond["rejected_of_in_window"] == pytest.approx(10 / 100)
    kzz = cond["lnKzz"]
    assert kzz["n_in_window"] == [19] + [9] * 9
    assert kzz["rejected_frac"] == pytest.approx([10 / 19] + [0.0] * 9)
    assert sum(kzz["posterior_weight"]) == pytest.approx(1.0)
    assert {"lnZ", "c_o", "Tirr"} <= cond.keys()
    assert sum(cond["c_o"]["n_in_window"]) == 100
    assert "Tint" not in cond
    # one batch in the fixture, so its prior batch is the whole map in fifths: 18 certified per fifth, 10 rejected low
    assert cond["prior_batch"]["lnKzz"]["n_in_window"] == [28, 18, 18, 18, 18]
    assert cond["prior_batch"]["lnKzz"]["rejected_frac"] == pytest.approx([10 / 28, 0.0, 0.0, 0.0, 0.0])
    text = " ".join(cert["caveats"])
    for phrase in (
        "5.0% of the draws",
        "no logZ error",
        "Warm starts",
        "records no warm-start guards",
        "Lane queue",
        "counted twice",
        "52.6% of the in-window draws in the lowest bin",
        "lnKzz 36% lowest, 0% highest",
    ):
        assert phrase in text, phrase
    assert "different run" not in text  # the manifest hashes to the digest
    (tmp_path / "target_digest.txt").write_text("0" * 64 + "|warm\n")
    assert any("different run" in c for c in NR.certificate(tmp_path)["caveats"])

    assert sorted(p.name for p in (tmp_path / "plots").iterdir()) == ["corner.png", "tp_posterior.png"]
    mu = depth + 2e-5 * np.random.default_rng(1).normal(size=(6, depth.size))
    obs = dict(np.load(tmp_path / "observations.npz"))
    np.savez(tmp_path / "observations.npz", **obs, correlation=np.eye(depth.size))
    replicates, drawn_with = report_figures.predictive_replicates, []
    monkeypatch.setattr(report_figures, "predictive_replicates", lambda *a: drawn_with.append(a[4]) or replicates(*a))
    paths = report_figures.plot(tmp_path, (theta[:6], mu, np.arange(6) < 5, None))
    assert np.array_equal(drawn_with, [np.eye(depth.size)])  # the predictive band has the run's correlation
    assert [p.name for p in paths] == ["corner.png", "tp_posterior.png", "spectrum_fit.png"]
    assert all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in paths)


def test_derived_quantiles_are_weighted(tmp_path, monkeypatch):
    """90% of the weight on the third of the rows at lnZ = -1: every quantile sits there, not at the majority's +1."""
    _run_dir(tmp_path)
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    theta = MEAN + np.zeros((300, len(NAMES)))
    theta[:100, 0], theta[100:, 0] = -1.0, 1.0
    w = np.r_[np.full(100, 0.9 / 100), np.full(200, 0.1 / 200)]
    np.savez(
        tmp_path / "nautilus_posterior.npz",
        param_names=np.asarray(NAMES),
        prior_type=np.asarray(["uniform"] * len(NAMES)),
        theta=theta,
        log_w=np.log(w),
    )
    z_o = NR.derived_quantities(tmp_path)["metallicity_O_H_solar"]
    assert z_o == pytest.approx([10.0 * np.exp(-1.0)] * 3, rel=1e-12)


@pytest.mark.skipif(importlib.util.find_spec("exojax") is None, reason="needs exojax (the Guillot profile)")
@pytest.mark.parametrize(
    "over",
    [
        {},
        {"tp_infer_gamma": False},
        {"tp_infer_Tint": True},
        {"tp_infer_Tint": True, "tp_deep_param": "T1bar", "tp_deep_p_bar": 1.0},
    ],
)
def test_the_reported_tp_curve_is_the_model_s_profile(over):
    """The report's numpy twin against the fitted evaluator, on every T-P option."""
    from vulcan_forward import vulcan_chem  # noqa: F401  # before exojax
    import jax

    from retrieval_framework import tp_profile

    cfg = case_config(rp_cm=1.0, rstar_cm=10.0, **over)
    specs = C.specs_from_config(cfg)
    names = [s.name for s in specs]
    values = {
        "Tirr": 1400.0,
        "log10kappa": -2.2,
        "log10gamma": -1.1,
        "Tint": 250.0,
        "T1bar": 2500.0,
    }
    t = np.array([values.get(n, 0.0) for n in names])
    tp = t[[names.index(s.name) for s in specs if s.kind == "tp"]]
    model = tp_profile.build_tp_model(cfg)
    p_bar = np.logspace(-8.0, 1.0, 40)
    want = np.asarray(model.eval(jax.numpy.asarray(tp), jax.numpy.asarray(p_bar)))
    assert np.all(np.isfinite(want))
    got = NR.tp_curve(t, names, asdict(cfg), p_bar)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=0)
    assert NR._tp_params(t, names, asdict(cfg))[3] == pytest.approx(
        float(model.tint_of(jax.numpy.asarray(tp))), rel=1e-11
    )


def test_the_reported_kzz_is_the_base_at_the_report_level_times_e_lnkzz(tmp_path, monkeypatch):
    """A base of 1e9 at 0.1 bar falling as P is 1e7 at 1 mbar; lnKzz = ln 100 makes it 1e9, through the report."""
    _run_dir(tmp_path)
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    # the stub's base depends on the level it is read at, so reading it at the wrong level shows
    monkeypatch.setattr(NR, "kzz_at_ref", lambda _name, p_bar=NR.KZZ_P_REF_BAR: 1.0e9 * (p_bar / 0.1))
    theta = np.tile(MEAN, (40, 1))
    theta[:, NAMES.index("lnKzz")] = np.log(100.0)
    np.savez(
        tmp_path / "nautilus_posterior.npz",
        param_names=np.asarray(NAMES),
        prior_type=np.asarray(["uniform"] * len(NAMES)),
        theta=theta,
        log_w=np.full(40, -np.log(40.0)),
    )
    got = NR.derived_quantities(tmp_path)["log10_kzz_ref_cgs"]
    np.testing.assert_allclose(got, 9.0, rtol=1e-12, atol=0)


def test_kzz_contraction_is_zero_when_the_data_add_nothing_and_one_when_they_pin_it():
    """A posterior equal to its uniform prior has contraction 0; a point posterior has 1."""
    x = np.linspace(-4.6, 6.9, 200001)
    w = np.full(x.size, 1.0 / x.size)
    assert NR._contraction(x, w, [-4.6, 6.9], "uniform") == pytest.approx(0.0, abs=1e-4)
    assert NR._contraction(np.full(10, 1.3), np.full(10, 0.1), [-4.6, 6.9], "uniform") == pytest.approx(1.0)
    with pytest.raises(ValueError, match="uniform prior"):
        NR._contraction(x, w, [-4.6, 6.9], "gaussian")
