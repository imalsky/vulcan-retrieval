"""run_nautilus.main on a stub pipeline and a stub sampler, no chemistry: a finished run's files, the identity a resume
is checked against, and the order of that check against everything the run writes.
"""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from test_run_nautilus import D, _FrozenStats, _stub_pipe

from retrieval_framework import config_schema as C
from retrieval_framework import constants
from retrieval_framework import hardware
from retrieval_framework import nautilus_report as NR
from retrieval_framework import pipeline as P
from retrieval_framework import provenance
from retrieval_framework import run_nautilus as RN
from retrieval_framework import run_setup as R
from retrieval_framework import warm_checks
from conftest import case_config, write_smoke_variant

DLOG_L_ROUNDING = 1e-12  # |d log L| that is float rounding: about 4500 ulp of a log L near 1

DIGEST = "d" * 64
N_BATCH, N_LIVE = 8, 16
IDENTITY = (
    f"{DIGEST}|warm|n_batch={N_BATCH}|n_live={N_LIVE}|n_update={N_LIVE // 2}|f_live=0.03"
    "|enlarge_per_dim=1.3|networks=4xrelu|stock"
)
LOG_Z, N_EFF = -4.5, 321.0


class _Sampler:
    """Stands for nautilus: ``run`` evaluates seeded points through the run's own likelihood, and hands them back."""

    def __init__(self, like, done=True, explored=True, shell_n=(24,)):
        self.like, self.done, self.explored, self.shell_n = like, done, explored, np.asarray(shell_n)
        self.n_like, self.log_z, self.n_eff = 0, LOG_Z, N_EFF

    def run(self, **kw):
        self.run_kw = kw
        self.z = np.random.default_rng(5).uniform(0.05, 0.95, size=(24, D))
        self.log_l = self.like(self.z)
        self.n_like += len(self.z)
        return self.done

    def posterior(self, equal_weight=False):
        """As nautilus's: a rejected row has no weight."""
        if equal_weight:
            return self.z[:4], None, self.log_l[:4]
        return self.z, np.where(np.isfinite(self.log_l), np.linspace(-3.0, 0.0, len(self.z)), -np.inf), self.log_l


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A spec on disk and main's collaborators replaced, recording the order of what the run does."""
    monkeypatch.chdir(R.__file__.rsplit("/src/", 1)[0])
    spec = write_smoke_variant(
        tmp_path / "stub_main.yaml", sampler={"n_live": N_LIVE, "n_batch": N_BATCH}, config={"cold_lanes": 8}
    )
    pipe = _stub_pipe()
    pipe.names = ["lnZ", "p1", "lnKzz"]
    pipe.prior_types = ["uniform"] * 3  # on [0, 1], as the stub's theta map
    pipe.param_prior_lo, pipe.param_prior_hi = np.zeros(3), np.ones(3)
    pipe.nuisance = None
    pipe.target_digest, pipe.target_manifest = DIGEST, {}
    pipe.fwd.chem_rtol = 0.05
    events = []
    sampler = {}

    def make_sampler(like, n_dim, settings, filepath=None, resume=False):
        events.append("sampler")
        sampler["args"] = (n_dim, settings.n_live, settings.n_batch, settings.seed, filepath, resume)
        sampler["s"] = _Sampler(like, sampler.get("done", True), **sampler.get("state", {}))
        return sampler["s"]

    monkeypatch.setattr(RN, "export_runtime", lambda _rt: None)
    monkeypatch.setattr(RN, "setup_logging", lambda _path: None)
    monkeypatch.setattr(C, "export_network", lambda _cfg: None)
    monkeypatch.setattr(hardware, "hardware_profile", lambda: "stub")
    monkeypatch.setattr(P, "build_pipeline", lambda _cfg: pipe)
    monkeypatch.setattr(RN, "set_observations", lambda _cfg, _pipe, _P: {})
    monkeypatch.setattr(RN, "write_run_identity", lambda *_a: events.append("identity"))
    monkeypatch.setattr(RN, "make_sampler", make_sampler)
    monkeypatch.setattr(NR, "kzz_at_ref", lambda _name, _p_bar=NR.KZZ_P_REF_BAR: 1.0e9)
    monkeypatch.setattr(NR, "write_certificate", lambda out: events.append("certificate") or out / "cert.json")
    out = tmp_path / "output" / "stub_main_nautilus"
    return SimpleNamespace(spec=str(spec), out=out, pipe=pipe, events=events, sampler=sampler)


def test_the_startup_kzz_decades_are_the_report_s(job, monkeypatch):
    """The launch guard's absolute log10 Kzz is the report's: the case's base at the report's level times e^lnKzz."""
    seen = {}
    real = RN.make_loglike

    def capture(*a, **kw):
        seen["startup_kzz"] = kw["startup_kzz"]
        return real(*a, **kw)

    monkeypatch.setattr(RN, "make_loglike", capture)
    monkeypatch.setattr(NR, "kzz_at_ref", lambda _name, p_bar=NR.KZZ_P_REF_BAR: 1.0e9 * (p_bar / 0.1))
    job.pipe.names = ["p0", "lnKzz"]
    cfg = case_config()
    RN._saved_loglike(job.pipe, cfg, job.out, N_BATCH, warm=False, resume=False, tally={})
    th = np.array([[0.0, np.log(10.0)]])
    # 1e9 at 0.1 bar is 1e7 at 1 mbar, x10 by lnKzz
    np.testing.assert_allclose(seen["startup_kzz"](th), [8.0], rtol=1e-12)


@pytest.mark.parametrize("solver", ["fast", "ffi"])
def test_the_run_builds_its_forward_at_the_spec_s_lanes_under_every_solver(job, monkeypatch, solver):
    """The lane count that reaches the forward model at execution is the spec's cold_lanes, under ffi too (the forward's
    dispatch width is cold_lanes: tests/test_retrieval_forward_stub.py).
    """
    seen = []
    monkeypatch.setattr(P, "build_pipeline", lambda cfg: seen.append(cfg.cold_lanes) or job.pipe)
    spec = write_smoke_variant(
        Path(job.spec).with_name(f"stub_{solver}.yaml"),
        runtime={"solver": solver},
        sampler={"n_live": N_LIVE, "n_batch": N_BATCH},
        config={"cold_lanes": 8},
    )
    RN.main([str(spec)])
    assert seen == [8]


def test_a_finished_run_writes_its_posterior_summary_and_identity(job):
    RN.main([job.spec])
    s = job.sampler["s"]
    assert job.events == ["identity", "sampler", "certificate"]
    assert job.sampler["args"][:3] == (D, N_LIVE, N_BATCH)
    assert (job.out / "target_digest.txt").read_text() == IDENTITY + "\n"
    assert (job.out / "spec.yaml").exists()
    assert s.run_kw["f_live"] == constants.F_LIVE
    assert s.run_kw["discard_exploration"] is constants.DISCARD_EXPLORATION

    post = np.load(job.out / "nautilus_posterior.npz")
    assert [str(n) for n in post["param_names"]] == ["lnZ", "p1", "lnKzz"]
    assert str(post["target_digest"]) == IDENTITY
    u = np.log(s.z) - np.log1p(-s.z)
    np.testing.assert_array_equal(post["u"], u)
    # the stub's prior is uniform on [0, 1]: theta is z back, through the pipeline's own map
    np.testing.assert_allclose(post["theta"], s.z, rtol=1e-12, atol=0)
    np.testing.assert_allclose(post["samples"], s.z[:4], rtol=1e-12, atol=0)
    np.testing.assert_array_equal(post["log_w"], s.posterior()[1])
    np.testing.assert_array_equal(post["log_l"], s.log_l)
    assert float(post["logZ_box"]) == LOG_Z
    assert int(post["n_like"]) == len(s.z)
    assert "nuisance" not in post.files
    # the stated prior, for a population model to reweight by: uniform on [0, 1], log density 0
    assert [str(k) for k in post["prior_type"]] == ["uniform"] * 3
    np.testing.assert_array_equal(post["log_prior"], np.zeros(len(s.z)))

    summary = json.loads((job.out / "nautilus_summary.json").read_text())
    tally = json.loads((job.out / RN.TALLY_FILE).read_text())
    assert tally["n_eval"] == len(s.z)
    assert summary["rejections_and_starts"] == tally
    assert (summary["logZ_box"], summary["n_eff"], summary["n_like"]) == (LOG_Z, N_EFF, len(s.z))
    assert (summary["n_live"], summary["n_batch"], summary["n_update"]) == (N_LIVE, N_BATCH, N_LIVE // 2)
    assert summary["chem_rtol"] == 0.05
    assert summary["starts"] == "anchored warm (growing)"
    assert summary["finished"] is True
    assert "APPROXIMATE" in summary["evidence_note"]


def _tilt_cold(pipe, tilt):
    """Make the stub's cold solve score each certified row ``tilt * lnZ`` higher than its warm solve does."""
    make = pipe._make_batch_eval

    def tilted(mode):
        ev = make(mode)
        if mode != "cold":
            return ev

        def cold(U, Y, refs, active):
            L, Ynew, rnew, st = ev(U, Y, refs, active)
            return L + tilt * jax.nn.sigmoid(U[:, 0]), Ynew, rnew, st

        return cold

    pipe._make_batch_eval = tilted


@pytest.mark.parametrize("tilt", [0.0, 20.0])
def test_a_finished_warm_run_spot_checks_its_rows_cold(job, monkeypatch, caplog, tilt):
    """At the end of a warm run, posterior rows drawn by weight and the warm rows rejected at the step cap are solved by
    the run's own cold evaluator: a cold likelihood equal to the warm one moves nothing, one that rises with lnZ moves
    its mean past the limit, and that ends the run with an error once every file is written. No posterior row is lost
    cold, so nothing is built for a second solve.
    """
    builds = []
    monkeypatch.setattr(P, "build_pipeline", lambda cfg: builds.append(cfg) or job.pipe)
    _tilt_cold(job.pipe, tilt)
    with caplog.at_level("INFO", logger="retrieval"):
        if tilt == 0.0:
            RN.main([job.spec])
        else:
            with pytest.raises(warm_checks.WarmCheckError, match="not reportable") as err:
                RN.main([job.spec])
    assert job.events[-1] == "certificate"
    spot = json.loads((job.out / "spot_check.json").read_text())
    summary = json.loads((job.out / "nautilus_summary.json").read_text())
    assert summary["spot_check"] == spot
    assert summary["warm_start_guards"]["warm_in_window"] == summary["rejections_and_starts"]["warm_in_window"] > 0
    capped = 0
    for f in (job.out / "rejected").glob("rejected_*.npz"):
        with np.load(f) as d:
            capped += int(d["warm"]) * int((d["cls"] == 1).sum())
    assert capped > 0
    assert spot["status"] == "done"
    assert (spot["posterior_rows"], spot["rejected_rows"]) == (constants.SPOT_CHECK_POSTERIOR_ROWS, capped)
    assert spot["rejected_certified_cold"] == spot["rejected_above_posterior_1pct"] == 0  # the stub caps them cold too
    assert spot["posterior_certified_cold"] == spot["posterior_rows"]
    assert (spot["posterior_not_certified_cold"], spot["frozen_rows"]) == (0, 0)
    assert (len(builds), spot["second_rows_sent"], spot["second_seconds"]) == (1, 0, 0.0)
    assert not (job.out / warm_checks.SPOT_CASE_FILE).exists()
    assert spot["estimate_seconds"] > 0
    if tilt == 0.0:
        # the same likelihood through the warm and the cold evaluator: equal up to the order of the float operations
        # (1.8e-15 measured on x86-64, 0 elsewhere), against the d log L > 1 of the tilted case
        dlog_l = (spot["median_abs_dlog_l"], spot["max_abs_dlog_l"], spot["worst_mean_shift_sigma"])
        assert dlog_l == pytest.approx((0.0, 0.0, 0.0), abs=DLOG_L_ROUNDING)
        assert spot["worst_shift_sigma"] == pytest.approx(0.0, abs=DLOG_L_ROUNDING)
        assert spot["warnings"] == []
    else:
        assert spot["max_abs_dlog_l"] > 1.0
        assert spot["worst_mean"] == "lnZ"
        assert spot["worst_mean_shift_sigma"] > constants.SPOT_CHECK_SHIFT_SIGMA
        assert len(spot["warnings"]) == 1
        assert f"spot-check: {spot['warnings'][0]}" in caplog.text
        assert spot["warnings"][0] in str(err.value)


def test_rows_a_warm_run_loses_cold_are_solved_again_at_a_higher_cap_and_a_looser_floor(job, monkeypatch):
    """The run's cold evaluator loses the rows of lnZ above 0.5, which its warm solves keep. The second build is made
    from the run's vulcan3 config with count_max and atol alone raised, written beside the run once its case files are
    checked against the run's, and given the run's own observations; it certifies those rows, so none is lost.
    """
    make = job.pipe._make_batch_eval

    def losing(mode):
        ev = make(mode)
        if mode != "cold":
            return ev

        def cold(U, Y, refs, active):
            L, Ynew, rnew, st = ev(U, Y, refs, active)
            return L, Ynew, rnew, st._replace(conv_ok=st.conv_ok & (jax.nn.sigmoid(U[:, 0]) <= 0.5))

        return cold

    job.pipe._make_batch_eval = losing
    job.pipe.obs_depth, job.pipe.obs_sigma = np.ones(2), np.full(2, 2.0)
    cap = constants.SPOT_CHECK_SECOND_CAP_FACTOR * job.pipe.fwd.chem.count_max
    second = _stub_pipe()
    second.names, second.fwd.chem.count_max = job.pipe.names, cap
    builds, given, checked = [], [], []
    job.pipe.target_manifest = {"case_inputs": provenance.case_inputs("data/w39b_smc_retrieval/W39b_smoke.yaml")}
    second.set_observations = lambda depth, sigma: (
        given.append((depth, sigma))
        or setattr(
            second,
            "target_manifest",
            {"case_inputs": provenance.case_inputs(str(job.out / warm_checks.SPOT_CASE_FILE))},
        )
    )
    monkeypatch.setattr(provenance, "check_case_file", lambda out, name: checked.append((out, name)))

    def build(cfg):
        builds.append(cfg)
        job.pipe.cfg = cfg
        return job.pipe if len(builds) == 1 else second

    monkeypatch.setattr(P, "build_pipeline", build)
    RN.main([job.spec])
    spot = json.loads((job.out / "spot_check.json").read_text())
    case = job.out / warm_checks.SPOT_CASE_FILE
    assert len(builds) == 2
    assert checked == [(job.out, builds[0].vulcan_cfg_name)]
    assert builds[1] == replace(builds[0], vulcan_cfg_name=str(case))
    ran = provenance.case_config(str(job.out / provenance.CASE_FILE))[1]
    assert constants.SPOT_CHECK_SECOND_ATOL > ran["atol"]
    assert provenance.case_config(str(case))[1] == {**ran, "count_max": cap, "atol": constants.SPOT_CHECK_SECOND_ATOL}
    assert given == [(job.pipe.obs_depth, job.pipe.obs_sigma)]
    assert (spot["second_count_max"], spot["second_atol"]) == (cap, constants.SPOT_CHECK_SECOND_ATOL)
    assert spot["second_rows_sent"] == spot["second_rows_certified"] > 0
    assert (spot["posterior_not_certified_cold"], spot["warnings"]) == (0, [])


@pytest.mark.parametrize("why", ["no time", "failure"])
def test_a_spot_check_with_no_time_or_a_failure_is_recorded_and_ends_the_run_after_its_files(job, monkeypatch, why):
    if why == "no time":
        monkeypatch.setattr(constants, "JOB_HEADROOM_S", 0)  # the governor is the whole budget, and it is spent
        write_smoke_variant(
            Path(job.spec),
            sampler={"n_live": N_LIVE, "n_batch": N_BATCH},
            config={"cold_lanes": 8, "walltime_seconds": 1.0e-9},
        )
    else:

        def broken(*_a):
            raise ValueError("a broken posterior file")

        monkeypatch.setattr(warm_checks, "_spot_check", broken)
    with pytest.raises(warm_checks.WarmCheckError, match="skipped" if why == "no time" else "crashed"):
        RN.main([job.spec])
    assert job.events[-1] == "certificate"
    spot = json.loads((job.out / "nautilus_summary.json").read_text())["spot_check"]
    assert spot == json.loads((job.out / "spot_check.json").read_text())
    if why == "no time":
        assert spot["status"] == "skipped"
        assert " s are left before half the job's headroom" in spot["reason"]
    else:
        assert spot == {"status": "failed", "error": "ValueError: a broken posterior file"}


def _earlier_anchors(out):
    """The anchors of an earlier job: a warm resume refuses to go on without them."""
    (out / "anchors").mkdir()
    np.savez(out / "anchors" / "anchors_00000.npz", z=np.zeros((1, 2)), Y=np.zeros((1, 2, 2)), refs=np.zeros((1, 3)))


def test_a_changed_target_is_refused_before_the_run_writes_anything(job):
    job.out.mkdir(parents=True)
    (job.out / "nautilus_checkpoint.hdf5").write_text("")
    (job.out / "target_digest.txt").write_text("another target\n")
    (job.out / RN.TALLY_FILE).write_text("{}")
    _earlier_anchors(job.out)
    with pytest.raises(RuntimeError, match="resume refused"):
        RN.main([job.spec, "--resume"])
    assert job.events == []
    assert (job.out / "target_digest.txt").read_text() == "another target\n"
    assert not (job.out / "spec.yaml").exists()
    assert (job.out / RN.TALLY_FILE).read_text() == "{}"


def test_a_resume_with_no_tally_is_refused_before_the_run_writes_anything(job):
    """The tally holds the earlier jobs' rejection and warm-start counts: without it the certificate undercounts."""
    job.out.mkdir(parents=True)
    (job.out / "nautilus_checkpoint.hdf5").write_text("")
    (job.out / "target_digest.txt").write_text(IDENTITY + "\n")
    with pytest.raises(FileNotFoundError, match=r"nautilus_tally\.json is missing"):
        RN.main([job.spec, "--resume"])
    assert job.events == []
    assert not (job.out / "spec.yaml").exists()


def test_a_spec_edited_while_the_run_starts_is_refused(job, monkeypatch):
    """The model is built from the files as they were at load, so the run's record must not describe later ones."""

    def build_and_edit(_cfg):
        with Path(job.spec).open("a") as f:
            f.write("# edited\n")
        return job.pipe

    monkeypatch.setattr(P, "build_pipeline", build_and_edit)
    with pytest.raises(RuntimeError, match="changed while the run was starting"):
        RN.main([job.spec])
    assert job.events == []
    assert not (job.out / "spec.yaml").exists()


def test_a_resume_continues_the_tally_and_skips_the_startup_check(job, monkeypatch):
    job.out.mkdir(parents=True)
    (job.out / "nautilus_checkpoint.hdf5").write_text("")
    (job.out / "target_digest.txt").write_text(IDENTITY + "\n")
    (job.out / RN.TALLY_FILE).write_text(json.dumps({"n_eval": 100}))
    _earlier_anchors(job.out)

    def no_check(*_a, **_k):
        raise AssertionError("the startup check is the first chunk of a fresh run only")

    monkeypatch.setattr(RN, "startup_check", no_check)
    job.sampler["done"] = False  # the wall budget ends it while exploring: a checkpoint, and no posterior
    job.sampler["state"] = {"explored": False}
    RN.main([job.spec, "--resume"])
    assert job.sampler["args"][5] is True
    assert json.loads((job.out / RN.TALLY_FILE).read_text())["n_eval"] == 124
    assert not (job.out / "nautilus_posterior.npz").exists()
    assert "certificate" not in job.events


def test_a_run_stopped_while_its_shells_refill_writes_no_posterior(job):
    """After exploration nautilus discards its points, then samples each shell again in turn: a posterior from before
    the last of them holds points is missing that shell.
    """
    job.sampler["done"] = False
    job.sampler["state"] = {"shell_n": (24, 0)}
    RN.main([job.spec])
    assert not (job.out / "nautilus_posterior.npz").exists()
    assert "certificate" not in job.events


def test_a_run_the_wall_budget_stops_after_exploration_writes_what_it_has(job):
    job.sampler["done"] = False
    RN.main([job.spec])
    assert (job.out / "nautilus_posterior.npz").exists()
    summary = json.loads((job.out / "nautilus_summary.json").read_text())
    assert summary["finished"] is False
    assert (summary["n_eff"], summary["n_eff_target"]) == (N_EFF, RN.nautilus_settings(RN.load_spec(job.spec)).n_eff)
    assert job.events[-1] == "certificate"


def test_a_fresh_run_over_a_previous_one_is_refused(job):
    job.out.mkdir(parents=True)
    (job.out / "nautilus_checkpoint.hdf5").write_text("")
    with pytest.raises(FileExistsError, match="--resume"):
        RN.main([job.spec])
    assert job.events == []


def test_a_second_run_on_a_held_run_directory_is_refused_before_it_writes_anything(job):
    """Two launches of one spec would write the same files: while one holds the directory the other is refused, and it
    runs once the holder is gone.
    """
    job.out.mkdir(parents=True)
    with R.lock_run_dir(job.out), pytest.raises(RuntimeError, match=f"pid {os.getpid()} on"):
        RN.main([job.spec])
    assert job.events == []
    assert not (job.out / "spec.yaml").exists()
    RN.main([job.spec])
    assert job.events[-1] == "certificate"


class _NuisStats(NamedTuple):
    acc: jnp.ndarray
    conv_ok: jnp.ndarray
    nuis: jnp.ndarray

    @property
    def reason(self):
        return jnp.zeros_like(self.acc)

    @property
    def last_delta(self):
        return jnp.zeros_like(self.acc, dtype=float)


def test_integrated_nuisances_reach_the_posterior_file_from_the_logged_statistics(job):
    """Each row's conditional draw comes from the statistics logged with its own log L; a rejected row has none."""
    make = job.pipe._make_batch_eval

    def make_with_stats(mode):
        ev = make(mode)

        def with_stats(U, Y, refs, active):
            L, Ynew, rnew, st = ev(U, Y, refs, active)
            return L, Ynew, rnew, _NuisStats(st.acc, st.conv_ok, jnp.stack([U[:, 0], U[:, 1]], axis=1))

        return with_stats

    job.pipe._make_batch_eval = make_with_stats
    job.pipe.obs_sigma = np.ones(2)
    job.pipe.nuisance = SimpleNamespace(
        groups=["g"],
        names=["offset_g"],
        draw=lambda st, _sigma, _rng: 2.0 * st[:, :1],
    )
    RN.main([job.spec])
    s = job.sampler["s"]
    post = np.load(job.out / "nautilus_posterior.npz")
    assert [str(n) for n in post["nuisance_names"]] == ["offset_g"]
    assert post["nuisance"].shape == (len(s.z), 1)
    alive = np.isfinite(s.log_l)
    assert alive.any()
    assert not alive.all()
    u0 = np.log(s.z[:, 0]) - np.log1p(-s.z[:, 0])
    np.testing.assert_allclose(post["nuisance"][alive, 0], 2.0 * u0[alive], rtol=1e-12, atol=0)
    assert np.all(np.isnan(post["nuisance"][~alive]))
    assert post["samples_nuisance"].shape == (4, 1)


@pytest.mark.parametrize("frozen_row", [0, 2])
def test_a_frozen_lane_aborts_the_run_naming_the_row_the_ratio_and_rtol(job, frozen_row):
    """The evaluator returns normally under jit; a row's reason must stop the run before anything is logged of it."""

    def make(_mode):
        def frozen(U, Y, refs, _active):
            n = U.shape[0]
            reason = jnp.zeros(n, int).at[frozen_row].set(constants.TERM_DT_MIN_FROZEN)
            delta = jnp.full(n, 0.01).at[frozen_row].set(0.0808)
            stats = _FrozenStats(jnp.full(n, 2), jnp.zeros(n, bool), reason, delta)
            return jnp.full(n, constants.REJECT_LOGL), Y, refs, stats

        return frozen

    job.pipe._make_batch_eval = make
    from vulcan3 import DtMinFrozenError

    with pytest.raises(DtMinFrozenError) as e:
        RN.main([job.spec])
    text = str(e.value)
    assert f"at rows [{frozen_row}] of this batch" in text
    assert "ratio 0.0808 against rtol 0.05" in text
    assert "Point of row" in text
    assert "certificate" not in job.events
    assert not (job.out / RN.TALLY_FILE).exists()
    assert list((job.out / "rejected").iterdir()) == []
    assert not (job.out / "nautilus_posterior.npz").exists()


def test_the_local_frozen_code_is_vulcan3_s():
    from vulcan3 import state

    assert constants.TERM_DT_MIN_FROZEN == state.TERM_DT_MIN_FROZEN


def test_a_solver_error_aborts_the_run_and_is_not_taken_for_a_rejection(job):
    """A column frozen at dt_min raises out of the evaluator (under jit, as a runtime error): it must stop the run."""

    def make(_mode):
        def frozen(*_a):
            raise RuntimeError("DtMinFrozenError: 1 of 8 columns froze")

        return frozen

    job.pipe._make_batch_eval = make
    with pytest.raises(RuntimeError, match="DtMinFrozenError"):
        RN.main([job.spec])
    assert "certificate" not in job.events
    assert not (job.out / RN.TALLY_FILE).exists()
    assert list((job.out / "rejected").iterdir()) == []
    assert not (job.out / "nautilus_posterior.npz").exists()


@pytest.mark.parametrize(
    ("kind", "lo", "hi", "x"),
    [
        ("uniform", -2.0, 3.0, np.linspace(-2.0, 3.0, 20001)),
        ("log10_uniform", 0.1, 10.0, np.linspace(0.1, 10.0, 200001)),
        ("gaussian", 5.0, 2.0, np.linspace(-15.0, 25.0, 20001)),  # lo the mean, hi the sigma
        ("exp_uniform", -3.1, 0.5, np.linspace(-3.1, 0.5, 20001)),  # a C/O uniform in the ratio
        # the mass at sigma 0.5, where the cut at M = 0 holds 2.3 % of the normal: e^theta from 2e-18 to 7
        ("exp_gaussian", 0.0, 0.5, np.linspace(-40.0, np.log(7.0), 400001)),
    ],
)
def test_the_saved_prior_density_integrates_to_one_for_every_prior_kind(kind, lo, hi, x):
    pipe = SimpleNamespace(prior_types=[kind], param_prior_lo=np.asarray([lo]), param_prior_hi=np.asarray([hi]))
    dens = np.exp(RN._log_box_prior(pipe, x[:, None]))
    assert abs(np.sum(0.5 * (dens[1:] + dens[:-1]) * np.diff(x)) - 1.0) < 1e-4


def test_the_saved_prior_density_refuses_an_unknown_prior_kind():
    pipe = SimpleNamespace(
        prior_types=["triangular"], param_prior_lo=np.asarray([0.0]), param_prior_hi=np.asarray([1.0])
    )
    with pytest.raises(ValueError, match="triangular"):
        RN._log_box_prior(pipe, np.zeros((3, 1)))
