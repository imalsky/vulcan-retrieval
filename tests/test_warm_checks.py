"""warm_checks.spot_check on saved posterior files and stub cold solves: the matched-row shift and its judged mean,
the lost-row share after the second cold solve at a higher step cap, the time budget, and the rows saved; and the
identity checks of the second build (chunks.cold_log_l_at_cap).
"""

import json
import re
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from conftest import SMOKE_CASE
from test_run_nautilus import _FrozenStats, _stub_pipe

from retrieval_framework import constants
from retrieval_framework import pipeline as P
from retrieval_framework import provenance, warm_checks
from retrieval_framework.chunks import cold_log_l, cold_log_l_at_cap

N_BATCH = 8
TILT = -0.8  # nats per unit lnZ: a cold-against-warm difference of under one nat across the stub's rows
RUN_CAP = 100  # the run's step cap the spot-check is given here
SECOND_CAP = constants.SPOT_CHECK_SECOND_CAP_FACTOR * RUN_CAP


def _not_built(_cap):
    raise AssertionError("no posterior row was lost cold, so no second evaluator may be built")


def _check(out, cold, again=_not_built, n_batch=N_BATCH, left=np.inf):
    """Run the spot-check on ``out`` with the run's cold solve ``cold``; ``again`` builds the second one at a cap."""
    return warm_checks.spot_check(out, cold, 0, n_batch, left, RUN_CAP, again)


# Posterior rows that certify on the stub's cold solve (T-P window, p1 >= 0.35, p0 <= 0.6), with theta = z.
SPOT_Z = np.array([[0.45, 0.5, 0.5], [0.5, 0.45, 0.4], [0.55, 0.55, 0.6], [0.5, 0.6, 0.5]])


def _spot_run(out, z, log_l, capped=None, names=("lnZ", "p1", "p2"), log_w=None):
    """Write the files the spot-check reads: equal-weight posterior rows at ``z``, one cold batch, and ``capped`` as
    warm rows rejected at the step cap.
    """
    np.savez(
        out / "nautilus_posterior.npz",
        u=np.log(z) - np.log1p(-z),
        log_l=log_l,
        theta=z,
        log_w=np.zeros(len(z)) if log_w is None else log_w,
        param_names=np.array(names),
    )
    (out / "batches.jsonl").write_text(json.dumps({"t": 1.0, "mode": "cold", "acc": []}) + "\n")
    if capped is not None:
        (out / "rejected").mkdir()
        np.savez(out / "rejected" / "rejected_00000.npz", z=capped, cls=np.ones(len(capped), np.int8), warm=np.int8(1))


def test_the_shift_compares_matched_rows_reweighted_and_counts_a_row_lost_cold(tmp_path):
    """Rows A and B certify warm and cold, C only warm. The cold log L is 50 above the run's on B alone, so reweighted,
    every quantile of lnZ and its mean sit at B; unweighted, the 16th sits at A and the mean between A and B. The worst
    percentile shift is then (lnZ_B - lnZ_A) / sd(lnZ) at the 16th, and the judged shift is of lnZ's mean, the one
    chemistry parameter here; p1 differs only on C, so it moves only if C enters the comparison.
    """
    pipe = _stub_pipe()
    cold = jax.jit(pipe._make_batch_eval("cold"))
    z = np.array([[0.42, 0.5, 0.5], [0.55, 0.5, 0.5], [0.4, 0.3, 0.5]])  # A, B, and C, which stalls cold (p1 < 0.35)
    log_l, _ = cold_log_l(pipe, cold, N_BATCH, z)
    assert np.isfinite(log_l[:2]).all()
    assert np.isneginf(log_l[2])
    _spot_run(tmp_path, z, np.array([log_l[0], log_l[1] - 50.0, log_l[0]]))
    solve = partial(cold_log_l, pipe, cold, N_BATCH)
    spot = _check(tmp_path, solve, lambda _cap: solve)  # C stalls at any cap
    assert spot["status"] == "done"
    assert spot["worst"] == "lnZ q16"
    assert spot["worst_shift_sigma"] == pytest.approx((0.55 - 0.42) / np.std(z[:, 0]), rel=1e-12)
    assert spot["max_abs_dlog_l"] == pytest.approx(50.0, rel=1e-12)
    # The draw, as the spot-check makes it: seed + 3, three rows of equal weight.
    drawn = np.random.default_rng(0 + 3).choice(3, size=constants.SPOT_CHECK_POSTERIOR_ROWS, p=np.full(3, 1 / 3))
    unweighted = z[drawn[drawn < 2], 0].mean()
    assert spot["worst_mean"] == "lnZ"
    assert spot["worst_mean_shift_sigma"] == pytest.approx((0.55 - unweighted) / np.std(z[:, 0]), rel=1e-9)
    assert spot["reweight_ess_frac"] == pytest.approx(1 / (drawn < 2).sum() * (drawn == 1).sum(), rel=1e-9)
    lost = int((drawn == 2).sum())
    assert 0 < lost == spot["posterior_not_certified_cold"] == spot["second_rows_sent"]
    assert spot["second_rows_certified"] == 0
    assert spot["posterior_not_certified_cold_weight_frac"] == pytest.approx(lost / constants.SPOT_CHECK_POSTERIOR_ROWS)
    assert spot["frozen_rows"] == 0
    # every solved row is saved: the draw, the run's log L of each row and its cold one (-inf on C)
    with np.load(tmp_path / warm_checks.SPOT_ROWS_FILE) as rows:
        np.testing.assert_array_equal(rows["posterior_index"], drawn)
        np.testing.assert_array_equal(rows["log_l_run"], np.array([log_l[0], log_l[1] - 50.0, log_l[0]])[drawn])
        np.testing.assert_array_equal(np.isneginf(rows["log_l_cold"]), drawn == 2)
        assert not rows["frozen"].any()
        assert (rows["rejected_z"].shape, rows["rejected_log_l_cold"].shape) == ((0, 3), (0,))


def test_the_judged_shift_is_of_the_chemistry_mean_in_posterior_sigma_and_a_percentile_alone_does_not_fail(tmp_path):
    """Six rows of unequal posterior weight, and a cold log L that falls with lnZ by under one nat across them. The
    judged shift is of lnZ's reweighted mean over the drawn rows, in the weighted posterior sigma, and is negative; a
    percentile of six weighted points jumps further, past the limit, and is only recorded.
    """
    z = np.array(
        [[0.30, 0.5, 0.5], [0.42, 0.5, 0.4], [0.50, 0.5, 0.6], [0.55, 0.5, 0.5], [0.62, 0.5, 0.5], [0.80, 0.5, 0.5]]
    )
    w = np.array([0.17, 0.23, 0.20, 0.10, 0.25, 0.05])  # the 16th percentile sits between the first two rows
    _spot_run(tmp_path, z, np.zeros(len(z)), log_w=np.log(w))
    spot = _check(tmp_path, lambda Z: (TILT * Z[:, 0], np.zeros(len(Z), bool)))
    drawn = z[np.random.default_rng(0 + 3).choice(len(z), size=constants.SPOT_CHECK_POSTERIOR_ROWS, p=w), 0]
    rew = np.exp(TILT * drawn)
    sd = np.sqrt(w @ (z[:, 0] - w @ z[:, 0]) ** 2)
    want = (rew @ drawn / rew.sum() - drawn.mean()) / sd
    assert (spot["worst_mean"], spot["warnings"]) == ("lnZ", [])
    assert spot["worst_mean_shift_sigma"] == pytest.approx(want, rel=1e-9)
    assert -constants.SPOT_CHECK_SHIFT_SIGMA < want < -0.05
    assert abs(spot["worst_shift_sigma"]) > constants.SPOT_CHECK_SHIFT_SIGMA
    assert spot["reweight_ess_frac"] == pytest.approx(rew.sum() ** 2 / (rew**2).sum() / len(rew), rel=1e-9)


def test_a_comparison_carried_by_a_few_rows_fails_the_spot_check(tmp_path):
    """One row in twenty scores far higher cold: the others barely count. The row sits near the middle of lnZ, so
    the mean stays inside its limit and this guard alone fails the check.
    """
    z = np.full((20, 3), 0.5)
    z[:, 0] = np.linspace(0.3, 0.7, 20)
    _spot_run(tmp_path, z, np.zeros(len(z)))

    def cold(Z):
        return np.where(np.isclose(Z[:, 0], z[10, 0]), 12.0, 0.0), np.zeros(len(Z), bool)

    spot = _check(tmp_path, cold)
    assert spot["reweight_ess_frac"] < constants.SPOT_CHECK_MIN_ESS_FRAC
    assert abs(spot["worst_mean_shift_sigma"]) < constants.SPOT_CHECK_SHIFT_SIGMA
    (warning,) = spot["warnings"]
    assert "a few rows carry the comparison" in warning
    with pytest.raises(warm_checks.WarmCheckError, match="a few rows carry the comparison"):
        warm_checks.raise_if_failed({"spot_check": spot, "finished": True}, tmp_path)


def test_a_mean_that_falls_past_the_limit_fails_the_spot_check(tmp_path):
    """A cold log L that falls with lnZ moves its mean down past the limit: the limit is on the size of the shift."""
    z = np.array(
        [[0.30, 0.5, 0.5], [0.42, 0.5, 0.4], [0.50, 0.5, 0.6], [0.55, 0.5, 0.5], [0.62, 0.5, 0.5], [0.80, 0.5, 0.5]]
    )
    _spot_run(tmp_path, z, np.zeros(len(z)), log_w=np.log([0.17, 0.23, 0.20, 0.10, 0.25, 0.05]))
    spot = _check(tmp_path, lambda Z: (-1.5 * Z[:, 0], np.zeros(len(Z), bool)))
    assert spot["worst_mean_shift_sigma"] < -constants.SPOT_CHECK_SHIFT_SIGMA
    assert spot["reweight_ess_frac"] > 0.9
    (warning,) = spot["warnings"]
    assert "move the mean of lnZ" in warning
    with pytest.raises(warm_checks.WarmCheckError, match="move the mean of lnZ"):
        warm_checks.raise_if_failed({"spot_check": spot, "finished": True}, tmp_path)


@pytest.mark.parametrize("bad", ["log L", "unit-cube point"])
def test_a_posterior_row_with_no_saved_likelihood_fails_the_spot_check(tmp_path, bad):
    """A NaN in a drawn row's saved log L would turn every judged number into NaN, and NaN passes every limit; a NaN
    in its unit-cube point would make the cold solve lose it, an ordinary loss.
    """
    z = np.array([[0.4, 0.5, 0.5], [0.6, 0.5, 0.5]])
    _spot_run(tmp_path, z, np.array([np.nan if bad == "log L" else 0.0, 0.0]))
    if bad == "unit-cube point":
        post = dict(np.load(tmp_path / "nautilus_posterior.npz"))
        post["u"][0, 1] = np.nan
        np.savez(tmp_path / "nautilus_posterior.npz", **post)
    spot = _check(tmp_path, lambda Z: (np.zeros(len(Z)), np.zeros(len(Z), bool)))
    assert spot["status"] == "failed"
    assert (
        "the log L or unit-cube point of a drawn row is not finite in 1 posterior rows (first index 0)" in spot["error"]
    )
    with pytest.raises(warm_checks.WarmCheckError, match="crashed"):
        warm_checks.raise_if_failed({"spot_check": spot, "finished": True}, tmp_path)


def test_a_reweighting_that_is_not_finite_fails_the_spot_check(tmp_path):
    """Finite log L whose difference overflows give a NaN shift and effective-sample share, which pass every limit."""
    _spot_run(tmp_path, SPOT_Z, np.full(len(SPOT_Z), -1e308))
    with np.errstate(all="ignore"):  # warnings are errors in the tests, not in a run
        spot = _check(tmp_path, lambda Z: (np.full(len(Z), 1e308), np.zeros(len(Z), bool)))
    assert spot["status"] == "failed"
    assert (
        "the reweighted shift or effective-sample share is not finite (largest |L_cold - L_run| inf)" in spot["error"]
    )


def test_a_posterior_with_no_chemistry_parameter_fails_the_spot_check(tmp_path):
    """The judged shift is of a chemistry parameter's mean, so a posterior that samples none has nothing to judge."""
    _spot_run(tmp_path, SPOT_Z, np.zeros(len(SPOT_Z)), names=("p0", "p1", "p2"))
    spot = _check(tmp_path, lambda Z: (np.zeros(len(Z)), np.zeros(len(Z), bool)))
    assert spot["status"] == "failed"
    assert "samples none of ('lnZ', 'c_o', 'lnKzz', 's_o')" in spot["error"]


def test_no_posterior_row_certified_cold_is_a_warning_with_no_shift(tmp_path):
    pipe = _stub_pipe()
    cold = jax.jit(pipe._make_batch_eval("cold"))
    z = np.array([[0.4, 0.3, 0.5], [0.5, 0.2, 0.4]])  # both stall cold, at any cap
    _spot_run(tmp_path, z, np.zeros(len(z)))
    solve = partial(cold_log_l, pipe, cold, N_BATCH)
    spot = _check(tmp_path, solve, lambda _cap: solve)
    n = constants.SPOT_CHECK_POSTERIOR_ROWS
    assert spot["status"] == "done"
    assert (spot["posterior_certified_cold"], spot["posterior_not_certified_cold"]) == (0, n)
    assert spot["posterior_not_certified_cold_weight_frac"] == 1.0
    assert (spot["worst"], spot["worst_shift_sigma"], spot["median_abs_dlog_l"]) == (None, None, None)
    assert (spot["worst_mean"], spot["worst_mean_shift_sigma"], spot["reweight_ess_frac"]) == (None, None, None)
    assert spot["warnings"] == [f"none of the {n} posterior rows certified cold: no shift could be measured."]


@pytest.mark.parametrize(("lost", "rescued"), [(20, 0), (30, 0), (40, 0), (40, 10), (40, 9)])
def test_a_row_counts_as_lost_only_if_the_second_cold_solve_loses_it_too(tmp_path, lost, rescued):
    """With more than SPOT_CHECK_LOST_WARN_FRAC of the posterior rows lost cold, the shift rests on few rows: a warning
    naming the share, though the shift itself is zero. 30 of 200 is at the limit. The rows lost at the run's cap are
    solved again at the second cap, and those certified there are not lost: 40 lost with 10 certified again is at the
    limit, with 9 past it.
    """
    _spot_run(tmp_path, SPOT_Z, np.zeros(len(SPOT_Z)))
    caps = []

    def cold(Z):  # the first ``lost`` posterior rows do not certify; the rest score the run's log L
        return np.where(np.arange(len(Z)) < lost, -np.inf, 0.0), np.zeros(len(Z), bool)

    def again(cap):  # certifies the first ``rescued`` of the rows sent, at the run's log L
        caps.append(cap)
        return lambda Z: (np.where(np.arange(len(Z)) < rescued, 0.0, -np.inf), np.zeros(len(Z), bool))

    spot = _check(tmp_path, cold, again)
    n, left = constants.SPOT_CHECK_POSTERIOR_ROWS, lost - rescued
    assert caps == [SECOND_CAP]
    assert (spot["status"], spot["posterior_not_certified_cold"], spot["worst_shift_sigma"]) == ("done", left, 0.0)
    assert (spot["second_count_max"], spot["second_rows_sent"], spot["second_rows_certified"]) == (
        SECOND_CAP,
        lost,
        rescued,
    )
    msg = (
        f"the shift was measured on only {n - left} of {n} posterior rows: ~{left / n:.1%} of the posterior weight "
        f"(estimated) did not certify cold, at the run's step cap or at {SECOND_CAP} steps with gases below "
        f"{constants.SPOT_CHECK_SECOND_ATOL:g} cm^-3 left out of the step control and the certificate (limit 15%)."
    )
    assert spot["warnings"] == ([] if left <= 30 else [msg])


def test_rows_certified_only_in_the_second_solve_join_the_shift_and_are_saved(tmp_path):
    """The rows of lnZ above 0.5 do not certify at the run's cap. At the second cap they certify 2 nats above the run's
    log L, and the other rows are not solved again: the rescued rows count as certified cold, and their second log L
    moves the reweighted mean of lnZ up. Each posterior row's second solve is saved, NaN where it was not sent.
    """
    z = np.array([[0.30, 0.5, 0.5], [0.42, 0.5, 0.4], [0.50, 0.5, 0.6], [0.55, 0.5, 0.5], [0.62, 0.5, 0.5]])
    _spot_run(tmp_path, z, np.zeros(len(z)))
    sent = []

    def again(_cap):
        def solve(Z):
            sent.append(Z)
            return np.full(len(Z), 2.0), np.zeros(len(Z), bool)

        return solve

    spot = _check(tmp_path, lambda Z: (np.where(Z[:, 0] > 0.5, -np.inf, 0.0), np.zeros(len(Z), bool)), again)
    idx = np.random.default_rng(0 + 3).choice(len(z), size=constants.SPOT_CHECK_POSTERIOR_ROWS, p=np.full(5, 0.2))
    high = z[idx, 0] > 0.5
    rew = np.where(high, np.exp(2.0), 1.0)
    want = (rew @ z[idx, 0] / rew.sum() - z[idx, 0].mean()) / np.std(z[:, 0])
    assert len(sent) == 1
    np.testing.assert_allclose(sent[0], z[idx[high]], rtol=1e-12)
    assert spot["second_rows_sent"] == spot["second_rows_certified"] == high.sum() > 0
    assert (spot["posterior_certified_cold"], spot["posterior_not_certified_cold"]) == (len(idx), 0)
    assert spot["worst_mean_shift_sigma"] == pytest.approx(want, rel=1e-9)
    assert spot["max_abs_dlog_l"] == spot["second_median_dlog_l"] == spot["second_max_abs_dlog_l"] == 2.0
    with np.load(tmp_path / warm_checks.SPOT_ROWS_FILE) as rows:
        assert np.isneginf(rows["log_l_cold"][high]).all()
        np.testing.assert_array_equal(rows["log_l_cold_second"], np.where(high, 2.0, np.nan))
        assert not rows["frozen_second"].any()
        assert int(rows["second_count_max"]) == SECOND_CAP


@pytest.mark.parametrize("short", ["up front", "after the first solve"])
def test_a_second_solve_that_does_not_fit_skips_the_check_and_builds_nothing(tmp_path, monkeypatch, short):
    """Up front, the first solve (the run's first cold batch, 1 s, per batch of rows: 25 s) and the second solve of
    every posterior row (3 times that: 75 s) must fit together. After the first solve, the second solve of the rows
    it lost (40 rows, 5 batches: 15 s) must fit in what is left: here the first solve took 90 s of the 101 s. The rows
    file and the second config an earlier attempt left do not survive: the rows file is this attempt's or none.
    """
    _spot_run(tmp_path, SPOT_Z, np.zeros(len(SPOT_Z)))
    np.savez(tmp_path / warm_checks.SPOT_ROWS_FILE, earlier=np.ones(1))
    (tmp_path / warm_checks.SPOT_CASE_FILE).write_text("count_max: 1\n")
    clock = [0.0]
    monkeypatch.setattr(warm_checks, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    def cold(Z):  # the first 40 rows are lost, and the solve takes 90 s
        clock[0] += 90.0
        return np.where(np.arange(len(Z)) < 40, -np.inf, 0.0), np.zeros(len(Z), bool)

    spot = _check(tmp_path, cold, left=99.0 if short == "up front" else 101.0)
    assert spot["status"] == "skipped"
    if short == "up front":
        assert clock == [0.0]
        assert spot["reason"] == (
            "it needs about 25 s (the run's first cold batch per batch of rows), and up to 75 s more for the second "
            f"solve of the rows lost at the run's step cap (at {SECOND_CAP} steps), and 99 s are left before half "
            "the job's headroom"
        )
    else:
        assert spot["reason"] == (
            f"40 of the 200 posterior rows did not certify cold at the run's step cap, and their second solve at "
            f"{SECOND_CAP} steps needs about 15 s (3 times the run's first cold batch per batch of rows), and 11 s are "
            "left before half the job's headroom"
        )
        with np.load(tmp_path / warm_checks.SPOT_ROWS_FILE) as rows:
            assert np.isneginf(rows["log_l_cold"]).sum() == 40
            assert "log_l_cold_second" not in rows.files
    assert (tmp_path / warm_checks.SPOT_ROWS_FILE).exists() == (short != "up front")
    assert not (tmp_path / warm_checks.SPOT_CASE_FILE).exists()
    assert json.loads((tmp_path / warm_checks.SPOT_CHECK_FILE).read_text()) == spot


def _flag_frozen(fn, where):
    """Wrap a stub evaluator: rows where ``where(U)`` report a freeze at dt_min, and are otherwise as ``fn`` gives."""

    def ev(U, Y, refs, active):
        L, Ynew, rnew, st = fn(U, Y, refs, active)
        fz = jnp.asarray(active, bool) & where(U)
        reason = jnp.where(fz, constants.TERM_DT_MIN_FROZEN, 1)
        return L, Ynew, rnew, _FrozenStats(st.acc, st.conv_ok, reason, jnp.zeros_like(L))

    return ev


def test_the_spot_check_fills_one_batch_with_posterior_rows(tmp_path):
    """A batch wider than the fewest rows is filled: the rows rejected at the cap first, the rest posterior rows."""
    wide = constants.SPOT_CHECK_POSTERIOR_ROWS + constants.SPOT_CHECK_REJECTED_ROWS + 50
    _spot_run(tmp_path, SPOT_Z, np.zeros(len(SPOT_Z)), capped=np.full((3, 3), 0.5))
    solved = []

    def cold(z):
        solved.append(len(z))
        return np.zeros(len(z)), np.zeros(len(z), bool)

    spot = _check(tmp_path, cold, n_batch=wide)
    assert (spot["posterior_rows"], spot["rejected_rows"]) == (wide - 3, 3)
    assert solved == [wide]


def test_a_row_frozen_in_the_spot_check_is_counted_and_the_rest_computed(tmp_path):
    """A column frozen at dt_min in the spot-check's cold solve is a row that does not certify, by its freeze alone
    (the stub certifies it otherwise), and is counted: the check still finishes, where a run's own chunk would stop.
    """
    pipe = _stub_pipe()
    plain = jax.jit(pipe._make_batch_eval("cold"))
    cold = jax.jit(_flag_frozen(plain, lambda U: jnp.abs(jax.nn.sigmoid(U[:, 1]) - 0.52) < 1e-9))
    # The last posterior row freezes, as does the rejected row; nine rows keep its share under the lost-row limit.
    z = np.vstack([SPOT_Z, SPOT_Z + 0.03, [[0.5, 0.52, 0.45]]])
    stuck = np.array([[0.5, 0.52, 0.5]])
    want, none = cold_log_l(pipe, plain, N_BATCH, np.vstack([z, stuck]))
    assert np.isfinite(want).all()
    assert not none.any()
    log_l, frozen = cold_log_l(pipe, cold, N_BATCH, np.vstack([z, stuck]))
    assert frozen.tolist() == [False] * (len(z) - 1) + [True, True]
    assert np.array_equal(log_l, np.where(frozen, -np.inf, want))
    _spot_run(tmp_path, z, want[: len(z)], capped=stuck)
    solve = partial(cold_log_l, pipe, cold, N_BATCH)
    spot = _check(tmp_path, solve, lambda _cap: solve)  # the frozen row is sent to the second solve, and freezes again
    assert spot["status"] == "done"
    assert (spot["rejected_rows"], spot["rejected_certified_cold"]) == (1, 0)
    lost = spot["posterior_not_certified_cold"]
    assert 0 < lost == spot["frozen_rows"] - 1 == spot["second_rows_sent"] == spot["second_frozen_rows"]
    with np.load(tmp_path / warm_checks.SPOT_ROWS_FILE) as rows:
        np.testing.assert_array_equal(rows["frozen_second"], rows["frozen"])
    assert spot["posterior_certified_cold"] == constants.SPOT_CHECK_POSTERIOR_ROWS - lost
    assert (spot["worst_shift_sigma"], spot["warnings"]) == (0.0, [])


@pytest.mark.parametrize("c_o", [0.5, np.nan])
def test_a_value_that_is_not_finite_in_any_posterior_row_fails_the_spot_check(tmp_path, c_o):
    """A row rejected in the run sits in the posterior at zero weight with log L -inf, and is never drawn: it passes.
    Its parameters still enter the posterior's sd, at zero weight, so a NaN there would fail sd > 0 and drop c_o from
    the judged parameters unseen; the check fails instead.
    """
    z = np.vstack([SPOT_Z, [[0.5, c_o, 0.5]]])
    log_l = np.r_[np.zeros(len(SPOT_Z)), -np.inf]
    _spot_run(tmp_path, z, log_l, names=("lnZ", "c_o", "p2"), log_w=log_l)
    spot = _check(tmp_path, lambda Z: (np.zeros(len(Z)), np.zeros(len(Z), bool)))
    if np.isfinite(c_o):
        assert (spot["status"], spot["posterior_rows"], spot["warnings"]) == ("done", 200, [])
    else:
        assert spot["status"] == "failed"
        assert "a weight or parameter is not finite in 1 posterior rows (first index 4)" in spot["error"]


@pytest.mark.parametrize("where", ["build", "solve"])
def test_a_second_solve_that_crashes_fails_the_check_and_keeps_the_first_solve(tmp_path, where):
    """The rows of the first cold solve are saved before the second build, so a crash in it leaves them whole."""
    _spot_run(tmp_path, SPOT_Z, np.zeros(len(SPOT_Z)))

    def again(_cap):
        if where == "build":
            raise RuntimeError("the second build broke")

        def solve(_Z):
            raise RuntimeError("the second solve broke")

        return solve

    spot = _check(tmp_path, lambda Z: (np.where(np.arange(len(Z)) < 40, -np.inf, 0.0), np.zeros(len(Z), bool)), again)
    assert spot == {"status": "failed", "error": f"RuntimeError: the second {where} broke"}
    with np.load(tmp_path / warm_checks.SPOT_ROWS_FILE) as rows:
        assert np.isneginf(rows["log_l_cold"]).sum() == 40
        assert "log_l_cold_second" not in rows.files
    with pytest.raises(warm_checks.WarmCheckError, match="crashed"):
        warm_checks.raise_if_failed({"spot_check": spot, "finished": True}, tmp_path)


@dataclass(frozen=True)
class _Cfg:
    vulcan_cfg_name: str


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "the run's config copy",
        "the variant as written",
        "the variant before it was loaded",
        "the observations",
        "the source",
        "the cap",
    ],
)
def test_the_second_build_differs_from_the_run_in_its_step_cap_and_floor_alone(tmp_path, monkeypatch, change):
    """The second build is refused before it is made when a case file is not the one the run solved with, or when its
    config differs from the run's copy beyond count_max and atol (here yconv_cri); after, when the config it
    loaded is not the one checked, when it did not take the cap, or when its target differs from the run's beyond its
    vulcan3 config's name and bytes: the observations, or the code state, which binds the data packaged under a
    repository's src/.
    """
    monkeypatch.chdir(Path(__file__).resolve().parents[1])  # case paths resolve against the working directory
    shutil.copy(SMOKE_CASE, tmp_path / provenance.CASE_FILE)
    inputs = provenance.case_inputs(SMOKE_CASE)
    (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps({"case_inputs": inputs}))
    if change == "the run's config copy":
        with (tmp_path / provenance.CASE_FILE).open("a") as f:
            f.write("# edited after the run\n")
    run = _stub_pipe()
    run.cfg, run.obs_depth, run.obs_sigma = _Cfg(SMOKE_CASE), np.ones(2), np.full(2, 2.0)
    run.target_manifest = {
        "config": {"vulcan_cfg_name": SMOKE_CASE},
        "case_inputs": inputs,
        "observations_sha256": "ab",
        "code": {"vulcan-retrieval": {"src_tree": "1", "src_diff": "a"}},
    }
    variant = tmp_path / warm_checks.SPOT_CASE_FILE
    second = _stub_pipe()
    second.fwd.chem.count_max = RUN_CAP if change == "the cap" else SECOND_CAP

    def given(_depth, _sigma):
        second.target_manifest = {
            "config": {"vulcan_cfg_name": str(variant)},
            "case_inputs": provenance.case_inputs(str(variant)),
            "observations_sha256": "cd" if change == "the observations" else "ab",
            "code": {"vulcan-retrieval": {"src_tree": "1", "src_diff": "b" if change == "the source" else "a"}},
        }

    second.set_observations = given
    yconv = 2 * provenance.case_config(SMOKE_CASE)[1]["yconv_cri"]
    if change == "the variant as written":
        write = provenance.write_case_variant
        monkeypatch.setattr(provenance, "write_case_variant", lambda n, d, **c: write(n, d, **c, yconv_cri=yconv))
    builds = []

    def build(cfg):
        builds.append(cfg)
        if change == "the variant before it was loaded":
            provenance.write_case_variant(str(variant), variant, yconv_cri=yconv)
        return second

    monkeypatch.setattr(P, "build_pipeline", build)
    make = partial(cold_log_l_at_cap, run, N_BATCH, tmp_path, SECOND_CAP)
    if change == "none":
        solve = make()
        assert solve.args[0] is second
        assert builds == [_Cfg(str(variant))]
        assert provenance.case_config(str(variant))[1] == {
            **provenance.case_config(SMOKE_CASE)[1],
            "count_max": SECOND_CAP,
            "atol": constants.SPOT_CHECK_SECOND_ATOL,
        }
        return
    want = {
        "the run's config copy": "is not the vulcan3 config the run in",
        "the variant as written": "differs from the run's copy in ['yconv_cri'], not in ['atol', 'count_max'] alone",
        "the variant before it was loaded": "changed between its check and the second build",
        "the observations": "differs from the run in ['observations_sha256'], beyond its vulcan3 config",
        "the source": "differs from the run in ['code.vulcan-retrieval.src_diff'], beyond its vulcan3 config",
        "the cap": f"has step cap {RUN_CAP}, not {SECOND_CAP}",
    }[change]
    with pytest.raises(RuntimeError, match=re.escape(want)):
        make()
    assert len(builds) == (0 if change in ("the run's config copy", "the variant as written") else 1)
    assert variant.exists() == (change != "the run's config copy")
