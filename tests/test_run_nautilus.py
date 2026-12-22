"""run_nautilus.make_loglike on a stub pipeline: every rejection class (T-P
window, count_max exhausted, stall-certified, non-finite) is log L = -inf and a
solve the solver certified at the cap is kept, so the stock sampler's evidence
is the zero-filled box integral (pinned against
the exact value on a 3-D Gaussian with three cut regions); with
anchors, each warm solve starts from the nearest certified column and only
certified columns become anchors. Padding and T-P-invalid rows are masked: a
short chunk's filler rows and its out-of-window rows reach the evaluator as
``active`` False. The first chunk's startup check refuses a run whose Kzz
decade is solver-cut or whose first chunk kept nothing; the real job path runs
end to end on the smoke case (slow). A resume across a changed target is refused. Last, the config refusals of
validate_config that a case's identity and options can hit.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import nautilus
import numpy as np
import pytest
from scipy.special import ndtr

jax.config.update("jax_enable_x64", True)

from retrieval_framework import config_schema as C
from retrieval_framework import constants
from retrieval_framework import pipeline as P
from retrieval_framework import provenance
from retrieval_framework import warm_checks
from retrieval_framework.anchors import Anchors
from retrieval_framework.run_nautilus import NautilusSettings, _check_resume, make_loglike, make_sampler, startup_check
from conftest import OMP_SET_BY_CALLER, SMOKE_CASE, case_config, write_smoke_variant

D, MU, SD, COUNT_MAX = 3, 0.5, 0.1, 50
# log Z of the stub likelihood over the unit box with its three cut regions
EXACT_LOGZ = math.log(ndtr(1.0) - ndtr(-5.0)) + math.log(ndtr(5.0) - ndtr(-1.5)) + math.log(ndtr(2.0) - ndtr(-5.0))


class _Stats(NamedTuple):
    acc: jnp.ndarray
    conv_ok: jnp.ndarray

    @property
    def reason(self):
        return jnp.zeros_like(self.acc)

    @property
    def last_delta(self):
        return jnp.zeros_like(self.acc, dtype=float)


def _masked(name, seen, active, L, acc, conv):
    """The pipeline's padding contract: an inactive row takes no step (acc 0,
    uncertified) and scores the reject sentinel. Records (name, active) per call.
    """
    if seen is not None:
        jax.debug.callback(lambda a: seen.append((name, np.asarray(a).tolist())), active, ordered=True)
    return (jnp.where(active, L, constants.REJECT_LOGL), jnp.where(active, acc, 0), active & conv)


def _stub_pipe(seen=None, start_ok=None):
    specs = [C.ParamSpec(f"p{i}", f"p{i}", "uniform", 0.0, 1.0, MU, "chem") for i in range(D)]
    theta_from_u, _ = P.make_uspace(specs, jnp.float64)

    def common(U):
        th = jax.vmap(theta_from_u)(U)
        L = jnp.sum(-0.5 * ((th - MU) / SD) ** 2 - math.log(SD * math.sqrt(2 * math.pi)), axis=1)
        conv = (th[:, 1] >= 0.35) & (th[:, 0] <= 0.6)  # stalled below p1 0.35
        # at the cap: exhausted above p0 = 0.6 (a cap exit never certifies),
        # certified AT the cap in (0.55, 0.6] (kept, as the solver says)
        acc = jnp.where((th[:, 0] > 0.6) | (conv & (th[:, 0] > 0.55)), COUNT_MAX, 10)
        return th, jnp.where(th[:, 2] > 0.7, -jnp.inf, L), acc, conv  # T-P window

    def refs_of(th):  # (lnZ, c_o, s_o): the pipeline's three-wide references
        return jnp.concatenate([th[:, :2], jnp.zeros((th.shape[0], 1))], axis=1)

    def cold(U, _Y, _refs, active):  # the column is a code of the point's own chemistry
        th, L, acc, conv = common(U)
        L, acc, conv = _masked("cold", seen, active, L, acc, conv)
        return L, (th[:, 0] + 1000 * th[:, 1])[:, None, None], refs_of(th), _Stats(acc, conv)

    def warm(U, Y, refs, active):  # hands back the column it started from; like the
        _, L, acc, conv = common(U)  # pipeline's, it floors L on a stalled/exhausted exit
        L, acc, conv = _masked("warm", seen, active, L, acc, conv)
        L = jnp.where(conv, L, constants.REJECT_LOGL)
        return L, Y, refs, _Stats(acc, conv)

    def make(mode):
        return cold if mode == "cold" else warm

    return SimpleNamespace(
        _make_batch_eval=make,
        n_dim=D,
        refs_of=refs_of,
        theta_from_u=theta_from_u,
        theta_batch=jax.vmap(theta_from_u),
        tp_valid_batch=jax.vmap(lambda u: theta_from_u(u)[2] <= 0.7),
        warm_start_ok_batch=start_ok or (lambda U, _Y, _refs: jnp.ones(U.shape[0], bool)),
        dtype=jnp.float64,
        n_chem_tp=2,
        y_baseline=jnp.zeros((1, 1)),
        fwd=SimpleNamespace(chem=SimpleNamespace(count_max=COUNT_MAX), chem_rtol=0.05, rt=SimpleNamespace(jit=jax.jit)),
    )


def test_rejection_classes(tmp_path):
    tally = {}
    like = make_loglike(_stub_pipe(), 64, tally, rejects=tmp_path / "rejected")
    z = np.array(
        [[0.5, 0.5, 0.5], [0.65, 0.5, 0.5], [0.5, 0.3, 0.5], [0.5, 0.5, 0.75], [0.58, 0.5, 0.5]]
    )  # the last certifies at the cap
    L = like(z)  # 5 rows through one padded chunk of 64
    assert np.all(np.isfinite(L[[0, 4]]))
    assert np.all(np.isneginf(L[1:4]))
    assert {k: tally[k] for k in ("n_eval", "tp_out", "exhausted", "stalled", "nonfinite")} == {
        "n_eval": 5,
        "tp_out": 1,
        "exhausted": 1,
        "stalled": 1,
        "nonfinite": 0,
    }
    # the rejected draws are kept with their class: exhausted, stalled, T-P out (a
    # T-P-out row is masked, so its lane took no step)
    with np.load(tmp_path / "rejected" / "rejected_00000.npz") as d:
        assert np.array_equal(d["z"], z[1:4])
        assert d["cls"].tolist() == [1, 2, 0]
        assert d["acc"].tolist() == [COUNT_MAX, 10, 0]
        assert int(d["warm"]) == 0
    like(z[:1])  # a chunk with nothing rejected writes nothing
    assert sorted(p.name for p in (tmp_path / "rejected").iterdir()) == ["rejected_00000.npz"]


def test_sampler_is_stock_nautilus_with_default_relu_networks(tmp_path):
    """run_nautilus builds a STOCK nautilus.Sampler (PyPI 1.0.6, not the former
    SiLU / spread_batch fork) with nautilus's default networks, discards the
    exploration phase, and on the stub pipeline gets the exact zero-filled evidence;
    its checkpoint resumes.
    """
    assert nautilus.__version__ == "1.0.6"
    assert not hasattr(nautilus.Sampler, "add_samples_spread")
    like = make_loglike(_stub_pipe(), 64, {})
    f = tmp_path / "ckpt.hdf5"
    settings = NautilusSettings(n_live=300, n_update=150, n_batch=64, n_eff=2000, warm=False, seed=0)
    s = make_sampler(like, D, settings, filepath=str(f))
    assert type(s) is nautilus.Sampler
    assert s.n_networks == constants.N_NETWORKS == 4
    assert s.neural_network_kwargs == {}
    assert constants.DISCARD_EXPLORATION is True
    s.run(f_live=constants.F_LIVE, n_eff=2000, discard_exploration=constants.DISCARD_EXPLORATION, verbose=False)
    assert s.n_eff >= 2000
    assert abs(s.log_z - EXACT_LOGZ) < 0.05
    r = make_sampler(like, D, settings, filepath=str(f), resume=True)
    assert r.n_like == s.n_like
    assert r.explored
    assert abs(r.log_z - s.log_z) < 1e-12


def test_warm_starts_from_the_nearest_certified_column(tmp_path):
    rng = np.random.default_rng(0)
    anchors, tally = Anchors(tmp_path, 2), {}
    like = make_loglike(_stub_pipe(), 16, tally, anchors, tmp_path / "batches.jsonl")
    z1 = rng.uniform(0.02, 0.98, (16, D))
    L1 = like(z1)  # no anchors yet: cold
    assert len(anchors) == np.isfinite(L1).sum() > 0
    assert tally["n_cold"] == 16
    z_a, code_a = anchors.z.copy(), anchors.columns(np.arange(len(anchors)))[0][:, 0, 0]
    z2 = rng.uniform(0.02, 0.98, (16, D))
    L2 = like(z2)  # warm from the first batch's anchors
    new = np.arange(len(z_a), len(anchors))
    assert tally["n_warm"] == 16
    assert len(new) == np.isfinite(L2).sum()
    # a stalled warm exit is tallied as stalled, not as a non-finite forward
    z = np.concatenate([z1, z2])  # theta = z on the unit box
    live = (z[:, 2] <= 0.7) & (z[:, 0] <= 0.6)
    assert (live & (z[:, 1] < 0.35))[16:].any()
    assert tally["stalled"] == (live & (z[:, 1] < 0.35)).sum()
    assert tally["nonfinite"] == 0
    want = code_a[((anchors.z[new, None, :] - z_a[None]) ** 2).sum(-1).argmin(1)]
    assert np.array_equal(anchors.columns(new)[0][:, 0, 0], want)
    assert len(Anchors(tmp_path, 2)) == len(anchors)  # reloads on resume
    np.savez(tmp_path / "anchors_999999.npz", z=np.zeros((1, 2)), Y=np.zeros((1, 2, 2)), refs=np.zeros((1, 2)))
    with pytest.raises(ValueError, match="references are 2 wide, not 3"):  # another layout is refused, not padded
        Anchors(tmp_path, 2)
    rows = [json.loads(r) for r in (tmp_path / "batches.jsonl").read_text().splitlines()]
    assert [(r["mode"], len(r["acc"])) for r in rows] == [("cold", 16), ("warm", 16)]


def test_a_warm_start_takes_the_nearest_anchor_whose_start_is_physical(tmp_path):
    """The stub's start is physical only from a column whose second reference is not below the draw's own (as the
    engine refuses a start that is no physical column): each warm row starts from the nearest such anchor
    among the nearest ``WARM_START_TRIES``, a row with none keeps its nearest, and both are counted.
    """
    rng = np.random.default_rng(3)

    def start_ok(U, _Y, refs):
        return refs[:, 1] >= jax.nn.sigmoid(U[:, 1])  # theta = z on the unit box

    anchors, tally = Anchors(tmp_path, 2), {}
    like = make_loglike(_stub_pipe(start_ok=start_ok), 64, tally, anchors)
    like(rng.uniform(0.02, 0.98, (64, D)))  # cold: the anchors
    z_a, code_a = anchors.z.copy(), anchors.columns(np.arange(len(anchors)))[0][:, 0, 0]
    assert len(z_a) > constants.WARM_START_TRIES
    z2 = rng.uniform(0.02, 0.98, (64, D))
    L2 = like(z2)
    order = np.argsort(((z2[:, None, :2] - z_a[None]) ** 2).sum(-1), axis=1, kind="stable")[
        :, : constants.WARM_START_TRIES
    ]
    fits = z_a[order][:, :, 1] >= z2[:, 1][:, None]
    rank = np.where(fits.any(1), fits.argmax(1), 0)
    in_window = z2[:, 2] <= 0.7
    assert tally["warm_start_moved"] == (in_window & (rank > 0)).sum() > 0
    assert tally["warm_start_none"] == (in_window & ~fits.any(1)).sum() > 0
    alive = np.isfinite(L2)
    assert (alive & (rank > 0)).any()
    used = anchors.columns(np.arange(len(z_a), len(anchors)))[0][:, 0, 0]  # the stub's warm solve returns its start
    assert np.array_equal(used, code_a[order[np.arange(64), rank]][alive])


def test_the_warm_start_guard_counts_warm_rows_and_warns_only_past_its_limit(tmp_path, caplog):
    """The tally counts the in-window warm rows; the no-start guard warns only past its limit, where it ends the run
    (``raise_if_failed``), and is named as skipped when it cannot be computed. A cold step-cap count, which a run's
    first chunks draw from the whole prior rather than near the posterior, is neither tallied nor guarded, and an
    older tally that holds one is read.
    """
    rng = np.random.default_rng(3)
    tally = {}
    like = make_loglike(_stub_pipe(), 64, tally, Anchors(tmp_path, 2))
    like(rng.uniform(0.02, 0.98, (64, D)))
    z = rng.uniform(0.02, 0.98, (64, D))
    like(z)
    assert tally["warm_in_window"] == (z[:, 2] <= 0.7).sum()  # theta = z on the unit box
    assert not {"cold_in_window", "warm_exhausted", "cold_exhausted"} & tally.keys()

    old = {"warm_in_window": 1000, "cold_in_window": 500, "warm_exhausted": 103, "cold_exhausted": 26}
    with caplog.at_level("WARNING", logger="retrieval"):
        quiet = warm_checks.guards({**old, "warm_start_none": 5})  # 0.5 %: at the limit
        assert not caplog.records
        loud = warm_checks.guards({**old, "warm_start_none": 6})
    assert (quiet["warnings"], quiet["skipped"]) == ([], [])
    assert quiet["warm_start_none_frac"] == pytest.approx(0.005)
    assert [w.split()[0] for w in loud["warnings"]] == ["0.60%"]
    assert len(caplog.records) == 1
    assert warm_checks.guards({})["skipped"] == ["no-start guard: no in-window warm row"]
    crashed = {"status": "failed", "error": "ValueError: x"}
    no_time = {"status": "skipped", "reason": "it needs about 900 s"}
    warm_checks.raise_if_failed({"warm_start_guards": quiet, "finished": True}, tmp_path)
    for finished in (True, False):
        with pytest.raises(warm_checks.WarmCheckError, match=r"0\.60% of the in-window warm rows"):
            warm_checks.raise_if_failed({"warm_start_guards": loud, "finished": finished}, tmp_path)
        with pytest.raises(warm_checks.WarmCheckError, match="crashed: ValueError: x"):
            warm_checks.raise_if_failed(
                {"warm_start_guards": quiet, "spot_check": crashed, "finished": finished}, tmp_path
            )
    # a check with no time is an error only for a finished run: a run the governor stopped is resumed anyway
    warm_checks.raise_if_failed({"warm_start_guards": quiet, "spot_check": no_time, "finished": False}, tmp_path)
    with pytest.raises(warm_checks.WarmCheckError, match="skipped: it needs about 900 s"):
        warm_checks.raise_if_failed({"warm_start_guards": quiet, "spot_check": no_time, "finished": True}, tmp_path)


@pytest.mark.parametrize("n_anchors", [1, 7, 8, 9, 40])
def test_the_start_search_is_the_stable_order_of_distance(tmp_path, n_anchors):
    """``nearest`` is a stable sort by distance (a tie to the older anchor, at the k-th place too), and
    ``nearest_physical`` takes the first candidate whose start passes, searches only active rows and ends once every
    active row has one.
    """
    k = constants.WARM_START_TRIES
    rng = np.random.default_rng(n_anchors)
    anchors = Anchors(tmp_path, 1)
    grid = np.arange(1, 17) / 16.0  # exact binary distances, so ties are exact
    z = rng.choice(grid, (n_anchors, 1))
    anchors.add(z, np.arange(n_anchors, dtype=float)[:, None, None], np.zeros((n_anchors, 3)))
    zq = np.array([[0.5], [0.25], [0.75], [0.5], [0.875]])
    d2 = (zq - z.T) ** 2
    want = np.argsort(d2, axis=1, kind="stable")[:, :k]
    idx, dist = anchors.nearest(zq, k)
    assert np.array_equal(idx, want)
    assert np.array_equal(dist, np.sqrt(np.take_along_axis(d2, want, axis=1)))
    # A case where the nearest anchors are newer and the k-th place is a tie with the oldest.
    tie = Anchors(tmp_path / "tie", 1)
    zt = np.array([[0.875], [0.125], [0.375], [0.5625], [0.25], [0.4375], [0.5], [0.625], [0.75]])
    tie.add(zt, np.zeros((9, 1, 1)), np.zeros((9, 3)))
    assert tie.nearest(np.array([[0.5]]), 8)[0][0, -1] == 0  # 0.875 and 0.125 tie; the older one is kept

    passes = rng.random(n_anchors) < 0.3  # a start passes from these anchors only
    active = np.array([True, True, False, True, True])
    widths = []

    def ok(_Y, _refs):
        widths.append(len(_Y))
        return passes[_Y[:, 0, 0].astype(int)]

    got, gdist, rank = anchors.nearest_physical(zq, ok, k, active)
    hit = passes[want]
    first = np.where(hit.any(1), hit.argmax(1), -1)
    want_rank = np.where(active, first, 0)
    assert np.array_equal(rank, want_rank)
    assert np.array_equal(got, want[np.arange(len(zq)), np.maximum(want_rank, 0)])
    assert np.array_equal(gdist, dist[np.arange(len(zq)), np.maximum(want_rank, 0)])
    # One call per candidate place, until the last active row has its start (or the candidates run out).
    last = want.shape[1] if (want_rank[active] < 0).any() else want_rank[active].max() + 1
    assert widths == [len(zq)] * last


def test_the_tree_search_is_the_brute_force_search_bit_for_bit(tmp_path):
    """The k-d tree only shortlists: index and distance equal an exhaustive search's, with duplicate keys (a batch
    added twice after a resume), queries on an anchor, and k-th place ties.
    """
    k = constants.WARM_START_TRIES
    rng = np.random.default_rng(7)
    base = rng.uniform(0.0, 1.0, (3000, 8))
    z = np.concatenate([base, base[:500], np.repeat(base[500:510], 40, axis=0)])
    anchors = Anchors(tmp_path, 8)
    anchors.add(z, np.zeros((len(z), 1, 1)), np.zeros((len(z), 3)))
    zq = np.concatenate([rng.uniform(0.0, 1.0, (200, 8)), base[:20], base[500:510]])
    d2 = ((zq[:, None, :] - z[None]) ** 2).sum(-1)
    want = np.argsort(d2, axis=1, kind="stable")[:, :k]
    idx, dist = anchors.nearest(zq, k)
    assert np.array_equal(idx, want)
    assert np.array_equal(dist, np.sqrt(np.take_along_axis(d2, want, axis=1)))


def test_a_chunk_far_slower_than_the_runs_best_is_reported(tmp_path, caplog):
    """Seconds per solver iteration against the run's best of the mode, carried over a resume; a first chunk is not
    judged (it also pays the compile), and the report is a log line and a count, never a rejection.
    """
    from retrieval_framework.run_nautilus import _ChunkLogs, _iteration_seconds

    acc = np.array([2001, 400, 0, 900])
    best = 410.0 / 2001
    assert _iteration_seconds(410.0, acc, 4) == pytest.approx(best)
    assert _iteration_seconds(10.0, np.full(4, 300), 2) == pytest.approx(10.0 / 600)  # two lanes, refilled
    assert _iteration_seconds(5.0, np.zeros(4, int), 4) is None  # no row was solved
    batch_log = tmp_path / "batches.jsonl"
    batch_log.write_text(json.dumps({"t": 410.0, "mode": "warm", "acc": acc.tolist()}) + "\n")
    tally = {}
    logs = _ChunkLogs(tally, batch_log, None, None, lanes=4)
    with caplog.at_level("WARNING", logger="retrieval"):
        logs._report_if_slow("warm", 8.0 * best)  # this process's first warm chunk
        logs._report_if_slow("warm", 2.5 * best)  # as far apart as chunks of a loaded run get
        assert "slow_chunks" not in tally
        assert not caplog.records
        logs._report_if_slow("warm", 8.0 * best)
    assert tally == {"slow_chunks": 1}
    assert "8.0 times this run's best" in caplog.text
    assert _ChunkLogs({}, batch_log, None, None).best == {}  # no lane count: nothing is judged


class _FrozenStats(NamedTuple):
    acc: jnp.ndarray
    conv_ok: jnp.ndarray
    reason: jnp.ndarray
    last_delta: jnp.ndarray
    nuis: None = None


def _freezing(fn, where):
    """Wrap a stub evaluator: rows where ``where(theta)`` holds freeze at dt_min, uncertified at the reject sentinel."""

    def ev(U, Y, refs, active):
        L, Ynew, rnew, st = fn(U, Y, refs, active)
        fz = jnp.asarray(active, bool) & where(U)
        return (
            jnp.where(fz, constants.REJECT_LOGL, L),
            Ynew,
            rnew,
            _FrozenStats(
                jnp.where(fz, 7, st.acc),
                st.conv_ok & ~fz,
                jnp.where(fz, constants.TERM_DT_MIN_FROZEN, 1),
                jnp.where(fz, 0.3, 0.0),
            ),
        )

    return ev


def _hot(U):
    return U[:, 1] > 0.0  # theta p1 > 0.5


def _never(U):
    return jnp.zeros(U.shape[0], bool)


def test_a_frozen_warm_draw_is_re_solved_cold(tmp_path):
    """A warm column frozen at dt_min is re-solved cold, alone, and counted; a cold freeze still stops the run."""
    from vulcan_forward import vulcan_chem  # noqa: F401  # before vulcan3

    import vulcan3

    rng = np.random.default_rng(1)
    seen = []
    stub = _stub_pipe(seen)
    cold, warm = stub._make_batch_eval("cold"), stub._make_batch_eval("warm")
    stub._make_batch_eval = lambda mode: _freezing(cold, _never) if mode == "cold" else _freezing(warm, _hot)
    anchors, tally = Anchors(tmp_path, 2), {}
    like = make_loglike(stub, 16, tally, anchors, tmp_path / "batches.jsonl")
    like(rng.uniform(0.02, 0.98, (16, D)))
    n_a = len(anchors)
    z2 = rng.uniform(0.02, 0.98, (16, D))
    seen.clear()
    L2 = like(z2)
    fz = (z2[:, 1] > 0.5) & (z2[:, 2] <= 0.7)
    assert 0 < fz.sum() < 16
    assert [name for name, _ in seen] == ["warm", "cold"]
    assert seen[1][1] == fz.tolist()  # only the frozen rows take the cold solve
    assert tally["warm_frozen_resolved_cold"] == fz.sum()
    want = make_loglike(_stub_pipe(), 16, {})(z2)
    assert np.array_equal(L2, want)  # the frozen rows take the cold verdict, the others keep the warm one
    alive = np.isfinite(L2)
    assert (alive & fz).any()
    assert (alive & ~fz).any()
    Yn, rn = anchors.columns(np.arange(n_a, len(anchors)))
    own = z2[alive][:, 0] + 1000 * z2[alive][:, 1]
    f = fz[alive]
    assert np.allclose(Yn[f, 0, 0], own[f])  # its own cold column and references, not the anchor's
    assert np.allclose(rn[f], np.c_[z2[alive][f, :2], np.zeros(f.sum())])
    assert not np.isclose(Yn[~f, 0, 0], own[~f]).any()
    acc = np.array(json.loads((tmp_path / "batches.jsonl").read_text().splitlines()[-1])["acc"])
    assert (acc != 7).all()  # the frozen rows log the cold step count, not the warm one

    stub._make_batch_eval = lambda mode: _freezing(cold, _hot) if mode == "cold" else _freezing(warm, _hot)
    like = make_loglike(stub, 16, {}, anchors)
    with pytest.raises(vulcan3.DtMinFrozenError, match="froze at dt_min"):
        like(z2)


def test_startup_check_refuses_a_solver_cut_decade_and_an_empty_first_chunk():
    """A decade with constants.STARTUP_MIN_DRAWS in-window draws and none kept refuses the
    run, naming it; one kept draw passes it; a sparse decade is reported as too few
    to judge, never refused; out-of-window draws do not count; nothing kept refuses.
    """
    n = constants.STARTUP_MIN_DRAWS
    lk = np.r_[np.full(n, 6.5), np.full(n, 8.5), np.full(n - 1, 12.5), np.full(5, 7.5)]
    win = np.r_[np.ones(3 * n - 1, bool), np.zeros(5, bool)]
    kept = np.r_[np.zeros(n, bool), np.ones(n, bool), np.zeros(n + 4, bool)]
    with pytest.raises(RuntimeError, match=r"Kzz \[6, 7\)"):
        startup_check(lk, win, kept, {})
    kept[0] = True
    lines = startup_check(lk, win, kept, {})
    assert [ln.split(":", 1)[1] for ln in lines] == [
        f" log10 Kzz [6, 7): {n} in window, 1 kept",
        f" log10 Kzz [8, 9): {n} in window, {n} kept",
        f" log10 Kzz [12, 13): {n - 1} in window, 0 kept (too few to judge)",
    ]
    with pytest.raises(RuntimeError, match=r"no draw of the first chunk was kept .*7 exhausted"):
        startup_check(lk, win, np.zeros_like(kept), {"exhausted": 7})


@pytest.mark.slow
def test_run_nautilus_runs_the_smoke_case_end_to_end_and_resumes(tmp_path, monkeypatch):
    """The real job path on the CPU, each call in its own process as on NAS (the
    smoke case on a short sampler budget): the startup check on the first cold chunk,
    warm chunks after it, the return without a posterior when the budget ends, the
    refusal of a fresh run over an existing one, --resume continuing it, and the refusal of a --resume after the
    vulcan3 config was edited.
    """
    repo = Path(__file__).resolve().parents[1]
    case = provenance.write_case_variant(SMOKE_CASE, tmp_path / "W39b_short.yaml", count_max=2000)
    spec = write_smoke_variant(  # one draw per lane, short caps
        tmp_path / "smoke_main.yaml",
        sampler={"n_live": 16, "n_batch": 8},
        config={"cold_lanes": 8, "vulcan_cfg_name": str(case)},
    )
    job = (
        "import sys, nautilus\n"
        "run = nautilus.Sampler.run\n"
        # n_like_max counts the whole run, resumes included: 32 more per call
        "nautilus.Sampler.run = lambda self, **kw: run(self, n_like_max=self.n_like + 32, **kw)\n"
        "from retrieval_framework.run_nautilus import main\n"
        "main(sys.argv[1:])\n"
    )

    # one compile cache for the calls: the resume reuses the first call's programs
    env = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax_cache")}
    if not OMP_SET_BY_CALLER:
        del env["OMP_NUM_THREADS"]  # the job starts as a job does; one thread was the test session's own default

    def main(*args):
        return subprocess.run(
            [sys.executable, "-c", job, str(spec), *args],
            cwd=repo,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    r = main()
    assert r.returncode == 0, r.stderr[-3000:]
    out = tmp_path / "output" / "smoke_main_nautilus"
    rows = [json.loads(r) for r in (out / "batches.jsonl").read_text().splitlines()]
    assert rows[0]["mode"] == "cold"
    assert rows[-1]["mode"] == "warm"
    assert "startup: log10 Kzz" in (out / "run.log").read_text()
    assert (out / "nautilus_checkpoint.hdf5").exists()
    assert not (out / "nautilus_posterior.npz").exists()
    r = main()
    assert r.returncode != 0
    assert "FileExistsError" in r.stderr
    assert "--resume" in r.stderr
    n0 = json.loads((out / "nautilus_tally.json").read_text())["n_eval"]
    r = main("--resume")
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads((out / "nautilus_tally.json").read_text())["n_eval"] > n0
    # the run keeps its vulcan3 config, its manifest binds it, and the report's guard passes on the real directory
    assert (out / provenance.CASE_FILE).read_bytes() == case.read_bytes()
    monkeypatch.chdir(repo)
    assert json.loads((out / provenance.MANIFEST_FILE).read_text())["case_inputs"] == provenance.case_inputs(str(case))
    provenance.check_case_file(out, str(case))
    # a vulcan3 config edited between jobs is another target: the resume is refused before the run writes anything
    provenance.write_case_variant(SMOKE_CASE, case, count_max=1999)
    r = main("--resume")
    assert r.returncode != 0
    assert "resume refused" in r.stderr
    assert "count_max: 2000" in (out / provenance.CASE_FILE).read_text()


VALID = {
    "rp_cm": 1.0,
    "rstar_cm": 10.0,
    "p_ref_bar": 1.0e-3,
    "art_pbtm_bar": 7.0,
    "cold_lanes": 8,
}


@pytest.mark.parametrize(
    ("over", "msg"),
    [
        ({"cold_lanes": 0}, "cold_lanes"),  # every batch runs on the lane queue
        ({"tp_gravity_cgs": 0.0}, "finite and positive"),
        ({"p_ref_bar": -1.0e-3}, "finite and positive"),
        ({"rstar_cm": float("nan")}, "finite and positive"),
        ({"molecules": ("H2O", "CO2")}, "needs core absorbers"),  # the engine's refusal, raised at validation
        ({"nu_max": 12000.0}, "supported band"),
        ({"cold_lanes": -1}, "cold_lanes"),
        ({"cold_refill_chunk": 0}, "cold_refill_chunk"),
        ({"case": {"use_condense": True}}, "use_condense"),  # "case": a copy of the vulcan3 config with these values
        ({"tp_deep_param": "T_1bar", "tp_infer_Tint": True}, "tp_deep_param"),
        ({"tp_deep_p_bar": 0.0, "tp_infer_Tint": True, "tp_deep_param": "T1bar"}, "tp_deep_p_bar"),
        ({"cloud_model": "patchy"}, "cloud_model"),
        ({"cloud_model": "mie"}, None),  # one condensate's Mie extinction
        ({"cloud_model": "powerlaw_mie"}, None),  # the power law and the condensate together
        ({"cloud_model": "powerlaw_mie", "prior_log10r_mie": (-4.0, 1.0)}, "prior_log10r_mie"),
        ({"cloud_model": "mie", "mie_species": "SiO2"}, "mie_species"),  # the name states the polymorph
        ({"cloud_model": "mie", "mie_species": None}, r"\['mie_species'\] unset"),
        ({"cloud_model": "mie", "mie_ln_sigma": 0.0}, "mie_ln_sigma"),
        ({"cloud_model": "mie", "mie_ln_sigma": float("inf")}, "mie_ln_sigma"),  # the engine builds none this wide
        ({"cloud_model": "mie", "prior_log10r_mie": (-4.0, 1.0)}, "prior_log10r_mie"),  # outside the tables
        ({"infer_lnM": True, "prior_lnM_sigma": 0.0}, "prior_lnM_sigma"),
        ({"case": {"network": None}}, r"does not state \['network'\]"),  # the vulcan3 config names the network
        ({"case": {"count_max": None, "nz": None}}, r"does not state \['nz', 'count_max'\]"),
        ({"art_pbtm_bar": None}, "art_pbtm_bar"),  # nor an RT bottom
        ({"art_pbtm_bar": 0.0}, "finite and positive"),
        ({"rt_integration": "midpoint"}, "rt_integration"),
        # it scales the injected noise
        ({"truth_noise_inflation": -2.0, "generate_synthetic_data": True}, "truth_noise_inflation"),
        ({"truth_noise_inflation": float("nan"), "generate_synthetic_data": True}, "truth_noise_inflation"),
        ({"obs_dir": Path("data")}, "obs_products"),  # a data source names both
        # a name read twice would put every bin of it in the likelihood twice
        (
            {"obs_dir": Path("data"), "obs_products": {"A": ("a.csv",)}, "combo": ("A", "A"), "offset_reference": "A"},
            "combo=.*names a group twice",
        ),
        (
            {
                "obs_dir": Path("data"),
                "obs_products": {"A": ("a.csv", "a.csv")},
                "combo": ("A",),
                "offset_reference": "A",
            },
            r"obs_products\['A'\].*names a file twice",
        ),
        ({"report_kzz_ceiling_x": 0.0}, "report_kzz_ceiling_x"),
        ({"cloud_model": "none"}, None),  # a clear atmosphere
        ({"vulcan_cfg_name": None}, r"\['vulcan_cfg_name'\] unset"),  # no default planet
        ({"prior_lnZ": None, "seed": None}, r"\['prior_lnZ', 'seed'\] unset"),  # nor a case's prior or seed
        ({"prior_T1bar": None, "tp_infer_Tint": True, "tp_deep_param": "T1bar"}, r"\['prior_T1bar'\] unset"),
        ({"baseline_metallicity_solar": 3.0}, "disagrees with the case file's O/H, 9.999 x solar"),
        ({"case": {"ini_mix": "const_mix"}}, "ini_mix"),  # the report's C/O and metallicity need EQ
        ({"rp_cm": None}, "rp_cm"),
        ({"rstar_cm": None}, "rstar_cm"),
        ({"integrate_nuisance": True, "infer_offsets": False, "infer_noise_inflation": False}, "integrate_nuisance"),
        # accepted: condensation with its explicit opt-in, and every optional model choice
        ({"case": {"use_condense": True}, "allow_condense_inference": True}, None),
        (
            {
                "tp_infer_Tint": True,
                "tp_deep_param": "T1bar",
                "infer_s_o": True,
                "infer_lnM": True,
                "cloud_model": "deck",
            },
            None,
        ),
    ],
)
def test_validate_config_refusals(over, msg, tmp_path):
    """The refusals a spec can hit (msg None: accepted), the repository's fail-fast list among them."""
    over = dict(over)
    if "case" in over:
        variant = provenance.write_case_variant(SMOKE_CASE, tmp_path / "case.yaml", **over.pop("case"))
        over["vulcan_cfg_name"] = str(variant)
    cfg = case_config(**{**VALID, **over})
    if msg is None:
        C.validate_config(cfg)
    else:
        with pytest.raises(ValueError, match=msg):
            C.validate_config(cfg)


def test_resume_refuses_a_changed_target(tmp_path):
    """A checkpoint continues only with its own target string; an absent identity file is refused too. The refusal
    names the manifest keys that differ from the run's target_manifest.json (a tuple and its JSON list are the same
    value) and whether the sampler settings differ.
    """
    digest = tmp_path / "target_digest.txt"
    manifest = {
        "manifest_version": 13,
        "code": {},
        "config": {"prior_Tirr": (800.0, 2600.0)},
        "versions": {"platform": "a"},
    }
    with pytest.raises(RuntimeError, match="absent"):
        _check_resume(digest, "abc|warm|n_batch=8", "ckpt.hdf5", manifest)
    digest.write_text("abc|warm|n_batch=8\n")
    _check_resume(digest, "abc|warm|n_batch=8", "ckpt.hdf5", manifest)
    for changed in ("xyz|warm|n_batch=8", "abc|cold|n_batch=8", "abc|warm|n_batch=16"):
        with pytest.raises(RuntimeError, match="resume refused"):
            _check_resume(digest, changed, "ckpt.hdf5", manifest)
    (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps({**manifest, "versions": {"platform": "b"}}))
    with pytest.raises(RuntimeError, match=r"differs in versions\.platform\. Restore"):
        _check_resume(digest, "xyz|warm|n_batch=8", "ckpt.hdf5", manifest)
    with pytest.raises(RuntimeError, match=r"differs in versions\.platform; the start policy or sampler settings"):
        _check_resume(digest, "xyz|cold|n_batch=8", "ckpt.hdf5", manifest)
