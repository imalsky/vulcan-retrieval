"""The integrated nuisances (cfg.integrate_nuisance, nuisance.make_nuisance_marginal):
the marginal likelihood equals a brute-force integral of the sampled model over the
offsets and the inflation(s) in every mode, tails included; the conditional draws
have the brute-force posterior's moments; the layout drops exactly the five
nuisance parameters; and run_nautilus logs each certified row's statistics and joins
them back to the posterior by (z, log L). Last, on the real smoke pipeline (slow), the
batched evaluator's log L is the marginal of its own spectrum.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

from retrieval_framework import config_schema as C
from retrieval_framework import constants
from retrieval_framework import pipeline as P
from retrieval_framework.nuisance import make_nuisance_marginal
from retrieval_framework.nuisance import nuisance_posterior
from retrieval_framework.run_nautilus import make_loglike
from conftest import case_config

GROUPS = ["NIRISS", "G395H_NRS1", "G395H_NRS2"]
SIZES = (91, 30, 29)  # the WASP-39b case's bins per group
BASE = case_config(
    molecules=("H2O",),
    infer_noise_inflation=True,
    noise_inflation_per_group=True,
    integrate_nuisance=True,
    cold_lanes=8,
)


def _data(case, rng):
    grp = np.repeat(GROUPS, SIZES)
    s0 = rng.uniform(80e-6, 300e-6, grp.size)
    if case == "realistic":  # inflated noise, offsets inside the prior
        r = 1.3 * s0 * rng.standard_normal(grp.size) + np.select(
            [grp == GROUPS[1], grp == GROUPS[2]], [150e-6, -60e-6], 0.0
        )
    else:  # overfit (b on its floor), an offset past its edge
        r = 0.3 * s0 * rng.standard_normal(grp.size) - 950e-6 * (grp == GROUPS[1])
    mu = np.full(grp.size, 0.02)
    return grp, s0, mu + r, mu


def test_a_single_row_chunk_draws_like_any_other():
    """A posterior whose row count leaves one row in the last chunk reaches ``draw`` with n = 1, where scipy's
    truncnorm returns a scalar for one-element arguments.
    """
    grp, s0, d, mu = _data("realistic", np.random.default_rng(0))
    nm = make_nuisance_marginal(BASE, GROUPS, grp)
    st = np.asarray(nm.stats(jnp.asarray(mu), jnp.asarray(d), jnp.asarray(s0)))
    one = nm.draw(st[None], s0, np.random.default_rng(1))
    assert one.shape == (1, len(nm.names))
    assert np.all(np.isfinite(one))


def test_one_group_with_offsets_and_no_inflation_posts_an_empty_block(tmp_path):
    """The Kepler-12b survey shape (one group, infer_offsets on, no inflation) integrates nothing: the end-of-run
    posterior still gets its nuisance block, with no column, and ``apply`` leaves the model as it is.
    """
    cfg = replace(BASE, infer_noise_inflation=False, noise_inflation_per_group=False)
    grp = np.repeat(["PRISM"], 20)
    s0, mu = np.full(20, 1e-4), np.full(20, 0.02)
    nm = make_nuisance_marginal(cfg, ["PRISM"], grp)
    assert nm.names == []
    st = np.asarray(nm.stats(jnp.asarray(mu), jnp.asarray(mu + s0), jnp.asarray(s0)))
    (tmp_path / "nuisance").mkdir()
    z, L = np.array([[0.1, 0.2], [0.3, 0.4]]), np.array([-1.0, -2.0])
    np.savez(tmp_path / "nuisance" / "nuisance_00000.npz", z=z, log_l=L, stats=np.stack([st, st]))
    pipe = SimpleNamespace(nuisance=nm, obs_sigma=s0)
    (nu,) = nuisance_posterior(pipe, tmp_path / "nuisance", [(z, L)], np.random.default_rng(0))
    assert nu.shape == (2, 0)
    mu2, mult = nm.apply(mu[None], nu[:1])
    np.testing.assert_array_equal(mu2[0], mu)
    np.testing.assert_array_equal(mult[0], np.ones(20))


def _brute(cfg, grp, s0, d, mu, n_t=4001, n_o=8001):
    """Log of the sampled likelihood integrated over the offset and inflation priors
    on dense trapezoid grids, from the bins (no closed form).
    """
    infl, per = cfg.infer_noise_inflation, cfg.noise_inflation_per_group
    t = np.linspace(*np.log10(cfg.prior_noise_inflation), n_t) if infl else np.zeros(1)
    wt = np.full(t.size, 1.0 / max(t.size - 1, 1))
    wt[[0, -1]] *= 0.5 if infl else 1.0
    lo, hi = (v * constants.PPM for v in cfg.prior_offset_ppm)
    o = np.linspace(lo, hi, n_o)
    wo = np.full(n_o, (hi - lo) / (n_o - 1) / (hi - lo))
    wo[[0, -1]] *= 0.5
    per_g = []  # (G, n_t): each group integrated over o
    for k, g in enumerate(GROUPS):
        m = grp == g
        r, s = d[m] - mu[m], s0[m]
        rows = []
        for b in 10.0**t:
            if cfg.infer_offsets and k > 0:
                z = (r[None, :] - o[:, None]) / (s * b)
                ll = -0.5 * (z * z).sum(1) - np.log(s * b).sum() - 0.5 * r.size * np.log(2 * np.pi)
                rows.append(logsumexp(ll + np.log(wo)))
            else:
                z = r / (s * b)
                rows.append(-0.5 * (z * z).sum() - np.log(s * b).sum() - 0.5 * r.size * np.log(2 * np.pi))
        per_g.append(np.asarray(rows))
    per_g = np.asarray(per_g)
    if per or not infl:
        return float(sum(logsumexp(x + np.log(wt)) for x in per_g))
    return float(logsumexp(per_g.sum(0) + np.log(wt)))


@pytest.mark.parametrize("case", ["realistic", "edges"])
@pytest.mark.parametrize(
    "mode",
    [
        {},
        {"noise_inflation_per_group": False},
        {"infer_noise_inflation": False, "noise_inflation_per_group": False},
        {"infer_offsets": False},
    ],
)
def test_marginal_matches_brute_force(case, mode):
    cfg = replace(BASE, **mode)
    grp, s0, d, mu = _data(case, np.random.default_rng(0))
    nm = make_nuisance_marginal(cfg, GROUPS, grp)
    st = nm.stats(jnp.asarray(mu), jnp.asarray(d), jnp.asarray(s0))
    got = float(nm.log_marginal(st, jnp.asarray(s0)))
    tol = 1e-4 if case == "realistic" else 2e-3  # the floor case is the quadrature's worst
    assert abs(got - _brute(cfg, grp, s0, d, mu)) < tol


def test_layout_and_draws():
    grp, s0, d, mu = _data("realistic", np.random.default_rng(1))
    nm = make_nuisance_marginal(BASE, GROUPS, grp)
    assert nm.names == [
        "offset_G395H_NRS1",
        "offset_G395H_NRS2",
        "noise_inflation_NIRISS",
        "noise_inflation_G395H_NRS1",
        "noise_inflation_G395H_NRS2",
    ]
    sampled = [s.name for s in C.specs_from_config(replace(BASE, integrate_nuisance=False), GROUPS)]
    kept = [s.name for s in C.specs_from_config(BASE, GROUPS)]
    assert sampled == kept + nm.names  # exactly the five leave the layout
    # the draws against the brute-force conditional moments of NRS1's (o, b)
    st = np.asarray(nm.stats(jnp.asarray(mu), jnp.asarray(d), jnp.asarray(s0)))
    n = 40000
    dr = nm.draw(np.tile(st, (n, 1)), s0, np.random.default_rng(2))
    m = grp == GROUPS[1]
    r, s = d[m] - mu[m], s0[m]
    t = np.linspace(np.log10(0.5), np.log10(3.0), 1501)
    o = np.linspace(-800e-6, 800e-6, 4001)
    z = (r[None, None, :] - o[None, :, None]) / (s[None, None, :] * 10.0 ** t[:, None, None])
    ll = -0.5 * (z * z).sum(-1) - r.size * t[:, None] * np.log(10.0)
    p = np.exp(ll - ll.max())
    p /= p.sum()
    for j, x in (
        (0, np.broadcast_to(o[None, :] / constants.PPM, p.shape)),
        (3, np.broadcast_to(10.0 ** t[:, None], p.shape)),
    ):
        mean, sd = (p * x).sum(), np.sqrt((p * (x - (p * x).sum()) ** 2).sum())
        assert abs(dr[:, j].mean() - mean) < 4 * sd / np.sqrt(n)
        assert abs(dr[:, j].std() / sd - 1) < 0.03
    # apply: each bin gets its group's offset once and its group's inflation
    mu2, mult = nm.apply(mu[None], dr[:1])
    np.testing.assert_allclose(
        mu2[0] - mu, dr[0, 0] * constants.PPM * m + dr[0, 1] * constants.PPM * (grp == GROUPS[2])
    )
    np.testing.assert_allclose(mult[0], np.select([grp == g for g in GROUPS], dr[0, 2:]))


@pytest.mark.parametrize(
    ("over", "msg"),
    [
        (
            {"infer_offsets": False, "infer_noise_inflation": False, "noise_inflation_per_group": False},
            "nothing to integrate",
        ),
        ({"prior_noise_inflation": (0.0, 3.0)}, "0 < lo < hi"),
        ({"prior_offset_ppm": (800.0, -800.0)}, "prior_offset_ppm"),
    ],
)
def test_refusals(over, msg):
    with pytest.raises(ValueError, match=msg):
        C.validate_config(replace(BASE, **over))


class _Stats(NamedTuple):
    acc: Any
    conv_ok: Any
    nuis: Any

    @property
    def reason(self):
        return jnp.zeros_like(self.acc)

    @property
    def last_delta(self):
        return jnp.zeros_like(self.acc, dtype=float)


def test_run_logs_and_joins_the_statistics(tmp_path):
    """Certified rows' statistics are logged with the log L nautilus sees; the join
    takes the entry whose log L matches (a row logged twice after a resume), NaN on
    a rejected row, and raises on a finite row it cannot find.
    """

    def cold(U, Y, refs, _active):
        z = jax.nn.sigmoid(U)
        L = jnp.where(z[:, 0] < 0.5, -jnp.sum(z, axis=1), constants.REJECT_LOGL)
        st = jnp.stack([z[:, 0], 2 * z[:, 0]], axis=1)  # G = 1
        return L, Y, refs, _Stats(jnp.full(z.shape[0], 5), z[:, 0] < 0.5, st)

    nuis = SimpleNamespace(groups=["A"], names=["noise_inflation"], draw=lambda st, _sigma0, _rng: st[:, :1] * 10)
    pipe = SimpleNamespace(
        _make_batch_eval=lambda _mode: cold,
        n_dim=2,
        dtype=jnp.float64,
        theta_from_u=lambda u: u,
        theta_batch=lambda U: U,
        tp_valid_batch=lambda U: jnp.ones(U.shape[0], bool),
        warm_start_ok_batch=lambda U, _Y, _refs: jnp.ones(U.shape[0], bool),
        n_chem_tp=2,
        y_baseline=jnp.zeros((1, 1)),
        nuisance=nuis,
        obs_sigma=None,
        fwd=SimpleNamespace(chem=SimpleNamespace(count_max=10), chem_rtol=0.05, rt=SimpleNamespace(jit=jax.jit)),
    )
    like = make_loglike(pipe, 8, {}, nuisance=tmp_path / "nuisance")
    z = np.array([[0.2, 0.3], [0.7, 0.1], [0.4, 0.4]])
    L = like(z)
    assert np.isneginf(L[1])
    assert np.isfinite(L[[0, 2]]).all()
    with np.load(tmp_path / "nuisance" / "nuisance_00000.npz") as d:
        assert np.array_equal(d["z"], z[[0, 2]])
        assert np.array_equal(d["log_l"], L[[0, 2]])
    # a resume's replay logs row 0 again with another log L: the join takes the match
    np.savez(tmp_path / "nuisance" / "nuisance_00001.npz", z=z[:1], log_l=L[:1] - 1.0, stats=np.array([[9.0, 9.0]]))
    (nu,) = nuisance_posterior(pipe, tmp_path / "nuisance", [(z, L)], None)
    np.testing.assert_allclose(nu[[0, 2], 0], 10 * z[[0, 2], 0])
    assert np.isnan(nu[1]).all()
    with pytest.raises(RuntimeError, match="no logged nuisance statistics"):
        nuisance_posterior(pipe, tmp_path / "nuisance", [(z[:1] + 0.01, L[:1])], None)


@pytest.mark.slow
def test_smoke_pipeline_scores_the_marginal_of_its_own_spectrum():
    """Smoke (one group, no offsets) with one integrated inflation: the batched
    evaluator's log L is the marginal of the spectrum its RT produced, and that
    marginal is the brute-force integral of the sampled likelihood over b.
    """
    from conftest import build_smoke_pipe

    pipe = build_smoke_pipe(
        infer_noise_inflation=True,
        noise_inflation_per_group=False,
        integrate_nuisance=True,
        prior_noise_inflation=(0.5, 3.0),
    )
    assert pipe.nuisance.names == ["noise_inflation"]
    assert "noise_inflation" not in pipe.names
    U = pipe.sample_prior_u(jax.random.PRNGKey(0), 2)
    Y0, refs0 = P._blank_state(pipe, 2)
    L, Y, _, st = jax.jit(pipe._make_batch_eval("cold"))(U, Y0, refs0, np.ones(2, bool))
    keep = np.asarray(L) > constants.REJECT_BELOW
    assert keep.any()
    th = jax.vmap(pipe.theta_from_u)(U)
    mu = np.asarray(pipe.observed_depth_from_y_jit(Y, th))
    d, s0 = pipe.obs_depth, pipe.obs_sigma
    for i in np.flatnonzero(keep):
        np.testing.assert_allclose(
            np.asarray(st.nuis)[i],
            np.asarray(pipe.nuisance.stats(jnp.asarray(mu[i]), jnp.asarray(d), jnp.asarray(s0))),
            rtol=1e-10,
        )
        t = np.linspace(np.log10(0.5), np.log10(3.0), 20001)
        z = (d - mu[i])[None, :] / (s0[None, :] * 10.0 ** t[:, None])
        ll = -0.5 * (z * z).sum(1) - np.log(s0[None, :] * 10.0 ** t[:, None]).sum(1) - 0.5 * d.size * np.log(2 * np.pi)
        w = np.full(t.size, 1.0 / (t.size - 1))
        w[[0, -1]] *= 0.5
        assert abs(float(L[i]) - logsumexp(ll + np.log(w))) < 1e-4


def _correlation(grp, rng):
    """A shared-noise correlation inside each group: one common factor and a decay with bin distance."""
    k = np.arange(grp.size)
    load = rng.uniform(0.3, 0.8, grp.size)
    rho = np.outer(load, load) + 0.2 * np.exp(-np.abs(k[:, None] - k[None, :]) / 2.0)
    np.fill_diagonal(rho, 1.0)
    return np.where(grp[:, None] == grp[None, :], rho, 0.0)


@pytest.mark.parametrize("mode", ["offsets", "one_inflation", "per_group"])
def test_correlated_marginal_is_the_dense_normal_integrated_over_the_nuisances(mode):
    """The marginal with a correlation against scipy's dense multivariate normal at b^2 diag(s0) rho diag(s0),
    integrated over each offset by Gauss-Legendre and over b by the same trapezoid; the identity gives the diagonal.
    """
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(4)
    grp, s0, d, mu = _data("realistic", rng)
    rho = _correlation(grp, rng)
    cfg = replace(BASE, infer_noise_inflation=mode != "offsets", noise_inflation_per_group=mode == "per_group")

    def marginal(correlation):
        nm = make_nuisance_marginal(cfg, GROUPS, grp, correlation)
        return float(nm.log_marginal(nm.stats(jnp.asarray(mu), jnp.asarray(d), jnp.asarray(s0)), jnp.asarray(s0)))

    lo, hi = (v * constants.PPM for v in cfg.prior_offset_ppm)
    if mode == "offsets":
        b, wb = np.ones(1), np.ones(1)
    else:
        b = np.logspace(*np.log10(cfg.prior_noise_inflation), constants.NUISANCE_NODES)
        wb = np.full(b.size, 1.0 / (b.size - 1))
        wb[[0, -1]] *= 0.5
    x, wx = np.polynomial.legendre.leggauss(200)
    table = np.empty((len(GROUPS), b.size))
    for g, name in enumerate(GROUPS):
        i = grp == name
        cov = rho[np.ix_(i, i)] * np.outer(s0[i], s0[i])
        for k, bk in enumerate(b):
            dist = multivariate_normal(mu[i], bk**2 * cov)
            if g == 0:
                table[g, k] = dist.logpdf(d[i])
                continue
            # the quadrature window: 12 conditional sds about the conditional mean, inside the prior
            u = np.linalg.solve(cov, np.ones(i.sum()))
            mid, sd = u @ (d - mu)[i] / u.sum(), bk / np.sqrt(u.sum())
            a, c = max(lo, mid - 12 * sd), min(hi, mid + 12 * sd)
            o = 0.5 * (c + a) + 0.5 * (c - a) * x
            table[g, k] = logsumexp(dist.logpdf(d[i] - o[:, None]), b=0.5 * (c - a) * wx) - np.log(hi - lo)
    if mode == "per_group":
        want = logsumexp(table + np.log(wb), axis=1).sum()
    else:
        want = logsumexp(table.sum(axis=0) + np.log(wb))
    assert marginal(rho) == pytest.approx(want, rel=1e-11)
    assert marginal(np.eye(grp.size)) == pytest.approx(marginal(None), rel=1e-14)
    assert abs(marginal(rho) - marginal(None)) > 1.0


def test_best_chi2_with_a_correlation_is_the_dense_chi_square_at_the_best_offset(tmp_path):
    """best_chi2 from the logged statistics against r' C^-1 r minimised over each offset by a bounded search."""
    from scipy.optimize import minimize_scalar

    from retrieval_framework.fit_quality import best_chi2

    rng = np.random.default_rng(6)
    grp, s0, d, mu = _data("realistic", rng)
    rho = _correlation(grp, rng)
    nm = make_nuisance_marginal(BASE, GROUPS, grp, rho)
    st = np.stack([np.asarray(nm.stats(jnp.asarray(m), jnp.asarray(d), jnp.asarray(s0))) for m in (mu, mu + 2e-4)])
    np.savez(tmp_path / "nuisance_0.npz", stats=st, log_l=np.array([0.0, -1.0]))
    got = best_chi2(tmp_path, s0, grp, GROUPS, BASE.prior_offset_ppm, rho)
    ci = np.linalg.inv(rho * np.outer(s0, s0))
    for g, name in enumerate(GROUPS):
        i = grp == name

        def chi2(o_ppm, i=i):
            r = (d - mu)[i] - o_ppm * constants.PPM
            return r @ ci[np.ix_(i, i)] @ r

        want = minimize_scalar(chi2, bounds=BASE.prior_offset_ppm, method="bounded").fun if g else chi2(0.0)
        assert got["groups"][name]["chi2"] == pytest.approx(want, rel=1e-8)


@pytest.mark.parametrize(
    "change", [{"obs_dir": None}, {"integrate_nuisance": False}, {"generate_synthetic_data": True}]
)
def test_a_correlation_the_run_would_not_read_is_refused(change):
    from conftest import RUN_DIR

    from retrieval_framework.run_setup import load_spec

    good = replace(load_spec(RUN_DIR / "wasp39_test1.yaml").cfg, obs_correlation="c.npz")
    C.validate_config(good)
    if change.get("generate_synthetic_data"):  # a synthetic run states a truth for each parameter
        names = [s.name for s in C.specs_from_config(replace(good, integrate_nuisance=False), groups=GROUPS)]
        change = change | {f"truth_{n}": 0.1 for n in names if hasattr(good, f"truth_{n}")}
        change |= {"truth_offset_ppm": 0.0, "truth_noise_inflation": 1.0}
    with pytest.raises(ValueError, match="obs_correlation"):
        C.validate_config(replace(good, **change))
