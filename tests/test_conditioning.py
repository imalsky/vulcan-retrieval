"""The conditioning map: where a run's rejected draws sit in its prior box."""

import json

import numpy as np
import pytest

from retrieval_framework import conditioning


def test_the_conditioning_map_bins_c_o_on_the_axis_its_prior_is_uniform_on(tmp_path):
    """Under a C/O prior uniform in the ratio, equal unit-cube bins are equal in C/O, not in ln(C/O)."""
    lo, hi = -3.0, 0.25
    z = np.linspace(0.005, 0.995, 100)[:, None]
    (tmp_path / "anchors").mkdir()
    (tmp_path / "rejected").mkdir()
    np.savez(tmp_path / "anchors" / "anchors_0.npz", z=z)
    np.savez(tmp_path / "rejected" / "rejected_0.npz", z=z[:0], cls=np.zeros(0, int))
    theta = lo + np.log1p(np.expm1(hi - lo) * z[:, 0])  # the posterior points at the anchors' own z
    np.savez(
        tmp_path / "nautilus_posterior.npz",
        param_names=np.array(["c_o"]),
        theta=theta[:, None],
        log_w=np.zeros(z.shape[0]),
        prior_type=np.array(["exp_uniform"]),
    )
    (tmp_path / "config.json").write_text(json.dumps({"prior_c_o": [lo, hi]}))
    m = conditioning.conditioning_map(tmp_path)["c_o"]
    np.testing.assert_allclose(np.diff(np.exp(m["edges"])), (np.exp(hi) - np.exp(lo)) / 10)
    assert m["n_in_window"] == [10] * 10
    np.testing.assert_allclose(m["posterior_weight"], [0.1] * 10)


def test_the_prior_batch_counts_the_first_batch_alone_and_is_absent_without_its_files(tmp_path):
    """Later batches follow the likelihood, so only batch 0 measures the share of the prior the chemistry removes."""
    (tmp_path / "anchors").mkdir()
    (tmp_path / "rejected").mkdir()
    z0 = np.column_stack([np.linspace(0.01, 0.99, 50), np.full(50, 0.5)])  # 10 certified per lnKzz fifth
    low = np.column_stack([np.full(10, 0.1), np.full(10, 0.9)])  # low lnKzz, high s_o
    np.savez(tmp_path / "anchors" / "anchors_00000.npz", z=z0)
    np.savez(tmp_path / "rejected" / "rejected_00000.npz", z=np.r_[low, low], cls=np.r_[[1] * 10, [0] * 10])
    np.savez(tmp_path / "anchors" / "anchors_00001.npz", z=z0[:5])
    np.savez(tmp_path / "rejected" / "rejected_00001.npz", z=np.r_[low, low, low], cls=np.ones(30, int))
    np.savez(
        tmp_path / "nautilus_posterior.npz",
        param_names=np.array(["lnKzz", "s_o"]),
        theta=z0,
        log_w=np.zeros(50),
        prior_type=np.array(["uniform", "uniform"]),
    )
    (tmp_path / "config.json").write_text(json.dumps({"prior_lnKzz": [0.0, 1.0], "prior_s_o": [0.0, 1.0]}))
    m = conditioning.conditioning_map(tmp_path)
    assert m["rejected_in_log"] == 40  # both batches, without the T-P-out rows
    pb = m["prior_batch"]
    assert pb["lnKzz"]["n_in_window"] == [20, 10, 10, 10, 10]
    assert pb["lnKzz"]["rejected_frac"] == pytest.approx([0.5, 0.0, 0.0, 0.0, 0.0])
    assert pb["s_o"]["n_in_window"] == [0, 0, 50, 0, 10]
    assert pb["s_o"]["rejected_frac"] == [None, None, 0.0, None, 1.0]
    text = " ".join(conditioning.caveats(m, 40))
    assert "lnKzz 50% lowest, 0% highest; s_o no draws lowest, 100% highest" in text
    (tmp_path / "rejected" / "rejected_00000.npz").unlink()
    m = conditioning.conditioning_map(tmp_path)
    assert m["prior_batch"] is None
    assert "Share of the prior" not in " ".join(conditioning.caveats(m, 30))
