"""The run specification (run_setup.load_spec): every shipped spec loads to the
parameter count it is documented with and to its derived output directory; a spec is one whole
file (`base:` and `unset:` are refused); a malformed file is refused by name;
the runtime block is exported only when the environment does not contradict it;
a network other than the one vulcan3 froze is refused;
check_inputs refuses a missing input file before anything is queued or built;
tools/submit.py charges $PBS_GROUP and sets the wall from the spec's governor.
"""

import importlib.util
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import CASE, RUN_DIR, SMOKE_CASE
from retrieval_framework import config_schema as C
from retrieval_framework import observations as OBS
from retrieval_framework import provenance
from retrieval_framework import run_setup as R

RUNTIME = {"solver": "fast", "chem_rhs": "codegen", "bt_buffers": None, "gpu_memory_fraction": None, "xla_flags": None}
SAMPLER = {"n_live": 1000, "n_eff": 10000, "n_batch": 24, "warm_starts": False}

# A whole config block: every key each spec states and those this mode reads, and no other.
MINIMAL = {
    "run_label": "minimal",
    "art_nlayer": 67,
    "rt_integration": "simpson",
    "obs_dir": None,
    "obs_correlation": None,
    "tp_infer_gamma": True,
    "tp_infer_Tint": False,
    "infer_offsets": True,
    "stellar_contamination": False,
    "infer_cloud_fraction": False,
    "infer_s_o": False,
    "infer_lnM": False,
    "infer_noise_inflation": False,
    "integrate_nuisance": False,
    "generate_synthetic_data": False,
    "allow_condense_inference": False,
    "smc_rt_chunk": 16,
    "cold_refill_chunk": 8,
    "report_kzz_ceiling_x": None,
    "walltime_seconds": 0.0,
    "vulcan_cfg_name": SMOKE_CASE,
    "rp_cm": 1.0,
    "rstar_cm": 1.0,
    # the keys every spec states (case_keys.CASE_KEYS)
    "tp_gravity_cgs": 422.0,
    "p_ref_bar": 1.0e-3,
    "art_pbtm_bar": 7.0,
    "molecules": ["H2O", "CO2", "CO", "CH4", "NH3", "HCN", "H2S", "SO2"],
    "nu_min": 1923.0,
    "nu_max": 3450.0,
    "cloud_model": "powerlaw",
    "cold_lanes": 8,
    "prior_Tirr": [800.0, 2600.0],
    "prior_lnM_sigma": 0.11,
    "baseline_metallicity_solar": 10.0,
    "seed": 1,
    "tp_Tint_K": 150.0,  # tp_infer_Tint is off (case_keys.MODE_KEYS)
    "prior_lnZ": [-2.3, 2.3],
    "prior_c_o": [-1.7, 0.24],
    "c_o_prior_shape": "log",
    "prior_lnKzz": [-2.3, 6.9],
    "prior_log10kappa": [-3.5, 0.5],
    "prior_lnR0": [-0.05, 0.15],
    # what the schema's modes read here: gamma inferred, the power-law cloud, offsets inferred
    "prior_log10gamma": [-2.0, 0.7],
    "prior_log10kappa_cloud": [-7.0, 1.0],
    "prior_cloud_alpha": [0.0, 6.0],
    "prior_offset_ppm": [-800.0, 800.0],
}


# The truths of MINIMAL's sampled parameters, at the schema's values, without truth_noise_inflation.
TRUTHS = {
    "truth_lnZ": 0.0,
    "truth_c_o": 0.0,
    "truth_lnKzz": 0.0,
    "truth_Tirr": 1650.0,
    "truth_log10kappa": -2.0,
    "truth_log10gamma": -0.4,
    "truth_lnR0": 0.0,
    "truth_log10kappa_cloud": -6.5,
    "truth_cloud_alpha": 1.0,
}


# MINIMAL as a whole run: with no data source it injects the truths it states.
SUBMITTABLE = dict(MINIMAL, generate_synthetic_data=True, truth_noise_inflation=1.0, truth_offset_ppm=0.0, **TRUTHS)


def _but(block, *keys):
    return {k: v for k, v in block.items() if k not in keys}


def _drop(*keys):
    return _but(MINIMAL, *keys)


def _write(path: Path, doc) -> Path:
    """Write a spec; a dict that leaves out ``runtime`` or ``sampler`` gets the whole block."""
    if not isinstance(doc, str):
        doc = yaml.safe_dump({"runtime": RUNTIME, "sampler": SAMPLER, **doc})
    path.write_text(doc)
    return path


@pytest.mark.parametrize(
    ("case", "name", "n_dim"),
    [  # the WASP-39b case and the survey integrate their nuisances out
        *[
            (RUN_DIR.name, n, d)
            for n, d in (
                ("wasp39_test1", 12),
                ("smoke", 8),
            )
        ],
        *[  # the survey: 11 parameters, 2 more for the Mie cloud where a MIRI band is fitted, 1 for the sampled mass
            (
                "survey",
                f"{planet}_all",
                12 + 2 * (planet in ("hatp12b", "hd209458b", "wasp39b", "wasp80b", "wasp107b")),
            )
            for planet in (
                "gj3470b",
                "hatp1b",
                "hatp11b",
                "hatp12b",
                "hatp26b",
                "hatp30b",
                "hd189733b",
                "hd209458b",
                "ngts2b",
                "toi1130b",
                "tres4b",
                "wasp15b",
                "wasp80b",
                "wasp107b",
                "wasp166b",
                "wasp39b",
                "wasp96b",
            )
        ],
    ],
)
def test_shipped_spec_loads_to_its_parameter_count(case, name, n_dim):
    run_dir = RUN_DIR.parent / case
    spec = R.load_spec(run_dir / f"{name}.yaml")
    # the smoke case names no data source: one synthetic group
    groups = list(OBS.load_real_observations(spec.cfg)["groups"]) if spec.cfg.obs_dir else ["SYNTH"]
    assert len(C.specs_from_config(spec.cfg, groups=groups)) == n_dim
    assert spec.cfg.out_dir == R.output_base(run_dir) / f"{name}_nautilus"


def test_every_survey_spec_samples_the_four_guillot_numbers_and_resolves_sh():
    """Tint, never T at 1 bar (CLAUDE.md, "Sampler and policy"); 0.1 nm photolysis bins over SH's lines (315-345 nm)."""
    paths = sorted((RUN_DIR.parent / "survey").glob("*.yaml"))
    assert len(paths) >= 15
    for path in paths:
        sampled = [p.name for p in C.active_parameters(R.load_spec(path).cfg) if p.kind == "tp"]
        assert sampled == ["Tirr", "log10kappa", "log10gamma", "Tint"], path.name
        case = provenance.run_case(R.load_spec(path).cfg.vulcan_cfg_name)
        assert (case["dbin1"], case["dbin_12trans"]) == (0.1, 360.0), path.name


def test_a_spec_takes_no_key_from_another_file(tmp_path):
    _write(tmp_path / "whole.yaml", {"config": SUBMITTABLE})
    assert R.load_spec(tmp_path / "whole.yaml").name == "whole"
    with pytest.raises(ValueError, match="`base:` was removed, a spec is one whole file"):
        R.load_spec(_write(tmp_path / "v.yaml", {"base": "whole.yaml", "config": {"seed": 2}}))
    with pytest.raises(ValueError, match="`unset:` was removed"):
        R.load_spec(_write(tmp_path / "u.yaml", {"unset": ["seed"], "config": MINIMAL}))


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        ({"config": {"nope": 1}}, "unknown key"),
        ({"config": dict(MINIMAL, walltime_seconds="1e11")}, "1.0e[+]11"),
        ({"config": dict(MINIMAL, out_dir="x")}, "derived"),
        ({"config": dict(MINIMAL, art_nlayer=True)}, "must be a number"),
        ({"config": dict(MINIMAL, art_nlayer=2.5)}, "must be an integer"),
        ({"sampler": dict(SAMPLER, n_live=0), "config": MINIMAL}, "positive"),
        ({"sampler": dict(SAMPLER, n_batch=None), "config": MINIMAL}, "sampler: `n_batch`"),  # no derived width
        ({"runtime": dict(RUNTIME, solver="cuda"), "config": MINIMAL}, "fast, ffi or reference"),
        # no key has a default: a block that leaves one out is refused, the start mode among them
        ({"sampler": _but(SAMPLER, "warm_starts"), "config": MINIMAL}, r"sampler: missing key\(s\) \['warm_starts'\]"),
        ({"runtime": _but(RUNTIME, "xla_flags"), "config": MINIMAL}, r"runtime: missing key\(s\) \['xla_flags'\]"),
        ({"runtime": None, "config": MINIMAL}, "`runtime:` must be a mapping"),
        ({"config": dict(MINIMAL, use_rayleigh=True)}, "`use_rayleigh` was removed"),
        # the vulcan3 config is the only source of a chemistry setting: a run file that states one is refused
        ({"config": dict(MINIMAL, count_max=5000)}, "`count_max` was removed, set it in the vulcan3 config"),
        ({"config": dict(MINIMAL, network="thermo/x.txt", nz=30)}, "`network` was removed.*`nz` was removed"),
        ({"config": dict(MINIMAL, cfg_overrides={"rtol": 0.1})}, "changes no key of its vulcan3 config"),
        ({"job": {}, "config": MINIMAL}, "unknown top-level"),  # the PBS job is submit.py's
        ("config:\n  seed: 1\n  seed: 2\n", "duplicate key"),
        # a key every spec states (case_keys.CASE_KEYS): absent, or null where a value is needed
        ({"config": _drop("molecules", "cloud_model")}, r"missing key\(s\) \['cloud_model', 'molecules'\]"),
        *[
            ({"config": _drop(k)}, rf"missing key\(s\) \['{k}'\]")
            for k in ("tp_gravity_cgs", "cold_lanes", "prior_lnM_sigma", "baseline_metallicity_solar")
        ],
        *[({"config": _drop(k)}, rf"missing key\(s\) \['{k}'\]") for k in ("infer_s_o", "obs_dir", "smc_rt_chunk")],
        ({"config": dict(MINIMAL, cold_lanes=None)}, "`cold_lanes` must be a number"),
        ({"config": _drop("prior_Tirr")}, r"\['prior_Tirr'\] unset"),
        # a key the case's mode reads, with no default (case_keys.required_keys)
        ({"config": _drop("tp_Tint_K")}, r"\['tp_Tint_K'\] unset"),
        (
            {"config": dict(_drop("prior_log10kappa_cloud", "prior_cloud_alpha"), cloud_model="deck")},
            r"\['prior_log10P_deck'\] unset",
        ),
        ({"config": _drop("prior_log10kappa")}, r"\['prior_log10kappa'\] unset"),
        ({"config": _drop("prior_offset_ppm")}, r"\['prior_offset_ppm'\] unset"),
        (
            {"config": dict(MINIMAL, infer_noise_inflation=True)},
            r"\['noise_inflation_per_group', 'prior_noise_inflation'\] unset",
        ),
        ({"config": dict(_drop("tp_Tint_K"), tp_infer_Tint=True)}, r"\['prior_Tint', 'tp_deep_param'\] unset"),
        (
            {"config": dict(MINIMAL, tp_infer_gamma=False)},
            r"\['prior_log10gamma'\] would change nothing: prior_log10gamma: no parameter",
        ),
        ({"config": dict(_drop("prior_log10gamma"), tp_infer_gamma=False)}, r"\['tp_gamma_fixed'\] unset"),
        (
            {
                "config": dict(
                    MINIMAL, tp_infer_Tint=True, tp_deep_param="T1bar", tp_deep_p_bar=1.0, prior_T1bar=[320.0, 2980.0]
                )
            },
            r"\['tp_Tint_K'\] would change nothing",
        ),
        (
            {
                "config": dict(
                    _drop("tp_Tint_K"),
                    tp_infer_Tint=True,
                    tp_deep_param="T1bar",
                    prior_T1bar=[320.0, 2980.0],
                )
            },
            r"\['tp_deep_p_bar'\] unset",
        ),
        ({"config": dict(MINIMAL, tp_deep_p_bar=1.0)}, "tp_deep_p_bar: it is read only with tp_deep_param: T1bar"),
        # a synthetic run states every truth it injects, truth_noise_inflation included
        (
            {"config": dict(_drop("prior_offset_ppm"), generate_synthetic_data=True, infer_offsets=False)},
            r"\['truth_.*\] unset",
        ),
        (  # the injection reads truth_noise_inflation whether or not the inflation is inferred
            {"config": dict(_drop("prior_offset_ppm"), generate_synthetic_data=True, infer_offsets=False, **TRUTHS)},
            r"\['truth_noise_inflation'\] unset",
        ),
        (
            {"config": dict(MINIMAL, truth_noise_inflation=1.0)},
            r"truth_noise_inflation: it is read only with generate_synthetic_data",
        ),
        (
            {"config": dict(MINIMAL, obs_dir="data/x", obs_products={"G": ["a.csv"]})},
            r"\['combo', 'obs_max_bin_R', 'obs_wl_hi', 'obs_wl_lo', 'offset_reference'\] unset",
        ),
        # a key the case's mode does not read (case_keys.refused_keys)
        ({"config": dict(MINIMAL, tp_gamma_fixed=0.3)}, r"tp_gamma_fixed: it is read only with tp_infer_gamma: false"),
        ({"config": dict(MINIMAL, tp_infer_Tint=True)}, r"\['tp_Tint_K'\] would change nothing"),
        (
            {"config": dict(MINIMAL, prior_log10P_deck=[-6.0, 0.8])},
            r"prior_log10P_deck: no parameter this spec samples reads it",
        ),
        ({"config": dict(MINIMAL, cloud_model="none")}, "prior_cloud_alpha: no parameter this spec samples reads it"),
        # what validate_config no longer repeats: the table refuses a deep parameter or a per-group split nobody reads
        ({"config": dict(MINIMAL, tp_deep_param="T1bar")}, "tp_deep_param: it is read only with tp_infer_Tint: true"),
        ({"config": dict(MINIMAL, noise_inflation_per_group=True)}, "noise_inflation_per_group: it is read only"),
        ({"config": dict(MINIMAL, truth_lnZ=0.5)}, "only with generate_synthetic_data"),
        ({"config": dict(MINIMAL, obs_wl_lo=2.0)}, "only with a data source"),
        # a value no run can use, refused at load and not at the job's start
        ({"config": dict(MINIMAL, prior_Tirr=[2600.0, 800.0])}, r"prior_Tirr=\(2600.0, 800.0\): .* lo < hi"),
        ({"config": dict(MINIMAL, prior_Tirr=[800.0])}, "`prior_Tirr` must hold 2 values"),
        ({"config": dict(MINIMAL, prior_Tirr=[800.0, 2600.0, 3000.0])}, "`prior_Tirr` must hold 2 values"),
        ({"config": dict(MINIMAL, prior_lnM_sigma=-0.1)}, "prior_lnM_sigma=-0.1: a Gaussian prior's sigma"),
        ({"config": dict(MINIMAL, seed=-1)}, "seed=-1 must be >= 0"),
        ({"config": dict(MINIMAL, art_nlayer=1)}, "art_nlayer=1 must be >= 2"),
        # the RT grid the engine builds: its bottom below the model top, and p_ref_bar on it
        ({"config": dict(MINIMAL, art_pbtm_bar=1e-12)}, "art_pbtm_bar=1e-12 bar must lie below the case's model top"),
        ({"config": dict(MINIMAL, p_ref_bar=1e-12)}, "p_ref_bar=1e-12 bar must lie on the RT grid"),
        ({"config": dict(MINIMAL, p_ref_bar=70.0)}, "p_ref_bar=70.0 bar must lie on the RT grid"),
        ({"config": MINIMAL}, "nothing to fit"),  # no data source and no injection
        ({"runtime": dict(RUNTIME, gpu_memory_fraction=5.0), "config": MINIMAL}, r"gpu_memory_fraction 5.0 .*\(0, 1\]"),
        (
            {"config": dict(_drop("prior_log10gamma"), tp_infer_gamma=False, tp_gamma_fixed=-1.0)},
            "tp_gamma_fixed=-1.0 must be > 0",
        ),
        ({"config": dict(MINIMAL, obs_dir="")}, "`obs_dir` is empty"),
        ({"config": dict(MINIMAL, obs_dir="data/x", obs_products={"G": [1]})}, r"`obs_products\['G'\]\[0\]` must be"),
        (
            {
                "config": dict(
                    MINIMAL,
                    obs_dir="data/x",
                    obs_products={"G": ["a.csv"]},
                    combo=["G"],
                    offset_reference="G",
                    obs_wl_lo=1.0,
                    obs_wl_hi=5.0,
                    obs_max_bin_R=-1.0,
                )
            },
            "obs_max_bin_R=-1.0 must be >= 0",
        ),
    ],
)
def test_malformed_spec_is_refused_by_name(tmp_path, doc, match):
    with pytest.raises((ValueError, TypeError), match=match):
        R.load_spec(_write(tmp_path / "bad.yaml", doc))


def test_infer_s_o_is_refused_on_a_case_without_sulfur(tmp_path):
    case = provenance.write_case_variant(SMOKE_CASE, tmp_path / "ncho.yaml", atom_list=["H", "O", "C", "N"])
    doc = {"config": dict(MINIMAL, infer_s_o=True, prior_s_o=[-2.0, 2.0], vulcan_cfg_name=str(case))}
    with pytest.raises(ValueError, match=r"infer_s_o=True but the case's atom_list .* has no S"):
        R.load_spec(_write(tmp_path / "s.yaml", doc))


def test_runtime_env_refuses_a_contradicting_environment():
    rt = R.Runtime(**{**RUNTIME, "solver": "ffi", "chem_rhs": "grouped"})
    assert R.runtime_env_updates(rt, {"VULCAN3_SOLVER": "ffi"}) == rt.env()
    with pytest.raises(RuntimeError, match="disagrees"):
        R.runtime_env_updates(rt, {"VULCAN3_SOLVER": "fast"})
    with pytest.raises(RuntimeError, match="leaves it unset"):
        R.runtime_env_updates(rt, {"XLA_FLAGS": "--x"})
    # the memory fraction is a number: the same one spelled another way agrees, another one does not
    frac = R.Runtime(**{**RUNTIME, "gpu_memory_fraction": 0.9})
    assert R.runtime_env_updates(frac, {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.90"}) == frac.env()
    for other in ("0.8", "ninety"):
        with pytest.raises(RuntimeError, match="disagrees"):
            R.runtime_env_updates(frac, {"XLA_PYTHON_CLIENT_MEM_FRACTION": other})


def test_submit_charges_pbs_group_and_walls_past_the_governor(tmp_path, monkeypatch, capsys):
    """The qsub line charges $PBS_GROUP, walls JOB_HEADROOM_S (4 h) past the governor on gpu_long, and
    carries the spec digest the job checks (run_setup.main refuses an edited spec).
    """
    monkeypatch.chdir(tmp_path)  # submit.py moves to the repo; restored after
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "submit.py"))["main"]
    spec = str(_write(tmp_path / "s.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=165600.0)}))
    monkeypatch.delenv("PBS_GROUP", raising=False)
    with pytest.raises(SystemExit, match="PBS_GROUP"):
        main([spec, "--dry-run"])
    monkeypatch.setenv("PBS_GROUP", "g0")
    # a shipped spec names its case relative to the repo root; submit from elsewhere still finds it
    rel_case = str(Path(SMOKE_CASE).relative_to(Path(__file__).resolve().parents[1]))
    rel_cfg = dict(SUBMITTABLE, walltime_seconds=165600.0, vulcan_cfg_name=rel_case)
    rel_spec = _write(tmp_path / "r.yaml", {"config": rel_cfg})
    monkeypatch.chdir(tmp_path)  # the call above moved to the repo
    main([str(rel_spec), "--dry-run"])
    capsys.readouterr()
    main([spec, "--dry-run"])
    line = capsys.readouterr().out
    assert "walltime=50:00:00" in line
    assert "group_list=g0" in line
    assert "-q gpu_long" in line
    digest = R.spec_digest(R.load_spec(spec))
    assert f"VR_SPEC_DIGEST={digest}" in line
    R.main([spec, "--digest", digest])
    Path(spec).write_text(Path(spec).read_text() + "# edited after submission\n")
    with pytest.raises(SystemExit, match="changed after it was submitted"):
        R.main([spec, "--digest", digest])
    with pytest.raises(SystemExit, match="past gpu_long"):  # 120 h + the headroom > 72 h
        main([str(_write(tmp_path / "u.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=432000.0)})), "--dry-run"])
    with pytest.raises(SystemExit, match="walltime_seconds"):
        main([str(_write(tmp_path / "t.yaml", {"config": SUBMITTABLE})), "--dry-run"])
    with pytest.raises(SystemExit, match="past gpu_normal"):  # 46 h + the headroom > the 24 h queue
        main([spec, "--queue", "gpu_normal", "--dry-run"])
    capsys.readouterr()
    main(
        [
            str(_write(tmp_path / "n.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=72000.0)})),
            "--queue",
            "gpu_normal",
            "--dry-run",
        ]
    )
    line = capsys.readouterr().out
    assert "-q gpu_normal" in line
    assert "walltime=24:00:00" in line


def test_submit_deals_the_specs_over_the_nodes_asked_for(tmp_path, monkeypatch, capsys):
    """One job holds --nodes nodes, 1 unless given. The i-th spec goes to node i modulo the node count, the wall covers
    the node with the longest runs in turn, and the job carries every run's spec, digest and output directory in the
    order given. More nodes than the queue or the specs allow, a run named twice and a wall past the queue are refused.
    """
    monkeypatch.chdir(tmp_path)  # submit.py moves to the repo; restored after
    monkeypatch.setenv("PBS_GROUP", "g0")
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "submit.py"))["main"]
    long = str(_write(tmp_path / "long.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=165600.0)}))
    short = str(_write(tmp_path / "short.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=3600.0)}))
    brief = str(_write(tmp_path / "brief.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=3600.0)}))
    main([short, long, "--dry-run"])  # one node: 1 h, then 46 h, each with 4 h of headroom
    line = capsys.readouterr().out
    assert "node 1 (up to 55 h): short, then long" in line
    assert "select=1:ncpus=72:ngpus=1:mem=400gb:model=gh200" in line
    assert "walltime=55:00:00" in line
    main([short, long, brief, "--nodes", "2", "--dry-run"])
    line = capsys.readouterr().out
    assert "node 1 (up to 10 h): short, then brief" in line
    assert "node 2 (up to 50 h): long" in line
    assert "select=2:ncpus=72:ngpus=1:mem=400gb:model=gh200" in line
    assert "walltime=50:00:00" in line
    assert "-N short_and_2_more" in line
    assert f"VR_SPEC={short}:{long}:{brief}," in line
    runs = [R.load_spec(path) for path in (short, long, brief)]
    assert "VR_SPEC_DIGEST=" + ":".join(R.spec_digest(run) for run in runs) + "," in line
    assert "VR_OUT=" + ":".join(str(run.cfg.out_dir) for run in runs) + "," in line
    with pytest.raises(SystemExit, match="holds 1 to 8 nodes"):
        main([long, "--nodes", "9", "--dry-run"])
    with pytest.raises(SystemExit, match="--nodes 2 for 1 spec"):
        main([long, "--nodes", "2", "--dry-run"])
    with pytest.raises(SystemExit, match="output directory of two specs"):
        main([long, short, long, "--nodes", "3", "--dry-run"])
    another = str(_write(tmp_path / "another.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=165600.0)}))
    third = str(_write(tmp_path / "third.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=165600.0)}))
    with pytest.raises(SystemExit, match=r"walltime 150:00:00 .* past gpu_long's 72 h: use more nodes \(--nodes"):
        main([long, another, third, "--dry-run"])


def test_a_job_of_several_runs_makes_them_in_turn_on_each_node_and_fails_if_any_fails(tmp_path):
    """The job script deals the i-th run to node i modulo the node count, as submit.py sized the wall, gives each run
    its own spec, digest and output directory, makes a node's runs in the order given whatever the first returns, and
    exits nonzero when one fails. On one node it starts the runs itself, with no ssh. More nodes than runs are refused.
    """
    repo = Path(__file__).resolve().parents[1]
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    # the stub logs each call in order with its node, speaks on both streams and fails run a
    ssh.write_text(
        '#!/bin/sh\nnode="$3"\necho "$node $4" >> "$REC/calls"\necho "the run\'s own output"\n'
        'echo "refused by $node" >&2\ncase "$4" in *a.yaml*) exit 3;; esac\n'
    )
    ssh.chmod(0o755)
    nodefile = tmp_path / "nodes"
    env = {
        "PATH": f"{ssh.parent}:{os.environ['PATH']}",
        "REC": str(tmp_path),
        "VR_SPEC": "/x/a.yaml:/x/b.yaml:/x/c.yaml",
        "VR_SPEC_DIGEST": "d1:d2:d3",
        "VR_OUT": f"{tmp_path}/o/a:{tmp_path}/o/b:{tmp_path}/o/c",
        "VR_RESUME": "1",
        "PBS_O_WORKDIR": str(repo),
        "PBS_JOBID": "42.srv",
        "PBS_NODEFILE": str(nodefile),
        "VULCAN_SCRATCH": str(tmp_path / "scratch"),
        "NVCC": "/x/nvcc",
    }

    def job():
        return subprocess.run(
            ["bash", "tools/run_nas.pbs"], cwd=repo, env=env, capture_output=True, text=True, check=False
        )

    nodefile.write_text("n1\nn2\n")
    r = job()
    assert r.returncode == 1, r.stdout + r.stderr
    calls = [ln.split() for ln in (tmp_path / "calls").read_text().splitlines()]
    assert [c[0] for c in calls if c[0] == "n1"] == ["n1", "n1"]  # a then c on the first node, b on the second
    by_spec = {c[2]: c for c in calls}
    for node, name, digest in (("n1", "a", "d1"), ("n2", "b", "d2"), ("n1", "c", "d3")):
        sent = by_spec[f"VR_SPEC=/x/{name}.yaml"]
        want = f"{node} env VR_SPEC=/x/{name}.yaml VR_SPEC_DIGEST={digest} VR_OUT={tmp_path}/o/{name} VR_RESUME=1"
        assert sent[:6] == want.split()
        assert "PBS_JOBID=42.srv" in sent
        assert f"VULCAN_SCRATCH={tmp_path}/scratch" in sent
        assert "NVCC=/x/nvcc" in sent  # the knob run_nas.pbs tells the user to set
        assert sent[-3:] == ["bash", "-l", f"{repo.resolve()}/tools/run_nas.pbs"]
        assert f"[{name}] refused by {node}" in r.stdout
    n1 = [c[2] for c in calls if c[0] == "n1"]
    assert n1 == ["VR_SPEC=/x/a.yaml", "VR_SPEC=/x/c.yaml"]  # c ran after a failed
    assert "run a on n1 ended rc=3" in r.stdout
    assert "run c on n1 ended rc=0" in r.stdout
    assert "own output" not in r.stdout  # each run's output is in its own log, not the job's

    # one node: the script starts each run itself, which stops here where a GH200 node's setup is missing
    (tmp_path / "calls").unlink()
    nodefile.write_text("n1\n")
    r = job()
    assert not (tmp_path / "calls").exists()
    ends = [ln.split(" ended")[0] for ln in r.stdout.splitlines() if " ended rc=" in ln]
    assert ends == ["run a on n1", "run b on n1", "run c on n1"]
    for name in "abc":
        assert "spec=/x/" + name + ".yaml" in (tmp_path / "o" / name / "jobs" / "42.log").read_text()

    nodefile.write_text("n1\nn2\nn3\nn4\n")
    r = job()
    assert r.returncode == 1
    assert "3 specs with 3 digests and 3 output directories on 4 nodes" in r.stdout


# find_spec, not importorskip: importing exojax before vulcan_chem breaks the
# import-order guard for every later test in the worker.
@pytest.mark.skipif(
    importlib.util.find_spec("exojax") is None, reason="needs exojax (the engine's vulcan_chem); CI is stack-free"
)
def test_the_network_is_refused_once_vulcan3_froze_another(tmp_path):
    """A run's network is its vulcan3 config's: once vulcan3 froze the session's network, a tool that rebuilds a run on
    another would solve other chemistry, so export_network refuses it (the engine's select_network).
    """
    import vulcan3  # noqa: F401  # frozen on the session's network (conftest)

    C.export_network(C.Config(**MINIMAL))
    for change in ({"network": "thermo/SNCHO_photo_network.txt"}, {"atom_list": ["H", "O", "C", "N"]}):
        other = provenance.write_case_variant(SMOKE_CASE, tmp_path / "other.yaml", **change)
        with pytest.raises(RuntimeError, match="already imported"):
            C.export_network(C.Config(**{**MINIMAL, "vulcan_cfg_name": str(other)}))


@pytest.mark.skipif(
    importlib.util.find_spec("exojax") is None, reason="needs exojax (the engine's vulcan_chem); CI is stack-free"
)
def test_the_vulcan3_config_is_the_only_source_of_a_chemistry_setting(tmp_path):
    """The engine ends with the values of the file a run names, the model top among them: the engine sets the chemistry
    top from the profile's RT top and has a constant for a profile without one, so a file at another top shows which
    one acts. A file that leaves a setting to vulcan3's derivation, or whose top the unit conversion would move, is
    refused.
    """
    from vulcan_forward import vulcan_chem

    values = {"P_t": 1.0e-2, "nz": 41, "count_max": 77, "dt_max": 3.0e9, "yconv_cri": 0.02, "rtol": 0.11}
    case = provenance.write_case_variant(SMOKE_CASE, tmp_path / "case.yaml", **values)
    profile = C.Config(**{**CASE, "vulcan_cfg_name": str(case)}).profile()
    assert profile["art_ptop_bar"] == 1.0e-8
    assert not {"nz", "count_max", "dt_max", "cfg_overrides"} & set(profile)
    built = vulcan_chem._configured_cfg(profile)
    assert {k: getattr(built, k) for k in values} == values

    with pytest.raises(ValueError, match=r"does not state \['dt_max'\]"):
        provenance.run_case("W39b")  # vulcan3's packaged file leaves dt_max to its derivation
    short = tmp_path / "short.yaml"
    short.write_text("".join(ln for ln in Path(SMOKE_CASE).read_text().splitlines(keepends=True) if "Kzz" not in ln))
    with pytest.raises(ValueError, match=r"omits vulcan3 config key\(s\) \[.*'const_Kzz'"):
        provenance.run_case(str(short))  # refused at spec load, not at the model build
    moved = provenance.write_case_variant(SMOKE_CASE, tmp_path / "moved.yaml", P_t=0.0004697)
    with pytest.raises(ValueError, match="changes when converted to bar and back"):
        provenance.run_case(str(moved))


@pytest.mark.parametrize(
    ("broken", "msg"),
    [
        (None, None),
        ("network", "network"),
        ("atm", "atm_file"),
        ("obs", "obs.csv"),
        ("window", "bins of"),
        ("window_synthetic", "bins of"),  # a named source is fitted or refused, in a synthetic run too
    ],
)
def test_check_inputs_refuses_a_missing_input_before_any_build(broken, msg, tmp_path, monkeypatch):
    """submit.py and validate_env refuse a spec whose input files would fail only
    minutes into a job: the network, the case's atm and stellar-flux files, the
    observation products and, for real data, bins in the fit window.
    """
    monkeypatch.chdir(tmp_path)
    case = tmp_path / "data" / "c"
    case.mkdir(parents=True)
    for f in ("atm.txt", "sflux.txt"):
        (case / f).write_text("x\n")
    network = "thermo/no_such_network.txt" if broken == "network" else "thermo/SNCHO_photo_network_2025.txt"
    (case / "C.yaml").write_text(f"network: {network}\natm_file: data/c/atm.txt\nsflux_file: data/c/sflux.txt\n")
    rows = [f"{i},{w},{w - 0.01},{w + 0.01},0.1,0.001,0.001" for i, w in enumerate(np.linspace(3.0, 3.4, 5))]
    (case / "obs.csv").write_text("i,wave,lo,hi,rprs,el,eh\n" + "\n".join(rows) + "\n")
    over = {
        "vulcan_cfg_name": "data/c/C.yaml",
        "obs_dir": "data/c",
        "obs_products": {"G": ["obs.csv"]},
        "combo": ("G",),
        "offset_reference": "G",
        "obs_wl_lo": 2.9,
        "obs_wl_hi": 3.5,
        "obs_max_bin_R": 0.0,
    }
    if broken in ("atm", "obs"):
        (case / {"atm": "atm.txt", "obs": "obs.csv"}[broken]).unlink()
    elif broken in ("window", "window_synthetic"):
        over.update(obs_wl_lo=4.0, obs_wl_hi=5.0, generate_synthetic_data=broken == "window_synthetic")
    cfg = C.Config(**{**MINIMAL, **over})
    if msg is None:
        R.check_inputs(cfg)
    else:
        with pytest.raises((OSError, ValueError), match=msg):
            R.check_inputs(cfg)


@pytest.mark.parametrize("synthetic", [False, True])
def test_observations_npz_keeps_a_long_group_name_whole(synthetic):
    """A group label longer than 16 characters is saved whole: a cut one would merge NRS1 and NRS2 in the report."""
    from types import SimpleNamespace

    names = np.repeat(["NIRSpec_G395H_NRS1", "NIRSpec_G395H_NRS2"], 2)
    obs = {"wl": np.arange(4.0), "wl_lo": np.arange(4.0), "wl_hi": np.arange(4.0) + 1, "group": names}
    pipe = SimpleNamespace(obs=obs, n_bin=4, groups=list(dict.fromkeys(names)), names=[], param_truth=[])
    data = {"depth": np.zeros(4), "sigma": np.ones(4), "flux_true": np.zeros(4)}
    P = SimpleNamespace(generate_observations=lambda *_a, **_k: data, load_real_into_pipe=lambda _p: data)
    cfg = C.Config(**{**MINIMAL, "generate_synthetic_data": synthetic})
    assert R.set_observations(cfg, pipe, P)["group"].tolist() == names.tolist()


@pytest.mark.parametrize(("state", "held"), [("F", None), ("R", "7.srv")])
def test_resume_chains_only_after_a_job_pbs_still_holds(tmp_path, monkeypatch, capsys, state, held):
    """PBS keeps a finished job in its history, where a plain qstat exits with an error: the resume chain asks with -x
    and waits only for a job still queued or running. A fresh submit into a directory such a job writes to is refused,
    though before its first checkpoint the directory holds nothing check_run_dir can see.
    """
    qstat = tmp_path / "bin" / "qstat"
    qstat.parent.mkdir()
    qstat.write_text(
        "#!/bin/sh\n"
        f'case "{state}$*" in R*|*-x*) echo \'{{"Jobs": {{"7.srv": {{"job_state": "{state}"}}}}}}\';;\n'
        '*) echo "qstat: 7.srv Job has finished, use -x or -H to obtain historical job information" >&2; exit 35;;\n'
        "esac\n"
    )
    qstat.chmod(0o755)
    monkeypatch.setenv("PATH", str(qstat.parent), prepend=":")
    submit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "submit.py"))
    assert submit["_last_active_job"](_write(tmp_path / "jobs.txt", "7.srv resume=0\n")) == held
    monkeypatch.chdir(tmp_path)  # submit.py moves to the repo; restored after
    monkeypatch.setenv("PBS_GROUP", "g0")
    spec = _write(tmp_path / "s.yaml", {"config": dict(SUBMITTABLE, walltime_seconds=3600.0)})
    jobs = R.load_spec(spec).cfg.out_dir / "jobs"
    jobs.mkdir(parents=True)
    _write(jobs / "jobs.txt", "7.srv resume=0\n")
    if held:
        with pytest.raises(SystemExit, match=r"a job PBS still holds writes to .*\(job 7\.srv\)"):
            submit["main"]([str(spec), "--dry-run"])
    else:
        submit["main"]([str(spec), "--dry-run"])
        assert "qsub" in capsys.readouterr().out


def test_one_run_directory_check_for_submit_and_the_runner(tmp_path):
    """submit.py and run_nautilus refuse with the same check: a resume needs the
    checkpoint and the tally, a fresh run refuses a checkpoint or anchor files, and the empty
    anchors/ a run stopped at its startup check leaves does not block a resubmit.
    """
    (tmp_path / "anchors").mkdir()
    R.check_run_dir(tmp_path, False, False, False)
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        R.check_run_dir(tmp_path, True, False, False)
    (tmp_path / "anchors" / "anchors_00000.npz").write_bytes(b"")
    with pytest.raises(FileExistsError, match="--resume"):
        R.check_run_dir(tmp_path, False, False, False)
    (tmp_path / "nautilus_checkpoint.hdf5").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=r"nautilus_tally\.json is missing"):
        R.check_run_dir(tmp_path, True, False, False)
    (tmp_path / R.TALLY_FILE).write_text("{}")
    R.check_run_dir(tmp_path, True, False, False)
    # a resume with the anchors or the nuisance statistics of the earlier jobs gone would go on without them
    (tmp_path / "anchors" / "anchors_00000.npz").unlink()
    with pytest.raises(FileNotFoundError, match=r"anchors holds no anchors_\*\.npz"):
        R.check_run_dir(tmp_path, True, True, False)
    with pytest.raises(FileNotFoundError, match=r"nuisance holds no nuisance_\*\.npz"):
        R.check_run_dir(tmp_path, True, False, True)
    (tmp_path / "nuisance").mkdir()
    (tmp_path / "nuisance" / "nuisance_00000.npz").write_bytes(b"")
    R.check_run_dir(tmp_path, True, False, True)


# A second process that holds a run directory's lock until it is killed.
_HOLDER = """
import sys
from pathlib import Path

from retrieval_framework.run_setup import lock_run_dir

with lock_run_dir(Path(sys.argv[1])):
    print("held", flush=True)
    sys.stdin.read()
"""


def test_the_run_directory_lock_refuses_a_second_process_and_dies_with_its_holder(tmp_path):
    """Two processes on one run directory would write the same files: the second is refused, naming the holder. A killed
    holder leaves no lock behind, so a resume of a dead run starts.
    """
    with subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as holder:
        try:
            assert holder.stdout.readline() == "held\n"
            refused = pytest.raises(RuntimeError, match=rf"is in use by another run \(pid {holder.pid} on ")
            with refused, R.lock_run_dir(tmp_path):
                pass
        finally:
            holder.kill()  # SIGKILL: the holder gets no chance to release the lock itself
    with R.lock_run_dir(tmp_path):
        assert (tmp_path / R.LOCK_FILE).read_text().startswith(f"pid {os.getpid()} on ")


@pytest.mark.parametrize("solver", ["fast", "ffi"])
def test_the_lanes_that_run_are_cold_lanes_under_every_solver(tmp_path, monkeypatch, capsys, solver):
    """cold_lanes is the lane count that runs, under ffi too; the batch is the spec's n_batch; a dry run prints both."""
    from retrieval_framework.run_nautilus import lanes_and_batch, main

    doc = {"runtime": dict(RUNTIME, solver=solver), "sampler": dict(SAMPLER, n_batch=10), "config": SUBMITTABLE}
    spec = R.load_spec(_write(tmp_path / "lanes.yaml", doc))
    assert lanes_and_batch(spec) == (MINIMAL["cold_lanes"], 10)
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    main([str(spec.path), "--dry-run"])
    assert f"lanes: {MINIMAL['cold_lanes']}   batch: 10 points" in capsys.readouterr().out


@pytest.mark.slow
def test_a_fresh_process_builds_the_smoke_case_with_no_network_in_the_environment():
    """build_pipeline selects the case's network itself: no VULCAN3_* variable and no prior vulcan3 import needed."""
    repo = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("VULCAN3_")}
    job = (
        "import sys\n"
        "assert 'vulcan3' not in sys.modules\n"
        "from retrieval_framework import pipeline as P, run_setup as R\n"
        "pipe = P.build_pipeline(R.load_spec('runs/w39b_smc_retrieval/smoke.yaml').cfg)\n"
        "from vulcan3.config import default_config\n"
        "print('FROZEN', default_config().network, ','.join(default_config().atom_list), pipe.n_dim)\n"
    )
    r = subprocess.run([sys.executable, "-c", job], cwd=repo, env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "FROZEN thermo/SNCHO_photo_network_2025.txt H,O,C,N,S 8" in r.stdout


def test_dry_run_prints_the_resolved_settings_and_touches_nothing(capsys, monkeypatch):
    """What a user checks before submitting: the production spec's parameters, priors and output directory, with no
    run directory written.
    """
    from retrieval_framework.run_nautilus import main

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    spec = R.load_spec(RUN_DIR / "wasp39_test1.yaml")
    existed = spec.cfg.out_dir.exists()
    main([str(spec.path), "--dry-run"])
    out = capsys.readouterr().out
    case = provenance.run_case(spec.cfg.vulcan_cfg_name)
    assert f"nz={case['nz']}" in out
    assert f"count_max={case['count_max']}" in out
    assert f"out_dir: {spec.cfg.out_dir}" in out
    assert "REAL observed spectrum" in out
    specs = C.specs_from_config(spec.cfg, groups=list(spec.cfg.combo))
    assert f"parameters ({len(specs)})" in out
    for s in specs:
        assert f"    {s.name:<17s} " in out, s.name
    assert spec.cfg.out_dir.exists() == existed


def test_run_log_drops_jax_tracing_lines_and_the_outer_jit_warning(tmp_path):
    """The run log keeps compile times, cache hits and every other warning, but not JAX's per-function tracing lines
    or vulcan3's outer-jit warning (the batches check termination_reason themselves).
    """
    import logging

    from vulcan3.outer_loop import _TRACED_CHECK

    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    try:
        R.setup_logging(tmp_path / "run.log", mode="w")
        logging.getLogger("jax._src.pjit").warning("Finished tracing + transforming f for pjit in 0.1 sec")
        logging.getLogger("jax._src.interpreters.pxla").warning("Compiling f with global shapes and types [x].")
        logging.getLogger("jax._src.interpreters.pxla").warning("Finished XLA compilation of jit(f) in 3.0 sec")
        logging.getLogger("jax._src.compiler").warning("Persistent compilation cache hit for 'jit_f' with key 'k'")
        logging.getLogger("vulcan3.outer_loop").warning(_TRACED_CHECK)
        logging.getLogger("vulcan3.outer_loop").warning("2 trials were force-accepted")
        logging.getLogger("retrieval_framework").info("startup: kept")
        for handler in logging.getLogger().handlers:
            handler.flush()
        text = (tmp_path / "run.log").read_text()
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:], root.level = saved
    assert "Finished tracing" not in text
    assert "global shapes" not in text
    assert "outer jit" not in text
    for kept in ("Finished XLA compilation", "cache hit", "force-accepted", "startup: kept"):
        assert kept in text


def test_submit_refuses_a_mie_cloud_with_no_condensate_table(tmp_path):
    """submit.py refuses a Mie cloud whose table is not under the job's data root, before anything is queued."""
    from types import SimpleNamespace

    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "submit.py"))["_check_aerosol_table"]
    cfg = SimpleNamespace(cloud_model="powerlaw_mie", mie_species="NoSuchCondensate_x", mie_ln_sigma=0.5)
    with pytest.raises(SystemExit, match=r"missing condensate table .*NoSuchCondensate_x"):
        check(SimpleNamespace(cfg=cfg, path=tmp_path / "s.yaml"))
    check(SimpleNamespace(cfg=SimpleNamespace(cloud_model="powerlaw"), path=tmp_path / "s.yaml"))
