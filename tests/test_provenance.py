"""Run provenance: the target digest binds every class that defines the target
and nothing that churns, and the data identity says why when it cannot resolve.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from retrieval_framework import provenance
from conftest import SMOKE_CASE, case_config

# digest_pipe stubs this, so that a test without the data tree can build a manifest.
SCIENCE_DATA_IDENTITY = provenance.science_data_identity
# A path-style case at data/c/C.yaml with its own atm and stellar-flux files and the packaged chemistry inputs.
PATH_CASE = (
    "atm_file: data/c/atm.txt\nsflux_file: data/c/sflux.txt\nnetwork: thermo/SNCHO_photo_network_2025.txt\n"
    "fastchem_solar_abundance_file: thermo/solar_element_abundances.dat\ncross_folder: thermo/photo_cross/\n"
    "use_photo: true\n"
)


def _path_case(repo: Path, extra: str = "") -> Path:
    """Write PATH_CASE, plus ``extra`` lines, and its two data files under ``repo``; return the case folder."""
    case = repo / "data" / "c"
    case.mkdir(parents=True, exist_ok=True)
    (case / "atm.txt").write_text("atm\n")
    (case / "sflux.txt").write_text("flux\n")
    (case / "C.yaml").write_text(PATH_CASE + extra)
    return case


def test_data_identity_never_reports_null_opacity_without_saying_why(tmp_path, monkeypatch):
    """The data identity must not silently claim a run read no opacity data.

    This repo never sets $VULCAN_FORWARD_DATA -- it hands the engine its tree
    through paths.set_data_root -- so resolving the trees from the environment
    yields null for a run that read gigabytes of them. Holds in any
    environment: either the root resolves, or the identity says why not.
    """
    monkeypatch.delenv("VULCAN_FORWARD_DATA", raising=False)
    ident = provenance._data_identity(tmp_path, {})
    assert not (ident["data_root_resolved"] is None and "engine_data_error" not in ident), (
        "data identity is null with no stated reason -- the environment-only resolution regressed"
    )
    # the variable's own field reports the variable, never the resolved root
    assert ident["VULCAN_FORWARD_DATA"] is None


# --- target identity: what a checkpoint's numbers belong to --------------------


@pytest.mark.parametrize(
    ("field", "value", "moves"),
    [
        ("molecules", ("H2O",), True),  # opacity list
        ("prior_lnZ", (-1.0, 1.0), True),  # prior definition
        ("seed", 999, True),  # RNG identity (bit-identical resume)
        ("art_pbtm_bar", 9.0, True),  # the RT grid
        ("report_kzz_ceiling_x", 10.0, False),  # read by the report only
        ("walltime_seconds", 3600.0, False),  # per-JOB governor
        ("smc_rt_chunk", 24, False),  # batch split, numerically identical
        ("out_dir", Path("/tmp/elsewhere"), False),
    ],
)
def test_target_digest_moves_with_every_bound_class(field, value, moves, digest_pipe):
    """Each manifest class must change the digest, or a resume could carry numbers from a different density.

    A chained RESUME job legitimately changes the per-job settings; binding them would refuse the documented NAS
    chaining workflow.
    """
    base = case_config(molecules=("H2O", "CO2"))
    assert getattr(base, field) != value, f"{field} probe equals the default"
    changed = replace(base, **{field: value})
    assert (provenance.target_digest(base, digest_pipe) != provenance.target_digest(changed, digest_pipe)) is moves


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("yconv_cri", 0.001),  # convergence tolerance
        ("nz", 80),  # chemistry grid
        ("P_t", 1.0e-2),  # pressure domain
        ("count_max", 4000),  # solver-defined support
        ("rtol", 0.05),  # the step tolerance
    ],
)
def test_target_digest_moves_with_an_edit_of_the_vulcan3_config(key, value, digest_pipe, tmp_path):
    """The chemistry settings are the vulcan3 config's alone, and the manifest binds that file by its bytes: an edit
    of one of them changes the target.
    """
    case = provenance.write_case_variant(SMOKE_CASE, tmp_path / "case.yaml")
    cfg = case_config(molecules=("H2O", "CO2"), vulcan_cfg_name=str(case))
    d0 = provenance.target_digest(cfg, digest_pipe)
    provenance.write_case_variant(SMOKE_CASE, case, **{key: value})
    assert provenance.target_digest(cfg, digest_pipe) != d0


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("VULCAN3_SOLVER", "ffi"),
        ("VULCAN3_CHEM_RHS", "grouped"),
        ("VULCAN3_BT_BUFFERS", "1"),
    ],
)
def test_target_digest_binds_the_solver_env(var, value, digest_pipe, monkeypatch):
    """Each env var is a numerical choice of the solve, so a resume must not switch it."""
    cfg = case_config(molecules=("H2O",))
    monkeypatch.delenv(var, raising=False)
    d0 = provenance.target_digest(cfg, digest_pipe)
    monkeypatch.setenv(var, value)
    assert provenance.target_digest(cfg, digest_pipe) != d0, f"{var} not bound"


def test_target_digest_binds_each_runtime_input_and_fixed_number_alone(digest_pipe, monkeypatch, tmp_path):
    """The composition table's content at one path, XLA's flags and memory fraction, the backend, and a fixed number of
    either package: each, changed alone with everything else held, must move the digest, and restoring it restores it.
    """
    import jax
    from vulcan_forward import constants as engine_constants

    from retrieval_framework import constants

    cfg = case_config(molecules=("H2O",))
    table = tmp_path / "compose.txt"
    table.write_text("a\n")
    # the solver's loaded table, as once vulcan3 is imported
    monkeypatch.setitem(sys.modules, "vulcan3.composition", SimpleNamespace(COM_FILE_PATH=str(table)))
    for var in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION"):
        monkeypatch.delenv(var, raising=False)
    m = provenance.target_manifest(cfg, digest_pipe)
    assert m["manifest_version"] == 14
    assert m["composition_file"]["path"] == os.path.relpath(table.resolve(), provenance.REPO)
    d0 = provenance.manifest_digest(m)

    def digest() -> str:
        return provenance.target_digest(cfg, digest_pipe)

    table.write_text("b\n")
    assert digest() != d0, "composition table content not bound"
    table.write_text("a\n")
    assert digest() == d0
    digest_pipe.obs["correlation"] = np.eye(2)
    assert digest() != d0, "the bins' error correlation not bound"
    del digest_pipe.obs["correlation"]
    for var, value in (("XLA_FLAGS", "--xla_gpu_enable_command_buffer="), ("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")):
        with monkeypatch.context() as mp:
            mp.setenv(var, value)
            assert digest() != d0, f"{var} not bound"
        assert digest() == d0
    for module, name, value in (
        (jax, "default_backend", lambda: "gpu"),
        (constants, "T_EDGE_INSET_K", 30.0),
        (engine_constants, "GM_MATCH_RTOL", 0.03),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(module, name, value)
            assert digest() != d0, f"{name} not bound"
        assert digest() == d0


def test_target_digest_binds_a_network_its_thermo_data_and_a_preset_outside_the_package(
    digest_pipe, monkeypatch, tmp_path
):
    """A network, its NASA9 folder, an abundance preset and cross sections that resolve outside vulcan3's package are
    outside every code state, so their content must move the digest.
    """
    monkeypatch.chdir(tmp_path)
    case = tmp_path / "data" / "c"
    (case / "thermo" / "NASA9").mkdir(parents=True)
    (case / "cross").mkdir()
    files = {
        "atm.txt": "atm\n",
        "sflux.txt": "flux\n",
        "thermo/net.txt": "net\n",
        "thermo/NASA9/H2.txt": "nasa\n",
        "preset.dat": "preset\n",
        "cross/H2O.csv": "cross\n",
    }
    for name, text in files.items():
        (case / name).write_text(text)
    (case / "C.yaml").write_text(
        "atm_file: data/c/atm.txt\nsflux_file: data/c/sflux.txt\nnetwork: data/c/thermo/net.txt\n"
        "fastchem_solar_abundance_file: data/c/preset.dat\ncross_folder: data/c/cross/\nuse_photo: true\n"
    )
    cfg = case_config(molecules=("H2O",), vulcan_cfg_name="data/c/C.yaml")
    m = provenance.target_manifest(cfg, digest_pipe)
    assert set(m["external_chemistry_inputs"]) == {"network", "nasa9", "abundance_preset", "cross_folder"}
    d0 = provenance.manifest_digest(m)
    for name in ("thermo/net.txt", "thermo/NASA9/H2.txt", "preset.dat", "cross/H2O.csv"):
        (case / name).write_text(files[name] + "# edited\n")
        assert provenance.target_digest(cfg, digest_pipe) != d0, f"{name} not bound"
        (case / name).write_text(files[name])
    assert provenance.target_digest(cfg, digest_pipe) == d0
    # vulcan3 reads no cross section with photochemistry off, so the folder is not part of that target
    (case / "C.yaml").write_text((case / "C.yaml").read_text().replace("use_photo: true", "use_photo: false"))
    assert "cross_folder" not in provenance.target_manifest(cfg, digest_pipe)["external_chemistry_inputs"]


def test_a_run_record_refuses_a_config_that_names_no_vulcan3_config(digest_pipe):
    """The external-input binding needs the case config, which names the network: an unset one is refused."""
    with pytest.raises(ValueError, match="vulcan_cfg_name is unset"):
        provenance.target_manifest(case_config(vulcan_cfg_name=None), digest_pipe)


def test_the_baseline_c_to_o_is_the_case_s_own(tmp_path):
    """The report's C/O multiplies the C_H / O_H of the case's vulcan3 config; a solar-preset case is refused."""

    def variant(**changes):
        return str(provenance.write_case_variant("W39b", tmp_path / "case.yaml", **changes))

    assert provenance.baseline_c_to_o("W39b") == 0.00295 / 0.00537
    assert provenance.baseline_c_to_o(variant(C_H=0.00537)) == 1.0
    for solar in (True, 1):  # vulcan3 reads 1 as true
        with pytest.raises(ValueError, match="use_solar"):
            provenance.baseline_c_to_o(variant(use_solar=solar))
    with pytest.raises(ValueError, match="sequestered_frac"):  # part of an element leaves the start column
        provenance.baseline_c_to_o(variant(sequestered_frac={"O": 0.2}))
    with pytest.raises(ValueError, match="ini_mix"):  # another start column, another C/O
        provenance.baseline_c_to_o(variant(ini_mix="const_mix"))


def test_target_digest_moves_with_the_observations(digest_pipe):
    cfg = case_config(molecules=("H2O",))
    a = provenance.target_digest(cfg, digest_pipe)
    digest_pipe.obs_sigma = digest_pipe.obs_sigma * 2.0
    assert provenance.target_digest(cfg, digest_pipe) != a, "observations not bound"


def _repo(**over):
    st = {"commit": "a" * 40, "src_tree": "t" * 40, "dirty": True, "dirty_files": ["a.py"], "src_diff": "d" * 64}
    st.update(over)
    return {"r": st}


@pytest.mark.parametrize(
    ("state", "moves"),
    [
        ({"dirty_files": ["a.py", "b.py"]}, False),  # the LIST churns; not an identity
        ({"dirty": False}, False),  # a PBS edit: the same commit and the same source
        ({"dirty": True}, False),
        ({"dirty": False, "dirty_files": [], "src_diff": None}, True),
        ({"src_diff": "e" * 64}, True),  # a DIFFERENT uncommitted src edit
        ({"commit": "b" * 40}, False),  # a commit that changes no source (docs, notes)
        ({"commit": "b" * 40, "src_tree": "u" * 40}, True),  # a commit that changes the source
    ],
)
def test_target_digest_binds_code_state_not_file_churn(state, moves, digest_pipe, monkeypatch):
    """A scratch edit must not refuse a resume, but a different source diff must.

    `dirty_files` churns with any untracked file; `src_diff` is the content hash
    of `git diff HEAD -- src`, so it moves only when the code that defines the
    target changed.
    """
    cfg = case_config(molecules=("H2O",))
    monkeypatch.setattr(provenance, "_repo_states", lambda *_a, **_k: _repo())
    d0 = provenance.target_digest(cfg, digest_pipe)
    monkeypatch.setattr(provenance, "_repo_states", lambda *_a, **_k: _repo(**state))
    assert (provenance.target_digest(cfg, digest_pipe) != d0) is moves


def test_target_digest_binds_the_cia_tables(digest_pipe, monkeypatch, tmp_path):
    """The CIA tables are outside git, so nothing else can notice a swapped continuum."""
    from vulcan_forward import paths

    monkeypatch.setattr(provenance, "science_data_identity", SCIENCE_DATA_IDENTITY)
    a, b = tmp_path / "a.cia", tmp_path / "b.cia"
    a.write_text("a")
    b.write_text("b")
    monkeypatch.setattr(paths, "cia_h2h2_file", lambda: a)
    monkeypatch.setattr(paths, "cia_h2he_file", lambda: a)
    cfg = case_config(molecules=())
    d0 = provenance.target_digest(cfg, digest_pipe)
    monkeypatch.setattr(paths, "cia_h2he_file", lambda: b)
    assert provenance.target_digest(cfg, digest_pipe) != d0


def test_untracked_source_moves_the_code_state(tmp_path, monkeypatch):
    """`git diff HEAD` cannot see an untracked module, but importing one changes the code that defines the target."""
    import subprocess
    from retrieval_framework.provenance import _src_state

    env = {**os.environ, "HOME": str(tmp_path), "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x", "--allow-empty"],
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, env=env, capture_output=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    clean = _src_state(repo)
    (repo / "src" / "new_module.py").write_text("x = 1\n")
    one = _src_state(repo)
    (repo / "src" / "new_module.py").write_text("x = 2\n")
    two = _src_state(repo)
    assert len({clean, one, two}) == 3, "untracked src content unbound"
    (repo / "src" / "new_module.py").unlink()
    assert _src_state(repo) == clean


def test_target_digest_binds_a_path_style_case_and_its_files(digest_pipe, tmp_path, monkeypatch):
    """A path-style case (`vulcan_cfg_name: data/<case>/X.yaml`) and the atm and
    stellar-flux files it names live outside every tree the code state binds, so
    an edit to any of them must refuse a resume; the shipped cases resolve all
    three files as vulcan3 does, from the repo root.
    """
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    case = _path_case(tmp_path)
    cfg = case_config(molecules=("H2O",), vulcan_cfg_name="data/c/C.yaml")
    d0 = provenance.target_digest(cfg, digest_pipe)
    for f in ("atm.txt", "sflux.txt", "C.yaml"):
        (case / f).write_text((case / f).read_text() + "# edited\n")
        d1 = provenance.target_digest(cfg, digest_pipe)
        assert d1 != d0, f"{f} not bound"
        d0 = d1
    monkeypatch.chdir(repo)
    for name in ("W39b", "data/survey/w96b/w96b_survey.yaml"):
        got = provenance.case_inputs(name)
        assert all(got[k] for k in ("config", "atm_file", "sflux_file")), (name, got)


@pytest.mark.parametrize(
    ("key", "switch"),
    [
        ("top_BC_flux_file", "use_topflux: true"),
        ("bot_BC_flux_file", "use_botflux: true"),
        ("vul_ini", "ini_mix: vulcan_ini"),
        ("vul_ini", "atm_type: table"),
    ],
)
def test_target_digest_binds_each_data_file_the_case_reads(key, switch, digest_pipe, tmp_path, monkeypatch):
    """A boundary-flux or start-column file is outside every code state: once the case reads it, an edit to it is
    another target. A file the case names but does not read is not part of the target.
    """
    monkeypatch.chdir(tmp_path)
    case = _path_case(tmp_path, f"{key}: data/c/extra.txt\n")
    (case / "extra.txt").write_text("extra\n")
    assert key not in provenance.case_inputs("data/c/C.yaml")
    _path_case(tmp_path, f"{key}: data/c/extra.txt\n{switch}\n")
    cfg = case_config(molecules=("H2O",), vulcan_cfg_name="data/c/C.yaml")
    d0 = provenance.target_digest(cfg, digest_pipe)
    (case / "extra.txt").write_text("edited\n")
    assert provenance.target_digest(cfg, digest_pipe) != d0, f"{key} not bound"


def test_the_target_digest_moves_with_the_exogibbs_release(monkeypatch):
    """The exogibbs release makes every cold start, and validate_env checks only its floor: it is part of the target."""
    monkeypatch.setitem(sys.modules, "exojax", SimpleNamespace(__version__="2.6.0"))  # exojax must follow vulcan_chem
    releases = {"exogibbs": "0.6.0"}
    monkeypatch.setattr(provenance, "version", lambda dist: releases.get(dist, "1.0"))
    before = provenance._versions()
    releases["exogibbs"] = "0.6.0rc1"
    assert provenance._versions() != before


def test_the_same_trees_under_another_root_are_the_same_target(digest_pipe, tmp_path, monkeypatch):
    """A byte-identical clone under another root resumes: the manifest holds no absolute path, and each file's sha256
    binds its content. The second root is reached through a link, as $VULCAN_PROJECT_ROOT may name one.
    """
    (tmp_path / "b" / "deeper").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "b" / "deeper")
    digests = []
    for root in (tmp_path / "a", tmp_path / "link"):
        repo = (root / "vulcan-retrieval").resolve()
        _path_case(repo)
        (root / "compose.txt").write_text("a\n")
        monkeypatch.setattr(provenance, "REPO", repo)
        monkeypatch.chdir(repo)
        monkeypatch.setitem(
            sys.modules, "vulcan3.composition", SimpleNamespace(COM_FILE_PATH=str(root / "compose.txt"))
        )
        obs_dir = root / "vulcan-retrieval" / "data" / "obs"  # through the link, as load_spec builds it
        cfg = case_config(molecules=("H2O",), vulcan_cfg_name="data/c/C.yaml", obs_dir=obs_dir)
        manifest = provenance.target_manifest(cfg, digest_pipe)
        assert str(tmp_path.resolve()) not in provenance._canonical(manifest)
        digests.append(provenance.manifest_digest(manifest))
    assert digests[0] == digests[1]


def test_a_case_that_reads_a_file_it_does_not_name_is_refused_by_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _path_case(tmp_path, "use_topflux: true\n")
    with pytest.raises(KeyError, match=r"reads \[.top_BC_flux_file.\] but does not name"):
        provenance.case_inputs("data/c/C.yaml")


def test_the_vulcan3_clone_folder_name_is_not_part_of_the_target(tmp_path, monkeypatch):
    """The vulcan3 checkout may be named VULCAN3 or VULCAN-JAX: its packaged composition table is named inside the
    package, so both names give one manifest entry.
    """
    entries = []
    for clone in ("VULCAN3", "VULCAN-JAX"):
        pkg = tmp_path / clone / "src" / "vulcan3"
        (pkg / "thermo").mkdir(parents=True)
        (pkg / "thermo" / "all_compose.txt").write_text("a\n")
        monkeypatch.setattr(provenance, "_vulcan3_root", lambda pkg=pkg: pkg)
        table = str(pkg / "thermo" / "all_compose.txt")
        monkeypatch.setitem(sys.modules, "vulcan3.composition", SimpleNamespace(COM_FILE_PATH=table))
        entries.append(provenance._composition_file())
    assert entries[0] == entries[1] == {"path": "vulcan3/thermo/all_compose.txt", "sha256": entries[0]["sha256"]}


def test_target_digest_binds_the_condensate_table(digest_pipe, monkeypatch, tmp_path):
    """The table is built by hand outside git: a rebuilt one is another target, and an absent one is refused."""
    from vulcan_forward import aerosol

    table = tmp_path / "SiO2_alpha.npz"
    monkeypatch.setattr(aerosol, "table_path", lambda _name: table)
    cfg = case_config(cloud_model="mie")
    with pytest.raises(FileNotFoundError, match=r"SiO2_alpha\.npz"):
        provenance.target_manifest(cfg, digest_pipe)
    table.write_text("a")
    d0 = provenance.target_digest(cfg, digest_pipe)
    table.write_text("b")
    assert provenance.target_digest(cfg, digest_pipe) != d0
    assert provenance.target_manifest(case_config(), digest_pipe)["aerosol_sha256"] == {}


@pytest.mark.parametrize("absent", ["cia", "opacity"])
def test_a_target_manifest_refuses_a_table_it_cannot_hash(digest_pipe, monkeypatch, tmp_path, absent):
    """A run read these tables: a manifest that says nothing about one would bind nothing."""
    from vulcan_forward import exomolop, paths

    monkeypatch.setattr(provenance, "science_data_identity", SCIENCE_DATA_IDENTITY)
    table = tmp_path / "table"
    table.write_text("x")
    missing = tmp_path / "absent.dat"
    monkeypatch.setattr(paths, "cia_h2h2_file", lambda: table)
    monkeypatch.setattr(paths, "cia_h2he_file", lambda: missing if absent == "cia" else table)
    monkeypatch.setattr(exomolop, "table_path", lambda _m: missing if absent == "opacity" else table)
    with pytest.raises(FileNotFoundError, match=r"absent\.dat"):
        provenance.target_manifest(case_config(molecules=("H2O",)), digest_pipe)


def test_an_archived_manifest_hashes_as_it_was_written(tmp_path):
    """Version 5 hashed `dirty`; its stored digest must still match, or every old certificate calls itself foreign."""
    import hashlib
    import json

    old = {"manifest_version": 5, "code": {"r": {"commit": "c", "dirty": True, "src_diff": None}}}
    new = {"manifest_version": 6, "code": {"r": {"commit": "c", "dirty": True, "src_diff": None}, "q": None}}
    (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps(old))
    want = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    assert provenance.archived_manifest_digest(tmp_path) == want
    (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps(new))
    clean = {"manifest_version": 6, "code": {"r": {"commit": "c", "dirty": False, "src_diff": None}, "q": None}}
    d_new = provenance.archived_manifest_digest(tmp_path)
    (tmp_path / provenance.MANIFEST_FILE).write_text(json.dumps(clean))
    assert provenance.archived_manifest_digest(tmp_path) == d_new


@pytest.mark.parametrize("manifest", ['{"manifest_version": 6}', '{"manifest_version": 6, "code": {"r": 3}}'])
def test_a_damaged_manifest_reads_as_unreadable(tmp_path, manifest):
    (tmp_path / provenance.MANIFEST_FILE).write_text(manifest)
    assert provenance.archived_manifest_digest(tmp_path).startswith("unreadable: ")


def test_the_manifest_records_each_commit_and_a_matching_tree_raises_no_code_caveat(digest_pipe, monkeypatch):
    """The commit is recorded but not hashed, so the report can tell whether it runs at the run's own commits."""
    from retrieval_framework import nautilus_report

    cfg = case_config(molecules=("H2O",))
    monkeypatch.setattr(provenance, "_repo_states", lambda *_a, **_k: _repo(dirty=False))
    manifest = provenance.target_manifest(cfg, digest_pipe)
    assert manifest["code"]["r"]["commit"] == "a" * 40
    digest = provenance.target_digest(cfg, digest_pipe)
    same = nautilus_report._identity_caveats(manifest, digest, digest, _repo(dirty=False))
    assert same == []
    moved = nautilus_report._identity_caveats(manifest, digest, digest, _repo(commit="b" * 40))
    assert len(moved) == 1
    assert "another commit" in moved[0]
    # a run that started where git could not run has no code identity: the certificate says so, whatever it reads now
    blind = {**manifest, "code": {"r": None}}
    unknown = nautilus_report._identity_caveats(blind, digest, digest, {"r": None})
    assert len(unknown) == 1
    assert "git could not say" in unknown[0]


def test_a_case_file_reads_the_same_numbers_as_vulcan3_does(tmp_path, monkeypatch):
    """vulcan3 reads 1e-2 and 1.0e5 as floats, stock YAML as strings; a folder named like a config does not hide it."""
    from vulcan3 import config as vulcan3_config

    assert provenance._FLOAT_RE.pattern == vulcan3_config._FLOAT_RE.pattern
    case = tmp_path / "case.yaml"
    case.write_text("rtol: 1e-2\ndt_max: 1e5\nyconv_cri: 1.0e-2\nnz: 100\n")
    assert provenance.load_yaml(case, provenance._CaseLoader) == {
        "rtol": 0.01,
        "dt_max": 1.0e5,
        "yconv_cri": 0.01,
        "nz": 100,
    }
    assert provenance.load_yaml(case)["rtol"] == "1e-2"  # a spec's number written so is still refused as text
    monkeypatch.chdir(tmp_path)
    (tmp_path / "W39b").mkdir()
    assert provenance.case_config("W39b")[0].name == "W39b.yaml"


def test_the_posterior_read_gives_the_hash_of_the_bytes_it_read(tmp_path):
    """A file rewritten after the read must not change what the stamp says the arrays came from."""
    path = tmp_path / "p.npz"
    np.savez(path, theta=np.arange(3.0))
    want = provenance._sha256(path)
    post, sha = provenance._read_npz_hashed(path)
    np.savez(path, theta=np.zeros(3))
    assert sha == want
    assert sha != provenance._sha256(path)
    np.testing.assert_array_equal(post["theta"], np.arange(3.0))
