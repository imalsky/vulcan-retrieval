"""Run provenance: code, version and data identity, and the target manifest.

The target digest is the sha256 of the canonical manifest (``target_manifest``: resolved config, ordered priors,
observation arrays, opacity and CIA content, the case's files, code trees and versions, the solver environment, the
composition table, the JAX backend and both packages' fixed numbers; every path relative to the repo root). A run writes
the manifest beside its outputs and binds its checkpoint to the digest, so a resume across a change is refused.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from os.path import relpath
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from vulcan_forward.constants import BAR_CGS

from retrieval_framework import config_schema as C, constants

if TYPE_CHECKING:
    from collections.abc import Iterable

    from retrieval_framework.pipeline import Pipeline

__all__ = [
    "CASE_FILE",
    "MANIFEST_FILE",
    "REPOSITORIES",
    "TARGET_FREE_KEYS",
    "archived_manifest_digest",
    "baseline_c_to_o",
    "baseline_metallicity_solar",
    "case_config",
    "case_data_file",
    "case_inputs",
    "check_case_file",
    "load_yaml",
    "manifest_digest",
    "run_case",
    "science_data_identity",
    "target_digest",
    "target_manifest",
    "write_case_variant",
]

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
# Repository labels and their accepted checkout names; the NAS clone of VULCAN3 is VULCAN-JAX.
REPOSITORIES = {
    "VULCAN3": ("VULCAN3", "VULCAN-JAX", "jax-vulcan"),
    "vulcan-forward": ("vulcan-forward",),
    "vulcan-retrieval": ("vulcan-retrieval",),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_npz_hashed(path: Path) -> tuple[Any, str]:
    raw = path.read_bytes()  # one read: the hash names the bytes the arrays came from
    return np.load(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()


def _git_raw(repo: Path, *args: str) -> str | None:
    """Return stdout on a zero exit, possibly empty, or None.

    ``git status --porcelain`` on a clean tree exits 0 with no bytes; provenance must not record a repo as clean because
    git was missing.
    """
    try:
        r = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, errors="replace", timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _git(repo: Path, *args: str) -> str | None:
    """Return stdout on a zero exit, or None when empty or failed."""
    out = _git_raw(repo, *args)
    return out or None


def _src_state(repo: Path) -> str | None:
    """Return the uncommitted src/ state, tracked diff and untracked files, or None when git could not run."""
    diff = _git_raw(repo, "diff", "HEAD", "--", "src")
    others = _git_raw(repo, "ls-files", "--others", "--exclude-standard", "--", "src")
    if diff is None or others is None:
        return None
    parts = [diff]
    for rel in sorted(p for p in others.splitlines() if p.strip()):
        f = repo / rel
        parts.append(f"?? {rel} {_sha256(f) if f.is_file() else 'gone'}")
    return "\n".join(parts)


def _repo_states(workspace: Path | None = None) -> dict:
    """Return commit and dirty state per repository; ``dirty`` is None when git could not run."""
    workspace = WORKSPACE if workspace is None else Path(workspace)
    out: dict[str, Any] = {}
    for name, directory_names in REPOSITORIES.items():
        repo = next(
            (
                workspace / directory
                for directory in directory_names
                if _git(workspace / directory, "rev-parse", "HEAD")
            ),
            None,
        )
        head = _git(repo, "rev-parse", "HEAD") if repo is not None else None
        if head is None or repo is None:
            out[name] = None
            continue
        dirty = _git_raw(repo, "status", "--porcelain")
        # Scoped to src/: an uncommitted solver edit is a different target, while editing a PBS script must not break a
        # chained resume. Untracked src files count: a new module is invisible to `git diff HEAD`.
        diff = _src_state(repo)
        out[name] = {
            "commit": head,
            # The committed source tree: a commit that changes no file under src/ (docs, notes, a PBS script) keeps it.
            "src_tree": _git(repo, "rev-parse", "HEAD:src"),
            "dirty": None if dirty is None else bool(dirty),
            "dirty_files": [] if dirty is None else dirty.splitlines()[:20],
            "src_diff": (None if diff is None else hashlib.sha256(diff.encode()).hexdigest()),
            "checkout": repo.name,
        }
    return out


def _versions() -> dict:
    """Return the interpreter, platform and package versions."""
    out: dict[str, str | None] = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("jax", "jaxlib", "numpy", "scipy", "exojax"):
        try:
            out[mod] = __import__(mod).__version__
        except (ImportError, AttributeError):
            out[mod] = None
    for dist in ("vulcan3", "vulcan-forward", "vulcan-retrieval", "exogibbs"):  # exogibbs makes every cold start
        try:
            out[dist] = version(dist)
        except PackageNotFoundError:
            out[dist] = None
    return out


CIA_TABLES = ("H2-H2_2011.cia", "H2-He_2011.cia")


def science_data_identity(molecules: Iterable[str]) -> dict[str, Any]:
    """Return the content identity of the data that defines the radiative model, by sha256.

    The part of the target manifest a validation artifact can also record: it binds which opacity data a ladder
    measured. The CIA tables are outside git, and a swapped H2-He table changes the continuum a retrieval fits. An
    absent table raises from its read: a run read these tables, so a target that cannot name them is not that run's.

    Parameters
    ----------
    molecules : iterable of str
        The species with a k-table.

    Returns
    -------
    dict
        ``opacity_sha256`` and ``cia_sha256``.
    """
    from vulcan_forward import exomolop as _exo, paths as _fwd_paths

    from retrieval_framework.forward import config as _fwd_config  # noqa: F401  # hands the engine its data root

    cia = (_fwd_paths.cia_h2h2_file(), _fwd_paths.cia_h2he_file())
    return {
        "opacity_sha256": {str(m): _sha256(_exo.table_path(m)) for m in molecules},
        "cia_sha256": {name: _sha256(p) for name, p in zip(CIA_TABLES, cia, strict=True)},
    }


def _aerosol_identity(cfg: C.Config) -> dict[str, str]:
    """Return the sha256 of the condensate table a Mie cloud reads, by species; empty for another cloud model.

    The table is outside git and is rebuilt by hand, so nothing else can notice a swapped one. An absent table raises.
    """
    if not C.has_mie(cfg):
        return {}
    from vulcan_forward import aerosol

    from retrieval_framework.forward import config as _fwd_config  # noqa: F401  # hands the engine its data root

    species = str(C.need(cfg.mie_species, "mie_species"))
    return {species: _sha256(aerosol.table_path(species))}


def _stellar_identity(cfg: C.Config) -> str | None:
    """Return the sha256 of the stellar grid, which the heterogeneity term and an eclipse read; None without either."""
    if not (cfg.stellar_contamination or cfg.eclipse):
        return None
    from retrieval_framework import stellar

    return _sha256(stellar.grid_path())


def _vulcan3_root() -> Path:
    """Return the installed vulcan3 package directory, by find_spec: importing vulcan3 import-locks its network."""
    import importlib.util

    spec = importlib.util.find_spec("vulcan3")
    if spec is None or not spec.origin:
        raise ModuleNotFoundError("vulcan3 is not installed")
    return Path(spec.origin).resolve().parent


def _file_identity(path: Path) -> dict[str, str] | None:
    """Return a file's path, relative to the repo root as every manifest path is, and sha256; None when absent."""
    return {"path": relpath(path, REPO), "sha256": _sha256(path)} if path.is_file() else None


class _StrictLoader(yaml.SafeLoader):
    """A YAML loader that refuses duplicate keys, which PyYAML otherwise resolves to the last one."""


def _no_duplicates(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    """Construct a mapping, refusing a duplicate key."""
    seen = set()
    for k, _ in node.value:
        key = loader.construct_object(k)
        if key in seen:
            raise ValueError(f"duplicate key {key!r} at {node.start_mark}")
        seen.add(key)
    return loader.construct_mapping(node)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


class _CaseLoader(_StrictLoader):
    """A vulcan3 case file's loader: 1e-2 and 1.0e5 are floats, as in vulcan3.config (not importable before jax)."""


_FLOAT_RE = re.compile(
    r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?\.[0-9][0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
    re.VERBOSE,
)
_CaseLoader.add_implicit_resolver("tag:yaml.org,2002:float", _FLOAT_RE, list("-+0123456789."))


def load_yaml(path: Path, loader: type[yaml.SafeLoader] = _StrictLoader) -> Any:
    """Parse a YAML file, refusing a key stated twice.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    loader : type, optional
        ``_StrictLoader`` for a spec; ``_CaseLoader`` for a vulcan3 config.

    Returns
    -------
    Any
        The parsed document.

    Raises
    ------
    ValueError
        If a mapping states a key twice.
    """
    try:
        return yaml.load(path.read_text(), Loader=loader)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def case_config(name: str) -> tuple[Path, dict]:
    """Return the path and settings of a vulcan3 case config, resolved as vulcan3 does from the working directory.

    A path or ``*.yaml``, else ``./configs/<name>.yaml``, else the packaged one. The settings are the file's own: a
    vulcan3 config file states every key, and vulcan3 refuses one that does not.

    Parameters
    ----------
    name : str
        The case's config name or path.

    Returns
    -------
    tuple
        ``(path, settings)``.

    Raises
    ------
    FileNotFoundError
        If the config is not found.
    ValueError
        If the file does not parse to a mapping.
    """
    pkg = _vulcan3_root()
    p = Path(name)
    if not (p.suffix in (".yaml", ".yml") or p.is_file()):
        p = Path("configs") / f"{name}.yaml"
        if not p.is_file():
            p = pkg / "configs" / f"{name}.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"vulcan3 config {name!r} not found (resolved to {p})")
    settings = load_yaml(p, _CaseLoader)
    if not isinstance(settings, dict):
        raise ValueError(f"vulcan3 config {p} did not parse to a mapping")  # noqa: TRY004 (a bad file, not a bad argument)
    return p.resolve(), settings


# The chemistry settings a run reads from its vulcan3 config, which is their only source. vulcan3 derives dt_max from
# runtime when a file leaves it out, so a run's file states it.
_RUN_CASE_KEYS = (
    "network",
    "atom_list",
    "nz",
    "P_t",
    "use_photo",
    "use_condense",
    "yconv_cri",
    "count_min",
    "count_max",
    "dt_max",
    "rtol",
)


def write_case_variant(name: str, dst: Path, **changes: Any) -> Path:
    """Write a copy of a vulcan3 config with some values changed: a variant of a case is a whole file.

    vulcan3 checks the keys when it loads the copy.

    Parameters
    ----------
    name : str
        The config to copy, a name or a path.
    dst : pathlib.Path
        The file to write.
    **changes : Any
        The keys to change and their values.

    Returns
    -------
    pathlib.Path
        ``dst``.
    """
    _, case = case_config(name)
    dst.write_text(yaml.safe_dump({**case, **changes}, sort_keys=False))
    return dst


def run_case(name: str) -> dict:
    """Return the settings of a run's vulcan3 config, the only source of the run's chemistry settings.

    Parameters
    ----------
    name : str
        The case's config name or path.

    Returns
    -------
    dict
        The file's settings.

    Raises
    ------
    ValueError
        If the file leaves out a key of vulcan3's template or a setting the run reads, or its ``P_t`` is not kept by
        the conversion to bar and back (the engine sets the chemistry top from the RT top, in bar).
    """
    path, case = case_config(name)
    # vulcan3 refuses the same file when it loads it, at the model build: here the refusal is at spec load.
    omitted = sorted(set(load_yaml(_vulcan3_root() / "configs" / "default.yaml", _CaseLoader)) - set(case))
    if omitted:
        raise ValueError(
            f"{path} omits vulcan3 config key(s) {omitted}: a vulcan3 config states every key of vulcan3's "
            "configs/default.yaml. Copy them from there and set them for this case."
        )
    absent = [k for k in _RUN_CASE_KEYS if k not in case or case[k] is None]
    if absent:
        raise ValueError(
            f"{path} does not state {absent}: a run reads each from its vulcan3 config, and no other file sets them"
        )
    top = float(case["P_t"])
    if top / BAR_CGS * BAR_CGS != top:
        raise ValueError(
            f"{path}: P_t={case['P_t']!r} dyn cm^-2 changes when converted to bar and back, so the engine would not "
            "keep it. State a top pressure that is a round number of bar."
        )
    return case


def check_case_file(out_dir: Path, name: str) -> None:
    """Refuse a vulcan3 config, atmosphere or stellar-flux file that is not the one the run in ``out_dir`` solved with.

    A finished run's chemistry is that of the files it ran with, which its manifest binds by sha256. Its directory
    keeps the config as ``CASE_FILE``, and that copy is checked too.

    Parameters
    ----------
    out_dir : pathlib.Path
        The run's output directory.
    name : str
        The case's config name or path.

    Raises
    ------
    RuntimeError
        If a file's sha256 is not the manifest's.
    """
    ran = json.loads((out_dir / MANIFEST_FILE).read_text())["case_inputs"]
    now = {**C.need(case_inputs(name), "vulcan_cfg_name"), "config copy": _file_identity(out_dir / CASE_FILE)}
    labels = {
        "config": "vulcan3 config",
        "config copy": "vulcan3 config",
        "atm_file": "atmosphere file",
        "sflux_file": "stellar-flux file",
    }
    for key, have in now.items():
        want = (ran.get("config" if key == "config copy" else key) or {}).get("sha256", "<none>")
        if have is None or have["sha256"] != want:
            raise RuntimeError(
                f"{have and have['path']} is not the {labels.get(key, key)} the run in {out_dir} "
                f"solved with (sha256 {have and have['sha256'][:12]}, the run's {want[:12]}). The run's copy of its "
                f"vulcan3 config is {CASE_FILE} there: restore the file the run used."
            )


def _start_abundances(name: str) -> tuple[Path, float, float]:
    """Return a case config's path, C_H and O_H, refusing a case whose start composition is not those two numbers."""
    path, case = case_config(name)
    if case.get("use_solar") is not False:
        raise ValueError(
            f"{path}: use_solar is {case.get('use_solar')!r}, so the baseline composition is vulcan3's preset "
            f"{case.get('fastchem_solar_abundance_file')!r}, which the report does not read. State C_H and O_H with "
            "use_solar: false in the case config."
        )
    if case.get("ini_mix") != "EQ":
        raise ValueError(
            f"{path}: ini_mix is {case.get('ini_mix')!r}, so the start column's composition comes from that column, "
            "not from C_H and O_H, which this reader uses. Report C/O and metallicity on an EQ case, or derive them "
            "from the start column."
        )
    if case["sequestered_frac"]:
        raise ValueError(
            f"{path}: sequestered_frac is {case['sequestered_frac']!r}, which removes part of an element from the "
            "start column, so C_H and O_H are not its composition. Report C/O and metallicity on a case without it."
        )
    c_h, o_h = float(case["C_H"]), float(case["O_H"])
    if not (c_h > 0.0 and o_h > 0.0):
        raise ValueError(f"{path}: C_H={c_h}, O_H={o_h}: both must be positive for a baseline composition")
    return path, c_h, o_h


def baseline_c_to_o(name: str) -> float:
    """Return the C/O of a case's baseline composition, the ratio that ``exp(c_o)`` multiplies.

    Read from the case's vulcan3 config, as ``C_H / O_H``: the elemental inventory of the equilibrium start, which the
    engine's C/O knob scales. ``_start_abundances`` raises ``ValueError`` for a case that takes its abundances from
    vulcan3's solar preset, whose start is not the equilibrium one, that sequesters part of an element, or whose C_H or
    O_H is not positive.

    Parameters
    ----------
    name : str
        The case's config name or path.

    Returns
    -------
    float
        C/O by number.
    """
    _, c_h, o_h = _start_abundances(name)
    return c_h / o_h


def baseline_metallicity_solar(name: str) -> float:
    """Return a case's baseline metallicity in solar units: its O_H over the Lodders (2020) photospheric O/H.

    Refuses the cases ``baseline_c_to_o`` refuses.

    Parameters
    ----------
    name : str
        The case's config name or path.

    Returns
    -------
    float
        O/H over solar.
    """
    _, _, o_h = _start_abundances(name)
    return o_h / 10.0 ** (constants.LODDERS2020_LOG_EPS["O"] - 12.0)


def case_data_file(rel: str | Path) -> Path:
    """Return a case's data path, resolved as ``vulcan3.paths.resolve_data_path`` does.

    Parameters
    ----------
    rel : str or pathlib.Path
        The path in the config.

    Returns
    -------
    pathlib.Path
        Absolute, else under the working directory, else under the package.
    """
    rel = Path(rel)
    return (rel if rel.is_absolute() or rel.exists() else _vulcan3_root() / rel).resolve()


def case_inputs(name: str | None) -> dict | None:
    """Return the sha256 of the case's vulcan3 config and each data file it reads: a path-style case's only identity.

    Parameters
    ----------
    name : str
        The case's config name or path; empty returns None.

    Returns
    -------
    dict or None
        The ``config`` identity and those of ``atm_file``, ``sflux_file`` and each data file the case reads.

    Raises
    ------
    KeyError
        The case reads a file (``top_BC_flux_file``, ``bot_BC_flux_file``, ``vul_ini``) it does not name.
    """
    if not name:
        return None
    path, case = case_config(name)
    # vulcan3's own conditions for reading each file (runtime_validation).
    reads = {"top_BC_flux_file": case.get("use_topflux"), "bot_BC_flux_file": case.get("use_botflux")}
    reads["vul_ini"] = bool({"vulcan_ini", "table"} & {case.get("atm_type"), case.get("ini_mix")})
    keys = ["atm_file", "sflux_file", *(k for k, read in reads.items() if read)]
    if missing := [k for k in keys if k not in case]:
        raise KeyError(f"{path} reads {missing} but does not name them: add each key to it")
    return {"config": _file_identity(path)} | {k: _file_identity(case_data_file(case[k])) for k in keys}


def _data_identity(out_dir: Path, cfg_dict: dict) -> dict:
    """Hash the observations and record the resolved data and VULCAN inputs."""
    ident: dict[str, Any] = {}
    obs = out_dir / "observations.npz"
    ident["observations"] = (
        {"path": str(obs), "sha256": _sha256(obs), "bytes": obs.stat().st_size} if obs.is_file() else None
    )

    # Resolve through the engine: paths.set_data_root takes precedence over
    # $VULCAN_FORWARD_DATA. Both are recorded, each under its own name.
    ident["VULCAN_FORWARD_DATA"] = os.environ.get("VULCAN_FORWARD_DATA")
    root = None
    try:
        from vulcan_forward import paths as _fwd_paths

        from retrieval_framework.forward import config as _fwd_config  # noqa: F401  # hands the engine its data root

        root = Path(_fwd_paths.data_root())
    except Exception as exc:
        # Never silently null: a check that cannot run says why it could not.
        ident["engine_data_error"] = f"{type(exc).__name__}: {exc}"
    ident["data_root_resolved"] = str(root) if root is not None else None

    net = cfg_dict.get("vulcan_cfg_name")
    ident["vulcan_cfg_name"] = net
    try:
        ident["case_inputs"] = case_inputs(net)
    # broad: a provenance collector records any failure instead of raising
    except Exception as exc:
        ident["case_inputs_error"] = f"{type(exc).__name__}: {exc}"
    try:
        # the reaction network the case file names; hash the exact file
        npath = case_data_file(run_case(C.need(net, "vulcan_cfg_name"))["network"])
        ident["network_file"] = {"path": str(npath), "sha256": _sha256(npath)}
    # broad: a provenance collector records any failure instead of raising
    except Exception as exc:
        ident["network_file_error"] = f"{type(exc).__name__}: {exc}"
    return ident


# Keys a chained job may differ in: the walltime governor is per job, the RT chunk size is a batch split, numerically
# identical at any width, and the label and the Kzz ceiling are read only by the report, not by the likelihood.
# Everything else is bound.
TARGET_FREE_KEYS = frozenset({"out_dir", "run_label", "walltime_seconds", "smc_rt_chunk", "report_kzz_ceiling_x"})


def _composition_file() -> dict[str, str]:
    """Return the table vulcan3 freezes at first import: the loaded one, else ``VULCAN3_COM_FILE`` or its default."""
    loaded = sys.modules.get("vulcan3.composition")
    if loaded is not None:
        path = Path(loaded.COM_FILE_PATH).resolve()
    else:
        value = os.environ.get("VULCAN3_COM_FILE")
        if value is None:
            value = str(yaml.safe_load((_vulcan3_root() / "configs" / "default.yaml").read_text())["com_file"])
        path = case_data_file(value)
    pkg = _vulcan3_root()  # a packaged table is named inside the package, so the clone's folder name is no target
    rel = f"vulcan3/{path.relative_to(pkg)}" if path.is_relative_to(pkg) else relpath(path, REPO)
    return {"path": rel, "sha256": _sha256(path)}


def _tree_sha256(path: Path) -> str:
    """Return the sha256 of a file, or of a folder's relative paths and file contents in sorted order."""
    if path.is_file():
        return _sha256(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist: a run that read it cannot be identified without it")
    h = hashlib.sha256()
    for f in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(str(f.relative_to(path)).encode())
        h.update(_sha256(f).encode())
    return h.hexdigest()


def _external_chemistry_inputs(cfg: C.Config) -> dict[str, dict[str, str]]:
    """Return the network, NASA9 folder, abundance preset and cross sections that resolve outside vulcan3's package.

    The packaged ones are bound by vulcan3's code state. The cross sections count only with photochemistry on, when
    vulcan3 reads them.
    """
    pkg = _vulcan3_root()
    _, case = case_config(C.need(cfg.vulcan_cfg_name, "vulcan_cfg_name"))
    net = case_data_file(case["network"])
    preset = case_data_file(case["fastchem_solar_abundance_file"])
    inputs = [("network", net), ("nasa9", net.parent / "NASA9"), ("abundance_preset", preset)]
    if case["use_photo"]:
        inputs.append(("cross_folder", case_data_file(case["cross_folder"])))
    return {k: {"path": relpath(f, REPO), "sha256": _tree_sha256(f)} for k, f in inputs if not f.is_relative_to(pkg)}


def target_manifest(cfg: C.Config, pipe: Pipeline) -> dict[str, Any]:
    """Return everything that defines the target a checkpoint's numbers belong to.

    A resume that changes any of this splices two densities into one evidence integral, which nothing downstream can
    detect.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.
    pipe : pipeline.Pipeline
        The pipeline, with its observations set.

    Returns
    -------
    dict
        The manifest.
    """
    from dataclasses import asdict

    import jax
    from vulcan_forward import constants as engine_constants

    cfg_bound = {k: v for k, v in asdict(cfg).items() if k not in TARGET_FREE_KEYS}
    # Relative to the resolved repo root, as every path here: $VULCAN_PROJECT_ROOT may reach the data through a link.
    cfg_bound["obs_dir"] = cfg.obs_dir and relpath(Path(cfg.obs_dir).resolve(), REPO)

    # The likelihood's actual inputs, not the file paths that produced them.
    h = hashlib.sha256()
    for a in (*(pipe.obs.get(k, ()) for k in ("wl", "wl_lo", "wl_hi", "correlation")), pipe.obs_depth, pipe.obs_sigma):
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    h.update("\x00".join(map(str, pipe.obs.get("group", []))).encode())

    return {
        # Bumped when the manifest's fields change, or the evaluators' keep/reject or start logic changes the target.
        "manifest_version": 14,
        "config": cfg_bound,
        "params": {
            "names": list(pipe.names),
            "prior_types": list(pipe.prior_types),
            "prior_lo": np.asarray(pipe.param_prior_lo, float).tolist(),
            "prior_hi": np.asarray(pipe.param_prior_hi, float).tolist(),
        },
        "groups": list(pipe.groups),
        "observations_sha256": h.hexdigest(),
        "n_bin": int(pipe.n_bin),
        **science_data_identity(C.need(cfg.molecules, "molecules")),
        "aerosol_sha256": _aerosol_identity(cfg),
        "stellar_grid_sha256": _stellar_identity(cfg),
        "case_inputs": case_inputs(cfg.vulcan_cfg_name),
        # The source tree binds the run, not the commit: a docs-only commit must not refuse a resume, so the commit is
        # recorded but not hashed (`_canonical`). Not dirty_files: that list churns with any scratch edit, while
        # src_diff moves only when the uncommitted code changes.
        "code": {
            r: None
            if s is None
            else {
                "commit": s.get("commit"),
                "src_tree": s.get("src_tree"),
                "dirty": s.get("dirty"),
                "src_diff": s.get("src_diff"),
            }
            for r, s in _repo_states().items()
        },
        "versions": _versions(),
        # The solver moves every column at the convergence scale, so a resume must not switch it. The RHS form and the
        # ffi kernel's forced buffer variant are bound the same way.
        # Each is the environment's own value, None when unset: a run's spec sets or unsets every one.
        "vulcan3_solver": os.environ.get("VULCAN3_SOLVER"),
        "vulcan3_chem_rhs": os.environ.get("VULCAN3_CHEM_RHS"),
        "vulcan3_bt_buffers": os.environ.get("VULCAN3_BT_BUFFERS"),
        # The rest of the spec's runtime block: XLA's flags and memory fraction move the compiled programs.
        "runtime": {k: os.environ.get(k) for k in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION")},
        "composition_file": _composition_file(),
        "external_chemistry_inputs": _external_chemistry_inputs(cfg),
        "jax_backend": jax.default_backend(),
        "fixed_values": {
            "vulcan-retrieval": constants.fixed_values(),
            "vulcan-forward": engine_constants.fixed_values(),
        },
    }


MANIFEST_FILE = "target_manifest.json"
CASE_FILE = "vulcan_cfg.yaml"  # the run directory's copy of the vulcan3 config the run solved with


def _canonical(manifest: dict) -> str:
    """Return the one serialization the digest is taken over, shared by the live digest and the archived re-hash.

    From version 6 a repository's ``dirty`` is recorded but not hashed: editing a PBS script must not break a chained
    resume, and ``src_diff`` binds the source. From version 11 the ``commit`` is recorded but not hashed: ``src_tree``
    binds the code. An older archived manifest hashes as it was written.
    """
    version = manifest.get("manifest_version", 0)
    if version >= 6:
        unhashed = {"dirty", "commit"} if version >= 11 else {"dirty"}
        code = {
            r: s if s is None else {k: v for k, v in s.items() if k not in unhashed}
            for r, s in manifest["code"].items()
        }
        manifest = {**manifest, "code": code}
    return json.dumps(manifest, sort_keys=True, default=str)


def target_digest(cfg: C.Config, pipe: Pipeline) -> str:
    """Return the sha256 of the canonical target manifest.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.
    pipe : pipeline.Pipeline
        The pipeline, with its observations set.

    Returns
    -------
    str
        The digest.
    """
    return manifest_digest(target_manifest(cfg, pipe))


def manifest_digest(manifest: dict) -> str:
    """Return the sha256 of a target manifest's canonical form."""
    return hashlib.sha256(_canonical(manifest).encode()).hexdigest()


def archived_manifest_digest(out_dir: Path) -> str | None:
    """Return the digest of the manifest archived in a run directory, or None if absent.

    A run started in an old directory can leave a new manifest beside old samples; re-hashing the archived document
    detects that.

    Parameters
    ----------
    out_dir : pathlib.Path
        The run's output directory.

    Returns
    -------
    str or None
        The digest, or a message starting ``unreadable:``.
    """
    p = Path(out_dir) / MANIFEST_FILE
    if not p.is_file():
        return None
    try:
        return manifest_digest(json.loads(p.read_text()))
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        return f"unreadable: {type(exc).__name__}: {exc}"
