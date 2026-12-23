"""The run specification, ``runs/<case>/<name>.yaml``, and a run's identity files.

Sections: ``runtime`` (the environment the engine is imported under), ``sampler`` (nautilus) and ``config`` (fields of
``config_schema.Config``, flat). The run's name is the file stem and its output directory
``<repo>/output/<case>/<name>_nautilus``. A spec is one whole file: it takes no key from another file, and no key has a
default. It states every key of ``runtime`` and ``sampler``, every ``config`` key each case states
(``case_keys.CASE_KEYS``) and those its mode reads (``case_keys.required_keys``); a key its mode does not read is
refused (``case_keys.refused_keys``). Loading writes no environment and imports no jax; ``export_runtime`` writes the
runtime block before the engine is imported and refuses a value that disagrees.

    python -m retrieval_framework.run_setup runs/<case>/<name>.yaml   # the runtime as export lines
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import shlex
import socket
import sys
import types
import typing
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from vulcan_forward.constants import check_core_molecules

from retrieval_framework import case_keys, config_schema as C, constants, hardware

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import ModuleType

    from retrieval_framework.pipeline import Pipeline

__all__ = [
    "LOCK_FILE",
    "TALLY_FILE",
    "Runtime",
    "Sampler",
    "Spec",
    "check_inputs",
    "check_run_dir",
    "export_runtime",
    "files_digest",
    "load_spec",
    "lock_run_dir",
    "main",
    "output_base",
    "runtime_env_updates",
    "set_observations",
    "setup_logging",
    "spec_digest",
    "write_run_identity",
]

log = logging.getLogger("retrieval")

TALLY_FILE = "nautilus_tally.json"
LOCK_FILE = "run.lock"  # in the run directory: held by the run that writes there
SECTIONS = ("runtime", "sampler", "config")
# Top-level keys a spec refuses, each with what to do instead.
_REMOVED_SECTIONS = {
    "base": "a spec is one whole file: copy the keys of the file it named into this one",
    "unset": "a spec is one whole file: leave out the key instead",
}
# Config keys a spec refuses, each with what to do instead.
_IN_THE_CASE_FILE = "set it in the vulcan3 config the spec names (vulcan_cfg_name), the only file that holds it"
_REMOVED_CONFIG_KEYS = {
    "use_rayleigh": "H2 and He Rayleigh scattering is in every retrieval: drop the key",
    **dict.fromkeys(
        ("network", "atom_list", "nz", "use_photo", "yconv_cri", "count_min", "count_max", "dt_max"), _IN_THE_CASE_FILE
    ),
    "art_ptop_bar": "the model top is P_t of the vulcan3 config the spec names: set it there",
    "cfg_overrides": "a run file changes no key of its vulcan3 config: copy that file, change the keys there and "
    "name the copy as vulcan_cfg_name",
}


@dataclass(frozen=True)
class Runtime:
    """Import-frozen engine settings, one environment variable each; a spec states all five.

    None (YAML null) means the variable must be unset.

    Attributes
    ----------
    solver : str
        VULCAN3_SOLVER: fast, ffi or reference.
    chem_rhs : str
        VULCAN3_CHEM_RHS: codegen or grouped.
    bt_buffers : int, optional
        VULCAN3_BT_BUFFERS: 1, 2 or None (per call).
    gpu_memory_fraction : float, optional
        XLA_PYTHON_CLIENT_MEM_FRACTION.
    xla_flags : str, optional
        XLA_FLAGS.
    """

    solver: str
    chem_rhs: str
    bt_buffers: int | None
    gpu_memory_fraction: float | None
    xla_flags: str | None

    def env(self) -> dict[str, str | None]:
        """Return the block as environment values.

        Returns
        -------
        dict
            Variable name to value, None for unset.
        """
        return {
            "VULCAN3_SOLVER": self.solver,
            "VULCAN3_CHEM_RHS": self.chem_rhs,
            "VULCAN3_BT_BUFFERS": None if self.bt_buffers is None else str(self.bt_buffers),
            "XLA_PYTHON_CLIENT_MEM_FRACTION": (
                None if self.gpu_memory_fraction is None else repr(float(self.gpu_memory_fraction))
            ),
            "XLA_FLAGS": self.xla_flags,
        }


@dataclass(frozen=True)
class Sampler:
    """The nautilus settings; a spec states all four.

    Attributes
    ----------
    n_live : int
        Live points.
    n_eff : int
        Effective posterior samples at which nautilus stops.
    n_batch : int
        Points per batch.
    warm_starts : bool
        Experimental: continue each solve from the nearest certified column, so the likelihood depends on the
        evaluation order. False starts every solve cold.
    """

    n_live: int
    n_eff: int
    n_batch: int
    warm_starts: bool


@dataclass(frozen=True)
class Spec:
    """One resolved run specification.

    Attributes
    ----------
    path : pathlib.Path
        The spec file.
    name : str
        The run's name, the file stem.
    cfg : config_schema.Config
        The configuration.
    sampler : Sampler
        The nautilus settings.
    runtime : Runtime
        The engine's environment.
    """

    path: Path
    name: str
    cfg: C.Config
    sampler: Sampler
    runtime: Runtime


def _read(path: Path) -> dict[str, Any]:
    """Read one spec file and check its top-level keys."""
    from retrieval_framework import provenance

    doc = provenance.load_yaml(path)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: the document must be a mapping")  # noqa: TRY004  # every refusal at load is a ValueError
    removed = sorted(set(doc) & set(_REMOVED_SECTIONS))
    if removed:
        raise ValueError(f"{path}: " + "; ".join(f"`{k}:` was removed, {_REMOVED_SECTIONS[k]}" for k in removed))
    bad = set(doc) - set(SECTIONS)
    if bad:
        raise ValueError(f"{path}: unknown top-level key(s) {sorted(bad)}; allowed: {SECTIONS}")
    for s in SECTIONS:
        if not isinstance(doc.get(s), dict):
            raise ValueError(f"{path}: `{s}:` must be a mapping of its keys, got {doc.get(s)!r}")  # noqa: TRY004  # every refusal at load is a ValueError
    return doc


def _tuples(v: Any) -> Any:
    """Return a YAML value with its lists as tuples, the Config annotations."""
    if isinstance(v, list):
        return tuple(_tuples(x) for x in v)
    if isinstance(v, dict):
        return {k: _tuples(x) for k, x in v.items()}
    return v


def _check(where: str, key: str, value: Any, hint: Any) -> None:  # noqa: C901  # one branch per annotation form
    """Check ``value`` against the field annotation ``hint``; a str for a number names the YAML exponent trap."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):  # X | None
        if value is None and type(None) in args:
            return
        _check(where, key, value, next(a for a in args if a is not type(None)))
        return
    if hint is Any or hint is object:
        return
    if origin in (tuple, dict):
        if not isinstance(value, origin):
            raise TypeError(f"{where}: `{key}` must be a {origin.__name__}, got {value!r}")
        if origin is tuple and args:
            elem = args[0] if (len(args) == 2 and args[1] is Ellipsis) else None
            if elem is None and len(value) != len(args):
                raise TypeError(f"{where}: `{key}` must hold {len(args)} values, got {value!r}")
            for i, x in enumerate(value):
                _check(where, f"{key}[{i}]", x, elem if elem is not None else args[i])
        if origin is dict and args:
            for k, x in value.items():
                _check(where, f"{key} key {k!r}", k, args[0])
                _check(where, f"{key}[{k!r}]", x, args[1])
        return
    if hint is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{where}: `{key}` must be true or false, got {value!r}")
        return
    if hint in (int, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            extra = " (YAML reads 1e11 as text: write 1.0e+11)" if isinstance(value, str) else ""
            raise TypeError(f"{where}: `{key}` must be a number, got {value!r}{extra}")
        if hint is int and not isinstance(value, int):
            raise TypeError(f"{where}: `{key}` must be an integer, got {value!r}")
        return
    if hint is str:
        if not isinstance(value, str):
            raise TypeError(f"{where}: `{key}` must be text, got {value!r}")
        return
    if hint is Path:
        if not isinstance(value, (str, Path)):
            raise TypeError(f"{where}: `{key}` must be a path, got {value!r}")
        return


def _build(cls: Any, mapping: dict[str, Any], where: str) -> Any:
    """Build a frozen dataclass from a YAML mapping, refusing unknown keys and type-checking every value."""
    hints = typing.get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    bad = set(mapping) - set(names)
    if bad:
        raise ValueError(f"{where}: unknown key(s) {sorted(bad)}; the fields are {names}")
    missing = [n for n in names if n not in mapping]
    if missing:
        raise ValueError(f"{where}: missing key(s) {missing}: a spec states every key, and none has a default")
    for k, v in mapping.items():
        _check(where, k, v, hints[k])
    return cls(**mapping)


def _check_runtime(rt: Runtime, where: str) -> None:
    """Refuse a runtime value the engine has no meaning for."""
    if rt.solver not in ("fast", "ffi", "reference"):
        raise ValueError(f"{where}: solver {rt.solver!r} is not fast, ffi or reference")
    if rt.chem_rhs not in ("codegen", "grouped"):
        raise ValueError(f"{where}: chem_rhs {rt.chem_rhs!r} is not codegen or grouped")
    if rt.bt_buffers not in (None, 1, 2):
        raise ValueError(f"{where}: bt_buffers {rt.bt_buffers!r} is not 1, 2 or null")
    if rt.gpu_memory_fraction is not None and not 0.0 < rt.gpu_memory_fraction <= 1.0:
        raise ValueError(f"{where}: gpu_memory_fraction {rt.gpu_memory_fraction!r} is not in (0, 1]")


def output_base(run_dir: Path) -> Path:
    """Return where a case's generated artifacts go.

    Parameters
    ----------
    run_dir : pathlib.Path
        The directory holding the spec.

    Returns
    -------
    pathlib.Path
        ``<repo>/output/<case>/`` for a case under ``<repo>/runs/``, else ``<run_dir>/output``.
    """
    run_dir = Path(run_dir).resolve()
    if run_dir.parent.name == "runs":
        return run_dir.parents[1] / "output" / run_dir.name
    return run_dir / "output"


def load_spec(path: str | Path) -> Spec:
    """Return the run specification at ``path``, validated.

    Parameters
    ----------
    path : str or pathlib.Path
        The spec file.

    Returns
    -------
    Spec
        The resolved specification.

    Raises
    ------
    ValueError
        On a bad file, key or value.
    """
    path = Path(path).resolve()
    if path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"{path}: a run specification is a .yaml file")
    sections = _read(path)

    runtime = _build(Runtime, sections["runtime"], f"{path.name} runtime")
    sampler = _build(Sampler, sections["sampler"], f"{path.name} sampler")
    _check_runtime(runtime, f"{path.name} runtime")
    if sampler.n_live < 2 or sampler.n_eff < 1 or sampler.n_batch < 1:
        raise ValueError(f"{path.name} sampler: n_live, n_eff and n_batch must be positive")

    cfgd = {k: _tuples(v) for k, v in sections["config"].items()}  # lists become tuples (the Config annotations)
    where = f"{path.name} config"
    if "out_dir" in cfgd:
        raise ValueError(f"{where}: `out_dir` is derived from the file name, never a key")
    removed = sorted(set(cfgd) & set(_REMOVED_CONFIG_KEYS))
    if removed:
        raise ValueError(f"{where}: " + "; ".join(f"`{k}` was removed, {_REMOVED_CONFIG_KEYS[k]}" for k in removed))
    names = {f.name for f in fields(C.Config)}
    bad = set(cfgd) - names
    if bad:
        raise ValueError(f"{where}: unknown key(s) {sorted(bad)}: not fields of config_schema.Config")
    missing = sorted(case_keys.CASE_KEYS - set(cfgd))
    if missing:
        raise ValueError(f"{where}: missing key(s) {missing}: every spec states each, and none has a default")
    hints = typing.get_type_hints(C.Config)
    for k, v in cfgd.items():
        _check(where, k, v, hints[k])
    if cfgd["obs_dir"] is not None:
        if not str(cfgd["obs_dir"]).strip():
            raise ValueError(f"{where}: `obs_dir` is empty: name the data folder, or null for the synthetic grid")
        od = Path(cfgd["obs_dir"])
        if not od.is_absolute():
            from retrieval_framework.forward import config as fwd_config  # the repo root (no jax)

            od = fwd_config.REPO_DIR / od
        cfgd["obs_dir"] = od
    name = path.stem
    cfg = C.Config(**cfgd, out_dir=output_base(path.parent) / f"{name}_nautilus")
    refused = case_keys.refused_keys(cfg)
    dead = sorted(set(cfgd) & set(refused))
    if dead:
        raise ValueError(
            f"{where}: {dead} would change nothing: " + "; ".join(f"{k}: {refused[k]}" for k in dead) + ". Drop them."
        )
    C.validate_config(cfg)
    if cfg.obs_dir is None and not cfg.generate_synthetic_data:
        raise ValueError(
            f"{where}: obs_dir is null and generate_synthetic_data is false: nothing to fit. Name a data source, or "
            "set generate_synthetic_data: true for a synthetic run on the synthetic grid"
        )
    unlisted = check_core_molecules(
        list(C.need(cfg.molecules, "molecules")),
        float(C.need(cfg.nu_min, "nu_min")),
        float(C.need(cfg.nu_max, "nu_max")),
    )
    if unlisted:
        log.warning(
            "%s: %s absorb in the model band and are not in `molecules`: their features are missing from the model",
            where,
            unlisted,
        )
    return Spec(path=path, name=name, cfg=cfg, sampler=sampler, runtime=runtime)


def files_digest(spec_file: Path, case_file: Path) -> str:
    """Return the sha256 over the bytes of a spec file and of its vulcan3 config, the two files that set a run.

    Parameters
    ----------
    spec_file : pathlib.Path
        The run specification.
    case_file : pathlib.Path
        The vulcan3 config it names.

    Returns
    -------
    str
        The digest.
    """
    return hashlib.sha256(spec_file.read_bytes() + b"\x00" + case_file.read_bytes()).hexdigest()


def spec_digest(spec: Spec) -> str:
    """Return the ``files_digest`` of a spec and the vulcan3 config it names.

    ``submit.py`` records it and the job refuses a run whose spec or vulcan3 config was edited while the job was
    queued.

    Parameters
    ----------
    spec : Spec
        The specification.

    Returns
    -------
    str
        The digest.
    """
    from retrieval_framework import provenance

    return files_digest(spec.path, provenance.case_config(C.need(spec.cfg.vulcan_cfg_name, "vulcan_cfg_name"))[0])


def check_run_dir(out: Path, resume: bool, warm: bool, nuisance: bool) -> None:
    """Refuse a resume that lacks a checkpoint, tally, anchors or nuisance file, and a fresh run into a used directory.

    An empty ``anchors/`` on a fresh run is a run stopped before its first chunk, and is not refused. A resume has run
    a chunk, so a warm one needs its anchors (else every later chunk starts cold) and an integrated nuisance its
    statistics (else the posterior fails after the sampling is spent).

    Parameters
    ----------
    out : pathlib.Path
        The run's output directory.
    resume : bool
        Whether this is a resume.
    warm : bool
        Whether the run is warm-started (``sampler.warm_starts``).
    nuisance : bool
        Whether the run integrates its nuisance parameters (``config.integrate_nuisance``).

    Raises
    ------
    FileNotFoundError
        On a resume with no checkpoint, no tally, no anchors of a warm run or no nuisance file of an integrated one.
    FileExistsError
        On a fresh run into a previous run's directory.
    """
    ckpt = Path(out) / "nautilus_checkpoint.hdf5"
    if resume and not ckpt.exists():
        raise FileNotFoundError(f"--resume but no checkpoint at {ckpt}; drop --resume to start a fresh run.")
    tally = Path(out) / TALLY_FILE
    if resume and not tally.exists():
        raise FileNotFoundError(
            f"--resume but {tally} is missing, so the rejection and warm-start counts of the earlier jobs are lost. "
            "Restore it, or start the run again in an empty directory."
        )
    for needed, folder, pattern in ((warm, "anchors", "anchors_*.npz"), (nuisance, "nuisance", "nuisance_*.npz")):
        if resume and needed and not any((Path(out) / folder).glob(pattern)):
            raise FileNotFoundError(
                f"--resume but {Path(out) / folder} holds no {pattern}: the earlier jobs' {folder} are lost, and the "
                "run would go on without them. Restore the folder, or start the run again in an empty directory."
            )
    if not resume and (ckpt.exists() or any((Path(out) / "anchors").glob("anchors_*.npz"))):
        raise FileExistsError(
            f"{out} holds a previous nautilus run (checkpoint or anchors/): "
            "pass --resume to continue it, or copy the spec to a new file "
            "name for a fresh run."
        )


@contextmanager
def lock_run_dir(out: Path) -> Iterator[None]:
    """Hold an exclusive lock on a run directory, refusing a second run that would write the same files.

    ``fcntl.flock`` on ``LOCK_FILE`` in ``out``. The kernel releases the lock when its holder exits or dies, so a
    resume of a dead run starts. The holder writes its host, pid and PBS job id into the file for a refused launch to
    name.

    Parameters
    ----------
    out : pathlib.Path
        The run's output directory, which exists.

    Yields
    ------
    None
        While the lock is held.

    Raises
    ------
    RuntimeError
        If another process holds the lock.
    OSError
        If the file system of ``out`` does not support flock.
    """
    with (Path(out) / LOCK_FILE).open("a+") as fh:  # not "w": a refused launch must not erase the holder's record
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            raise RuntimeError(
                f"{out} is in use by another run ({fh.read().strip() or 'holder not recorded'}): two runs would write "
                "the same files. Wait for that run to end or stop it, then start this one (with --resume to continue "
                "its checkpoint)."
            ) from None
        except OSError as exc:
            raise OSError(
                exc.errno,
                f"the file system of {out} does not support flock ({exc.strerror}), so the run cannot lock its "
                "directory. Write the run's output on a file system that supports flock.",
            ) from exc
        fh.truncate(0)
        fh.write(f"pid {os.getpid()} on {socket.gethostname()}, PBS job {os.environ.get('PBS_JOBID', 'none')}\n")
        fh.flush()
        yield


def check_inputs(cfg: C.Config) -> None:
    """Refuse a config whose input files would only fail minutes into a job.

    Checks the network, the case's vulcan3 config and its atm and stellar-flux files, and every product of ``combo``. A
    named data source also needs ``constants.MIN_REAL_BINS`` bins in the fit window and one in every group, in a
    synthetic run too. Imports no jax.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.

    Raises
    ------
    FileNotFoundError
        If an input file is missing.
    ValueError
        If a named data source has too few bins.
    """
    from retrieval_framework import observations as OBS, provenance

    path, case = provenance.case_config(C.need(cfg.vulcan_cfg_name, "vulcan_cfg_name"))
    for key in ("network", "atm_file", "sflux_file"):
        f = provenance.case_data_file(case[key])
        if not f.is_file():
            raise FileNotFoundError(f"{path}: its {key} {f} does not exist")
    if not cfg.obs_dir:
        return
    obs = OBS.load_real_observations(cfg)
    empty = [g for g in C.need(cfg.combo, "combo") if g not in obs["groups"]]
    if len(obs["wl"]) < constants.MIN_REAL_BINS or empty:
        raise ValueError(
            f"{cfg.obs_dir}: {len(obs['wl'])} bins of {list(C.need(cfg.combo, 'combo'))} in the fit window "
            f"[{cfg.obs_wl_lo}, {cfg.obs_wl_hi}] um (groups with none: {empty}); a named data "
            f"source needs {constants.MIN_REAL_BINS} and one in every group. A synthetic run on the synthetic grid "
            "names no data source"
        )


def _same_number(var: str, have: str, want: str) -> bool:
    """Say whether the memory fraction is the spec's number spelled another way (0.90 for 0.9)."""
    if var != "XLA_PYTHON_CLIENT_MEM_FRACTION":
        return False
    try:
        return float(have) == float(want)
    except ValueError:
        return False


def runtime_env_updates(rt: Runtime, environ: Mapping[str, str]) -> dict[str, str | None]:
    """Return the runtime block as environment values, checked against ``environ``.

    Parameters
    ----------
    rt : Runtime
        The block.
    environ : mapping
        The environment.

    Returns
    -------
    dict
        Variable name to value, None for unset.

    Raises
    ------
    RuntimeError
        If a variable is set to a different value, or set when the block leaves it unset.
    """
    for var, want in rt.env().items():
        have = environ.get(var)
        if want is None and have:
            raise RuntimeError(
                f"{var}={have!r} is set in the environment but the spec's "
                "runtime block leaves it unset: unset it, or set it in the spec"
            )
        if want is not None and have is not None and have != want and not _same_number(var, have, want):
            raise RuntimeError(
                f"{var}={have!r} in the environment disagrees with the spec's "
                f"runtime block ({want!r}): unset it, the spec decides"
            )
    return rt.env()


def export_runtime(rt: Runtime) -> None:
    """Write the runtime block into the environment, before the engine is imported.

    Parameters
    ----------
    rt : Runtime
        The block.

    Raises
    ------
    RuntimeError
        If vulcan3 or jax is already imported.
    """
    for mod in ("vulcan3", "jax"):
        if mod in sys.modules:
            raise RuntimeError(f"export_runtime: {mod} is already imported; the runtime block must be exported first")
    for var, want in runtime_env_updates(rt, os.environ).items():
        if want is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = want


# JAX_LOG_COMPILES (run_nas.pbs) logs every traced function at WARNING; the run log keeps the compile times and the
# persistent-cache hits it is set for, not these thousands of tracing lines.
_JAX_TRACE_LINES = ("Finished tracing + transforming", "Finished jaxpr to MLIR module conversion", "Compiling ")
# vulcan3 warns at each trace under an outer jit that it cannot raise on a frozen column; every chemistry batch here
# checks termination_reason itself (pipeline._abort_if_frozen, the run's per-chunk check), so the warning is noise.
_VULCAN3_TRACED_CHECK = "A runner is traced under an outer jit or vmap, so it cannot raise DtMinFrozenError."


def _keep_record(record: logging.LogRecord) -> bool:
    msg = record.getMessage()
    if record.name.startswith("jax"):
        return not msg.startswith(_JAX_TRACE_LINES)
    return not (record.name.startswith("vulcan3") and msg.startswith(_VULCAN3_TRACED_CHECK))


def setup_logging(log_file: Path | None = None, mode: str = "a") -> None:
    """Log at INFO to stderr, and to ``log_file`` when given.

    JAX's per-function tracing lines and vulcan3's outer-jit warning are left out (`_keep_record`).

    Parameters
    ----------
    log_file : pathlib.Path, optional
        The log file.
    mode : str, optional
        Its open mode.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, mode=mode))
    for handler in handlers:
        handler.addFilter(_keep_record)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", handlers=handlers, force=True
    )


def write_run_identity(cfg: C.Config, pipe: Pipeline, spec: Spec, obs_save: dict) -> None:
    """Write config.json, observations.npz and the target manifest; call only after the resume-identity check.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.
    pipe : pipeline.Pipeline
        The pipeline.
    spec : Spec
        The specification.
    obs_save : dict
        The arrays of observations.npz.
    """
    from retrieval_framework import pipeline as P, provenance

    _write_config_json(cfg, pipe, spec)
    out: Path = cfg.out_dir  # type: ignore[assignment]  # load_spec sets it
    P.save_npz(out / "observations.npz", **obs_save)
    # The canonical manifest, not only its hash: a refused resume names the
    # keys that differ from it (run_nautilus._check_resume). The digest that
    # binds the checkpoint is the sha256 of this manifest's canonical form
    # (provenance._canonical: compact, sorted keys), not of the indented file.
    (out / provenance.MANIFEST_FILE).write_text(
        json.dumps(pipe.target_manifest, indent=2, sort_keys=True, default=str) + "\n"
    )


def _write_config_json(cfg: C.Config, pipe: Pipeline, spec: Spec) -> None:
    """Write config.json: the Config, the spec, the parameter table and the hardware."""
    d = asdict(cfg)
    d.update(
        {
            "spec": spec.name,
            "spec_file": str(spec.path),
            "sampler": asdict(spec.sampler),
            "runtime": asdict(spec.runtime),
            "inferred_param_names": pipe.names,
            "inferred_param_labels": pipe.labels,
            "inferred_param_kinds": pipe.kinds,
            "inferred_param_prior_types": pipe.prior_types,
            "inferred_param_prior_lo": pipe.param_prior_lo.tolist(),
            "inferred_param_prior_hi": pipe.param_prior_hi.tolist(),
            "inferred_param_truth": _output_truth(cfg, pipe).tolist(),
            "instrument_groups": pipe.groups,
            "n_obs_bins": int(pipe.n_bin),
            "real_bins": bool(pipe.real_bins),
            "n_chem_tp": int(pipe.n_chem_tp),
        }
    )
    d["hardware"] = hardware.hardware_profile()
    out: Path = cfg.out_dir  # type: ignore[assignment]  # load_spec sets it
    (out / "config.json").write_text(json.dumps(d, indent=2, default=str))


def set_observations(cfg: C.Config, pipe: Pipeline, P: ModuleType) -> dict[str, Any]:
    """Load real or synthetic observations into ``pipe``, once, and return the bundle to save; writes nothing.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.
    pipe : pipeline.Pipeline
        The pipeline.
    P : module
        ``retrieval_framework.pipeline``, which the caller has imported after the runtime export.

    Returns
    -------
    dict
        The arrays of observations.npz.
    """
    if cfg.generate_synthetic_data:
        log.info("Generating synthetic observations (injection at truth_*)...")
        o = P.generate_observations(pipe, seed=int(C.need(cfg.seed, "seed")))
        obs_save = {
            "wl": pipe.obs["wl"],
            "wl_lo": pipe.obs["wl_lo"],
            "wl_hi": pipe.obs["wl_hi"],
            "depth": o["depth"],
            "sigma": o["sigma"],
            "flux_true": o["flux_true"],
            "group": np.asarray(pipe.obs["group"], dtype=str),
            "synthetic": np.asarray(1, np.int32),
            "inferred_param_names": np.asarray(pipe.names, dtype="<U64"),
            "inferred_param_truth": np.asarray(pipe.param_truth),
        }
    else:
        o = P.load_real_into_pipe(pipe)
        obs_save = {
            "wl": pipe.obs["wl"],
            "wl_lo": pipe.obs["wl_lo"],
            "wl_hi": pipe.obs["wl_hi"],
            "depth": o["depth"],
            "sigma": o["sigma"],
            "group": np.asarray(pipe.obs["group"], dtype=str),
            "synthetic": np.asarray(0, np.int32),
        }
        if "correlation" in pipe.obs:
            obs_save["correlation"] = pipe.obs["correlation"]
        log.info("Using REAL observed spectrum: %s bins (%s)", pipe.n_bin, ", ".join(pipe.groups))
    return obs_save


def _output_truth(cfg: C.Config, pipe: Pipeline) -> np.ndarray:
    """Return the truth vector [n_dim] for outputs: the injected values, or NaN for real data."""
    if cfg.generate_synthetic_data:
        return np.asarray(pipe.param_truth, dtype=np.float64)
    return np.full(pipe.n_dim, np.nan, dtype=np.float64)


def main(argv: list[str] | None = None) -> None:
    """Print the spec's runtime block as shell ``export`` and ``unset`` lines.

    So a job script can put the kernel build and the preflight under the run's environment:
    ``eval "$(python -m retrieval_framework.run_setup <spec>)"``.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default ``sys.argv``.
    """
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("spec", help="runs/<case>/<name>.yaml")
    ap.add_argument("--digest", default=None, help="refuse unless the spec still has this spec_digest (submit.py's)")
    args = ap.parse_args(argv)
    spec = load_spec(args.spec)
    if args.digest is not None and spec_digest(spec) != args.digest:
        sys.exit(
            f"{spec.path}: the spec or its vulcan3 config changed after it was submitted (digest "
            f"{spec_digest(spec)}, submitted {args.digest}): resubmit it"
        )
    for var, val in spec.runtime.env().items():
        print(f"unset {var}" if val is None else f"export {var}={shlex.quote(val)}")


if __name__ == "__main__":
    main()
