"""One-command environment validation for the retrieval stack.

    python -m retrieval_framework.validate_env <PROJECT_ROOT> [--require-gpu] [--spec <file>]

Jobs are read-only on the environment, so every PBS job runs this first instead of pip. It aggregates failures into one
report that names the remedy, in import-order-safe sequence: the interpreter, jax, the three editable checkouts and
their versions under PROJECT_ROOT (the directory containing VULCAN3, vulcan-forward and vulcan-retrieval), the
cross-repo requirements, the exojax pin, the spec's inputs, the k-tables and CIA, exogibbs and the stock nautilus
release.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from retrieval_framework import config_schema as C

__all__ = ["main"]

SUPPORTED_PYTHON = (3, 10)
EXOJAX_PIN = "2.6.0"  # keep in lockstep with vulcan-forward's pyproject.toml
EXOGIBBS_MIN = "0.6.0"  # the Gibbs minimizer behind vulcan3.ini_abun.eq_seed

_ERRORS: list[str] = []


def _err(msg: str) -> None:
    """Record and print one failure."""
    _ERRORS.append(msg)
    print(f"ERROR: {msg}", file=sys.stderr)


def _ok(msg: str) -> None:
    print(f"ok: {msg}")


def _repo_version(repo: Path, pkg_dir: str) -> str | None:
    """Read ``__version__`` out of a checkout's _version.py without importing it."""
    p = repo / "src" / pkg_dir / "_version.py"
    try:
        m = re.search(r'__version__\s*=\s*"([^"]+)"', p.read_text(encoding="utf-8"))
        return m.group(1) if m else None
    except OSError:
        return None


def _check_python() -> None:
    """Check the interpreter against the supported floor."""
    v = sys.version_info
    if (v.major, v.minor) < SUPPORTED_PYTHON:
        _err(
            f"python {v.major}.{v.minor}.{v.micro} is older than the supported "
            f"floor {SUPPORTED_PYTHON[0]}.{SUPPORTED_PYTHON[1]} (pyproject requires-python)."
        )
    else:
        _ok(f"python {v.major}.{v.minor}.{v.micro} ({sys.executable})")


def _check_jax(require_gpu: bool) -> None:
    """Check that jax imports, and that it found a GPU when required."""
    try:
        import jax

        backend = jax.default_backend()
        devices = jax.devices()
    except Exception as e:
        _err(f"jax failed to import or to start a backend: {e!r}. Re-run the bootstrap.")
        return
    _ok(f"jax {jax.__version__} backend={backend} devices={devices}")
    if require_gpu and backend not in ("gpu", "cuda", "rocm"):
        _err(
            f"JAX backend is '{backend}', not GPU. On NAS: wrong node type, or a "
            "CPU jaxlib shadowed the env's GPU build (re-run the bootstrap, which "
            "pins jax/jaxlib during dependency resolution)."
        )


def _check_editable(pkg_import: str, dist_name: str, repo: Path, pkg_dir: str) -> None:
    """Check that a package imports from its checkout and that its installed metadata matches."""
    try:
        mod = __import__(pkg_import)
    except Exception as e:
        _err(f"{pkg_import} failed to import: {e!r}. Run the bootstrap to install it.")
        return
    mod_path = Path(mod.__file__).resolve()  # type: ignore[arg-type]  # an installed package has a file
    expected = (repo / "src" / pkg_dir).resolve()
    if mod_path.parent != expected:
        _err(
            f"{pkg_import} resolves to {mod_path.parent}, not the checkout at "
            f"{expected}. A stale non-editable install is shadowing the tree; "
            "re-run the bootstrap."
        )
        return
    installed = getattr(mod, "__version__", None)
    checkout = _repo_version(repo, pkg_dir)
    if checkout is None:
        _err(f"no version readable in {repo / 'src' / pkg_dir / '_version.py'}: the checkout cannot be checked.")
        return
    if installed != checkout:
        # __version__ is read live from the editable tree, so a mismatch means a half-updated checkout.
        _err(f"{pkg_import} __version__ {installed} != checkout _version.py {checkout}.")
    from importlib import metadata

    try:
        dist_version = metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        _err(f"dist '{dist_name}' has no installed metadata; re-run the bootstrap.")
        return
    if dist_version != checkout:
        _err(
            f"installed dist {dist_name}=={dist_version} but the checkout is at "
            f"{checkout}: the editable install predates a packaging-metadata "
            "change (version/deps/entry points). Re-run the bootstrap."
        )
        return
    _ok(f"{dist_name} {dist_version} editable at {mod_path.parent}")


def _check_cross_repo_pin() -> None:
    """Check the installed vulcan3 and vulcan-forward against this distribution's requirements."""
    from importlib import metadata

    try:
        reqs = metadata.requires("vulcan-retrieval") or []
    except metadata.PackageNotFoundError:
        _err("vulcan-retrieval has no installed metadata, so the sibling-engine requirements cannot be checked.")
        return
    try:
        from packaging.requirements import Requirement
    except ImportError:
        _err(
            "`packaging` is not installed, so the sibling-engine requirements cannot be "
            "verified: install it (`pip install packaging`; the bootstrap does)."
        )
        return
    for dist in ("vulcan3", "vulcan-forward"):
        spec = next((r for r in reqs if r.split()[0].startswith(dist)), None)
        if spec is None:
            _err(f"this repo's pyproject states no requirement for {dist}, so its version floor cannot be checked")
            continue
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            _err(f"{dist} has no installed metadata, so its version cannot be checked: install it editable")
            continue
        req = Requirement(spec)
        if not req.specifier.contains(version, prereleases=True):
            _err(
                f"installed {dist} {version} does not satisfy "
                f"vulcan-retrieval's requirement '{spec}'. Pull/update the "
                f"{dist} checkout and re-run the bootstrap."
            )
        else:
            _ok(f"{dist} {version} satisfies '{spec}'")


def _check_aerosol_table(cfg: C.Config) -> None:
    """Check that a Mie cloud's condensate table is installed; after ``_check_data_tree``, which sets the data root."""
    if not C.has_mie(cfg):
        return
    from vulcan_forward import aerosol

    species, width = C.need(cfg.mie_species, "mie_species"), C.need(cfg.mie_ln_sigma, "mie_ln_sigma")
    table = aerosol.table_path(species)
    if table.is_file():
        _ok(f"condensate table present: {table}")
    else:
        _err(
            f"missing condensate table {table}, which the Mie cloud reads. Build it once with: python -m "
            f"vulcan_forward.fetch_aerosol --species {species} --ln-sigma {width}"
        )


def _check_stellar_grid(cfg: C.Config) -> None:
    """Check that the stellar grid a heterogeneity term or an eclipse reads is installed; after ``_check_data_tree``."""
    if not (cfg.stellar_contamination or cfg.eclipse):
        return
    from retrieval_framework import stellar

    path = stellar.grid_path()
    if path.is_file():
        _ok(f"stellar grid present: {path}")
    else:
        _err(f"missing stellar grid {path}. Build it once with: python -m retrieval_framework.stellar --cdbs <dir>")


def _check_engine_features() -> None:
    """Check that the engine reports a column frozen at dt_min; vulcan3 0.18.0 spans commits without that guard."""
    from vulcan3 import state
    from vulcan_forward import vulcan_chem

    if not hasattr(state, "TERM_DT_MIN_FROZEN") or "termination_reason" not in vulcan_chem.ConvDiag._fields:
        _err(
            "the vulcan3 and vulcan-forward checkouts predate the dt_min guard and the solve's exit reason this "
            "package reads (requirements-hpc.txt pins the commits): git pull --ff-only in both."
        )
    else:
        _ok("vulcan3 and vulcan-forward report a column frozen at dt_min")


def _check_geometry(cfg: C.Config) -> None:
    """Refuse a spec whose planet or star disagrees with its vulcan3 config, as the engine does at the build.

    Uses the engine's own comparisons, so the preflight and the build cannot differ; vulcan3 is imported here, which
    the spec load must not do.
    """
    from vulcan_forward.vulcan_chem import _check_one_planet, _check_one_star

    from retrieval_framework import provenance

    case = provenance.run_case(C.need(cfg.vulcan_cfg_name, "vulcan_cfg_name"))
    chem = SimpleNamespace(Mp=case["Mp"], r_star=case["r_star"])
    profile = {"rp_cm": cfg.rp_cm, "gs_cgs": cfg.tp_gravity_cgs, "rstar_cm": cfg.rstar_cm}
    try:
        _check_one_planet(chem, profile)
        if case["use_photo"]:  # nothing else reads the star
            _check_one_star(chem, profile)
    except ValueError as e:
        _err(f"{cfg.vulcan_cfg_name}: {e}")
    else:
        _ok("the spec's planet and star match its vulcan3 config")


def _check_exojax() -> None:
    """Check the exojax pin."""
    try:
        import exojax
    except Exception as e:
        _err(f"exojax failed to import: {e!r}. Re-run the bootstrap.")
        return
    if exojax.__version__ != EXOJAX_PIN:
        _err(f"exojax {exojax.__version__} != pinned {EXOJAX_PIN} (vulcan-forward). Re-run the bootstrap.")
    else:
        _ok(f"exojax {exojax.__version__}")


PRODUCTION_SPEC = Path("runs/w39b_smc_retrieval/wasp39_test1.yaml")
# The vulcan3 checkout's accepted folder names: git's default clone name, and the name the NAS tree keeps.
VULCAN3_DIRS = ("VULCAN3", "VULCAN-JAX")


def _check_spec_inputs(cfg: C.Config) -> None:
    """Check the spec's input files, from the job's working directory."""
    from retrieval_framework.run_setup import check_inputs

    try:
        check_inputs(cfg)
    except (OSError, ValueError) as e:
        _err(str(e))
    else:
        _ok("the spec's network, case files and observation products are present")


def _check_data_tree(root: Path, prod: tuple[str, ...]) -> None:
    """Check the k-tables and CIA at the paths the engine reads."""
    from vulcan_forward import paths

    data = root / "vulcan-retrieval" / "data"
    paths.set_data_root(data)
    try:
        ckdir = paths.exomolop_dir()
    except RuntimeError as e:
        _err(str(e))
        return
    missing_k = [m for m in prod if not (ckdir / f"{m}.ktable.h5").exists()]
    if missing_k:
        _err(
            f"missing ExoMolOP k-tables for {missing_k} in {ckdir}. Correlated-k "
            "over these tables is the only opacity path. Fetch once with: python -m "
            f"vulcan_forward.fetch_exomolop --molecules {','.join(prod)}"
        )
    else:
        _ok(f"ExoMolOP k-tables present for {len(prod)} molecules in {ckdir}")
    try:
        cia_files = (paths.cia_h2h2_file(), paths.cia_h2he_file())
    except RuntimeError as e:
        _err(str(e))
        return
    for f in cia_files:
        if not f.exists():
            _err(
                f"missing {f.name} under {f.parent} -- H2/He CIA is REQUIRED in "
                "every RT call (exojax_rt raises without it)."
            )


def _check_exogibbs() -> None:
    """Check exogibbs, a hard import of every cold solve, against its floor."""
    remedy = f'pip install --user --no-deps "exogibbs=={EXOGIBBS_MIN}"'
    try:
        import exogibbs
    except Exception as e:
        _err(f"exogibbs failed to import: {e!r}. Install it: {remedy}")
        return
    got = str(getattr(exogibbs, "__version__", ""))
    parts = tuple(int(n) for n in re.findall(r"\d+", got)[:3])
    if parts < tuple(int(n) for n in EXOGIBBS_MIN.split(".")):
        _err(
            f"exogibbs {got or '?'} is below the {EXOGIBBS_MIN} floor the equilibrium seed needs. Upgrade it: {remedy}"
        )
    else:
        _ok(f"exogibbs {got}")


NAUTILUS_PIN = "1.0.6"  # keep in lockstep with pyproject.toml and requirements-hpc.txt


def _check_nautilus() -> None:
    """Check for the stock nautilus release that run_nautilus is written for, refusing the former fork."""
    fix = (
        f'pip install --user --no-deps --force-reinstall "nautilus-sampler=={NAUTILUS_PIN}" '
        "(tools/bootstrap_nas_env.pbs does)."
    )
    try:
        import nautilus
        import nautilus.neural
    except Exception as e:
        _err(f"nautilus failed to import: {e!r}. Install it: {fix}")
        return
    got = str(getattr(nautilus, "__version__", ""))
    if got != NAUTILUS_PIN:
        _err(
            f"nautilus {got or '?'} at {nautilus.__file__}; run_nautilus is pinned to {NAUTILUS_PIN}. Install it: {fix}"
        )
        return
    if hasattr(nautilus.Sampler, "add_samples_spread") or hasattr(nautilus.neural, "SiLUMLPRegressor"):
        _err(
            f"nautilus at {nautilus.__file__} is the former fork (spread_batch, SiLU "
            f"networks), not the PyPI release. Replace it: {fix}"
        )
        return
    _ok(f"nautilus {got} (stock PyPI release)")


def main(argv: list[str] | None = None) -> int:
    """Run every check and report.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default ``sys.argv``.

    Returns
    -------
    int
        0 when every check passes.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument(
        "--spec", type=Path, default=None, help=f"the run specification whose data to check (default {PRODUCTION_SPEC})"
    )
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    spec = (args.spec or root / "vulcan-retrieval" / PRODUCTION_SPEC).resolve()

    vulcan3_dir = next((root / d for d in VULCAN3_DIRS if (root / d).is_dir()), None)
    if not (root / "vulcan-retrieval").is_dir() or vulcan3_dir is None:
        _err(
            f"PROJECT_ROOT={root} must contain the vulcan-retrieval checkout and the vulcan3 one, "
            f"in a folder named {' or '.join(VULCAN3_DIRS)}."
        )
    else:
        _check_python()
        _check_jax(args.require_gpu)
        from retrieval_framework.config_schema import export_network
        from retrieval_framework.run_setup import load_spec

        # The job's working directory, before the spec loads: its vulcan3 config path is relative to it.
        os.chdir(root / "vulcan-retrieval")
        cfg = load_spec(spec).cfg
        # vulcan3 freezes its network at its first import, which the checks below make: without the spec's network
        # it freezes on its own default, and the engine's select_network then refuses the spec's.
        export_network(cfg)
        # Before exojax: vulcan_chem's import-order guard raises if exojax comes first.
        _check_editable("vulcan3", "vulcan3", vulcan3_dir, "vulcan3")
        _check_editable("vulcan_forward", "vulcan-forward", root / "vulcan-forward", "vulcan_forward")
        _check_editable("retrieval_framework", "vulcan-retrieval", root / "vulcan-retrieval", "retrieval_framework")
        _check_cross_repo_pin()
        _check_engine_features()
        _check_geometry(cfg)
        _check_exojax()
        _check_spec_inputs(cfg)
        _check_data_tree(root, tuple(C.need(cfg.molecules, "molecules")))
        _check_aerosol_table(cfg)
        _check_stellar_grid(cfg)
        _check_exogibbs()
        _check_nautilus()

    print()
    if _ERRORS:
        print(
            f"validate_env: FAIL ({len(_ERRORS)} error(s)).\n"
            "Remedy: one-time bootstrap (the editable installs), then resubmit:\n"
            f"  cd {root / 'vulcan-retrieval'}\n"
            "  qsub -W group_list=$PBS_GROUP tools/bootstrap_nas_env.pbs",
            file=sys.stderr,
        )
        return 1
    print("validate_env: PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
