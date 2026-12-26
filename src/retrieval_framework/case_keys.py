"""Which ``Config`` keys a run specification states: those every case states, and those its mode reads.

No key has a default. ``CASE_KEYS`` are stated by every specification (``run_setup.load_spec`` refuses one that is
absent). A key one mode reads is stated by a specification in that mode (``config_schema.validate_config`` refuses it
unset) and refused in any other (``run_setup.load_spec``), since it would change nothing. The prior and truth keys
follow from ``config_schema.active_parameters``, the one place a mode decides what is inferred; the other
mode-dependent keys are ``MODE_KEYS``. Imports no jax.
"""

from __future__ import annotations

from dataclasses import MISSING, fields, replace
from typing import TYPE_CHECKING, NamedTuple, get_args, get_type_hints

from retrieval_framework import config_schema as C

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["CASE_KEYS", "MODE_KEYS", "ModeKey", "read_parameter_keys", "refused_keys", "required_keys"]

# Keys every case states: the Config fields with no ``= None``. prior_lnM_sigma is one because the forward checks'
# mass variant reads it with lnM fixed too.
CASE_KEYS = frozenset(f.name for f in fields(C.Config) if f.default is MISSING and f.default_factory is MISSING)
# Those of them whose stated value may be null (no data source, no Kzz ceiling).
_NULLABLE = frozenset(k for k in CASE_KEYS if type(None) in get_args(get_type_hints(C.Config)[k]))


class ModeKey(NamedTuple):
    """Keys that are not a parameter's prior or truth, read in one mode only.

    Attributes
    ----------
    keys : tuple of str
        The Config keys.
    reads : callable
        Whether a Config's mode reads them.
    mode : str
        That mode, in the words of a specification.
    """

    keys: tuple[str, ...]
    reads: Callable[[C.Config], bool]
    mode: str


_DATA_KEYS = ("obs_products", "combo", "obs_wl_lo", "obs_wl_hi", "obs_max_bin_R")
MODE_KEYS = (
    ModeKey(("tp_Tint_K",), lambda c: not c.tp_infer_Tint, "tp_infer_Tint: false"),
    ModeKey(("tp_deep_param",), lambda c: c.tp_infer_Tint, "tp_infer_Tint: true"),
    ModeKey(("tp_deep_p_bar",), lambda c: c.tp_infer_Tint and c.tp_deep_param == "T1bar", "tp_deep_param: T1bar"),
    ModeKey(("tp_gamma_fixed",), lambda c: not c.tp_infer_gamma, "tp_infer_gamma: false"),
    ModeKey(("noise_inflation_per_group",), lambda c: c.infer_noise_inflation, "infer_noise_inflation: true"),
    ModeKey(_DATA_KEYS, lambda c: bool(c.obs_dir), "a data source (obs_dir)"),
    ModeKey(("mie_species", "mie_ln_sigma"), C.has_mie, "cloud_model: mie or powerlaw_mie"),
    ModeKey(
        ("star_teff_k", "star_logg_cgs"),
        lambda c: c.stellar_contamination or bool(c.eclipse),
        "stellar_contamination: true or eclipse: true",
    ),
    ModeKey(("het_visits",), lambda c: c.stellar_contamination, "stellar_contamination: true"),
    ModeKey(("offset_reference",), lambda c: c.infer_offsets and bool(c.obs_dir), "infer_offsets with a data source"),
)

# Two placeholder groups, so the offsets, the per-group inflations and a visit's f_het count as read whenever they
# are inferred.
_GROUPS = ["group_a", "group_b"]
_PARAMETER_KEYS = frozenset(f.name for f in fields(C.Config) if f.name.startswith(("prior_", "truth_")))


def read_parameter_keys(cfg: C.Config) -> frozenset[str]:
    """Return the prior and truth keys this Config reads: those of every sampled or integrated parameter.

    A synthetic run also reads each one's truth, and ``truth_noise_inflation``, which scales the injected noise.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.

    Returns
    -------
    frozenset of str
        The keys.
    """
    params = C.active_parameters(replace(cfg, integrate_nuisance=False, het_visits=(tuple(_GROUPS),)), groups=_GROUPS)
    keys = {p.prior_key for p in params}
    if cfg.generate_synthetic_data:
        keys |= {p.truth_key for p in params} | {"truth_noise_inflation"}
    return frozenset(keys)


def required_keys(cfg: C.Config) -> frozenset[str]:
    """Return the keys this Config must have a value for: ``CASE_KEYS`` but the nullable ones, and its mode's keys.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.

    Returns
    -------
    frozenset of str
        The keys.
    """
    mode = {k for m in MODE_KEYS if m.reads(cfg) for k in m.keys}
    return (CASE_KEYS - _NULLABLE) | read_parameter_keys(cfg) | mode


def refused_keys(cfg: C.Config) -> dict[str, str]:
    """Return the keys this Config's mode does not read, each with why, for a specification that states one.

    Parameters
    ----------
    cfg : config_schema.Config
        The run's configuration.

    Returns
    -------
    dict
        Key to the reason, in a specification's words.
    """
    unread = _PARAMETER_KEYS - read_parameter_keys(cfg) - CASE_KEYS
    out = {
        k: "it is read only with generate_synthetic_data: true"
        if k.startswith("truth_") and not cfg.generate_synthetic_data
        else "no parameter this spec samples reads it"
        for k in unread
    }
    out.update({k: f"it is read only with {m.mode}" for m in MODE_KEYS if not m.reads(cfg) for k in m.keys})
    return out
