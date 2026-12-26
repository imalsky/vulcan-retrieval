# size-limit-ok: the one schema: each Config field beside its parameter and its refusal; a split would part them
"""The static configuration of one retrieval: the frozen ``Config``, the parameter list and the run banner.

The planet and the run live in the spec, ``runs/<case>/<name>.yaml`` (``run_setup.load_spec``). The parameter vector
is

    theta = [lnZ, dln(C/O), lnKzz, [s_o], [lnM], <T-P>, lnR0, <cloud>, [<star>], offset_g ..., <noise inflation>]

The chemistry and T-P entries re-converge VULCAN, the expensive part of a likelihood call; lnM enters the RT as well,
and the rest enter only the RT or apply after it. Imports no jax. docs/method.md describes the parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path  # noqa: TC003  # run_setup resolves the Config annotations at run time
from typing import Any, NamedTuple, TypeVar

from vulcan_forward.constants import (
    AEROSOL_DENSITY_G_CM3,
    AEROSOL_LN_SIGMA_MAX,
    AEROSOL_LOG10_R_MAX_UM,
    AEROSOL_LOG10_R_MIN_UM,
    ART_NLAYER_MIN,
    BAR_CGS,
    check_band,
    check_core_molecules,
)

from retrieval_framework import constants

__all__ = [
    "CLOUD_MODELS",
    "SIGMA_PRIOR_TYPES",
    "Config",
    "ParamSpec",
    "Parameter",
    "active_parameters",
    "check_truths",
    "chem_extras",
    "describe_config",
    "export_network",
    "has_mie",
    "has_powerlaw",
    "need",
    "specs_from_config",
    "validate_config",
]


_T = TypeVar("_T")

CLOUD_MODELS = ("powerlaw", "deck", "mie", "powerlaw_mie", "none")
# The prior types stated as one sigma, not two bounds: a ParamSpec of one has lo 0 and hi the sigma.
SIGMA_PRIOR_TYPES = ("gaussian", "exp_gaussian")


def has_powerlaw(cfg: Any) -> bool:
    """Return whether the cloud model has the power-law term (its two parameters lead the cloud block)."""
    return cfg.cloud_model in ("powerlaw", "powerlaw_mie")


def has_mie(cfg: Any) -> bool:
    """Return whether the cloud model has the Mie condensate term (its two parameters end the cloud block)."""
    return cfg.cloud_model in ("mie", "powerlaw_mie")


def need(value: _T | None, key: str) -> _T:
    """Return a Config value a case states, refusing it unset.

    ``validate_config`` refuses every unset one first, so None here is a caller that skipped it.

    Parameters
    ----------
    value : object or None
        The Config field's value.
    key : str
        Its name, for the message.

    Returns
    -------
    object
        ``value``.

    Raises
    ------
    ValueError
        If ``value`` is None.
    """
    if value is None:
        raise ValueError(
            f"{key} is unset: run_setup.load_spec and validate_config refuse such a Config; validate it first"
        )
    return value


@dataclass(frozen=True, kw_only=True)
class Config:
    """Everything static for one retrieval run; ``run_setup.load_spec`` builds one from the spec's ``config`` block.

    No field has a default value. A field with no ``= None`` is stated by every spec (``case_keys.CASE_KEYS``). A field
    with ``= None`` is read in one mode only: a spec whose mode reads it states it (``case_keys.required_keys``,
    refused unset by ``validate_config``), and None means the mode does not read it.

    The chemistry settings (the network, the grid, the solver's caps and tolerances) are not fields: the vulcan3
    config that ``vulcan_cfg_name`` names holds each (``provenance.run_case``).
    """

    # ---- I/O and reproducibility ----
    out_dir: Path | None = None  # set by load_spec, never by a spec key
    run_label: str  # short human label for plot titles (e.g. "WASP-39b")
    seed: int  # nautilus and the synthetic injection

    # ---- the spectrum model: the engine's profile dict ----
    # The RT's absorbers: the engine's core ones its band needs and the minor species its planet needs.
    molecules: tuple[str, ...]
    nu_min: float  # cm^-1
    nu_max: float  # cm^-1
    art_nlayer: int  # RT layers
    # RT grid bottom, bar: it must sit above the case's chemistry bottom (the engine refuses one below).
    art_pbtm_bar: float
    # exojax ArtTransPure's chord quadrature: "simpson" or "trapezoid".
    rt_integration: str

    # ---- planet identity: validate_config refuses an unset value ----
    # The run's vulcan3 config, a name or path vulcan3.load_config takes: the only source of its chemistry settings.
    vulcan_cfg_name: str
    # Planet/stellar radii for the RT depth normalization (cm).
    # tp_gravity_cgs below doubles as the RT's gravity at rp_cm; the planet mass
    # GM = g rp_cm^2 stays fixed when lnR0 scales the radius.
    rp_cm: float
    rstar_cm: float
    # Pressure (bar) where rp_cm and tp_gravity_cgs apply. lnR0 is the log radius change here, so moving it needs a
    # matching prior_lnR0 (the W39b case anchors at 1 mbar).
    p_ref_bar: float

    # ---- observed spectrum source ----
    # obs_products maps a group label to its product CSVs in obs_dir; combo selects the groups to
    # fit. G groups give G-1 offsets: offset_reference names the group with none. No obs_dir or products: a
    # synthetic bin grid.
    obs_dir: Path | None  # stated by every spec: null is the synthetic bin grid
    obs_products: dict[str, tuple[str, ...]] | None = None
    combo: tuple[str, ...] | None = None
    offset_reference: str | None = None  # the combo group with no offset; read with infer_offsets and a data source
    obs_wl_lo: float | None = None  # um: the fit window's edges
    obs_wl_hi: float | None = None
    # Drop product bins finer than this R before they reach the binning operator.
    # Published R100 products carry truncation remnants where a masked region cuts a
    # bin short: they are a few times narrower than the nominal grid, carry a much
    # larger sigma, and come close to the model R, where the binning operator has no
    # LSF (observations._refuse_unresolved_products). 0 disables the cut. Read with a data source.
    obs_max_bin_R: float | None = None
    # true: the data are secondary-eclipse depths, fitted with the dayside's emission. Transit spectra leave it out.
    eclipse: bool | None = None
    # The bins' error correlation, an npz in obs_dir (observations.load_correlation); null is independent bins.
    obs_correlation: str | None

    # ---- T-P profile: exojax's atmprof_Guillot(P, g, kappa, gamma, Tint, Tirr, f), f = constants.GUILLOT_F ----
    tp_gravity_cgs: float  # cm/s^2, at rp_cm
    tp_Tint_K: float | None = None  # interior temperature, K, when tp_infer_Tint=False
    tp_infer_gamma: bool  # retrieve log10(gamma); False -> fixed
    tp_gamma_fixed: float | None = None  # used only when tp_infer_gamma=False
    # Retrieve the deep T-P parameter, which sets the CO/CH4/NH3 quench: Tint itself
    # (tp_deep_param="Tint") or the temperature at tp_deep_p_bar ("T1bar"; docs/method.md).
    tp_infer_Tint: bool
    tp_deep_param: str | None = None  # {"Tint", "T1bar"}, with tp_infer_Tint
    tp_deep_p_bar: float | None = None  # bar: the level of T1bar, with tp_deep_param="T1bar"

    # ---- clouds: "powerlaw" is ExoJax's kappa(nu) = kappac0 (nu / CLOUD_NUC0)^alphac, cm^2 per gram
    #      of atmosphere, uniformly mixed; "deck" is an opaque grey deck below a free pressure; "mie" is the Mie
    #      extinction of one condensate, uniformly mixed (the engine's aerosol term); "powerlaw_mie" is both, their
    #      extinctions added; "none" is a clear atmosphere with no cloud term ----
    cloud_model: str
    prior_log10kappa_cloud: tuple[float, float] | None = None  # cm^2/g at 3.5 um
    truth_log10kappa_cloud: float | None = None
    prior_cloud_alpha: tuple[float, float] | None = None  # 0=gray, 4~Rayleigh haze
    truth_cloud_alpha: float | None = None
    prior_log10P_deck: tuple[float, float] | None = None  # bar
    truth_log10P_deck: float | None = None
    mie_species: str | None = None  # the condensate, a name of vulcan_forward.constants.AEROSOL_DENSITY_G_CM3
    mie_ln_sigma: float | None = None  # width in ln r of the log-normal size distribution the table was built with
    prior_log10X_mie: tuple[float, float] | None = None  # log10 mass mixing ratio, g condensate per g atmosphere
    truth_log10X_mie: float | None = None
    prior_log10r_mie: tuple[float, float] | None = None  # log10 median grain radius, um; inside the table's range
    truth_log10r_mie: float | None = None
    # Patchy cloud: depth = phi D(cloud) + (1 - phi) D(clear) (Line & Parmentier 2016); after the cloud entries
    infer_cloud_fraction: bool
    prior_cloud_fraction: tuple[float, float] | None = None  # inside [0, 1]
    truth_cloud_fraction: float | None = None

    # ---- unocculted stellar heterogeneity (stellar.py): a fraction f_het of the disk at T_het, the rest at
    #      T_phot = star_teff_k + delta_T_phot; f_het = 0 is the unspotted star ----
    stellar_contamination: bool
    # K: the host's effective temperature, the photosphere prior's centre; an eclipse divides by the star's flux at it
    star_teff_k: float | None = None
    star_logg_cgs: float | None = None  # log10 cm s^-2: the host's gravity, where the stellar grid is read
    # The groups of each visit that has its own covering fraction f_het_<first group>; T_het and T_phot are shared.
    # Every fitted group is in exactly one visit (the synthetic grid's one group is SYNTH).
    het_visits: tuple[tuple[str, ...], ...] | None = None
    prior_f_het: tuple[float, float] | None = None  # covering fraction
    truth_f_het: float | None = None
    prior_T_het: tuple[float, float] | None = None  # K
    truth_T_het: float | None = None
    prior_delta_T_phot: float | None = None  # K: the sigma of the Gaussian photosphere offset from star_teff_k
    truth_delta_T_phot: float | None = None

    # ---- inference toggles: the chemistry block is always inferred ----
    infer_offsets: bool  # one flat depth offset per instrument group beyond the reference

    # ---- priors, bounded and uniform unless noted; truth_* is the synthetic-injection value ----
    # lnZ is relative to the vulcan cfg's baseline composition (its <X>_H).
    prior_lnZ: tuple[float, float] | None = None
    truth_lnZ: float | None = None
    # dln(C/O) about the vulcan3 config's baseline C/O, at fixed O. The chemistry is gas-phase, so an edge above
    # C/O = 1 ignores graphite (vulcan-forward docs/method.md "Warm C/O guess").
    prior_c_o: tuple[float, float] | None = None
    truth_c_o: float | None = None
    # The C/O prior's shape on prior_c_o's edges: "log" is uniform in dln(C/O), "linear" uniform in C/O itself.
    c_o_prior_shape: str
    prior_lnKzz: tuple[float, float] | None = None  # ln of the eddy-diffusion multiplier
    truth_lnKzz: float | None = None
    # Sulfur freed from the metallicity scaling: s_o = ln of the S/O multiple of
    # the baseline (S/H = e^(lnZ + s_o) times the baseline's), a fourth chemistry
    # entry after lnKzz. Off, sulfur scales with lnZ like O and N.
    infer_s_o: bool
    prior_s_o: tuple[float, float] | None = None
    truth_s_o: float | None = None
    # The vulcan cfg's baseline metallicity in solar units (its <X>_H over the
    # Lodders 2020 photospheric values): the report quotes e^lnZ times this.
    baseline_metallicity_solar: float
    # Guillot irradiation temperature, sqrt(2) Teq for full redistribution
    # (with f=0.25 the skin temperature is ~0.6*Tirr: 0.59 at gamma << 1, 0.64 at 0.4).
    prior_Tirr: tuple[float, float] | None = None  # K
    truth_Tirr: float | None = None
    prior_log10kappa: tuple[float, float] | None = None  # IR opacity, cm^2/g (log10)
    truth_log10kappa: float | None = None
    prior_log10gamma: tuple[float, float] | None = None  # kappa_v/kappa_th (log10)
    truth_log10gamma: float | None = None
    prior_Tint: tuple[float, float] | None = None  # K
    truth_Tint: float | None = None
    # T at tp_deep_p_bar (K), used with tp_deep_param="T1bar": the irradiation term and the [220, 2980] K T-P window
    # shape the accepted prior (report it).
    prior_T1bar: tuple[float, float] | None = None
    truth_T1bar: float | None = None
    prior_lnR0: tuple[float, float] | None = None  # reference-radius log scaling
    truth_lnR0: float | None = None
    # Planet mass as a nuisance: lnM = ln(M / M0), with M / M0 ~ N(1, prior_lnM_sigma) cut at M > 0 ("exp_gaussian"),
    # a chemistry entry after s_o. The chemistry and the RT both scale GM by e^lnM (engine CHEM_EXTRAS "lnM" and
    # transmission_depth_r lnM); the Guillot tau keeps M0. Off, the mass is fixed at M0 = g rp^2 / G.
    infer_lnM: bool
    # The mass's fractional error, sigma of M / M0; read with lnM fixed too (the forward checks' mass variant).
    prior_lnM_sigma: float
    truth_lnM: float | None = None
    prior_offset_ppm: tuple[float, float] | None = None  # per-group depth offset, ppm
    truth_offset_ppm: float | None = None

    # A free multiplicative noise-inflation term (Line 2015 style) guards against
    # underestimated JWST error bars; b multiplies every sigma.
    infer_noise_inflation: bool
    prior_noise_inflation: tuple[float, float] | None = None  # log10-uniform
    truth_noise_inflation: float | None = None
    # One inflation b_g per observation group, the reference group included, each with the
    # prior above. Needs infer_noise_inflation=True.
    noise_inflation_per_group: bool | None = None
    # Integrate the offsets and the noise inflation(s) out of the likelihood at the same priors
    # (nuisance.make_nuisance_marginal); their posteriors are drawn after the run. Needs
    # infer_offsets or infer_noise_inflation.
    integrate_nuisance: bool

    # ---- data source ----
    # False : fit the real observed spectrum (obs_dir/obs_products above).
    # True  : inject the truth_* parameters, add Gaussian noise at the real per-bin
    #         sigma (or the synthetic grid's), and fit that (recovery self-test).
    generate_synthetic_data: bool

    # ---- inference ----
    # Opt in to a retrieval with condensation; none has been validated. A condensation forward
    # model goes through vulcan_forward.vulcan_chem.build_chem_model instead.
    allow_condense_inference: bool
    # Rows per lax.map chunk through the ExoJAX RT. 0 = one all-row batch.
    smc_rt_chunk: int
    # Lanes of the chemistry queue, the number that runs: a lane that certifies is refilled with the next draw in the
    # same while loop, so wall time follows total work / lanes.
    cold_lanes: int
    # Lanes refilled per pass, capped at cold_lanes; more amortizes the refill.
    cold_refill_chunk: int

    # ---- report only ----
    # A Kzz ceiling, a multiple of the case's base Kzz: the report also quotes the posterior truncated there. Stated by
    # every spec: null is no truncated block.
    report_kzz_ceiling_x: float | None

    # ---- walltime governor ----
    # Soft wall-clock budget, s (0: none); run_nautilus stops at it with its checkpoint written, and --resume
    # continues. It exits 0 there, unless a warm run's check did not pass (warm_checks).
    walltime_seconds: float

    def profile(self) -> dict[str, Any]:
        """Return the settings dict the engine's model builders take.

        Returns
        -------
        dict
            Keys in ``vulcan_forward.constants.PROFILE_KEYS``; optional fields only when set. The chemistry keys the
            engine has no way to leave to the vulcan3 config (the network pair, ``use_photo``, ``yconv_cri`` and the
            model top) are that config's own values, handed back.
        """
        from retrieval_framework import provenance

        case = provenance.run_case(need(self.vulcan_cfg_name, "vulcan_cfg_name"))
        p: dict[str, Any] = {
            "use_photo": bool(case["use_photo"]),
            "yconv_cri": float(case["yconv_cri"]),
            "molecules": list(need(self.molecules, "molecules")),
            "nu_min": float(need(self.nu_min, "nu_min")),
            "nu_max": float(need(self.nu_max, "nu_max")),
            "art_nlayer": int(self.art_nlayer),
            "art_ptop_bar": float(case["P_t"]) / BAR_CGS,  # the RT ends where the chemistry does
            "rt_integration": str(self.rt_integration),
            "use_rayleigh": True,  # H2 and He Rayleigh scattering is in every retrieval (oracle.md)
            "gs_cgs": float(need(self.tp_gravity_cgs, "tp_gravity_cgs")),  # RT g at rp_cm = the T-P gravity
            "network": str(case["network"]),
            "atom_list": list(case["atom_list"]),
            "vulcan_cfg_name": str(self.vulcan_cfg_name),
        }
        if self.rp_cm is not None:
            p["rp_cm"] = float(self.rp_cm)
        if self.rstar_cm is not None:
            p["rstar_cm"] = float(self.rstar_cm)
        if self.p_ref_bar is not None:
            p["p_ref_bar"] = float(self.p_ref_bar)  # where rp_cm/gs_cgs apply
        if self.art_pbtm_bar is not None:
            p["art_pbtm_bar"] = float(self.art_pbtm_bar)
        if has_mie(self):
            p["aerosol"] = str(need(self.mie_species, "mie_species"))
            p["aerosol_ln_sigma"] = float(need(self.mie_ln_sigma, "mie_ln_sigma"))
        return p


@dataclass(frozen=True)
class ParamSpec:
    """One sampled parameter and its prior.

    Attributes
    ----------
    name : str
        The parameter's name.
    label : str
        Its mathtext label.
    prior_type : str
        "uniform", "log10_uniform", "exp_uniform" (e^theta uniform), "gaussian" or "exp_gaussian" (e^theta normal
        with mean 1, cut at 0).
    lo : float
        The lower bound; a gaussian's mean; 0 for an exp_gaussian.
    hi : float
        The upper bound; the sigma of a gaussian or an exp_gaussian.
    truth : float
        The synthetic-injection value.
    kind : str
        How the forward consumes it: "chem", "tp", "lnR0", "lnM" (the chemistry and the RT), "cloud", "star", "offset"
        or "noise".
    """

    name: str
    label: str
    prior_type: str
    lo: float
    hi: float
    truth: float
    kind: str


def chem_extras(cfg: Config) -> tuple[str, ...]:
    """Return the optional chemistry entries this Config carries, in the engine's layout order.

    Parameters
    ----------
    cfg : Config
        The run's configuration.

    Returns
    -------
    tuple of str
        A subset of ``vulcan_chem.CHEM_EXTRAS``, ``("s_o", "lnM")``, in its order.
    """
    return tuple(name for name, on in (("s_o", cfg.infer_s_o), ("lnM", cfg.infer_lnM)) if on)


class Parameter(NamedTuple):
    """One parameter a Config samples, and the Config keys of its prior and its synthetic-injection value."""

    name: str
    label: str
    kind: str
    prior_key: str
    truth_key: str
    prior_type: str = "uniform"


def active_parameters(cfg: Config, groups: list[str] | None = None) -> list[Parameter]:  # noqa: C901  # one branch per optional parameter
    """Return the parameters this Config samples, in theta order: the one place a mode decides what is inferred.

    Parameters
    ----------
    cfg : Config
        The run's configuration.
    groups : list of str, optional
        The ordered instrument groups; offsets go on ``groups[1:]``, relative to ``groups[0]``.

    Returns
    -------
    list of Parameter
        The parameters, in theta order.

    Raises
    ------
    ValueError
        If per-group noise is asked for without the groups.
    """

    def p(name: str, label: str, kind: str, prior_type: str = "uniform") -> Parameter:
        return Parameter(name, label, kind, f"prior_{name}", f"truth_{name}", prior_type)

    # Chemistry: always inferred, unpacked by position.
    out = [
        p("lnZ", r"$\ln Z$", "chem"),
        p("c_o", r"$\Delta\ln(\mathrm{C/O})$", "chem", "exp_uniform" if cfg.c_o_prior_shape == "linear" else "uniform"),
        p("lnKzz", r"$\ln K_{zz}$", "chem"),
    ]
    if cfg.infer_s_o:
        out.append(p("s_o", r"$\Delta\ln(\mathrm{S/O})$", "chem"))
    if cfg.infer_lnM:  # the chemistry's last entry, which the RT reads too
        out.append(Parameter("lnM", r"$\ln M$", "lnM", "prior_lnM_sigma", "truth_lnM", "exp_gaussian"))

    out += [p("Tirr", r"$T_{\rm irr}$ (K)", "tp"), p("log10kappa", r"$\log_{10}\kappa_{\rm IR}$", "tp")]
    if cfg.tp_infer_gamma:
        out.append(p("log10gamma", r"$\log_{10}\gamma$", "tp"))
    if cfg.tp_infer_Tint:
        if cfg.tp_deep_param == "T1bar":
            level = format(cfg.tp_deep_p_bar or math.nan, "g")  # unset: validate_config refuses it by name
            out.append(p("T1bar", rf"$T_{{{level}\,\rm bar}}$ (K)", "tp"))
        else:
            out.append(p("Tint", r"$T_{\rm int}$ (K)", "tp"))

    out.append(p("lnR0", r"$\ln R_0$", "lnR0"))

    if cfg.cloud_model == "deck":
        out.append(p("log10P_deck", r"$\log_{10}P_{\rm deck}$", "cloud"))
    if has_powerlaw(cfg):
        out += [
            p("log10kappa_cloud", r"$\log_{10}\kappa_{\rm cl}$", "cloud"),
            p("cloud_alpha", r"$\alpha_{\rm cl}$", "cloud"),
        ]
    if has_mie(cfg):
        out += [
            p("log10X_mie", r"$\log_{10}X_{\rm cond}$", "cloud"),
            p("log10r_mie", r"$\log_{10}r_{\rm med}$ ($\mu$m)", "cloud"),
        ]

    if cfg.infer_cloud_fraction:
        out.append(p("cloud_fraction", r"$\phi_{\rm cl}$", "cloud"))

    if cfg.stellar_contamination:
        for v in need(cfg.het_visits, "het_visits"):  # one covering fraction per visit
            tex = v[0].replace("_", r"\_")  # mathtext: a literal underscore
            out.append(Parameter(f"f_het_{v[0]}", rf"$f_{{\rm het,{tex}}}$", "star", "prior_f_het", "truth_f_het"))
        out += [
            p("T_het", r"$T_{\rm het}$ (K)", "star"),
            Parameter(
                "delta_T_phot",
                r"$\Delta T_{\rm phot}$ (K)",
                "star",
                "prior_delta_T_phot",
                "truth_delta_T_phot",
                "gaussian",
            ),
        ]

    # the integrated nuisances are not parameters (nuisance.make_nuisance_marginal)
    if cfg.integrate_nuisance:
        return out

    if cfg.infer_offsets and groups is not None and len(groups) > 1:
        for g in groups[1:]:
            out.append(
                Parameter(f"offset_{g}", rf"$\delta_{{{g}}}$ (ppm)", "offset", "prior_offset_ppm", "truth_offset_ppm")
            )

    noise = ("prior_noise_inflation", "truth_noise_inflation", "log10_uniform")
    if cfg.infer_noise_inflation and cfg.noise_inflation_per_group:
        if not groups:
            raise ValueError(
                "noise_inflation_per_group needs the observation groups: call specs_from_config(cfg, groups=...)"
            )
        for g in groups:
            tex = g.replace("_", r"\_")  # mathtext: a literal underscore
            out.append(Parameter(f"noise_inflation_{g}", rf"$b_{{\rm {tex}}}$", "noise", *noise))
    elif cfg.infer_noise_inflation:
        out.append(Parameter("noise_inflation", r"$b$", "noise", *noise))
    return out


def _check_prior(key: str, prior: Any, gaussian: bool) -> None:
    """Refuse a uniform prior that is not two finite bounds lo < hi, or a sigma that is not finite and > 0."""
    if gaussian:
        if not (math.isfinite(float(prior)) and float(prior) > 0.0):
            raise ValueError(f"{key}={prior!r}: a Gaussian prior's sigma must be finite and > 0")
    elif len(prior) != 2 or not (math.isfinite(prior[0]) and math.isfinite(prior[1]) and prior[0] < prior[1]):
        raise ValueError(f"{key}={prior!r}: a prior is two finite bounds [lo, hi] with lo < hi")


def specs_from_config(cfg: Config, groups: list[str] | None = None) -> list[ParamSpec]:
    """Build the ordered active parameter list with its priors.

    Parameters
    ----------
    cfg : Config
        The run's configuration.
    groups : list of str, optional
        The ordered instrument groups; offsets go on ``groups[1:]``, relative to ``groups[0]``.

    Returns
    -------
    list of ParamSpec
        The parameters, in theta order; a truth the Config leaves unset is NaN.

    Raises
    ------
    ValueError
        On a prior that is unset or has bad bounds.
    """
    specs = []
    for par in active_parameters(cfg, groups):
        prior = getattr(cfg, par.prior_key)
        if prior is None:
            raise ValueError(f"{par.prior_key} is unset: the {par.name} parameter needs its prior")
        _check_prior(par.prior_key, prior, par.prior_type in SIGMA_PRIOR_TYPES)
        lo, hi = (0.0, prior) if par.prior_type in SIGMA_PRIOR_TYPES else prior
        if par.prior_type == "log10_uniform" and (lo <= 0 or hi <= 0):
            raise ValueError(f"log10_uniform prior needs positive bounds for {par.name}")
        truth = getattr(cfg, par.truth_key)
        specs.append(
            ParamSpec(
                par.name,
                par.label,
                par.prior_type,
                float(lo),
                float(hi),
                math.nan if truth is None else float(truth),
                par.kind,
            )
        )
    return specs


def check_truths(specs: list[ParamSpec], *, tp_ok: bool) -> None:
    """Refuse a synthetic truth that the sampler cannot visit.

    Parameters
    ----------
    specs : list of ParamSpec
        The parameters, with their ``truth_*`` values.
    tp_ok : bool
        Whether the truth's T-P profile lies inside the window draws are held to.

    Raises
    ------
    ValueError
        Naming the truth and its prior, or the T-P window, and the fix.
    """
    outside = [
        f"{s.name} truth {s.truth:g} not in its prior [{s.lo:g}, {s.hi:g}]"
        for s in specs
        if s.prior_type not in SIGMA_PRIOR_TYPES and not s.lo <= s.truth <= s.hi
    ]
    if outside:
        raise ValueError(f"{outside}: the sampler cannot reach that truth; move truth_* inside its prior_*")
    if not tp_ok:
        raise ValueError("the truth T-P profile leaves the opacity window: move the truth_* T-P values inside it")


def export_network(cfg: Config) -> None:
    """Hand the case's network and its elements to the engine, which freezes both at vulcan3's first import.

    Imports the engine's ``vulcan_chem``, and with it jax: call it after ``run_setup.export_runtime``, on a Config
    ``validate_config`` accepted. The engine's ``select_network`` raises ``RuntimeError`` when the environment, or a
    vulcan3 already imported, holds another pair.

    Parameters
    ----------
    cfg : Config
        The run's configuration.
    """
    from vulcan_forward.vulcan_chem import select_network

    from retrieval_framework import provenance

    case = provenance.run_case(need(cfg.vulcan_cfg_name, "vulcan_cfg_name"))
    select_network(case["network"], case["atom_list"])


def _check_mie(cfg: Config) -> None:
    """Refuse a Mie cloud the engine has no table for: an unknown condensate, or a radius prior outside the table."""
    species = need(cfg.mie_species, "mie_species")
    if species not in AEROSOL_DENSITY_G_CM3:
        raise ValueError(f"mie_species={species!r}: expected one of {sorted(AEROSOL_DENSITY_G_CM3)}")
    if not 0.0 < float(need(cfg.mie_ln_sigma, "mie_ln_sigma")) <= AEROSOL_LN_SIGMA_MAX:
        raise ValueError(
            f"mie_ln_sigma={cfg.mie_ln_sigma!r} must be in (0, {AEROSOL_LN_SIGMA_MAX}], a width in ln r: the engine "
            "builds no wider table."
        )
    lo, hi = need(cfg.prior_log10r_mie, "prior_log10r_mie")
    if not AEROSOL_LOG10_R_MIN_UM <= lo < hi <= AEROSOL_LOG10_R_MAX_UM:
        raise ValueError(
            f"prior_log10r_mie=[{lo}, {hi}] must lie inside the condensate tables' range "
            f"[{AEROSOL_LOG10_R_MIN_UM}, {AEROSOL_LOG10_R_MAX_UM}] (log10 um): a radius outside it has no opacity."
        )


def _check_star_gravity(cfg: Config) -> None:
    """Refuse a host gravity outside the stellar grid."""
    g_lo, g_hi = constants.STELLAR_GRID_LOGG
    if not g_lo <= float(need(cfg.star_logg_cgs, "star_logg_cgs")) <= g_hi:
        raise ValueError(f"star_logg_cgs={cfg.star_logg_cgs} is outside the stellar grid's [{g_lo}, {g_hi}]")


def _check_stellar(cfg: Config) -> None:
    """Refuse a heterogeneity prior that reaches outside the stellar grid or past a whole-disk covering fraction."""
    t_lo, t_hi = constants.STELLAR_GRID_TEFF_K
    f_lo, f_hi = need(cfg.prior_f_het, "prior_f_het")
    if not 0.0 <= f_lo < f_hi < 1.0:
        raise ValueError(f"prior_f_het=[{f_lo}, {f_hi}] must satisfy 0 <= lo < hi < 1: a covering fraction")
    h_lo, h_hi = need(cfg.prior_T_het, "prior_T_het")
    if not t_lo <= h_lo < h_hi <= t_hi:
        raise ValueError(f"prior_T_het=[{h_lo}, {h_hi}] K must lie inside the stellar grid's [{t_lo}, {t_hi}] K")
    teff, sigma = float(need(cfg.star_teff_k, "star_teff_k")), float(need(cfg.prior_delta_T_phot, "prior_delta_T_phot"))
    reach = constants.STELLAR_PRIOR_REACH_SIGMA * sigma
    if not (t_lo <= teff - reach and teff + reach <= t_hi):
        raise ValueError(
            f"star_teff_k={teff} K +- {constants.STELLAR_PRIOR_REACH_SIGMA} x prior_delta_T_phot={sigma} K leaves the "
            f"stellar grid's [{t_lo}, {t_hi}] K"
        )
    _check_star_gravity(cfg)
    if not all(need(cfg.het_visits, "het_visits")):
        raise ValueError(f"het_visits={cfg.het_visits} holds an empty visit: each visit names its groups")
    visits = [g for v in need(cfg.het_visits, "het_visits") for g in v]
    fitted = list(need(cfg.combo, "combo")) if cfg.obs_dir else ["SYNTH"]
    if sorted(visits) != sorted(fitted):
        raise ValueError(f"het_visits={cfg.het_visits} must hold every fitted group {fitted} exactly once")


def _check_eclipse(cfg: Config) -> None:
    """Refuse an eclipse fit with a term only the transit model has, or a host outside the stellar grid."""
    if cfg.eclipse is None:
        return
    if not cfg.eclipse:
        raise ValueError("eclipse=False: leave the key out of a transit spec")
    transit_only = {
        "stellar_contamination": cfg.stellar_contamination,
        "infer_cloud_fraction": cfg.infer_cloud_fraction,
        "infer_lnM": cfg.infer_lnM,
        f"cloud_model: {cfg.cloud_model}": has_mie(cfg),
    }
    if any(transit_only.values()):
        raise ValueError(f"eclipse=True cannot use {[k for k, on in transit_only.items() if on]}: turn each off")
    t_lo, t_hi = constants.STELLAR_GRID_TEFF_K
    if not t_lo <= float(need(cfg.star_teff_k, "star_teff_k")) <= t_hi:
        raise ValueError(f"star_teff_k={cfg.star_teff_k} K is outside the stellar grid's [{t_lo}, {t_hi}] K")
    _check_star_gravity(cfg)


def validate_config(cfg: Config) -> None:  # noqa: C901  # one refusal per knob
    """Refuse a configuration that is inconsistent or leaves the planet unset.

    Parameters
    ----------
    cfg : Config
        The run's configuration.

    Raises
    ------
    ValueError
        Naming the setting and what it needs.
    """
    from retrieval_framework import case_keys, provenance

    unset = sorted(k for k in case_keys.required_keys(cfg) if getattr(cfg, k) in (None, "", (), {}))
    if unset:
        raise ValueError(f"{unset} unset: this spec reads each, so it states a value for it; none has a default")
    for f in fields(cfg):  # every stated prior, read by this mode or by a forward check (prior_lnM_sigma)
        if f.name.startswith("prior_") and getattr(cfg, f.name) is not None:
            _check_prior(f.name, getattr(cfg, f.name), isinstance(getattr(cfg, f.name), (int, float)))
    if int(cfg.seed) < 0:
        raise ValueError(f"seed={cfg.seed} must be >= 0: numpy and nautilus take no negative seed")
    if int(cfg.art_nlayer) < ART_NLAYER_MIN:
        raise ValueError(f"art_nlayer={cfg.art_nlayer} must be >= {ART_NLAYER_MIN}: the RT needs that many layers")
    if not cfg.tp_infer_gamma and not float(need(cfg.tp_gamma_fixed, "tp_gamma_fixed")) > 0.0:
        raise ValueError(f"tp_gamma_fixed={cfg.tp_gamma_fixed} must be > 0: gamma is a ratio of opacities")
    if cfg.obs_dir and not float(need(cfg.obs_max_bin_R, "obs_max_bin_R")) >= 0.0:
        raise ValueError(f"obs_max_bin_R={cfg.obs_max_bin_R} must be >= 0 (0 turns the cut off)")
    if cfg.obs_dir:  # a name read twice puts every bin of it in the likelihood twice
        combo = list(need(cfg.combo, "combo"))
        if len(set(combo)) != len(combo):
            raise ValueError(f"combo={combo} names a group twice: name each fitted group once")
        for group, files in dict(need(cfg.obs_products, "obs_products")).items():
            if len(set(files)) != len(files):
                raise ValueError(f"obs_products[{group!r}]={list(files)} names a file twice: name each file once")
    if cfg.infer_offsets and cfg.obs_dir and cfg.offset_reference not in need(cfg.combo, "combo"):
        raise ValueError(f"offset_reference={cfg.offset_reference!r} is not a combo group {cfg.combo}")
    if int(cfg.cold_refill_chunk) < 1:
        raise ValueError(f"cold_refill_chunk must be >= 1, got {cfg.cold_refill_chunk!r}")
    if int(cfg.smc_rt_chunk) < 0:
        raise ValueError(f"smc_rt_chunk must be >= 0 (0 = no chunking), got {cfg.smc_rt_chunk!r}")
    if int(need(cfg.cold_lanes, "cold_lanes")) < 1:
        raise ValueError(
            "cold_lanes must be > 0 (the lane count of the chemistry "
            f"queue every batch runs on), got {cfg.cold_lanes!r}"
        )
    if not math.isfinite(cfg.walltime_seconds):
        raise ValueError("walltime_seconds must be finite (<= 0 means no limit)")
    case = provenance.run_case(need(cfg.vulcan_cfg_name, "vulcan_cfg_name"))
    if bool(case["use_condense"]) and not cfg.allow_condense_inference:
        raise ValueError(
            "use_condense=True is refused in a retrieval: no retrieval with "
            "condensation has been validated (certification and start dependence "
            "of condensing columns are untested). Run a condensation forward model "
            "through vulcan_forward.vulcan_chem.build_chem_model, or set "
            "allow_condense_inference=True after validating it on your case."
        )
    if cfg.infer_s_o and "S" not in case["atom_list"]:
        raise ValueError(
            f"infer_s_o=True but the case's atom_list {list(case['atom_list'])} has no S: the entry would change "
            "nothing. Set infer_s_o: false or name a sulfur case."
        )
    if cfg.integrate_nuisance and not (cfg.infer_offsets or cfg.infer_noise_inflation):
        raise ValueError(
            "integrate_nuisance=True needs infer_offsets or infer_noise_inflation: there is nothing to integrate"
        )
    if cfg.obs_correlation is not None and not (
        cfg.obs_dir and cfg.integrate_nuisance and not cfg.generate_synthetic_data
    ):
        raise ValueError(
            f"obs_correlation={cfg.obs_correlation!r} needs obs_dir, integrate_nuisance: true and "
            "generate_synthetic_data: false: only the integrated likelihood of real data reads it"
        )
    if cfg.infer_noise_inflation and not 0 < need(cfg.prior_noise_inflation, "prior_noise_inflation")[0]:
        raise ValueError(f"prior_noise_inflation needs 0 < lo < hi (log10-uniform), got {cfg.prior_noise_inflation}")
    if cfg.tp_infer_Tint and cfg.tp_deep_param not in ("Tint", "T1bar"):
        raise ValueError(f"tp_deep_param={cfg.tp_deep_param!r}: expected 'Tint' or 'T1bar'")
    if cfg.infer_cloud_fraction:
        if cfg.cloud_model == "none":
            raise ValueError("infer_cloud_fraction=True needs a cloud: cloud_model is 'none'")
        frac = need(cfg.prior_cloud_fraction, "prior_cloud_fraction")
        if not 0.0 <= frac[0] < frac[1] <= 1.0:
            raise ValueError(f"prior_cloud_fraction={cfg.prior_cloud_fraction} must lie inside [0, 1]")
    if cfg.c_o_prior_shape not in ("log", "linear"):
        raise ValueError(f"c_o_prior_shape={cfg.c_o_prior_shape!r}: expected 'log' or 'linear'")
    if cfg.cloud_model not in CLOUD_MODELS:
        raise ValueError(f"cloud_model={cfg.cloud_model!r}: expected one of {CLOUD_MODELS}")
    if has_mie(cfg):
        _check_mie(cfg)
    if cfg.stellar_contamination:
        _check_stellar(cfg)
    _check_eclipse(cfg)
    if cfg.generate_synthetic_data and not (
        math.isfinite(need(cfg.truth_noise_inflation, "truth_noise_inflation"))
        and need(cfg.truth_noise_inflation, "truth_noise_inflation") > 0.0
    ):
        raise ValueError(
            f"truth_noise_inflation must be finite and > 0 (it scales the noise), got {cfg.truth_noise_inflation}"
        )
    if cfg.report_kzz_ceiling_x is not None and not float(cfg.report_kzz_ceiling_x) > 0.0:
        raise ValueError(
            f"report_kzz_ceiling_x must be > 0 (a multiple of the base Kzz), got {cfg.report_kzz_ceiling_x}"
        )
    if cfg.rt_integration not in ("simpson", "trapezoid"):
        raise ValueError(f"rt_integration={cfg.rt_integration!r}: expected 'simpson' or 'trapezoid'")
    positive: dict[str, float | None] = {
        "rp_cm": cfg.rp_cm,
        "rstar_cm": cfg.rstar_cm,
        "tp_gravity_cgs": cfg.tp_gravity_cgs,
        "p_ref_bar": cfg.p_ref_bar,
        "art_pbtm_bar": cfg.art_pbtm_bar,
    }
    if cfg.tp_infer_Tint and cfg.tp_deep_param == "T1bar":
        positive["tp_deep_p_bar"] = cfg.tp_deep_p_bar
    bad = {k: v for k, v in positive.items() if not (math.isfinite(float(need(v, k))) and float(need(v, k)) > 0.0)}
    if bad:
        raise ValueError(f"{bad} must be finite and positive: a radius, a gravity or a pressure cannot be otherwise")
    # The RT grid runs from the case's model top to art_pbtm_bar, and p_ref_bar must lie on it.
    top_bar = float(case["P_t"]) / BAR_CGS
    if not top_bar < float(cfg.art_pbtm_bar):
        raise ValueError(
            f"art_pbtm_bar={cfg.art_pbtm_bar} bar must lie below the case's model top P_t={top_bar:g} bar: the RT "
            "bottom is deeper than its top"
        )
    if not top_bar <= float(cfg.p_ref_bar) <= float(cfg.art_pbtm_bar):
        raise ValueError(
            f"p_ref_bar={cfg.p_ref_bar} bar must lie on the RT grid [{top_bar:g}, {cfg.art_pbtm_bar}] bar: it is the "
            "pressure at which rp_cm and tp_gravity_cgs are defined"
        )
    # The engine's own refusals, raised here so a spec fails at load and not after the opacity build; the core
    # absorbers the band wants and the case lacks are logged by run_setup.load_spec.
    check_band(float(need(cfg.nu_min, "nu_min")), float(need(cfg.nu_max, "nu_max")))
    check_core_molecules(
        list(need(cfg.molecules, "molecules")),
        float(need(cfg.nu_min, "nu_min")),
        float(need(cfg.nu_max, "nu_max")),
    )
    # The report quotes C/O and metallicity against the case file's start composition: reading it refuses a case whose
    # start is not C_H and O_H (provenance.baseline_c_to_o shares that reader).
    z = provenance.baseline_metallicity_solar(need(cfg.vulcan_cfg_name, "vulcan_cfg_name"))
    if (
        abs(float(need(cfg.baseline_metallicity_solar, "baseline_metallicity_solar")) / z - 1.0)
        > constants.BASELINE_METALLICITY_RTOL
    ):
        raise ValueError(
            f"baseline_metallicity_solar={cfg.baseline_metallicity_solar} disagrees with the case file's O/H, "
            f"{z:.4g} x solar (Lodders 2020 O), beyond {constants.BASELINE_METALLICITY_RTOL:.0%}: state the file's "
            "value"
        )


def describe_config(cfg: Config, name: str = "") -> str:
    """Return the resolved configuration as text: the banner every entry point logs.

    Parameters
    ----------
    cfg : Config
        The run's configuration.
    name : str, optional
        The spec's name.

    Returns
    -------
    str
        Forward-model fidelity, convergence criteria, T-P handling, data source, run settings and the parameter
        table.
    """
    # The group order (offset_reference first, then wavelength order) comes from the product CSVs; band-edge drops can
    # still differ, and the built pipeline logs its groups.
    groups = ["SYNTH"]  # the synthetic grid's one group
    if cfg.obs_dir and cfg.obs_products:
        from retrieval_framework import observations as OBS

        groups = list(OBS.load_real_observations(cfg)["groups"])
    specs = specs_from_config(cfg, groups=groups)
    from retrieval_framework.provenance import baseline_c_to_o, run_case

    c_to_o = baseline_c_to_o(need(cfg.vulcan_cfg_name, "vulcan_cfg_name"))
    case = run_case(cfg.vulcan_cfg_name)
    W = 84
    bar = "=" * W

    def rule(title: str = "") -> str:
        """Return one section rule of the banner."""
        return f"  --- {title} " + "-" * max(0, W - 8 - len(title)) if title else "  " + "-" * (W - 2)

    opa = "correlated-k (ExoMolOP tables, R=1000 bands, H2/He broadening)"
    wl_lo, wl_hi = 1e4 / float(need(cfg.nu_max, "nu_max")), 1e4 / float(need(cfg.nu_min, "nu_min"))
    data = "SYNTHETIC (inject-and-recover at truth_*)" if cfg.generate_synthetic_data else "REAL observed spectrum"
    lanes = f"{need(cfg.cold_lanes, 'cold_lanes')} lanes, refill {int(cfg.cold_refill_chunk)}"

    lines = [
        "",
        bar,
        f"  RETRIEVAL CONFIG    spec={name or '?'}    {cfg.run_label or 'run'}    out_dir={cfg.out_dir}",
        bar,
        rule("forward model"),
        f"    nz={case['nz']}   band {wl_lo:.2f}-{wl_hi:.2f} um   art_nlayer={cfg.art_nlayer}",
        f"    network: {case['network']}   vulcan3 config: {cfg.vulcan_cfg_name}",
        f"    opacity: {opa}",
        f"    molecules: {' '.join(need(cfg.molecules, 'molecules'))}",
        f"    photo={'ON' if case['use_photo'] else 'OFF'}   lane queue: {lanes}",
        rule("chemistry solve  (every value from the vulcan3 config)"),
        f"    yconv_cri={case['yconv_cri']:g}   count_max={case['count_max']}   count_min={case['count_min']}",
        f"    rtol={case['rtol']:g}   dt_max={case['dt_max']:g} s",
        rule("T-P profile"),
        (
            "    model=guillot   deep="
            f"{f'free {cfg.tp_deep_param}' if cfg.tp_infer_Tint else f'Tint {cfg.tp_Tint_K:g}K'}"
            f"   f={constants.GUILLOT_F:g}   g={cfg.tp_gravity_cgs:g}cgs"
            f"   infer_gamma={'on' if cfg.tp_infer_gamma else 'off'}"
        ),
        (
            "    drawn RAW (no clip); profiles leaving the opacity window on the RT grid, or the "
            "thermo data's range on the chemistry grid, are REJECTED + REDRAWN"
        ),
        rule("composition, Kzz, mass, clouds"),
        (
            f"    sulfur={'free (s_o)' if cfg.infer_s_o else 'scales with lnZ'}"
            f"   mass={f'M/M0 ~ N(1, {cfg.prior_lnM_sigma:g}), M > 0' if cfg.infer_lnM else 'fixed'}"
            f"   cloud_model={cfg.cloud_model}"
        ),
        rule("data"),
        f"    {data}   "
        + (f"band {cfg.obs_wl_lo:g}-{cfg.obs_wl_hi:g} um   groups={groups}" if cfg.obs_dir else "synthetic bin grid"),
        rule("run"),
        f"    rt_chunk={cfg.smc_rt_chunk}   walltime governor: "
        f"{cfg.walltime_seconds / 3600.0:.1f} h" + ("  (no limit)" if cfg.walltime_seconds <= 0 else ""),
        rule(f"parameters ({len(specs)})   [prior : truth]"),
    ]
    short = {"uniform": "U", "log10_uniform": "log10U", "gaussian": "N", "exp_uniform": "expU", "exp_gaussian": "expN"}
    for s in specs:
        pt = short[s.prior_type]
        note = ""
        if s.name == "c_o":
            note = f"  [C/O {math.exp(s.lo) * c_to_o:.2g}-{math.exp(s.hi) * c_to_o:.2g}]"
        elif s.name == "log10gamma":
            note = f"  [gamma {10**s.lo:.2g}-{10**s.hi:.2g}]"
        elif s.name == "lnKzz":
            note = f"  [Kzz x{math.exp(s.lo):.2g}-x{math.exp(s.hi):.2g}]"
        elif s.name == "s_o":
            note = f"  [S/O x{math.exp(s.lo):.2g}-x{math.exp(s.hi):.2g}]"
        elif s.name == "lnM":
            note = "  [M/M0 mean 1, sigma]"
        tr = "n/a" if not math.isfinite(s.truth) else f"{s.truth:g}"
        lines.append(f"    {s.name:<17s} {pt}({s.lo:g}, {s.hi:g}){note:<26s}  truth={tr}")
    lines += [bar, ""]
    return "\n".join(lines)
