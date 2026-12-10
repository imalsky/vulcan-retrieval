# The code

The code is three packages. [Method](method_summary.md#code-flow) shows how a run passes through them. This page
describes each package and its settings.

## vulcan3

[vulcan3](https://github.com/imalsky/VULCAN3) is the package of VULCAN 3.0. It solves the photochemistry of a
one-dimensional atmosphere. It works on its own, without the other two packages. Its reaction networks,
thermodynamic data and photolysis cross sections install with it.

```bash
vulcan3 -c HD189            # an example that ships with the package
vulcan3 -c my_planet.yaml   # your own config file
```

A run writes a `.vul` file, which the plotting scripts of VULCAN 2.0 can read.
[Tutorial 1](tutorials/01_photochemistry.md) runs a planet from Python.

### The vulcan3 config file

One YAML file sets a vulcan3 run. The file needs only the keys that differ from
[`default.yaml`](https://github.com/imalsky/VULCAN3/blob/main/src/vulcan3/configs/default.yaml). That file lists
every key, most with a comment, so it is the full reference. vulcan3 refuses a key that it does not know.

The package ships example configs for HD 189733b (`HD189`), HD 209458b (`HD209`), WASP-39b (`W39b`), Jupiter, Earth
and K2-18b. Copy the one nearest to your planet and change it. The tables below describe the settings you are most
likely to change.

**Network and input files.** vulcan3 looks for a path in your working folder first, then in the package.

| Key | What it sets |
|---|---|
| `network` | the reaction network file |
| `atom_list` | the elements of the network |
| `atm_file` | the temperature, pressure and eddy-diffusion profile |
| `sflux_file` | the stellar flux, given at the surface of the star |
| `output_dir`, `out_name` | the folder and the name of the output file |
| `remove_list` | reactions to switch off |

**Composition.**

| Key | What it sets |
|---|---|
| `use_solar` | `true` uses the solar abundance file. `false` takes the elements of the network from the ratios below. |
| `O_H`, `C_H`, `N_H`, `S_H` | the elemental ratios to hydrogen |
| `ini_mix` | the starting abundances. `EQ` is chemical equilibrium. `const_mix` is a set of constant mixing ratios. `vulcan_ini` reads an earlier output file. `const_lowT` and `table` are two more options. |
| `sequestered_frac` | the fraction of an element that condensates outside the network remove, for example oxygen in silicates |

**Star and planet.**

| Key | What it sets |
|---|---|
| `r_star` | the stellar radius, in solar radii |
| `orbit_radius` | the distance from the planet to the star, in AU |
| `Rp`, `Mp` | the planet radius in cm and mass in g. vulcan3 computes the gravity from them. |
| `sl_angle` | the zenith angle of the star, in radians |
| `f_diurnal` | a factor on the photolysis rates for the day and night average. It is 1 for a tidally locked planet and 0.5 for Earth. |

**Atmosphere.**

| Key | What it sets |
|---|---|
| `nz` | the number of layers |
| `P_b`, `P_t` | the pressures at the bottom and the top, in dyn cm<sup>-2</sup> |
| `atm_base` | the main gas, which is `H2`, `N2`, `O2` or `CO2`. It sets the molecular diffusion. |
| `rocky` | `true` puts the radius and the gravity at the surface. `false` puts them at 1 bar. |
| `atm_type` | where the temperature profile comes from. The options are `file`, `isothermal`, `analytical`, `vulcan_ini` and `table`. |
| `Kzz_prof` | where the eddy diffusion comes from. The options are `file`, `const`, `JM16` and `Pfunc`. |
| `const_Kzz` | the eddy diffusion in cm<sup>2</sup> s<sup>-1</sup>, when `Kzz_prof` is `const` |

**Processes.** Each of these is `true` or `false`.

| Key | What it switches on |
|---|---|
| `use_photo` | photochemistry |
| `use_Kzz` | eddy diffusion |
| `use_moldiff` | molecular diffusion |
| `use_vz` | vertical advection |
| `use_condense` | condensation of the species in `condense_sp` |
| `use_settling` | gravitational settling of particles |
| `use_ion` | ion chemistry |

**Boundaries.**

| Key | What it sets |
|---|---|
| `use_topflux`, `use_botflux` | read fluxes at the top or the bottom from `top_BC_flux_file` or `bot_BC_flux_file` |
| `use_fix_sp_bot` | mixing ratios to hold fixed at the bottom, for example `{H2O: 0.01}` |
| `diff_esc` | the species that escape from the top at the diffusion limit |

**Solver.** The defaults suit most runs.

| Key | What it sets |
|---|---|
| `rtol` | the relative tolerance that sets the step size |
| `atol` | the absolute tolerance. The solver ignores abundances below it. |
| `count_max` | the largest number of steps |
| `runtime` | the longest model time, in seconds |
| `yconv_cri`, `slope_cri`, `yconv_min` | the limits of the steady-state test |
| `ini_update_photo_frq`, `final_update_photo_frq` | the number of steps between updates of the actinic flux, early and late in a run |
| `save_evolution` | save the abundances during the run, not only at the end |

The file below is the WASP-39b config that ships with vulcan3, with a comment on each key. It leaves out `He_H`,
`const_mix` and `vul_ini`, because a start from equilibrium does not read them. It adds nine keys at their default
values, to show them. Save it as `W39b_commented.yaml` to use it.

```yaml
# WASP-39b on the 2025 sulfur network.

# ---- Chemistry ----
network: thermo/SNCHO_photo_network_2025.txt  # the reaction network, 93 species
atom_list: [H, O, C, N, S]                    # its elements

# ---- Input and output files ----
atm_file: atm/atm_W39b_evening_TP_Kzz.txt             # temperature, pressure and Kzz profile
sflux_file: atm/stellar_flux/sflux-W39b_Tsai2023.txt  # stellar flux, at the stellar surface
out_name: W39b.vul                                    # the output file, written to output_dir

# ---- Elemental abundances ----
use_solar: false  # take O, C, N and S from the ratios below
O_H: 0.00537      # O/H, 10 times solar (Lodders 2020)
C_H: 0.00295      # C/H
N_H: 0.000708     # N/H
S_H: 0.000141     # S/H
ini_mix: EQ       # start from chemical equilibrium

# ---- Star and planet ----
r_star: 0.932                 # stellar radius, solar radii
orbit_radius: 0.04828         # planet-star distance, AU
Rp: 9143826800.0              # planet radius, cm
Mp: 5.2864327236450345e+29    # planet mass, g
sl_angle: 1.4486220555555556  # zenith angle of the star, rad (83 degrees)

# ---- Atmosphere ----
nz: 150            # number of layers
P_b: 7600000.0     # bottom pressure, dyn cm^-2 (7.6 bar)
P_t: 0.1           # top pressure, dyn cm^-2 (1e-7 bar)
atm_type: file     # temperature profile from atm_file
Kzz_prof: file     # eddy diffusion from atm_file

# ---- Processes ----
use_photo: true      # photochemistry
use_moldiff: true    # molecular diffusion
use_condense: false  # condensation

# ---- Solver ----
count_max: 30000         # the largest number of steps
rtol: 0.2                # relative tolerance that sets the step size
yconv_cri: 0.01          # a limit of the steady-state test
ini_update_photo_frq: 5  # steps between updates of the actinic flux, early in a run
```

vulcan3 reads `network` and `atom_list` once, when it is first imported. The command line does this for you. In
Python, set both before the import.

```python
import os

os.environ["VULCAN3_NETWORK"] = "thermo/SNCHO_photo_network_2025.txt"
os.environ["VULCAN3_ATOM_LIST"] = "H,O,C,N,S"

import vulcan3

cfg = vulcan3.load_config("W39b_commented.yaml")
rs = vulcan3.RunState.with_pre_loop_setup(cfg)  # the atmosphere, the rates and the starting abundances
```

### The networks

A network is a text file of reactions and their rate coefficients. Set it with the `network` key, and list its
elements in `atom_list`. These are the networks that the example configs use.

| Network | Elements | Species | Use |
|---|---|---|---|
| `NCHO_photo_network.txt` | H, O, C, N | 69 | the default; HD 189733b and HD 209458b |
| `SNCHO_photo_network_2025.txt` | H, O, C, N, S | 93 | the default with sulfur; WASP-39b |
| `NCHO_photo_network_lowT_Jupiter.txt` | H, O, C, N | 71 | cold atmospheres; Jupiter |
| `SNCHO_full_photo_network.txt` | H, O, C, N, S | 99 | Earth |
| `SNCHO_DMS_photo_network_2025.txt` | H, O, C, N, S | 101 | adds dimethyl sulfide; K2-18b |

The package's [`thermo` folder](https://github.com/imalsky/VULCAN3/tree/main/src/vulcan3/thermo) holds a few more.

## vulcan-forward

[vulcan-forward](https://github.com/imalsky/vulcan-forward) is the forward model. It runs the vulcan3 chemistry for a
set of atmospheric parameters, then computes the transit depth of the result with ExoJAX. It has no config file of its
own. The run file of vulcan-retrieval sets it.

- A spectrum includes the absorbers that the run file lists. Each one needs its opacity table
  ([install](install.md#opacity-data)). A missing table is an error.
- A band that overlaps H2O, CO2, CO, CH4 or NH3 must include them. The code warns about HCN,
  H2S, SO2, C2H2, OCS and SO.
- The `VULCAN_FORWARD_DATA` environment variable names the folder that holds the opacity data.

## vulcan-retrieval

[vulcan-retrieval](https://github.com/imalsky/vulcan-retrieval) holds the likelihood, the sampler driver, the run
files and the report.

### The run file

One YAML file sets a fit. The name of the file is the name of the run, and the output goes to
`output/<case>/<name>_nautilus/`. [Tutorial 4](tutorials/04_run_spec.md) walks through one.

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --dry-run   # the settings, no run
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml             # run it
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --resume    # continue it
python -m retrieval_framework.nautilus_report output/w39b_smc_retrieval/smoke_nautilus    # the report and figures
```

The file has three blocks.
[The WASP-39b run file](https://github.com/imalsky/vulcan-retrieval/blob/main/runs/w39b_smc_retrieval/wasp39_test1.yaml)
is a full example, with comments.

**`runtime`** sets how vulcan3 and JAX start. [Run on a GPU](gpu.md) explains the main ones.

```yaml
runtime:
  solver: fast               # the block solver of vulcan3; fast, ffi or reference
  chem_rhs: codegen          # the form of the reaction-rate code; codegen or grouped
  bt_buffers: null           # a setting of the ffi kernel; null lets the kernel choose
  gpu_memory_fraction: 0.90  # the share of the GPU memory that JAX takes
  xla_flags: null            # flags for the JAX compiler
```

**`sampler`** sets nautilus (Lange 2023), the only sampler.

```yaml
sampler:
  n_live: 1000        # live points
  n_eff: 5000         # nautilus stops at this many effective posterior samples
  n_batch: null       # points per batch; null is 3 for each chemistry lane
  warm_starts: true   # start each solve from a nearby solved atmosphere
```

**`config`** sets the planet, the data, the model and the priors.

| Group | Keys |
|---|---|
| The chemistry | `vulcan_cfg_name`, `network`, `atom_list`, `nz`, `count_max`, `dt_max`, `cfg_overrides` |
| The spectrum | `molecules`, `nu_min`, `nu_max`, `art_nlayer`, `art_pbtm_bar`, `cloud_model` |
| The planet | `rp_cm`, `rstar_cm`, `tp_gravity_cgs`, `p_ref_bar` |
| The data | `obs_dir`, `obs_products`, `combo`, `obs_wl_lo`, `obs_wl_hi` |
| The priors | one `prior_*` key for each fitted parameter |
| The run | `seed`, `cold_lanes`, `walltime_seconds` |

`vulcan_cfg_name` names the vulcan3 config that the chemistry starts from. `cfg_overrides` changes keys of that
config for the fit.

A variant is a second file that names the first as its `base:`. It restates only the keys that it changes. Its
`unset:` list removes keys of the base.

### The options of a fit

These `config` keys choose the model. The last column gives the part of the code that each key acts on.

| Key | Options | Acts on |
|---|---|---|
| `network`, `atom_list` | any [vulcan3 network](#the-networks) and its elements | vulcan3, the chemistry |
| `vulcan_cfg_name` | a [vulcan3 config](#the-vulcan3-config-file), as a name or a path | vulcan3, the chemistry |
| `infer_s_o` | fit S/O as well as the metallicity and C/O | vulcan3, the chemistry |
| `tp_infer_gamma` | fit the ratio of the visible opacity to the infrared opacity | the temperature profile, which vulcan3 and ExoJAX both read |
| `tp_infer_Tint`, `tp_deep_param` | fit a deep temperature, as `Tint` or as `T1bar`, the temperature at `tp_deep_p_bar` | the temperature profile |
| `molecules` | the absorbers of the spectrum | ExoJAX, the spectrum |
| `cloud_model` | `powerlaw` is a power-law opacity. `deck` is a grey cloud deck. `mie` is one condensate's Mie extinction. `powerlaw_mie` is both power law and condensate. `none` is no cloud. | ExoJAX, the spectrum |
| `infer_lnM` | fit the planet mass | ExoJAX, the spectrum. The chemistry keeps the fixed mass. |
| `infer_hminus` | add the H- bound-free continuum with a free abundance | vulcan-retrieval, the RT keywords |
| `infer_cloud_fraction` | fit the cloud's share of the limb: the depth mixes a cloudy and a clear spectrum | vulcan-retrieval, the RT depth |
| `c_o_prior_shape` | `log`: C/O prior uniform in ln(C/O); `linear`: uniform in C/O | vulcan-retrieval, the prior map |
| `stellar_contamination` | fit unocculted spots or faculae: a covering fraction per visit (`het_visits`) and two temperatures, with the host's `star_teff_k` and `star_logg_cgs` | vulcan-retrieval, the binned depth |
| `infer_offsets` | fit an offset for every group but `offset_reference` | vulcan-retrieval, the likelihood |
| `infer_noise_inflation`, `noise_inflation_per_group` | fit one noise factor, or one for each instrument | vulcan-retrieval, the likelihood |
| `integrate_nuisance` | integrate the offsets and noise factors out of the likelihood | vulcan-retrieval, the likelihood |
| `generate_synthetic_data` | fit simulated data made at the `truth_*` values | vulcan-retrieval, the data |

Every fitted parameter needs its prior, a `prior_*` key. The code refuses a run file that leaves one out. It also
refuses a key that it does not know, and a prior that the chosen model does not use.

### The cases

| Folder | What it is |
|---|---|
| `runs/w39b_smc_retrieval/` | the WASP-39b fit, and `smoke.yaml`, the small case of the tutorials |
| `runs/survey/` | a sulfur survey of six planets. `survey_base.yaml` holds the shared settings, and each planet has its own files. |
