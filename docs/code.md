# The code

The code is three packages. [Method](method_summary.md#code-flow) shows how a run passes through them. This page
lists what each one offers and how to set it.

## vulcan3: the chemistry

[vulcan3](https://github.com/imalsky/VULCAN3) is the package of VULCAN 3.0. It solves the photochemistry of a
one-dimensional atmosphere and works on its own, without the other two packages. It installs with its data: the
reaction networks, the thermodynamic data, the photolysis cross sections and the planets below.

```bash
vulcan3 -c HD189            # a planet that ships with the package
vulcan3 -c my_planet.yaml   # your own config file
```

A run writes a `.vul` file, which VULCAN 2.0's plotting scripts read. [Tutorial 1](tutorials/01_photochemistry.md)
runs a planet from Python.

### The planets

| Config | Planet | Network |
|---|---|---|
| `HD189` | HD 189733b, the VULCAN 2.0 comparison case | `NCHO_photo_network.txt` |
| `HD189_vulcan3` | HD 189733b with the numerics of upstream VULCAN 3 | `NCHO_photo_network.txt` |
| `HD209` | HD 209458b | `NCHO_photo_network.txt` |
| `W39b` | WASP-39b, 10 times solar metallicity | `SNCHO_photo_network_2025.txt` |
| `Jupiter` | Jupiter, VULCAN 2.0's example | `NCHO_photo_network_lowT_Jupiter.txt` |
| `Earth` | Earth, VULCAN 2.0's example, with O<sub>2</sub> fixed at 0.2 at the surface | `SNCHO_full_photo_network.txt` |
| `K2-18b` | K2-18b at 100 times solar metallicity, with a water cloud | `SNCHO_DMS_photo_network_2025.txt` |

`default` is the same run as `HD189`.

### The networks

A network is a text file of reactions with their rate coefficients. Choose one with the `network` key, and list its
elements in `atom_list`.

| Network | Elements | Species | Use |
|---|---|---|---|
| `NCHO_photo_network.txt` | H, O, C, N | 69 | the default |
| `NCHO_full_photo_network.txt` | H, O, C, N | 74 | adds O<sub>3</sub>, NO<sub>3</sub>, HNO<sub>3</sub>, N<sub>2</sub>O<sub>5</sub> and CH<sub>3</sub>O<sub>2</sub>, for oxidizing atmospheres |
| `NCHO_thermo_network.txt` | H, O, C, N | 69 | no photochemistry |
| `NCHO_photo_network_lowT_Jupiter.txt` | H, O, C, N | 71 | cold atmospheres; Jupiter |
| `CHO_photo_network.txt` | H, O, C | 41 | no nitrogen |
| `CHO_photo_network_lowT.txt` | H, O, C | 38 | cold atmospheres |
| `SNCHO_photo_network_2025.txt` | H, O, C, N, S | 93 | the default with sulfur |
| `SNCHO_full_photo_network.txt` | H, O, C, N, S | 99 | Earth |
| `SNCHO_DMS_photo_network_2025.txt` | H, O, C, N, S | 101 | adds dimethyl sulfide (CH<sub>3</sub>SCH<sub>3</sub>); K2-18b |
| `SNCHO_DMS_photo_network_Tsai2024.txt` | H, O, C, N, S | 97 | an earlier dimethyl sulfide network |
| `SNCHO_photo_network_C3.txt` | H, O, C, N, S | 93 | adds C<sub>3</sub>, C<sub>3</sub>H, C<sub>4</sub> and C<sub>4</sub>H |
| `SNCHO_photo_network.txt` | H, O, C, N, S | 89 | superseded by the 2025 file |
| `TiSNCHO_photo_network.txt` | H, O, C, N, S, Ti, V | 96 | adds TiO and VO chemistry |

### The config file

A vulcan3 run is set by one YAML file. The file lists only the keys that differ from vulcan3's
[`default.yaml`](https://github.com/imalsky/VULCAN3/blob/main/src/vulcan3/configs/default.yaml), which lists every
key with a comment. A key that does not exist is refused when the file is loaded.

This is the WASP-39b config that ships with vulcan3, with a comment on each key. It leaves out three keys of the
shipped file, `He_H`, `const_mix` and `vul_ini`, which a start from equilibrium does not read.

```yaml
# WASP-39b on the 2025 sulfur network: vulcan3's W39b.yaml, with comments.
# A config file lists only what differs from vulcan3's default.yaml. Every
# other key keeps its default value.

# ---- Chemistry ----
network: thermo/SNCHO_photo_network_2025.txt  # the reaction network: 93 species
atom_list: [H, O, C, N, S]                    # its elements; used to check element conservation

# ---- Input and output files: paths inside the vulcan3 package, or your own ----
atm_file: atm/atm_W39b_evening_TP_Kzz.txt             # temperature, pressure and Kzz profile
sflux_file: atm/stellar_flux/sflux-W39b_Tsai2023.txt  # stellar flux, at the stellar surface
out_name: W39b.vul                                    # the output file, written to output_dir

# ---- Elemental abundances ----
use_solar: false  # use the ratios below, not the solar abundance file
O_H: 0.00537      # O/H, 10 times solar (Lodders 2020)
C_H: 0.00295      # C/H
N_H: 0.000708     # N/H
S_H: 0.000141     # S/H
ini_mix: EQ       # start from chemical equilibrium, computed with ExoGibbs

# ---- Star, planet and illumination ----
r_star: 0.932                 # stellar radius, solar radii
orbit_radius: 0.04828         # planet-star distance, AU
Rp: 9143826800.0              # planet radius, cm
Mp: 5.2864327236450345e+29    # planet mass, g; gravity is G Mp / Rp^2
sl_angle: 1.4486220555555556  # zenith angle of the star, rad (83 degrees)

# ---- Atmosphere ----
nz: 150            # number of layers
P_b: 7600000.0     # bottom pressure, dyn cm^-2 (7.6 bar)
P_t: 0.1           # top pressure, dyn cm^-2 (1e-7 bar)
atm_type: file     # temperature profile from atm_file; or isothermal, analytical
Kzz_prof: file     # eddy diffusion from atm_file; or const, JM16, Pfunc

# ---- Processes ----
use_photo: true      # photochemistry
use_moldiff: true    # molecular diffusion
use_condense: false  # condensation; a run with it on cannot be differentiated

# ---- Solver ----
count_max: 30000         # the step limit: a run stops here if it has not converged
rtol: 0.2                # relative tolerance that sets the step size
yconv_cri: 0.01          # steady state: largest relative change in the mixing ratios
ini_update_photo_frq: 5  # steps between updates of the actinic flux
```

`network` and `atom_list` are read once, when vulcan3 is first imported. The command line handles this. In Python,
set them before the import:

```python
import os

os.environ["VULCAN3_NETWORK"] = "thermo/SNCHO_photo_network_2025.txt"
os.environ["VULCAN3_ATOM_LIST"] = "H,O,C,N,S"

import vulcan3

cfg = vulcan3.load_config("W39b_commented.yaml")
rs = vulcan3.RunState.with_pre_loop_setup(cfg)  # the atmosphere, the rates and the starting abundances
```

## vulcan-forward: the forward model

[vulcan-forward](https://github.com/imalsky/vulcan-forward) runs the vulcan3 chemistry for a set of atmospheric
parameters, then computes the transit depth of the result with ExoJAX. You set it through the run file below.

- **Molecules.** A spectrum includes the absorbers its run file lists. Each needs its opacity table
  ([install](install.md#opacity-data)); a missing table is an error.
- **Required molecules.** A band that overlaps H2O, CO2, CO, CH4 or NH3 must include them. The code warns about HCN,
  H2S, SO2, C2H2, OCS and SO.
- **Data.** The `VULCAN_FORWARD_DATA` environment variable names the folder of the opacity files.

## vulcan-retrieval: the fit

[vulcan-retrieval](https://github.com/imalsky/vulcan-retrieval) holds the likelihood, the sampler driver, the run
files and the report.

### The run file

A fit is one YAML file with three blocks: `runtime` (how the engine runs), `sampler` (the nautilus settings) and
`config` (the planet, the data, the forward model and the priors). The file's name is the run's name, and every
output goes to `output/<case>/<name>_nautilus/`. [Tutorial 4](tutorials/04_run_spec.md) walks through one.

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --dry-run   # the settings, no run
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml             # run it
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --resume    # continue it
python -m retrieval_framework.nautilus_report output/w39b_smc_retrieval/smoke_nautilus    # the report and figures
```

A variant is a second file that names the first as its `base:` and restates only the keys it changes.

### The sampler

The sampler is nautilus (Lange 2023). It is the only sampler. Its block in the WASP-39b run file:

```yaml
sampler:
  n_live: 1000        # live points
  n_eff: 5000         # nautilus stops at this many effective posterior samples
  n_batch: null       # points per batch; null is 3 for each chemistry lane
  warm_starts: true   # start each solve from a nearby solved atmosphere; false starts every solve from equilibrium
```

### The options of a fit

These `config` keys choose the model. The run files in `runs/` show each one in use.

| Key | Options |
|---|---|
| `network`, `atom_list` | any [vulcan3 network](#the-networks) and its elements |
| `vulcan_cfg_name` | the [vulcan3 config](#the-config-file) the chemistry starts from: a planet name or a path |
| `molecules` | the absorbers of the spectrum |
| `cloud_model` | `powerlaw`, a power-law opacity; `deck`, a grey cloud deck below a fitted pressure; `none` |
| `tp_deep_param` | the deep temperature parameter: `Tint`, or `T1bar`, the temperature at `tp_deep_p_bar` |
| `infer_s_o` | fit S/O as well as the metallicity and C/O |
| `infer_lnM` | fit the planet mass, with a Gaussian prior |
| `infer_offsets` | fit an offset between instruments |
| `infer_noise_inflation`, `noise_inflation_per_group` | fit one noise factor, or one for each instrument |
| `integrate_nuisance` | integrate the offsets and noise factors out of the likelihood |
| `generate_synthetic_data` | fit simulated data made at the `truth_*` values, to test the recovery |

Every parameter that is fitted needs its prior, a `prior_*` key. A run file that leaves one out, or sets a key its
model does not read, is refused when it is loaded.

### The cases

| Folder | What it is |
|---|---|
| `runs/w39b_smc_retrieval/` | the WASP-39b fit, and `smoke.yaml`, the small case of the tutorials |
| `runs/survey/` | one run file for each planet of a sulfur survey: HD 189733b, HD 209458b, WASP-39b, WASP-107b, WASP-166b and WASP-96b |
