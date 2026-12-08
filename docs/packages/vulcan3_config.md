# The vulcan3 config file

A vulcan3 run is set by one YAML file. The file lists only the keys that differ from vulcan3's `default.yaml`; every
other key keeps its default value. A key that does not exist is refused when the file is loaded,
with a message that names the fix.

This file is the WASP-39b config that ships with vulcan3, with a comment on each key. It loads to the same run as
`vulcan3 -c W39b`. It leaves out three keys of the shipped file, `He_H`, `const_mix` and `vul_ini`, which a start from
equilibrium does not read.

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

Run it from the command line, or load it in Python:

```bash
vulcan3 -c W39b_commented.yaml
```

```python
import os

os.environ["VULCAN3_NETWORK"] = "thermo/SNCHO_photo_network_2025.txt"  # before the first import of vulcan3
os.environ["VULCAN3_ATOM_LIST"] = "H,O,C,N,S"

import vulcan3

cfg = vulcan3.load_config("W39b_commented.yaml")
rs = vulcan3.RunState.with_pre_loop_setup(cfg)  # the atmosphere, the rates and the starting abundances
```

`vulcan3.make_config` takes the same keys as arguments, to change a run without a file:
[tutorial 1](../tutorials/01_photochemistry.md) uses it.

## Where to find every key

- [`default.yaml`](https://github.com/imalsky/VULCAN3/blob/main/src/vulcan3/configs/default.yaml) lists every key,
  with its default value and a comment.
- The [settings page](https://github.com/imalsky/VULCAN3/blob/main/docs/settings.md) explains the keys that need more
  than a comment.
- The [planets](vulcan3.md#the-planets) that ship with vulcan3 are config files too: read one to start a new planet.

## Three keys to know

- **`network` and `atom_list`** are read once, when vulcan3 is first imported, and cannot change in that Python
  process. The command line handles this for you. In Python, set them in the environment before the import, as
  `VULCAN3_NETWORK` and `VULCAN3_ATOM_LIST`, or call vulcan-forward's `select_network`.
- **`ini_mix`** sets the starting abundances. `EQ`, the default, is chemical equilibrium at the run's temperature
  profile and elemental abundances.
- **`count_max`** is the step limit. A run that has not reached a steady state by then stops, and is reported as not
  converged.
