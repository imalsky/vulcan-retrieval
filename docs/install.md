# Install

Python 3.10 to 3.12. Clone the three repositories side by side and install them in editable mode:

```bash
mkdir vulcan && cd vulcan
git clone https://github.com/imalsky/VULCAN3.git VULCAN-JAX
git clone https://github.com/imalsky/vulcan-forward.git
git clone https://github.com/imalsky/vulcan-retrieval.git
python -m pip install -e ./VULCAN-JAX -e ./vulcan-forward -e "./vulcan-retrieval[dev,plot]"
cd vulcan-retrieval
```

Keep the folder name `VULCAN-JAX` and the editable installs. The code checks both.

## Opacity data

The opacity data are not in git. Fetch one table for each molecule in your run file, and the two H2 continuum files.
The tutorials use the twelve molecules of the WASP-39b fit:

```bash
export VULCAN_FORWARD_DATA="$PWD/data"
python -m vulcan_forward.fetch_exomolop --molecules H2O,CO2,CO,CH4,SO2,HCN,C2H2,H2S,NH3,OCS,SH,SO
mkdir -p data/opacity_cache
for f in H2-H2_2011.cia H2-He_2011.cia; do
  curl -fL -o "data/opacity_cache/$f" "https://hitran.org/data/CIA/main/$f"
done
```

Each ExoMolOP table (Chubb et al. 2021) is about 390 MB, so the twelve take about 4.5 GB. The two continuum files are
from the [HITRAN CIA page](https://hitran.org/cia/) and take about 170 MB.

## Check

```bash
python -m retrieval_framework.validate_env .. --spec runs/w39b_smc_retrieval/smoke.yaml
python -m pytest tests -q -m "not slow"
```

The first line checks the install and the data for the tutorials' test case. It lists each problem with its fix.

## Build this site

```bash
python -m pip install --group docs
sphinx-build -W -b html docs docs/_build/html
```

The tutorials run once and are cached. Add `-D nb_execution_mode=force` to run them again.
