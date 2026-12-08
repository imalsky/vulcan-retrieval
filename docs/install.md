# Install

The code needs Python 3.10 to 3.12. Clone the three repositories side by side, and install them in editable mode.

```bash
mkdir vulcan && cd vulcan
git clone https://github.com/imalsky/VULCAN3.git
git clone https://github.com/imalsky/vulcan-forward.git
git clone https://github.com/imalsky/vulcan-retrieval.git
python -m pip install -e ./VULCAN3 -e ./vulcan-forward -e "./vulcan-retrieval[dev,plot]"
cd vulcan-retrieval
```

[The code](code.md) describes the three packages. Keep the installs editable, because the check below refuses any
other kind.

## Opacity data

The spectrum model needs an opacity table for each molecule that it includes. The tables are the correlated-k tables
of ExoMolOP (Chubb et al. 2021). The model also needs the H2-H2 and H2-He collision-induced absorption, which is the
continuum opacity of a hydrogen atmosphere. These files are too large for git, so you fetch them once. Fetch one
table for each molecule in your run file, and the two continuum files. The tutorials use the twelve molecules of the
WASP-39b fit.

```bash
export VULCAN_FORWARD_DATA="$PWD/data"
python -m vulcan_forward.fetch_exomolop --molecules H2O,CO2,CO,CH4,SO2,HCN,C2H2,H2S,NH3,OCS,SH,SO
mkdir -p data/opacity_cache
for f in H2-H2_2011.cia H2-He_2011.cia; do
  curl -fL -o "data/opacity_cache/$f" "https://hitran.org/data/CIA/main/$f"
done
```

Each ExoMolOP table is about 390 MB, so the twelve take about 4.7 GB. The two continuum files come from the
[HITRAN CIA page](https://hitran.org/cia/) and take about 170 MB.

## Check

```bash
python -m retrieval_framework.validate_env .. --spec runs/w39b_smc_retrieval/smoke.yaml
python -m pytest tests -q -m "not slow"
```

The first line checks the install and the data of the small test case, which uses five of the molecules. It lists
each problem that it finds. The second line runs the tests.

## Build this site

```bash
python -m pip install --group docs
sphinx-build -W -b html docs docs/_build/html
```

The first line needs a recent pip, one that has the `--group` option. The tutorials run once and are cached. Add `-D nb_execution_mode=force` to
run them again.
