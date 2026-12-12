# Run on a GPU

The same code runs on a CPU and on a GPU. On a GPU, vulcan3 solves many atmospheres side by side, which makes a fit
practical. This page gives the steps.

## 1. Install JAX for the GPU

You need Linux and an NVIDIA GPU. After the [install](install.md), replace JAX with the CUDA build of version 0.6.2,
the version that the code is tested with.

```bash
python -m pip install "jax[cuda12]==0.6.2"
```

Then check that JAX sees the GPU. Give the check the run file that you want to use.

```bash
python -m retrieval_framework.validate_env .. --require-gpu --spec runs/w39b_smc_retrieval/wasp39_test1.yaml
```

The check fails if JAX starts on the CPU.

## 2. Set the run file

Make a variant of a run file: copy `wasp39_test1.yaml` to a new file and change the values there. A run file is
whole, so a variant takes no key from another file (`base:` is refused). The lines below are the ones to change. They
set the solver to one that runs on any GPU, lower the number of lanes, and set the batch width to three times the lanes.

```yaml
runtime:
  solver: fast               # the block solver; fast runs on any GPU and on a CPU
  chem_rhs: codegen
  gpu_memory_fraction: 0.90  # the share of the GPU memory that JAX takes at the start
  xla_flags: null
sampler:
  n_batch: 852               # 3 x cold_lanes, as in the shipped run files
config:
  cold_lanes: 284            # the atmospheres solved side by side
```

| Key | What to set |
|---|---|
| `cold_lanes` | The number of lanes, which is the number of atmospheres solved at the same time. More lanes give more atmospheres per second and need more memory. The WASP-39b run file uses 528 lanes at 100 layers, which took 64 GiB with the `ffi` solver. Start lower on a smaller GPU. |
| `solver` | Use `fast` on any GPU. `ffi` is a compiled kernel of vulcan3. Build it first with `python -m vulcan3.solver_fast --cuda`. It is validated for fits on one type of GPU only, with CUDA compute capability 9.0. |
| `chem_rhs` | The form of the reaction-rate code, `codegen` or `grouped`. The WASP-39b run file uses `grouped` with `ffi`, where it gives the same result and is faster. |
| `xla_flags` | Flags for the JAX compiler. The WASP-39b run file sets flags for its own GPU, and `null` sets none. |
| `gpu_memory_fraction` | The share of the GPU memory that JAX takes at the start. |
| `n_batch` | In the `sampler` block. The number of points that nautilus asks for at once. It is a number, with no default. The shipped run files set it to 3 for each lane. |

A change in the number of lanes makes a new run. Start it from the beginning, and do not resume the old one.

## 3. Run

Save the copy beside the original, here as `runs/w39b_smc_retrieval/my_gpu.yaml`. Print the settings first, then run.

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/my_gpu.yaml --dry-run
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/my_gpu.yaml
```

The last line of the dry run gives the lanes and the batch width, for example `lanes: 284   batch: 852 points`.

A long run can stop itself before the time limit of a job. `walltime_seconds` in the `config` block is that limit. The
run writes a checkpoint and exits there, and `--resume` continues it.

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/my_gpu.yaml --resume
```

## How the lanes work

The atmospheres of one batch do not reach a steady state at the same step. A plain batch would wait for its slowest
member. vulcan3 runs the batch as a queue. When the atmosphere of a lane is done, the lane takes the next one. The wall
time of a batch therefore follows the total number of solver steps divided by the number of lanes. It is never
shorter than the longest single solve.
