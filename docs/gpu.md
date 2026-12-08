# Run on a GPU

The same code runs on a CPU and on a GPU. On a GPU, vulcan3 solves many atmospheres side by side, so a fit that
needs 100,000 atmospheres becomes practical. This page gives the steps.

## 1. Install JAX for the GPU

You need Linux and an NVIDIA GPU. After the [install](install.md), replace the CPU build of JAX with the CUDA build
of the same version:

```bash
python -m pip install "jax[cuda12]==0.6.2"
```

Check that JAX sees the GPU, with the run file you want to use:

```bash
python -m retrieval_framework.validate_env .. --require-gpu --spec runs/w39b_smc_retrieval/wasp39_test1.yaml
```

The check fails if JAX starts on the CPU, and lists each problem with its fix.

## 2. Set the run file

Three settings of a run file matter on a GPU. Make a variant of a run file, which restates only the keys it changes:

```yaml
base: wasp39_test1.yaml
runtime:
  solver: fast               # the block solver; fast runs on any GPU and on a CPU
  chem_rhs: codegen
  gpu_memory_fraction: 0.90  # the share of the GPU memory that JAX takes at the start
  xla_flags: null
config:
  cold_lanes: 284            # the atmospheres solved side by side
```

- **`cold_lanes`** is the number of lanes: the atmospheres that are solved at the same time. More lanes give more
  atmospheres per second, and need more memory. The WASP-39b run file uses 528 lanes at 100 layers, which takes 64 GiB.
  Start lower on a smaller GPU. A change in the number of lanes is a new run: start it again, do not resume it.
- **`solver`** is `fast` on any GPU. `ffi` is a CUDA kernel of vulcan3 that must be built first; it has been checked
  on one type of GPU only (CUDA compute capability 9.0).
- **`n_batch`**, in the `sampler` block, is the number of points nautilus asks for at once. Left at `null`, it is 3
  for each lane.

## 3. Run

Save the variant beside its base, here as `runs/w39b_smc_retrieval/my_gpu.yaml`. Print the settings first, then run:

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/my_gpu.yaml --dry-run
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/my_gpu.yaml
```

The last lines of the dry run give the lanes and the batch width, for example `lanes: 284   batch: 852 points`.

A long run can stop itself before the time limit of a job. `walltime_seconds` in the `config` block is that limit:
the run writes a checkpoint and exits there, and `--resume` continues it.

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/my_gpu.yaml --resume
```

## How the lanes work

The atmospheres of one batch do not reach a steady state at the same step. A plain batch would wait for its slowest
member. vulcan3 runs the batch as a queue: when a lane's atmosphere is done, the lane takes the next one. The wall
time of a fit therefore follows the total number of solver steps divided by the number of lanes.

## What to expect

```{figure} _static/paper/gpu_throughput.png
:width: 480px
:alt: Converged profiles per second against batch size, on log axes

Atmospheres solved per second against the number solved together, on one NVIDIA RTX 6000 Ada. The atmospheres are
HD 189733b-like, with 150 layers and no photochemistry.
```

A batch of 256 solves about 100 times more atmospheres per second than one atmosphere alone. The
[WASP-39b example](example.md) took 167,904 likelihood calls in 21.4 hours on one NVIDIA GH200.
