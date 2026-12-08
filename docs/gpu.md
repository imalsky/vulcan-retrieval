# GPU

The text on this page about VULCAN 3.0 is from the VULCAN 3.0 paper (Malsky et al., in prep.).

## Many atmospheres in one compiled call

VULCAN 3.0 supports GPU functionality. Although running single profiles sequentially on a GPU is possible, the benefits
of GPU parallelization are more important when calculating large batches of simulations at once. In these cases, the
JAX function `vmap` can extend the VULCAN 3.0 solver to operate on whole batches of atmospheres, so that a grid of
profiles is evolved in a single compiled call. With `vmap`, the integration step is recompiled so that the entire batch
is advanced one step at a time. GPUs and JAX are optimized for exactly these large, dense array operations. Computing
large batches of 1D profiles efficiently is particularly important when trying to explore a large, relatively
unconstrained parameter space.

```{figure} _static/paper/gpu_throughput.png
:width: 520px
:alt: Converged profiles per second against batch size, on log axes

GPU throughput for atmospheres simulated with VULCAN 3.0, measured on an NVIDIA RTX 6000 Ada. The profiles are
HD 189733b-like, started from chemical equilibrium, use 150 layers, and run without photochemistry.
```

Throughput (the number of converged profiles per second) improves from 0.009 for a single profile to 0.92 for a batch
of 256, a gain of roughly 100× (including the one-time compilation). These numbers are for a homogeneous batch of
HD 189733b-like profiles. Heterogeneous grids that span a range of temperatures or chemical regimes will exhibit a
larger straggler tax and correspondingly lower average throughput.

## The lane queue

One minor drawback to batched calculations is that profiles in one batch do not necessarily converge at the same step.
Naively, doing a simple `vmap` to batch over a group of profiles would require waiting for the slowest profile to
finish. This is particularly important in inverse (retrieval) models, where the model will run many edge cases and
profiles that are not well behaved. To reduce this cost, VULCAN 3.0 can instead run the batch as a queue of independent
solves. A finished solve is refilled with the next profile.

## In a retrieval

Every chemistry batch of vulcan-retrieval runs on this queue. A run file sets the number of lanes, the solves that run
side by side, with the `cold_lanes` key:

```yaml
config:
  cold_lanes: 528          # the lanes that run on one GPU
  cold_refill_chunk: 8     # lanes refilled per pass
```

When a lane's atmosphere reaches a steady state, the lane takes the next draw, so the wall time follows the total
number of solver steps divided by the number of lanes. The WASP-39b run file uses 528 lanes on one NVIDIA GH200. The
[WASP-39b example](example.md) took 167,904 likelihood calls in 21.4 hours on one such GPU.

`python -m retrieval_framework.run_nautilus <run file> --dry-run` prints the lanes and the batch width of a run
without starting it. On a CPU the same code runs with the same queue; the [tutorials](tutorials/index.md) run on a
laptop.
