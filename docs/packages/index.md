# The packages

The code is three packages, each in its own repository. Each one builds on the one above it:

```text
vulcan3             the chemistry: VULCAN 3.0
   |
vulcan-forward      the forward model: chemistry, then the spectrum with ExoJAX
   |
vulcan-retrieval    the fit: the likelihood, the sampler and the run files
```

The [code flow](../code_flow.md) page shows how a run passes through them.

```{toctree}
:maxdepth: 1

vulcan3
vulcan3_config
vulcan_forward
vulcan_retrieval
```
