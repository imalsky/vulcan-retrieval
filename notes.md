# vulcan-retrieval notes

What is true in this repo and why, by topic; open items are in `todo.md`. A study name (`<name>`, or `analysis/<name>`
from the deleted NAS tree) means its entry here or in VULCAN3's / vulcan-forward's `notes.md`. [M] measured, [E]
estimated or modelled, [I] inferred. sigma = posterior standard deviation, L = log-likelihood.

## Current state

- Version 0.28.0: the v5 model options (T at a deep level in place of Tint, which v5 used and the survey does not, the
  window on the chemistry grid, `s_o`, a
  free `lnM` and the grey deck; "Design records"), the rejected-draw log and the certificate's derived quantities.
  pyproject floors: vulcan-forward>=0.42.0 (overlapping gases are mixed exactly; every run before it carries the older
  mixing, "Survey: corrected posteriors"; 0.41.0 put a warm carbon increase in as CH4, so the survey's C/O prior passes 1; 0.40.0 took the planet mass as the chemistry's entry `lnM`; 0.39.0 passed the
  k-tables to the evaluators' jit as an argument, so the
  compiled program fits the persistent cache; 0.38.0 is the engine without the H- continuum, which the maintainer decided to remove
  from both repos; 0.37.0 brought the column composition shift of the stage-2 starts, 0.36.0 the aerosol continuum that
  `cloud_model: mie` passes), vulcan3>=0.21.0. `requirements-hpc.txt` pins vulcan3 `067284d` (0.21.0, not yet
  released) and vulcan-forward `172e3b8` (0.42.0, not yet released), jax
  0.6.2, exojax 2.6.0 and the stock nautilus-sampler 1.0.6. Latest on TestPyPI [M]:
  vulcan3 0.20.0, vulcan-forward 0.34.0, this repo 0.28.0, jwst-transit-authority 0.73.0.
- Production: `run_nautilus`, the only sampler, warm starts from a growing anchor set, solver `ffi` (the spec's
  `runtime` block), one chemistry program per draw (v5: rtol 0.05 within 5000 accepted steps; v4 ran the presolve chain,
  "Superseded designs"), per-instrument noise inflation and log10gamma down to -3. v4 sampled 15 parameters; v5 sampled
  12 (s_o and lnM added, T1bar in place of Tint, the 2 offsets and 3 inflations integrated out: `integrate_nuisance`).
  Every survey spec samples Tint, not T at 1 bar.
  The headline run is v5 (`runs/w39b_smc_retrieval/wasp39_test1.yaml`, the external-review configuration; "Runs",
  wasp39_test1). WASP-107b ("Design records"): three finished runs ("Runs", w107b), specs and inputs removed; their
  certificates lack the report's fixed Kzz block, so the "Runs" Kzz numbers are hand-derived.
- The final sulfur survey: 15 specs, `runs/survey/*_all.yaml` with inputs under `data/survey/`, built from the
  in-house spectra by the paper folder's spec builder. Eleven fits have finished, on the
  in-house spectra before the full rerun and earlier versions of the files ("Runs": WASP-96b, HD 189733b, WASP-15b, HAT-P-26b, WASP-166b, TOI-1130b, GJ 3470b, HAT-P-30b, HAT-P-1b, NGTS-2b, WASP-80b), all before the gas-overlap fix.
  A finished run's settings are its own `spec.yaml`. Since then all 15 files take a cloud slope to 12, the matrix of shared noise and a
  20 h governor (68 h for HAT-P-12b and WASP-107b), and the spectra of the full rerun of the reductions (`adfe894`, `0a8a4ff`,
  `9da86e1`, `79bfa4f`). The 15 fits on the new spectra started on 2026-12-24. WASP-96b, TOI-1130b, WASP-15b, HD 189733b, NGTS-2b, WASP-166b, HAT-P-1b, WASP-80b, HAT-P-26b,
  GJ 3470b, HD 209458b, HAT-P-30b, HAT-P-12b, WASP-39b and WASP-107b have finished and passed the end check: all 15. The new fits of WASP-80b
  and HD 209458b with the shared MIRI errors have finished and passed too; WASP-107b's is still running ("HPC (NAS GH200) and daw"). The new values
  ("Survey: the fits on the full-rerun spectra") are provisional until it is in. The WASP-39b and HD 189733b
  specs keep the names of the interim runs below, whose NAS folders are moved aside before the suite.
- The survey's grey-deck fits are withdrawn ("Survey: the grey-deck fits (withdrawn)"; "Superseded designs").
- Network: the case's vulcan3 config names it (`network`, `atom_list`; no default), and every shipped case names the
  2025 SNCHO file (93 species). Every run up to v5 and the three WASP-107b runs solved the 2021
  `SNCHO_photo_network.txt` (89). Their config.json holds chemistry settings the run file set then, so the report and
  the forward checks refuse them and name the commit that reads them (`9e9c310`; there the refusal names the lines to
  add: the 2021 network, H,O,C,N,S, 7.0 bar). The maintainer decided against rerunning the finished runs
  on the 2025 file and against the WASP-107b prior-edge rerun (Tirr, C/O and log10 gamma edges widened).
- Tests [M]: normal tier 415 passed in 60 s on daw CPU (`-n 8`, the commit of the e2e mismatch gate); CI runs it serially on Python
  3.10-3.12, and its stack-free unit job (`fail_under` 80) enforces the coverage floor. The full tier last ran on daw
  CPU at retrieval `7432018` with vulcan3 0.20.0 and vulcan-forward 0.34.0: the job-path test
  (`test_run_nautilus_runs_the_smoke_case_end_to_end_and_resumes`) passed alone on 10 unshared cores in 50.4 min; the
  rest at `-n 8` gave 315 passed, 2 failed, 1 xfailed in 15.2 min, and both failures failed the same way with the pins
  before (vulcan3 0.19.0, vulcan-forward 0.33.0). At the current pins (retrieval `971e2e6`, vulcan3 `61d49b6`,
  vulcan-forward `b07be2e`) on daw CPU: the job-path test passed alone in 5018 s; the normal tier 455 passed in 34 s
  (`-n 16`); each of the 15 other slow tests alone on 2 cores: 13 passed, 1 xfailed, and
  `test_smoke_pipeline_scores_the_marginal_of_its_own_spectrum` failed because the test left the required
  `noise_inflation_per_group` unset; with it stated (`e410660`) it passes. The longest are
  `test_v5_options_build_sample_and_evaluate` 21.8 min and the truth test 14.2 min. Running the slow tests together
  at `-n 8` on 8 cores did not finish in 2.5 h (threaded workers on shared cores).
- Truth test [M] (`tests/test_truth_scores_highest.py`, slow): `generate_observations` at the smoke truth with the
  injected noise scaled to nothing (`truth_noise_inflation` 1e-30; the cloud at log10 kappa -3.0, so cloud_alpha acts),
  then the run's own cold batched log-likelihood (`run_nautilus.make_loglike`) on the truth and 8 points each stepped
  0.3 prior widths inside the prior, all solved cold at `count_max` 5000, the production cap, and certified: the truth
  scores highest against all 8. The cap was 2000, too small for the two-stage cold solve: stage 1 is not gated and
  needs about 3000 steps at the truth and 3900 at the log10 kappa step (row 5), so at 2000 it was cut short on 7 of 9
  points and stage 2 finished the job, row 5 in 1817-2001 steps, at the cap. vulcan3 `501a676` (zero every finite
  negative, a parity fix inside 0.19.0) added about 4% to stage 1 and first pushed row 5 over [M]. At 5000 every
  count and the truth margin (0.018) equal those at 30000; the largest stage takes 3956 steps [M]. The test passes at 5000 on daw in 16.7 min, one process on 8 cores
  [M]. With the 120 ppm synthetic noise, chi^2 at the truth is 2.790 against 2.794-2.799 for the lnKzz step (a x16 Kzz
  moves the three CO bins by chi^2 0.001-0.002) and 2.789 for cloud_alpha at the smoke cloud (-6.5): a noisy draw cannot
  rank those, so the test uses noise-free data.

## Runs

One entry per run: job id, settings, numbers as run; posterior medians with [16%, 84%] unless stated. The
T(1 bar) of a survey run is computed from its sampled Guillot numbers (Tirr, kappa, gamma, Tint), not sampled; new
certificates do not quote it.

### fixedmass (job 91942) and wide
- fixedmass: logZ_box 1159.599, n_eff 10,098; max-L 1194.345, chi2 196.6 over 150 bins. Wide run: logZ 1160.98,
  metallicity 1.09 [1.01, 1.73], C/O 0.31.
- failure_diag (jobs 92255, 92259, 92278): the low-Kzz ridge of rejections came from upper-atmosphere trace species
  (O(1D), SO2, C, NS, CN at layers 45-52, ~4e-7..3e-8 bar, VMR 1e-13..1e-8) that never meet VULCAN's longdy/aflux test
  within the cap. Not the element budget (relaxing it rescues nothing), not too few steps (40000 steps: 0/4), not
  use_vm_mol. Stuck columns are spectrally stationary (L spread median 0.06-0.08).
- figdata: 2 of 24 rejected draws near the posterior converge at count_max 20000, best recovered L 1192.57 < max-L
  1194.35: no hidden better fit.

### baseline_v2 (job 93269, tag w39b-baseline-v2)
- Code: VULCAN-JAX d7021cb, vulcan-forward d26e9d3, vulcan-retrieval 29aa87e; its override file is at the tag. Retry C
  two-pass chemistry (rtol 0.1 to 3000 steps, then rtol 0.2 to 5000), per-instrument noise, log10gamma down to -3, 792
  lanes x n_batch 2376, compaction [264, 132], the nautilus fork ("Superseded designs").
- 17.4 h, 63 batches, 147,680 calls, n_eff 5111, logZ_box 1159.120 [M]. Posterior as run: lnKzz -0.069 [-1.566, 2.200];
  log10gamma -2.173 [-2.612, -1.728] (fixedmass -1.73: 64% below -2 once the prior reaches -3); Tint 181 [125, 251] K.
- Problems found (postrun_93269) [M]:
  1. rtol-0.2 retry columns are not converged at 0.1 nat: vs rtol 0.05 the median |dL| is 0.28-0.35 (pass-1 rows: 0.07
     at low Kzz, 0.012 at high Kzz).
  2. Warm-start path dependence: 97 of 1320 posterior rows certify warm, fail cold (lnKzz -1.9..-1.1); dlogZ -0.040.
- Correction (the postrun_93269 method): all 1623 retry rows and 6265 pass-1 rows at lnKzz < -0.7 re-solved at rtol 0.05
  / cap 15000, reweighted by exp(L_0.05 - L_run), uncertified rows w = 0. Every median moves <= 0.035 sigma (lnKzz
  -0.069 -> -0.002); 413/7888 rows rejected; ESS 5324; logZ 1159.092.

### baseline_v4 (job 94946) and v4_nopresolve_test (jobs 95161 + 95569, resumed)
- baseline_v4: VULCAN-JAX a420570, vulcan-forward acdf63e, vulcan-retrieval d850ce4; uniform 100 layers
  (`overrides/w39b_baseline_v4_nz100.json`, in the tree at 8e3a21c), presolve chain, 528 lanes, Tint prior 50-600 K,
  stock nautilus 1.0.6, n_eff 5000, grouped RHS. Batches 1-7 [M]: cold 1568 s, then warm 729-872 s (batch 3 profiled:
  "Pipeline speed", v4 batch profile). nautilus 23.82 h (job wall 24.1 h): 131 batches, 207,504 calls, n_eff 6873,
  logZ_box 1159.098, max log L 1195.95 [M]; T-P out of window 3.5% of calls; of in-window draws 1.60% rejected (1.597%
  exhausted, 5 stalled, 0 non-finite); 99.2% of calls warm; 63.7% of the 1584 cold draws certified. Tint 159 [86, 241]
  K, its 1% quantile at 52 K against the 50 K edge; 3.1% of the mass above 54.5x solar.
- v4_nopresolve_test: the v4 target with the presolve chain off, one program at rtol 0.05 within 5000. Stopped at a 4 h
  wall budget at 31,680 calls and resumed: nautilus 4.06 + 15.71 = 19.8 h against v4's 23.8 h [M, run.log]; 205,920
  calls, n_eff 6511, logZ_box 1159.034 (-0.064 against v4) [M]; T-P out 4.0% of calls; of in-window draws 2.56%
  rejected, 7 stalled, 0 non-finite; 99.2% warm.
- Posterior as run, against v4: lnZ 0.305 [0.076, 0.644] (v4 0.306); c_o -0.340 [-0.724, 0.018] (-0.350); lnKzz -0.190
  [-1.634, 2.421] (-0.233); Tirr 975 (974) K; log10gamma -2.232 (-2.187); Tint 158 [85, 240] (159) K; lnR0 0.0299
  (0.0300); clouds and offsets within 0.01 of v4; Kzz weight below x0.2 0.167 (0.167), below x0.15 0.097 (0.090), above
  x10 0.168 (0.162) [M, nautilus_posterior.npz]. Every median within 0.1 v4 sigma: the presolve chain moves the
  posterior by less than the sampling noise and buys 1.0 point of in-window rejection and ~0.06 in logZ_box at ~4 h of
  wall. On this result the maintainer decided v5 runs the plain program ("Design records", the chemistry program).

### wasp39_test1 (v5, job 96598)
- The v5 spec: 12 sampled parameters (offsets and inflations integrated out), rtol 0.05 within 5000, 528 lanes, warm
  starts, seed 20260704. Code: VULCAN3 fed3860, vulcan-forward c5770a4, vulcan-retrieval 14b3693.
- 21.4 h, 106 batches, 167,904 calls, n_eff 5009, logZ_box 1158.453 [M, certificate]. T-P out 7.5% of calls; of
  in-window draws 5.27% rejected (cap 5.26%, stalled 0.006%, 0 non-finite); 99.1% of calls warm. Rejected fraction per
  lnKzz decile 2.1-7.9%, the highest (7.8%) in the lowest bin (x0.10-0.18), which holds 0.250 of the posterior weight.
- Posterior (certificate `derived`, 16/50/84%): O/H 9.0 [6.9, 11.9] x solar, total metals 8.7 [6.7, 11.5]; C/O 0.454
  [0.339, 0.572]; S/O 2.55 [1.46, 3.99] x solar; Kzz factor 0.34 [0.14, 1.37], weight below x0.2 0.301, below x0.15
  0.175, above x10 0.014; T(1 bar) 1879 [1663, 2183] K, Tint 224 [166, 283] K; offsets NRS1 99.8 [74.6, 125.3], NRS2
  39.4 [-5.4, 86.4] ppm; inflations NIRISS 1.245, NRS1 0.899, NRS2 1.183. Its smallest chi-square at the quoted errors
  among the logged evaluations, no inflation and the offsets free in their prior [M, `fit_quality.best_chi2` on its
  `nuisance/`]: NIRISS 133.5 for 91 bins (probability 0.0025), NRS1 22.8 for 30, NRS2 30.9 for 29, all 187.1 for 150
  (0.021); so the sloped cloud still misfits NIRISS at its quoted errors. The Kzz posterior presses against the x0.1
  floor, a stated solver cut.
- Warm vs cold [M] (`e2e_check.py solve --posterior` on 1000 weighted posterior rows, production rung, then `warmcold`):
  919 certify cold (556 of the 630 at lnKzz < -0.7); median |dL| 0.0174; worst reweighted median shift c_o +0.075 sigma
  (gate 0.1); ESS 914: PASS.
- Report [M] (`nautilus_report --spectra 32`): corner, T-P and spectrum figures; 29 of 32 draws certify cold for the
  spectrum; the rewritten certificate's `derived` block matches the numbers above. It, the warm-vs-cold check and the
  forward checks ("Physics assumptions and limitations") ran at vulcan-retrieval ea0b96b, which differs from the launch
  commit only outside `src/` and `validation/` (vulcan3 and vulcan-forward at the launch commits). The conditioning map
  was not computed: it needs the run's `anchors/`, which only the NAS copy keeps, and the maintainer dropped it.

### w107b_joint, w107b_welbanks, w107b_g395h (jobs 96955, 96957, 96956 + 97202)
- The WASP-107b case ("Design records"): v5's model at rtol 0.2 within 5000, 528 lanes, warm starts, seed 20261024, 12
  sampled parameters (Tirr sampled, 600-1500 K; the offsets and inflations integrated out). Code: VULCAN3 fed3860,
  vulcan-forward c5770a4, vulcan-retrieval ea0b96b. All three reached n_eff >= 5000 [M, certificates].
- Joint (G395H + NIRCam + WFC3): 23.9 h, 122 batches, 193,248 calls, n_eff 5003, logZ_box 1253.521. T-P out 3.6% of
  calls; of in-window draws 6.0% rejected (cap 5.7%, stalled 0.3%, 0 non-finite); 99.2% of calls warm. Posterior
  (certificate `derived`, 16/50/84%): O/H 43.7 [26.0, 64.4] x solar, total metals 33.9 [20.8, 49.0]; C/O 0.166 [0.119,
  0.261]; S/O 0.39 [0.21, 0.84] x solar; Kzz factor 1.74 [0.14, 6.6] on 1e9 (log10 Kzz 9.24 [8.14, 9.82]), weight below
  x0.2 0.200, below x0.15 0.171, above x10 0.085, above 10^10.9 zero; T(1 bar) 1519 [1375, 1646] K, Tint 337 [203, 462]
  K; offsets (ppm) G141 86, F322W2 230, NRS1 326, NRS2 384, F444W 103; inflations G102 0.89, G141 1.24, F322W2 1.61,
  NRS1 1.65, NRS2 1.37, F444W 1.17.
- Welbanks's bands (NIRCam + WFC3): 18.1 h, 109 batches, 172,656 calls, n_eff 5047, logZ_box 770.020. T-P out 4.0%; 3.4%
  rejected (cap 3.2%, stalled 0.15%); 99.1% warm. O/H 28.0 [9.8, 49.9], total 21.1 [7.8, 37.0]; C/O 0.135 [0.108,
  0.216]; S/O 0.42 [0.22, 0.85]; Kzz factor 4.47 [1.06, 14.2] (log10 9.65 [9.03, 10.15]), below x0.2 0.029, above x10
  0.245, above 10^11.6 0.003; T(1 bar) 1410 [1263, 1591] K, Tint 338 [185, 514] K; offsets G141 102, F322W2 293, F444W
  214 ppm; inflations G102 0.88, G141 1.25, F322W2 1.45, F444W 1.24.
- G395H alone: 22.1 h to the wall at n_eff 2699, resumed once for 8.3 h more; 155 batches, 245,520 calls, n_eff 5096,
  logZ_box 480.396. T-P out 4.1%; 5.5% rejected (cap 5.2%, stalled 0.27%); 99.4% warm. O/H 48.4 [23.1, 82.2], total 41.9
  [20.0, 69.8]; C/O 0.309 [0.196, 0.468]; S/O 0.35 [0.17, 1.04]; Kzz factor 0.92 [0.08, 8.4] (log10 8.96 [7.91, 9.92]),
  below x0.2 0.292, above x10 0.133, above 10^11.6 zero; T(1 bar) 1610 [1465, 1741] K, Tint 336 [208, 476] K; offset
  NRS2 -4 ppm; inflations NRS1 1.37, NRS2 1.37.
- Kzz against the papers [M, the certificates' `conditioning` blocks and the posterior files; the readings are
  inferred]: the three fits put the median at log10 Kzz 9.0-9.7 with every 68% interval inside 7.9-10.2. Within this
  model (constant Kzz, the 10 bar bottom, T(1 bar) under the ~1680 K window ceiling) Kzz >= 10^11 is excluded by the
  likelihood, not the solver (rejections above 10^10.2 are 0.1-4%): Sing+2024's 10^11.6 holds at most 0.4% of the weight
  in any fit, but the model cannot represent a quench below 10 bar, so this is a statement about the data under this
  chemistry, not a test of Sing's grid. Welbanks+2024's 10^8.6 sits at the 6th percentile of the fit to his own bands
  (median 9.65) and at the 29% and 39% points of the joint and G395H fits. The joint and G395H posteriors are a plateau
  below 10^9 (joint: ~0.027 per 0.1 dex over 7.8-8.9 under a peak of 0.063 at 9.5; G395H: flat at 0.03-0.04 per 0.1 dex
  from 7.4 to 10.1, so close to an upper limit; 0.20 and 0.29 of the weight below 10^8.3) whose lower edge coincides
  with the solver cut: the rejected fraction of the in-window draws is 15-17% in bin 7.4-8.1, 70% in 6.7-7.4 and 93-95%
  in 6.0-6.7 (zero weight). Reweighting each bin by 1/(1 - rejected fraction), as if the rejected draws had the
  certified ones' likelihood [E], moves the joint weight below 10^8.1 from 0.15 to 0.19 (G395H 0.22 to 0.26): under that
  assumption the cut shapes the tail, not the bulk; if the rejected draws recover higher likelihoods than their
  certified neighbours the bulk moves too. The test of the cut (a re-solve of the rejected in-window draws below ~10^8.1
  with a longer cap against the posterior's log L) and the rtol 0.05 re-solve of the posterior rows are not run (the
  maintainer decided): a quoted WASP-107b Kzz carries the solver cut as a caveat. Across the fits every pairwise 68%
  interval overlaps for every quantity; the largest offset is C/O, 0.135 (Welbanks's bands, on the 0.10 floor) against
  0.309 (G395H), 1.5 sigma on the 68% half-widths in the log; O/H differs by <= 0.5 sigma, log10 Kzz by <= 0.6, T(1 bar)
  by <= 0.9. Tint's agreement carries no information: it is reconstructed from T(1 bar) and the Guillot parameters.
- Prior edges pressed [M, posterior files; 2.5/16/50/84/97.5%]: Tirr 604/621/671/759/864 K (joint), 611/655/745/847/975
  (Welbanks's bands), 612/673/755/841/959 (G395H) against the 600 K edge. The window's own floor on Tirr at the joint
  fit's draws (Tint re-solved to hold T(1 bar); the T window on the ART and chemistry grids) [E]: half the weight has no
  floor (the profile never leaves the window), the rest has floors of 386/446/473 K (16/50/84%); 4% of the weight has a
  floor above 600 K, so the edge, not the window, cuts the posterior, but a 400 K edge would meet the window for about
  half the posterior (these runs had the 320 K window edge). The limb itself is already cold: T(1 mbar) 485 [446, 546] K
  (joint), 542 [484, 654] (Welbanks's bands), 550 [497, 665] (G395H) [M, 3000 weighted draws], against the 447-525 K of
  Welbanks+2024's free retrievals (a 400-900 K prior; their grid dropped the irradiation temperature to 560 K). C/O: the
  Welbanks-bands fit rises toward the 0.10 floor (2.5% 0.102, 16% 0.108, 0.34 of the weight below 0.12 against 0.09 for
  the prior), the joint fit is flat down to it (0.17 below 0.12). log10 gamma piles into the last 0.1 dex below its
  +0.30 ceiling in the joint fit (0.16 of the weight against 0.03 for the prior; 0.06 and 0.03 in the other two fits).
  T(1 bar) reaches the ~1680 K where the 10 bar bottom caps a high-kappa deep profile ("Design records"): the 84%
  quantiles are 1591-1741 K and the weight above 1680 K is 0.08, 0.05 and 0.27 (joint, Welbanks's bands, G395H).
- Report [M] (`nautilus_report --spectra 32`, one GPU job at the runs' commits, about 15 min per run): 31, 32 and 31 of
  32 draws (joint, Welbanks's bands, G395H) certify cold for the spectrum (ffi with the default codegen RHS, bitwise
  with the runs' grouped RHS on the ffi path); the rewritten certificates' `derived` blocks equal the run-end ones.

### Survey: wasp39b_soss_powerlaw (job 131823)
- The survey model's one standing fit: WASP-39b on 152 bins over 1.03-5.13 um in three groups (NIRISS SOSS 93, NRS1 30,
  NRS2 29; the Carter & May product), the 2025 network at rtol 0.2 within 5000, Tint sampled, the power-law cloud of the
  earlier WASP-39b case with its priors, 528 lanes, warm starts: 11 sampled parameters. Code: retrieval `93e438c`,
  vulcan3 `9f75015`, vulcan-forward `f7aca28`.
- Result [M, its certificate, `spot_check.json` and saved points, fetched with matching sha256]: one job,
  nautilus 17.29 h, 150,480 calls, n_eff 5355, T-P out 3.6 %, rejected 6.2 %. S/O x2.70 [1.52, 3.96] (2.5-97.5 %:
  0.54-5.40), O/H 8.16 [6.35, 10.92], C/O 0.386 [0.279, 0.505], S/H 21.6 [14.7, 29.2], log10 Kzz at 1e-3 bar 8.76 [7.98,
  9.74], Tint 180 [127, 243] K, T(1 bar) 1912 [1544, 2441] K; cloud slope 1.72 [1.35, 2.18], log10 kappa_cloud -3.19
  [-3.47, -2.96]; offsets NRS1 +106 [82, 130] and NRS2 +50 [5, 96] ppm; error factors 1.23, 1.07, 1.19 (NIRISS, NRS1,
  NRS2). Best log L 1199.89; logZ_box 1171.5. Best point: S/O x3.55, O/H 7.6, C/O 0.372. Drop of the best point under
  the maximum in the S/O bins x0.1-0.2, 0.2-0.4, 0.4-0.8, 0.8-1.6, 1.6-3.2, 3.2-6.4 and 6.4-10: 7.6, 6.3, 4.2, 1.4, 0.1,
  0.0, 4.5. A low-sulfur solution is still there, 5.2 under (best point S/O x0.30, O/H 20.2, C/O 0.195): S/O under x1
  holds 0.07 of the weight, under x0.5 0.02. A flat cloud is disfavoured: slopes under 0.5 lie 11.3 under the maximum
  (1e-4 of the weight), 0.5-1 lie 4.0 under (0.02). Lowest Kzz bin: 42 % rejected, 0.023 of the weight.
- Spot-check [M]: 174 of 200 posterior rows certify cold (13 % of the weight not certified, limit 15 %); one warning,
  the 16th percentile of lnR0 moves -0.116 sigma (limit 0.1); warm-cold |dlog L| median 0.007, max 22.57; of 100
  rejected rows 32 certify cold, 6 above the posterior's 1 % point.
- Against the grey deck [M]: the same bins and nuisance priors under the deck (`wasp39b_soss`, job 129226, a withdrawn
  fit) reached a best log L of 1181.75, 18.1 lower with one parameter fewer, with S/O x0.168 [0.116, 0.358] pressed on
  the x0.1 prior edge, O/H 23.0, C/O 0.178 and a NIRISS error factor of 1.48 (logZ_box 1158.8 against 1171.5, one warm
  seed each, so not an evidence claim). So over 1.0-5.1 um the grey deck is the wrong cloud for WASP-39b, and its low
  S/O was the deck's doing [I]. Against v5 ("Runs", wasp39_test1: the 2021 network, rtol 0.05, T at 1 bar sampled, the
  same three data groups), which gave S/O x2.55 [1.46, 3.99], O/H 9.0 and C/O 0.45: the cloud law alone moves the survey
  model to v5's solution. v5 holds the low-sulfur solution as a disfavoured branch too [M,
  `scratch/w39b_factor15/v5_trends.py` on its saved points]: its points with S/O below x0.3 hold 0.0049 of the weight,
  8.5 under its maximum, and the branch's share of the weight grows as its cloud slope goes to grey (0.003 at slopes of
  1 and above, 0.055 at 0.5-1, 0.58 below 0.5, 21 effective samples in all); v5 puts the slope at 1.75 [1.32, 2.30], its
  best log L is 12.2 lower below 0.5, and its NIRISS error factor is 1.36 below 0.5 and 1.24 above 1. An outside review
  re-derived these v5 numbers and adds, not re-run here: reweighting v5 to an error-factor floor of 1 gives S/O 2.33,
  and to a flat Tint prior 2.43 (571 effective samples); with Kzz matched at 1 mbar the v5 profile mixes 0.031 times as
  fast as the survey's flat one at 1 bar and 9.9 times at 10 ubar. Small at fixed parameters: the 2025 network ("Physics
  assumptions and limitations") and rtol 0.2 against 0.05 ("Design records", why rtol 0.2). Not tested between v5 and
  the survey model: the Kzz profile's shape, the geometry (radii, gravity, the lnR0 range), the incident UV (x0.942 in
  the survey), the chemistry bottom (7.6 against 10 bar), 100 against 67 RT layers, the two added absorbers, the
  geometry refresh and `dt_min`, the code versions. The two specs, `runs/survey/wasp39b_soss.yaml` and
  `wasp39b_soss_powerlaw.yaml`, differ in the cloud keys alone [M, a diff of the two files].
- Not done: the report job (species with no opacity table are unchecked), the forward checks, the accepted joint prior,
  and the mirror (v5's archived target with the deck).

### Survey: hd189733b_all (job 140338)
- `runs/survey/hd189733b_all.yaml`: NIRCam F322W2 (83 bins) and F444W (56), the power-law cloud, 11 sampled
  parameters, the F444W offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval
  `eee64ab`, vulcan3 `a146609`, vulcan-forward `0d401b0`. One node of a two-node job beside `wasp39b_all`.
- Result [M, its certificate]: nautilus 14.44 h, 66 batches, 104,544 calls, n_eff 6398, logZ_box 1220.898, T-P out
  4.2 %, in-window rejected 3.2 % (stalled 4 rows, none non-finite). Posterior (16/50/84 %, `derived`): S/O x8.63
  [5.49, 12.88] solar, O/H 3.99 [3.25, 5.64] x solar, total metals 4.07 [3.17, 5.66], C/O 0.321 [0.235, 0.415], log10
  Kzz at 1 mbar 9.73 [8.37, 11.60], T(1 bar) 1849 [1654, 2124] K, Tint 453 [287, 614] K, F444W offset -12 [-21, -4]
  ppm. Best fit at the quoted errors: chi-square 132.1 for 139 bins (p 0.65; F322W2 77.7 / 83, F444W 54.5 / 56). Lowest
  Kzz bin: 29.8 % rejected, 0.019 of the weight.
- Spot-check [M]: 197 of 200 posterior rows certify cold (1.5 % of the weight not), |dlog L| median 0.0023 and max
  0.169, worst shift -0.009 sigma (c_o q84); of 100 rejected rows 37 certify cold, 9 above the posterior's 1 % point.
- Sulfur [M, the weighted posterior]: S/H 35.2 [23.4, 55.4] x solar (10 exp(lnZ + s_o)). It tracks the irradiation
  temperature: weighted correlation 0.80 between s_o and Tirr, 0.67 between ln S/H and Tirr. Fu+2024 report S/H 10.48
  (+3.25/-2.4) x solar from a grid with H2S scaled independently ("Literature (WASP-39b comparison set)"): about 3x
  lower, from another model, so not a like-for-like test.
- Report and checks [M, `nautilus_report --spectra 20` on daw CPU from the run's data commit; the certificate's
  caveats]: 20 of 20 posterior draws certify cold; no species without an opacity table reaches a mean VMR of 1e-4 at
  1e-5-1e-2 bar. Leaving one sulfur absorber out of the RT (`validation/opacity_leave_one_out.py --states 3
  --from-posterior`, 5 of 7 states certified; `output/survey/validation/opacity_leave_one_out_hd189733b_all.json`),
  the largest binned change: H2S 175 ppm (5.7 sigma at 3.78 um, 90 of 139 bins over the gate), SO2 52 ppm (2.0
  sigma at 4.01 um, 16 bins), OCS 35 ppm (0.7 sigma, 25 bins), SO 4.5, SH 3.5, CS 0 ppm. The sulfur signal is H2S.
- The host UV file is a MUSCLES proxy (HAT-P-26, nearest in Teff), not the Moses et al. 2011 composite of the
  earlier rule ("Design records", the survey sample). Its effect [M, `scratch/paper_tests/uv_sensitivity/`
  (`reweight200.py`), 200 weighted posterior rows (seed-0 draw, 196 unique) re-solved cold on daw CPU with vulcan3's
  Moses+2011 file at r_star 0.75, against the run's log L]: 197 certify; log L moves by median -0.03 (-3.49 to
  +2.29); reweighted (n_eff 112 of 197), s_o moves -0.01 sigma, lnZ -0.06, c_o -0.02, lnKzz +0.12, Tirr +0.03, Tint
  +0.08, the cloud parameters -0.07; the binned depth by at most 0.36 sigma (8 rows also solved with the proxy, whose
  log L matches the run's within 0.03). The first 48 rows alone gave s_o -0.03, lnKzz +0.16, Tirr -0.07 (n_eff 35.6
  of 47). A reweight sees only the run's posterior region.

### Survey: wasp39b_all (job 140338)
- `runs/survey/wasp39b_all.yaml`: NIRISS SOSS (93 bins), G395H NRS1 (30) and NRS2 (29), MIRI LRS (28), the
  power-law and Mie clouds together (`powerlaw_mie`, MgSiO3), the three offsets integrated out, no noise inflation,
  warm starts, seed 20261209, 528 lanes. Code: retrieval `eee64ab`, vulcan3 `a146609`, vulcan-forward `0d401b0`, all
  clean. The other node of the job that ran `hd189733b_all`.
- Result [M, its certificate, `finished: false`]: stopped by the 46 h governor at n_eff 3538 of the 5000 asked,
  277,200 calls in 45.99 h, logZ_box 1346.446; the job ended with exit status 0 after 46.36 h. T-P out 2.6 %,
  in-window rejected 7.1 % (stalled 31 rows, none non-finite); warm solves certified 90.7 %, cold 41.4 %. Lowest Kzz
  bin: 31.0 % rejected, 0.009 of the weight. Posterior at that point (16/50/84 %, `derived`): S/O x1.95 [1.13, 2.81]
  solar, O/H 7.23 [5.98, 9.34] x solar, total metals 6.44 [5.38, 8.20], C/O 0.333 [0.251, 0.430], log10 Kzz at
  1 mbar 8.86 [8.08, 9.86], T(1 bar) 2081 [1734, 2495] K, Tint 215 [204, 237] K (92 % of the weight in the prior's
  lowest tenth, 200-250 K), offsets NRS1 +118 [97, 138], NRS2 +83 [45, 121], MIRI -261 [-303, -219] ppm.
- Fit at the quoted errors [M, the certificate]: chi-square 237.4 for 180 bins (p 0.0027): NIRISS 132.3 / 93
  (p 0.0047, the certificate's warning), NRS1 23.4 / 30, NRS2 35.4 / 29, MIRI 46.3 / 28 (p 0.016).
- Spot-check [M, both of its warnings raised]: 154 of 200 posterior rows certify cold, so about 23 % of the weight
  does not (limit 15 %); over the 154, |dlog L| median 0.020 and max 21.3, and the cold reweight moves s_o q16 by
  -0.45 sigma (limit 0.1). Of 100 rejected rows 41 certify cold, 30 above the posterior's 1 % point. The
  HD 189733b run beside it passed the same check (197 of 200, worst shift -0.009 sigma).
- Resume (job 140605, same spec and code) [M, its checkpoint read on daw without calling the likelihood,
  `scratch/w39_run_check/after_stop/ckpt_neff.py`]: stopped by the maintainer after 3.4 h and 12 more batches, at
  296,208 calls and n_eff 4453 of 5000; it wrote no posterior, so the files of the first stop stand and the
  checkpoint holds the rest. Between n_eff 3538 and 4453 no 16th, 50th or 84th percentile of the 13 parameters
  moves by more than 0.031 sigma (s_o, 16th) [M, `post_shift.py` there].
- Where the calls went [M, the two checkpoints: points stored before and after each shell's `shell_end_exp`]:
  exploration took 117,216 calls in 56 shells (42 % of the first job's calls, about 19 h); sampling then cost
  45.2 calls per effective sample to the first stop (159,984 calls for 3538) and 20.8 over the resume (19,008
  for 915). `hd189733b_all` explored in 52,272 calls and 33 shells (half its calls) and then sampled at 8.2. So
  WASP-39b costs 2.2x in exploration and about 5x per sample. `shell_n_sample_exp` (202,916 and 90,540) counts
  points drawn from the bounds, not likelihood calls. n_eff 3000 was passed near 253,000 calls (42 h) [I,
  linear between the logged points]; 5000 needs 11,000-25,000 calls past the stop (7-16 batches) [E, at the two
  measured rates].
- The four certificate flags [M by an independent analysis on daw unless marked, `scratch/w39_run_check/`
  (`analysis/`, `fit_residuals.png`); posterior row 153028, cold log L 1376.336 against the run's 1376.333]:
  - NIRISS 135.9 / 93 is scatter with no slope, plus two bins at 1.083 um (+3.6 sigma; Carter, May et al. 2024,
    arXiv:2407.13893, report an excess there, possibly He I) and 1.990 um (-3.7 sigma); without the three worst
    bins 102.5 / 90.
  - MIRI 47.1 / 28 is a shape mismatch: +90 to +295 ppm at 5.1-6.1 um and negative in all 8 bins past 10 um.
    Powell et al. 2024, arXiv:2407.07965, fit the same Eureka! MIRI spectrum at chi-square 45.4 for 28 bins
    against 14.7 for their Tiberius one, and leave the drop past 10 um unexplained. The offset refitted on
    6-10 um alone is -336 ppm, on all bins -266: part of the offset absorbs the tilt.
  - Tint: the fit sits at log10 kappa -0.38 and log10 gamma -2.16, so T(10 bar) is 2475 [2233, 2762] K from
    irradiation alone and the T-P window (2980 K at 10 bar) caps Tint at 259-326 K per draw. Tint/cap is 0.68 / 0.75 /
    0.85 (16/50/84 %): the posterior sits on the 200 K prior floor, not on the cap. Best log L by Tint bin, all else
    free: 1380.28 (200-210 K), 1380.43 (210-225), 1380.02 (225-250), 1378.39 (250-275), 1376.76 (275-300), 1374.45
    (300-350), <= 1371.2 above 350 K; by T(100 bar) it peaks at 3700-4000 K and is 1371.55 at 2000-2600 K
    [M, `scratch/survey_implications/profile_tint.py`]. With the chemistry frozen, Tint 204 -> 260 K moves the depth
    by at most 6.3 ppm, so Tint acts through the 1-100 bar chemistry [I]. Tint here is a deep-temperature parameter,
    not interior heat. The earlier fit with a 100 K floor had Tint 180 [127, 243] K: the 200 K floor cuts that
    posterior.
  - S/O by Tint bin is flat near the floor: 2.00 [1.20, 2.84] at 200-205 K (weight 0.185), 2.02 at 205-215 (0.311),
    2.01 at 215-230 (0.273), 1.85 at 230-260 (0.179), 1.38 at 260 K and above (0.052) [M, same script]. A lower floor
    would probably move S/O little [I].
  - Rejections in the posterior core follow T(100 bar) and Kzz together, and not the Tint floor or T(1 bar) (0.088-
    0.109 in every T(1 bar) bin). Rejected share by T(100 bar), for lnKzz in [-4.6, -1) / [-1, 2) / [2, 6.9): below
    3400 K 0.019 / 0.014 / 0.027; 3400-3700 K 0.038 / 0.030 / 0.024; 3700-4000 K 0.218 / 0.172 / 0.025; 4000-4400 K
    0.664 / 0.469 / 0.050 [M, same script]. This is the known limit of hot deep columns at low Kzz ("Design
    records", the chemistry bottom). 0.483 of the posterior weight and 47 % of the 200 spot-check rows sit at
    T(100 bar) >= 3700 K with lnKzz < 2; S/O there is 2.06 [1.25, 2.84] against 1.84 [0.98, 2.75] elsewhere
    [M, `scratch/survey_implications/spot_rows.py`]. The cold-rows batch confirms that this zone holds the rows that fail cold
    (next item).
  - The 200 spot-check rows solved cold again in one batch with per-row results saved, and the same rows with Tint
    moved to 175, 150, 125 and 100 K (the run's code state; cold batch 2301 s) [M, `scratch/cold_rows/analyse.py`,
    `lost_zone.py`]. At the run's Tint 152 certify (the run's check: 154). All 48 lost rows end at the step cap
    (10001 steps; kept rows' median 1492) and have lnKzz < 2; 43 of the 48 sit at T(100 bar) >= 3700 K (43/93 lost
    in the zone, 5/107 outside); none has Tint above 250 K. At 175 / 150 / 125 / 100 K, 193 / 191 / 190 / 188 certify,
    43-44 of the 48 among them, and the rows' median T(100 bar) falls from 3787 K to 3119 / 2777 / 2469 / 2238 K.
    Same row against its own cold solve at the run's Tint: median log L change -0.06 / -0.08 / -0.14 / -0.17, with a
    tail (5th percentile about -12 to -17; nothing is refitted). Of the 152 cold-certified rows, 110 reproduce the run's log L within 0.1,
    17 sit more than 1 below it (12 more than 3 below; 8 of 50 in the hot low-Kzz zone, 9 of 102 outside), and one
    sits 2.63 above; this matches the 11% of posterior mass with two states ("Low-Kzz hole", bistable_policy). The
    failed check's shift, s_o 16th percentile -0.54 (in the 200 rows' sd; 67 effective rows of 152), rests on that
    one row: after the weighting it carries 9% of the weight (log L 1373.45 warm, 1376.08 cold; s_o -0.12, c_o
    -1.06), and without it the s_o shift is 0.00 and every shift of s_o, lnZ, c_o, lnKzz and Tint is <= 0.09. The
    rows that fit worse cold lose weight and move s_o by <= 0.10; the lost rows alone by -0.02. A bootstrap over the
    152 rows gives the s_o 16th-percentile shift an sd of 0.22 (c_o 0.39): the check's own sampling error is above
    its 0.1 limit on this run [M, `scratch/cold_rows/shift_noise.py`]. The same
    weighting at the lower Tint values gives -0.21 / -0.14 / -0.02 / -0.02, which mixes the Tint change with the
    warm-cold difference [I]. The best cold log L of the 200 rows is 1379.19 at the run's Tint and 1379.27 / 1379.36 /
    1379.35 / 1379.44 at 175 / 150 / 125 / 100 K with nothing refitted, a lower bound on the profile: the fit is flat
    down to 100 K [M].
  - The full-batch check on the saved posterior (job 141996, on the run's code state: two draws, each 1484 posterior
    rows and 100 capped rows, cold batches of 3349 and 3263 s; the statistic from the saved rows through
    `warm_checks._spot_check` at `cfd1509`) [M, the survey folder's
    `records/retrieval_method_checks/starts/cold_check/`]. The judged mean shift passes in both draws: worst lnKzz
    +0.077 and +0.091 sigma against 0.125 (lnZ +0.065 / +0.086, c_o +0.032 / +0.051, s_o -0.039 / -0.050), and
    the reweighting keeps 0.70 and 0.72 of the certified rows. The lost-rows limit fails in both: 316 and 285 of
    1484 rows did not certify cold, 21.3 % and 19.2 % against 15 %, so a final run like this one would stop on it.
    The draws share 159 of their 1314 and 1299 distinct rows; on each draw's own rows the shifts are the same
    (lnKzz +0.077 and +0.095). The cold result belongs to the row, not to chance: of the 159 shared rows 113
    certify in both batches, 44 in neither and 2 in one; of the 101 and 122 rows drawn more than once in a batch,
    2 and 2 certify in one lane and not in another; where both certify, log L differs by at most 0.39. Two groups
    of rows differ warm against cold, and both sit low in Kzz (median lnKzz -0.93 and -0.95, against +0.33 for the
    rows that agree within 1; first draw): the lost rows, and the 104 and 109 certified rows whose cold log L is
    more than 3 below the run's (160 and 167 more than 1 below, largest -21.3; 7 and 9 more than 1 above, none
    more than 3, largest +2.65). The second group gets no weight, and that is the judged shift; the lost rows
    alone would add lnKzz +0.120 and +0.100 sigma (both parts: lnKzz +0.198 and +0.191, lnZ +0.101 and +0.116,
    s_o -0.080 and -0.078, c_o +0.027 and +0.045). Of the 100 capped warm rows 41 and 30 certify cold, 17 and 20
    above the posterior's 1 % log-L point. Not measured: how the lost rows ended (the job saved log L only), which
    of the two solves is right for either group, and the lost share at the final settings (this posterior has
    the 200 K Tint floor).
- The run stays unfinished (the maintainer decided): the in-house spectra replace it. Its checkpoint is kept. Not
  done: the report job (species with no opacity table are unchecked) and the forward checks.

### Survey: hd189733b_all (jobs 143998, 144271)
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0)
  and without the added NIRCam column error.
- `runs/survey/hd189733b_all.yaml`: NIRCam F322W2 (46 bins) and F444W (25), the power-law cloud, the mass sampled,
  the F444W offset integrated out (F322W2 the reference), no noise inflation, warm starts, seed 20261209. Code:
  retrieval `624654b` (src clean; the checkout carried uncommitted non-source files), vulcan3 `97a26ed`,
  vulcan-forward `dbcb1fe`. Two jobs, the second resumed from the checkpoint; the spot-check took 1.32 h.
- Result [M, its certificate]: 67 batches, 106,128 calls, n_eff 3815, logZ_box 620.247, T-P out 4.7 %, in-window
  rejected 4.0 % (8 stalled, none non-finite); 57 % of cold draws certified. Posterior (16/50/84 %, `derived`): O/H
  4.76 [3.71, 6.25] x solar, total metals 4.13 [3.21, 5.62], C/O 0.214 [0.145, 0.300], S/O x4.5 [2.5, 7.9] solar,
  log10 Kzz 9.29 [7.85, 10.80] (constant with height; contraction 0.21, barely constrained), Tint 392 [201, 584] K,
  F444W offset 68 [54, 82] ppm. Best fit at the quoted errors: chi-square 54.0 for 71 bins (p 0.93; F322W2 39.7 / 46,
  F444W 14.3 / 25). Lowest Kzz bin: 40.4 % rejected, 0.063 of the weight.
- Spot-check [M]: 1450 of 1484 posterior rows certify cold (17 of the 51 that failed at 10000 steps certify at 30000),
  34 lost, 2.3 % of the weight, none frozen; |dlog L| median 0.0019 and max 2.09, worst shift +0.013 sigma (Tirr q16),
  worst mean +0.004 sigma (lnKzz); of 100 rejected rows 34 certify cold, 9 above the posterior's 1 % point. The report
  job and the forward checks have not been run.
- Why the 34 are lost [M, `scratch/hd189_lost_rows/`: daw CPU, `fast`, one row per process]. They are 25 distinct rows,
  all at ln Kzz -4.48 to -3.62 (relative to 1e9 cm^2/s; Kzz 1.1-2.7e7, the prior's bottom): 31 of the 39 drawn below ln Kzz -4 are
  lost, 3 of 1445 above. The cold solve is slow there, not failing: 16 lost rows solved cold again all end at 30000
  steps at t 3e5-9e6 s with dt 11-120 s, longdy 0.015-0.11 and longdydt 3e-7 to 7e-6 against the 1e-8 needed. In the
  first 8000 steps the cells over `rtol` are trace gases (CO2, N2, CO, SO, S, NO at 1e-13 to 1e-8) draining from the top
  layers. With the step control blind to them (`mtol` 1e-8 for 1e-22, nothing else changed) 7 of 7 lost rows tried (6 of
  those 16) certify cold, and then certify again under the run's own config, in 2,200-12,700 steps over both stages and the finish.
- The warm run's solutions for them hold [M]. Those 7, which use no column of the run, are at L - L_run -0.009 to
  +0.009 for 5, -0.058 for one (read before the finish under the run's config) and -0.25 for one; the 3 with a saved
  warm column agree with it to 0.06 dex in every gas above 1e-10. Started from another posterior row's column, 13 lost
  rows certify, 12 read, within 0.061 in log L; from a column at ln Kzz near +1, none of 14 rows does in 15000 steps.
  Six saved warm columns (5 lost rows) held for 4000 more steps change log L by at most 0.0074.
- What the low-Kzz corner does to the posterior: without the 34 rows lnZ, c_o and s_o move by at most 0.043 sigma and
  lnKzz by at most 0.06 [M]; giving the lowest bin's rejected draws their weight back moves lnKzz by up to -0.09 and the
  others by under 0.01 [E]. Weight below ln Kzz -4: 0.026 here, 0.010 on `toi1130b_all`, at most 0.002 on
  `wasp15b_all`, `wasp96b_all`, `wasp166b_all` and `hatp26b_all` [M]. The 11 lost rows of `wasp15b_all` are not at low
  Kzz: this does not explain them.

### Survey: wasp96b_all (jobs 143996, 144269)
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0) and the
  SOSS wavelength repair, and with the helium bin at 1.0806-1.0914 um.
- `runs/survey/wasp96b_all.yaml` as of retrieval `624654b`: NIRISS SOSS order 1 (99 bins), G395H NRS1 (30) and NRS2 (30), 1.02-5.13 um, the
  power-law cloud, the mass sampled, the NRS1 and NRS2 offsets integrated out (NIRISS the reference), no noise
  inflation, warm starts, seed 20261209. Code: retrieval `624654b` (src clean; the checkout carried uncommitted
  non-source files), vulcan3 `97a26ed`, vulcan-forward `dbcb1fe`. Two jobs, the second resumed from the checkpoint;
  the spot-check took 0.81 h.
- Result [M, its certificate]: 65 batches, 102,960 calls, n_eff 4268, logZ_box 1162.985, T-P out 4.9 %, in-window
  rejected 3.2 % (4 stalled, none non-finite); 51 % of cold draws certified. Posterior (16/50/84 %, `derived`): O/H
  18.4 [11.4, 29.9] x solar, total metals 17.6 [10.7, 28.3], C/O 0.466 [0.297, 0.622], S/O x0.57 [0.10, 2.07] solar,
  log10 Kzz 10.82 [9.55, 11.51] (constant with height), Tint 381 [199, 592] K, NRS1 offset 59 [22, 95] ppm, NRS2
  offset 46 [-10, 105] ppm. Best fit at the quoted errors: chi-square 165.5 for 159 bins (p 0.35; NIRISS 100.1 / 99, NRS1 35.0 / 30,
  NRS2 30.4 / 30). Lowest Kzz bin: 42.5 % rejected, 0.003 of the weight.
- Spot-check [M]: 1484 of 1484 posterior rows certify cold (9 of them at 30000 steps), |dlog L| median 0.0009 and
  max 0.93, worst shift +0.015 sigma (lnKzz q16), worst mean +0.002 sigma (lnKzz); of 100 rejected rows 27 certify
  cold, 6 above the posterior's 1 % point. The report job and the forward checks have not been run.
- The cloud slope presses the 6 edge of its prior [M, the saved posterior; `scratch/wasp96b_alpha/`]: 5.20 [4.35, 5.77],
  2.5 % point 3.45; best log L 0.8 under the maximum in the 4-4.5 bin, 10.5 at 1-1.5, 27 at 0-0.5, so a grey cloud is
  out. Correlations with lnZ, c_o, s_o, lnKzz and Tirr are at most 0.12 in size (log10 kappa_cloud -0.73). Under a
  wider prior: spectra of 80 saved posterior columns over slope 2.5-12, cloud opacity and lnR0, the chemistry fixed,
  each draw reweighted by its integrated likelihood (the same sum over 0-6 returns 5.17 [4.29, 5.75]). The slope peaks
  near 6 and turns over: 6.6 [5.1, 8.3] under 0-12, mean log L -0.9 at 8 and -3.1 at 10 against 6. The means move by
  lnZ +0.27 +- 0.06 posterior sd (O/H x1.14), s_o -0.25 +- 0.08 (S/O x0.69), c_o -0.08 +- 0.08, lnKzz -0.02 +- 0.06,
  Tirr -0.26 +- 0.07 (-48 K). Slope 6 beats 4 by chi-square 2.8 spread over 1.1-2.8 um, no single bin above 1.0. The
  Na and K red wings the model lacks are not the cause: at 18x solar, 1.02 um and 1 mbar they are about 1e4 below the
  retrieved cloud opacity (PICASO 4.1 k-tables). Not tested: unocculted spots, the field-star dilution left in
  the SOSS spectrum. The slope is flat over 0-6 where nothing below 2.4 um is fitted (`wasp15b_all`).
  An outside review of the same files, asked without these results, finds the same shifts (O/H +0.28 sd, S/O -0.25) and
  asks for a rerun under 0-12 before publication. With the field-star wavelengths cut (1.3-1.7 and 2.05-2.21 um, 35
  bins) slope 6 beats 4 by 0.8 instead of 2.9 and lnZ moves +0.37 sd, s_o -0.29 [M, `mask.py` on the same grid].
  The maintainer decided: every survey planet has the same priors, so the finished runs keep the limit of 6, with these shifts stated, and
  all 15 files now take 12 (`7aaaeb9`).
- Published slope priors, gamma = -cloud_alpha [M, the papers' text]: uniform -20 to 2 in MacDonald & Madhusudhan 2017
  (arXiv:1701.01113), Pinhas et al. 2019 (arXiv:1811.00011) and Dubey et al. 2026 (arXiv:2611.26548; there only on
  HAT-P-18b, K2-18b and WASP-39b, a grey deck on most others); on WASP-96b -5 to 5 (Radica et al. 2026,
  arXiv:2604.05049) and -8 to 1 (Wang et al. 2026, arXiv:2511.16771). Radica et al. find -2.3 to -3.0 on the JWST data
  alone, shallower than the 3.45 lower limit here, not explained; and that 5 % spots at 3900 K can mimic the slope. Rotman et
  al. 2025 (arXiv:2503.21702) find the uncorrected field stars do not bias their WASP-96b fit.
- What sets its O/H [M, 2776 saved rows reweighted, lnR0 and the offsets integrated; `scratch/wasp96b_metallicity/`]: the
  height of the CO2 band. Without 4.15-4.6 um O/H is 10 [5, 22] (effective sample 96); without NRS2 about 5, clipped by
  the saved rows (13). The best rows at 4-6x fit NRS2 worse than those at 15-20x by chi-square 11 and NIRISS by 3: the
  cloud takes up the change in the water bands, so NIRISS barely limits O/H. log10 CO2 rises 1.7 per dex of O/H, H2O 1.0.
- Against Radica et al. 2026 (6.5x, 4.6-8.7, photochemical grid; 14x, 9.8-19.5, equilibrium retrieval): not the
  reduction. Their exoTEDRF spectrum in our bins gives 18.2 [11.4, 27.7] at our errors, their Eureka! NIRSpec 20.5
  [12.7, 33.0]. Part is the free mixing and sulfur: S/O 0.3-3x solar with Kzz under 1e10 gives 11.9 [8.5, 17.5]
  (effective sample 119; 10 % of the posterior). The rest is not tested: their radiative-equilibrium T-P, cloud cover
  and VLT data. The lower published values (0.2-5x) rest on NIRISS without
  G395H: Radica et al. 2023 (arXiv:2305.17001) and Taylor et al. 2023 (arXiv:2305.16887) on NIRISS alone, Wang et al.
  2026 with VLT, HST and two Spitzer points. Typical spots and a slope prior to 12 raise O/H by 0.2 and 0.3 sd.

### Survey: hatp26b_all, first run (jobs 143677, 143785; superseded)
- Superseded by "Survey: hatp26b_all, current spec": an earlier version of the spec. Quote nothing from here.
- `runs/survey/hatp26b_all.yaml`: G395H NRS1 (30 bins) and NRS2 (30), 2.78-5.13 um, the power-law cloud, the mass
  sampled, the NRS2 offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `92bcd90`
  (src clean; the checkout carried uncommitted non-source files), vulcan3 `61d49b6`, vulcan-forward `b07be2e`.
  Started as one node of a two-node job beside `wasp15b_all` (143677, 46 h governor), stopped there after its
  checkpoint and resumed alone on one gpu_normal node (143785, 16 h governor): 5.07 h of sampling in the second
  job, then the spot-check (1.45 h).
- Result [M, its certificate and `nautilus_report.derived_quantities` on the run's files]: 93 batches, 147,312
  calls, n_eff 3074, logZ_box 473.436, T-P out 4.0 %, exhausted 2.0 % (3 stalled, none non-finite); 48 % of cold
  draws certified. Posterior (16/50/84 %): O/H 28.3 [10.7, 65.4] x solar, total metals 25.5 [10.3, 57.6], C/O 0.379
  [0.230, 0.541], S/O x0.94 [0.37, 2.94] solar, log10 Kzz at 1 mbar 9.95 [8.57, 10.98], T(1 bar) 1673 [1422, 2092]
  K, Tint 285 [153, 516] K, NRS2 offset -76 [-104, -47] ppm. Weight below 2x the Kzz floor 4e-5. Best-fit
  chi-square not computed (no forward re-solve was run).
- Spot-check [M]: 1471 of 1484 posterior rows certify cold (0.9 % of the weight not; 21 of 34 more certify at 30000
  steps), |dlog L| median 0.0030 and max 0.55, worst shift -0.012 sigma (lnKzz q50), worst mean -0.005 sigma
  (lnKzz); of 100 rejected rows 24 certify cold, 2 above the posterior's 1 % point. The report job and the forward
  checks have not been run.

### Survey: wasp15b_all, first run (job 143677; superseded)
- Superseded by "Survey: wasp15b_all, current spec": an earlier version of the spec, with a narrower C/O prior. Quote no
  posterior from here.
- `runs/survey/wasp15b_all.yaml`: G395H NRS1 (30 bins) and NRS2 (30), the power-law cloud, the mass sampled, the NRS2
  offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `64127c9` (src clean), vulcan3
  `61d49b6`, vulcan-forward `b07be2e`. One node of a two-node job beside `hatp26b_all`, on the 46 h governor.
- Result [M, its certificate]: job wall 14.6 h with the spot-check (1.45 h), 54 batches, 85,536 calls, n_eff 3133,
  logZ_box 496.091, T-P out 7.4 %, in-window rejected 5.3 % (none stalled or non-finite); 41 % of cold draws certified.
  Posterior (16/50/84 %, `derived`): O/H 16.1 [8.6, 39.5] x solar, total metals 15.2 [8.2, 36.2], C/O 0.470 [0.244,
  0.634], S/O x0.28 [0.04, 1.36] solar, log10 Kzz at 1 mbar 9.43 [8.20, 10.94], T(1 bar) 1339 [1048, 1877] K, Tint 313
  [157, 572] K, NRS2 offset 32 [12, 54] ppm. S/O is an upper limit, not a measurement: below x2.9 (95 %) here and x3.3
  in the current run ("Survey: measured, limit or unconstrained"). Best fit at the quoted errors: chi-square 39.1 for 60 bins (p 0.98; NRS1
  18.2 / 30, NRS2 20.9 / 30). Lowest Kzz bin: 31.6 % rejected, 0.019 of the weight.
- Spot-check [M]: 1473 of 1484 posterior rows certify cold (0.7 % of the weight not; 14 of 25 more certify at 30000
  steps), |dlog L| median 0.0021 and max 4.06, worst shift -0.027 sigma (log10kappa q16), worst chemistry mean -0.003
  sigma (s_o); of 100 rejected rows 33 certify cold, 16 above the posterior's 1 % point. The report job itself
  (`nautilus_report`, cold re-solves) has not been run.
- Species with no opacity table [M, `nautilus_report._unmodeled_absorbers` on the run's own certified columns of 500
  weighted posterior draws, matched to their anchors, no re-solve; `scratch/wasp15b_overview/unmodeled.py`]: only HSO
  passes the check (mean VMR over 1e-5 to 1e-2 bar above 1e-4), at most 3.3e-4, median 1.0e-5, above 1e-4 in 4.0 % of
  draws: the high-S/O, low-Kzz tail (medians: s_o 0.93 against -1.45, lnKzz -1.28 against 1.19). Next without a table:
  OH (max 4.0e-5), C2H4 (3.0e-5), NO (8.0e-6), NS (6.1e-6). Every other species above 1e-6 is in the RT or is not an
  absorber. How much HSO's absorption would move the G395H spectrum is not measured (no cross sections).
- Its first batch, a prior sample [M, `conditioning.conditioning_map` on its files]: 786 of 1584 draws leave the T-P
  window, 47-53 % in every fifth of lnZ, c_o, lnKzz and s_o; of the 798 in the window 144 are rejected (18 %), by fifth
  of the prior lnKzz 38 / 10 / 10 / 14 / 17 %, s_o 13 / 10 / 15 / 17 / 39 %, lnZ 4 / 6 / 10 / 26 / 46 %, c_o 17 / 21 /
  18 / 22 / 12 %. The best log L changes by at most 1.6 over each of the lnKzz and c_o priors, so the deficit of weight
  in the lowest lnKzz decade is partly this rejection.

### Survey: hatp26b_all, current spec
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0).
- `runs/survey/hatp26b_all.yaml`: G395H NRS1 (30 bins) and NRS2 (30), 2.78-5.13 um, the power-law cloud, the mass sampled, the
  NRS2 offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `624654b` (src clean; the checkout carried uncommitted non-source
  files), vulcan3 `97a26ed`, vulcan-forward `dbcb1fe`. Two jobs, the second resumed from the checkpoint: 19.7 h of sampling,
  then the spot-check (1.25 h).
- Result [M, its certificate]: 72 batches, 114,048 calls, n_eff 3193, logZ_box 472.876, T-P out 4.0 %, in-window rejected
  2.5 % (7 stalled, none non-finite); 47 % of cold draws certified. Posterior (16/50/84 %, `derived`): O/H 29.8 [11.5, 66.4] x
  solar, total metals 27.2 [11.0, 59.5], C/O 0.394 [0.236, 0.553], S/O x0.92 [0.37, 2.88] solar, log10 Kzz 9.95 [8.67, 10.96],
  Tint 281 [154, 517] K, NRS2 offset -76 [-105, -47] ppm. Best fit at the quoted errors: chi-square 65.9 for 60 bins (p 0.28;
  NRS1 33.3 / 30, NRS2 32.7 / 30). Lowest Kzz bin: 51.3 % rejected, 1e-4 of the weight.
- Spot-check [M]: 1473 of 1484 posterior rows certify cold (13 of them at 30000 steps; 0.7 % of the weight does not), |dlog L|
  median 0.0028 and max 0.36, worst shift -0.004 sigma (Tirr q84), worst chemistry mean -0.004 sigma (c_o); of 100 rejected
  rows 27 certify cold, 9 above the posterior's 1 % point. No warning.

### Survey: wasp15b_all, current spec
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0).
- `runs/survey/wasp15b_all.yaml`: G395H NRS1 (30 bins) and NRS2 (30), 2.78-5.13 um, the power-law cloud, the mass sampled, the
  NRS2 offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `624654b` (src clean; the checkout carried uncommitted non-source
  files), vulcan3 `97a26ed`, vulcan-forward `dbcb1fe`. Two jobs, the second resumed from the checkpoint: 17.7 h of sampling,
  then the spot-check (1.22 h).
- Result [M, its certificate]: 65 batches, 102,960 calls, n_eff 3169, logZ_box 495.890, T-P out 5.2 %, in-window rejected
  5.4 % (3 stalled, none non-finite); 42 % of cold draws certified. Posterior (16/50/84 %, `derived`): O/H 18.0 [9.6, 41.3] x
  solar, total metals 18.0 [9.4, 41.9], C/O 0.578 [0.295, 0.795], log10 Kzz 9.52 [8.20, 11.07], Tint 312 [153, 577] K, NRS2
  offset 30 [8, 52] ppm. S/O is an upper limit, below x3.3 solar at 95 % (its 16/50/84 % is x0.34 [0.05, 1.59]). Best fit at the
  quoted errors: chi-square 39.2 for 60 bins (p 0.98; NRS1 18.5 / 30, NRS2 20.7 / 30). Lowest Kzz bin: 30.6 % rejected, 0.024
  of the weight.
- Spot-check [M]: 1475 of 1484 posterior rows certify cold (15 of them at 30000 steps; 0.6 % of the weight does not), |dlog L|
  median 0.0020 and max 8.79, worst shift -0.027 sigma (log10gamma q84), worst chemistry mean +0.009 sigma (lnKzz); of 100
  rejected rows 29 certify cold, 10 above the posterior's 1 % point. No warning.

### Survey: wasp166b_all
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0) and the
  SOSS wavelength repair, and with the helium bin at 1.0806-1.0914 um.
- `runs/survey/wasp166b_all.yaml` as of retrieval `624654b`: NIRISS SOSS order 1 (101 bins) and G395M NRS1 (58), 1.02-5.12 um, the power-law cloud, the
  mass sampled, the G395M offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `624654b` (src clean; the checkout carried uncommitted non-source
  files), vulcan3 `97a26ed`, vulcan-forward `dbcb1fe`. Two jobs, the second resumed from the checkpoint: 19.7 h of sampling,
  then the spot-check (1.28 h).
- Result [M, its certificate]: 73 batches, 115,632 calls, n_eff 3346, logZ_box 1369.288, T-P out 4.0 %, in-window rejected
  4.7 % (3 stalled, none non-finite); 48 % of cold draws certified. Posterior (16/50/84 %, `derived`): O/H 62.7 [29.9, 100.7] x
  solar, total metals 50.1 [23.6, 81.8], C/O 0.223 [0.139, 0.358], log10 Kzz 10.91 [9.39, 11.61], Tint 327 [166, 557] K, G395M
  offset 47 [38, 56] ppm. S/O is an upper limit, below x0.43 solar at 95 % (its 16/50/84 % is x0.05 [0.02, 0.15]). Best fit at the
  quoted errors: chi-square 157.4 for 159 bins (p 0.52; NIRISS 92.1 / 101, G395M 65.3 / 58). Lowest Kzz bin: 41.5 % rejected,
  0.0009 of the weight.
- Spot-check [M]: 1475 of 1484 posterior rows certify cold (27 of them at 30000 steps; 0.6 % of the weight does not), |dlog L|
  median 0.0026 and max 3.72, worst shift -0.019 sigma (c_o q16), worst chemistry mean +0.005 sigma (s_o); of 100 rejected
  rows 41 certify cold, 16 above the posterior's 1 % point. No warning.

### Survey: toi1130b_all
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0) and the
  SOSS wavelength repair, and with the helium bin at 1.0806-1.0914 um.
- `runs/survey/toi1130b_all.yaml` as of retrieval `624654b`: NIRISS SOSS order 1 (99 bins), G395H NRS1 (30) and NRS2 (30), 1.02-5.13 um, the power-law
  cloud, the mass sampled, both NIRSpec offsets integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval
  `624654b` (src clean; the checkout carried uncommitted non-source files), vulcan3 `97a26ed`, vulcan-forward `dbcb1fe`.
- Result [M, its certificate]: 13.4 h of sampling, 46 batches, 72,864 calls, n_eff 3284, logZ_box 1323.515, T-P out 2.9 %,
  in-window rejected 5.4 % (15 stalled, none non-finite); 59 % of cold draws certified. Posterior (16/50/84 %, `derived`): O/H 65.5
  [4.9, 208.0] x solar, total metals 55.9 [4.7, 178.3], C/O 0.283 [0.088, 0.610], S/O x0.33 [0.03, 4.98] solar, log10 Kzz 9.90
  [8.33, 11.36], Tint 382 [202, 577] K, offsets NRS1 -13 [-28, 2] and NRS2 9 [-6, 24] ppm. Best fit at the quoted errors:
  chi-square 153.3 for 159 bins (p 0.61; NIRISS 95.4 / 99, NRS1 35.2 / 30, NRS2 22.7 / 30).
- Not a measurement of O/H, S/O or Kzz: a flat line per detector gives chi-square 174, and fake spectra with a true O/H of 1-11 x solar
  pile up at the 300 x ceiling as strongly as the data in 43-49 % of draws [M, the survey's notes "Clouds, mass and extreme sulfur in
  the finished runs"].
- Spot-check [M]: 1460 of 1484 posterior rows certify cold (1.6 % of the weight not; 52 of 76 more certify at 30000 steps), |dlog L|
  median 0.0015 and max 5.47, worst shift +0.066 sigma (Tirr q84), worst chemistry mean +0.022 sigma (c_o); of 100 rejected rows 21
  certify cold, 10 above the posterior's 1 % point. No warning.
- The run is kept, with no refit and no wider metallicity prior. Only C/O is reported, below about 0.8 (95 %).

### Survey: gj3470b_all
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0)
  and without the added NIRCam column error.
- `runs/survey/gj3470b_all.yaml` as of retrieval `624654b`: NIRCam F322W2 (46 bins) and F444W (25), the power-law cloud, the
  mass sampled, the F444W offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `624654b` (src
  clean; the checkout carried uncommitted non-source files), vulcan3 `97a26ed`, vulcan-forward `dbcb1fe`.
- Result [M, its certificate]: 91,872 calls, n_eff 3201, logZ_box 595.290, T-P out 2.3 %, in-window rejected 5.2 % (0.02 %
  stalled, none non-finite); 56 % of cold draws certified. Posterior (16/50/84 %, `derived`): O/H 180 [85, 258] x solar, total
  metals 162 [81, 239], C/O 0.426 [0.185, 0.728], S/O x0.45 [0.05, 2.25] solar, log10 Kzz 10.05 [8.83, 11.36], Tint 322
  [178, 461] K, F444W offset -45 [-65, -26] ppm. Best fit at the quoted errors: chi-square 43.2 for 71 bins (p 0.996; F322W2
  30.9 / 46, F444W 12.3 / 25). Lowest Kzz bin: 60.9 % rejected, 1e-4 of the weight.
- O/H piles up at the 300 x ceiling: a soft lower limit, never a value (the survey's notes "Weight at extreme sulfur").
- Spot-check [M]: 1480 of 1484 posterior rows certify cold (18 of them at 30000 steps; 0.3 % of the weight does not), |dlog L|
  median 0.0061 and max 17.9, worst shift +0.007 sigma (log10kappa_cloud q50), worst chemistry mean +0.008 sigma (c_o); of 100
  rejected rows 34 certify cold, 14 above the posterior's 1 % point. No warning.

### Survey: hatp30b_all
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0).
- `runs/survey/hatp30b_all.yaml` as of retrieval `624654b`: G395H NRS1 (30 bins) and NRS2 (30), the power-law cloud, the mass sampled,
  the NRS2 offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `624654b`, vulcan3 `97a26ed`,
  vulcan-forward `dbcb1fe`.
- Result [M, its certificate]: 101,376 calls, n_eff 3064, logZ_box 479.030, T-P out 4.9 %, in-window rejected 4.7 %; 43 % of cold
  draws certified. Posterior (16/50/84 %, `derived`): O/H 2.70 [0.67, 45.9] x solar, total metals 2.46 [0.55, 38.7], C/O 0.201
  [0.057, 0.540], S/O x0.88 [0.06, 9.6] solar, log10 Kzz 10.04 [8.06, 11.49], Tint 358 [177, 588] K, NRS2 offset -20 [-88, 21]
  ppm. Best fit at the quoted errors: chi-square 50.8 for 60 bins (p 0.80; NRS1 29.1 / 30, NRS2 21.7 / 30). Lowest Kzz bin:
  16.0 % rejected, 0.075 of the weight.
- O/H has a second mode near 120 x solar, so its upper bound is set by how much weight that mode holds.
- Spot-check [M]: 1476 of 1484 posterior rows certify cold (28 of them at 30000 steps; 0.5 % of the weight does not), |dlog L|
  median 0.0015 and max 1.00, worst shift +0.015 sigma (lnZ q84), worst chemistry mean +0.004 sigma (lnZ); of 100 rejected rows 41
  certify cold, 13 above the posterior's 1 % point. No warning.

### Survey: hatp1b_all
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0).
- `runs/survey/hatp1b_all.yaml` as of retrieval `624654b`: G395H NRS1 (30 bins) and NRS2 (30), the power-law cloud, the mass sampled,
  the NRS2 offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `624654b`, vulcan3 `97a26ed`,
  vulcan-forward `dbcb1fe`.
- Result [M, its certificate]: 110,880 calls, n_eff 3306, logZ_box 498.131, T-P out 4.4 %, in-window rejected 4.1 %; 48 % of cold
  draws certified. Posterior (16/50/84 %, `derived`): O/H 3.81 [2.82, 6.55] x solar, total metals 3.60 [2.63, 5.74], C/O 0.282
  [0.138, 0.450], S/O x4.73 [0.30, 10.3] solar, log10 Kzz 9.58 [7.60, 11.26], Tint 353 [187, 558] K, NRS2 offset +13 [-14, 42]
  ppm. Best fit at the quoted errors: chi-square 43.0 for 60 bins (p 0.95; NRS1 24.1 / 30, NRS2 18.9 / 30). Lowest Kzz bin:
  18.2 % rejected, 0.129 of the weight.
- Spot-check [M]: 1405 of 1484 posterior rows certify cold (28 of them at 30000 steps; 5.3 % of the weight does not), |dlog L|
  median 0.0027 and max 3.20, worst shift +0.014 sigma (cloud_alpha q84), worst chemistry mean -0.005 sigma (lnKzz); of 100 rejected
  rows 44 certify cold, 17 above the posterior's 1 % point. No warning.

### Survey: ngts2b_all
- Values as run, superseded by "Survey: corrected posteriors": from before the gas-overlap fix (vulcan-forward 0.42.0).
- `runs/survey/ngts2b_all.yaml` as of retrieval `624654b`: G395H NRS1 (30 bins) and NRS2 (30), the power-law cloud, the mass sampled,
  the NRS2 offset integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval `624654b`, vulcan3 `97a26ed`,
  vulcan-forward `dbcb1fe`.
- Result [M, its certificate]: 99,792 calls, n_eff 3254, logZ_box 483.238, T-P out 5.0 %, in-window rejected 5.6 %; 41 % of cold
  draws certified. Posterior (16/50/84 %, `derived`): O/H 3.06 [1.49, 6.49] x solar, total metals 2.90 [1.36, 6.43], C/O 0.401
  [0.164, 0.703], S/O x0.66 [0.05, 6.6] solar, log10 Kzz 9.27 [7.71, 11.24], Tint 371 [180, 586] K, NRS2 offset -61 [-90, -30]
  ppm. Best fit at the quoted errors: chi-square 67.3 for 60 bins (p 0.24; NRS1 32.3 / 30, NRS2 34.9 / 30). Lowest Kzz bin:
  21.1 % rejected, 0.108 of the weight.
- Spot-check [M]: 1474 of 1484 posterior rows certify cold (29 of them at 30000 steps; 0.7 % of the weight does not), |dlog L|
  median 0.0025 and max 1.95, worst shift +0.017 sigma (Tint q16), worst chemistry mean -0.005 sigma (lnKzz); of 100 rejected
  rows 30 certify cold, 12 above the posterior's 1 % point. No warning.

### Survey: wasp80b_all
- Superseded by "Survey: the fits on the full-rerun spectra".
- Values as run, not to be quoted: from before the gas-overlap fix (vulcan-forward 0.42.0) and on a MIRI spectrum with sky light
  under the trace. To be fitted again: with exact mixing and the final spectra C/O moves by -1.08+-0.05 sigma and widens by half (ESS
  2161 to 729), past the 1 sigma limit of the survey's rule, and the finer photolysis grid moves S/O by -0.38+-0.17 [M].
- `runs/survey/wasp80b_all.yaml` as of retrieval `624654b`: NIRCam F322W2 (47 bins) and F444W (24), MIRI LRS (20), the power-law cloud
  with MgSiO3 Mie grains, the mass sampled, the offsets integrated out, no noise inflation, warm starts, seed 20261209. Code: retrieval
  `624654b`, vulcan3 `97a26ed`, vulcan-forward `dbcb1fe`.
- Result [M, its certificate]: 171,072 calls, n_eff 3411, logZ_box 699.039, T-P out 1.1 %, in-window rejected 3.0 %; 62 % of cold
  draws certified. Posterior (16/50/84 %, `derived`): O/H 3.10 [1.63, 5.96] x solar, total metals 3.76 [1.88, 7.22], C/O 0.751
  [0.507, 0.871], S/O x6.8 [2.5, 13.6] solar, log10 Kzz 10.22 [9.71, 10.51], Tint 177 [120, 287] K, offsets F444W -26 [-54, 3] and
  MIRI -182 [-208, -157] ppm. Best fit at the quoted errors: chi-square 114.8 for 91 bins (p 0.046; F322W2 42.4 / 47, F444W
  28.7 / 24, MIRI 43.8 / 20, p 0.0016: the certificate warns). Lowest Kzz bin: 20.0 % rejected, no weight.
- Spot-check [M]: 1481 of 1484 posterior rows certify cold (8 of them at 30000 steps; 0.2 % of the weight does not), |dlog L|
  median 0.0034 and max 10.7, worst shift +0.008 sigma (Tirr q16), worst chemistry mean +0.003 sigma (lnKzz); of 100 rejected
  rows 33 certify cold, 6 above the posterior's 1 % point.

### Survey: the fits on the full-rerun spectra
- Provisional until WASP-107b's refit with the shared MIRI errors is in. Which values are measurements, limits or unconstrained is decided then.
- The final fits, all 15 started 2026-12-24 at retrieval `79bfa4f`, vulcan3 `b009c44` and vulcan-forward `2e3bd68`, each from its
  `runs/survey/<case>_all.yaml`: the spectra of the full rerun with the matrix of shared noise, and a cloud slope to 12. Twelve had
  finished and passed the end check at 16:34 PT on 2026-12-25, HAT-P-12b, WASP-39b and WASP-107b by 05:57 PT on 2026-12-26. The values
  below replace the earlier ones. Files: `output/survey/<case>_all_nautilus/`.
- Results [M; median and 16-84 %, each certificate's `derived`]. Where the density in the last twentieth of the prior range at one end is
  over a quarter of its peak, the 95 % bound from that end is added (from the saved posterior). Priors: C/O 0.025-1.20, O/H 0.1-300 x solar,
  S/O 0.01-100 x solar.

  | Run (job) | O/H, x solar | Total metals, x solar | C/O | S/O, x solar | log10 Kzz | Offset, ppm | Best chi-square / bins (p) | n_eff |
  |---|---|---|---|---|---|---|---|---|
  | wasp96b_all (145456) | 19.2 [11.3, 32.5] | 17.5 [10.3, 28.9] | 0.405 [0.231, 0.580] | 0.40 [0.06, 1.78]; 95 % below 3.8 | 10.61 [8.94, 11.43] | NRS1 72 [23, 119], NRS2 32 [-40, 102] | 178.0 / 158 (0.13) | 4959 |
  | toi1130b_all (145450) | 80 [7, 217]; 95 % above 1.6 | 72 [7, 189]; 95 % above 1.3 | 0.258 [0.081, 0.605]; 95 % below 0.78 | 0.35 [0.03, 5.30]; 95 % below 24 | 9.90 [8.31, 11.39] | NRS1 -23 [-43, -4], NRS2 -12 [-31, 9] | 149.3 / 158 (0.68) | 3274 |
  | wasp15b_all (145452) | 17.1 [8.7, 43.2] | 17.1 [8.5, 41.3] | 0.555 [0.276, 0.791] | 0.39 [0.05, 1.77]; 95 % below 3.7 | 9.56 [8.21, 11.01] | NRS2 27 [3, 52] | 39.8 / 60 (0.98) | 3351 |
  | hd189733b_all (145447) | 3.89 [2.74, 6.07] | 3.33 [2.41, 5.22] | 0.219 [0.122, 0.371]; 95 % below 0.49 | 2.88 [1.19, 5.75] | 9.22 [7.77, 11.07] | F444W 81 [59, 103] | 57.0 / 71 (0.89) | 5833 |
  | ngts2b_all (145449) | 3.44 [1.55, 8.78] | 3.46 [1.47, 9.47] | 0.460 [0.179, 0.770]; 95 % below 0.90 | 1.33 [0.07, 11.7]; 95 % below 28 | 9.35 [7.78, 11.1] | NRS2 -42 [-79, 1] | 66.5 / 60 (0.26) | 3006 |
  | wasp166b_all (145453) | 72.3 [35.9, 112] | 57.7 [29.0, 90.9] | 0.223 [0.132, 0.370] | 0.05 [0.02, 0.13]; 95 % below 0.39 | 10.9 [9.77, 11.6] | G395M 49 [38, 60] | 160.2 / 158 (0.44) | 3251 |
  | hatp1b_all (145444) | 3.27 [2.47, 5.30] | 3.12 [2.37, 4.83] | 0.279 [0.145, 0.453]; 95 % below 0.58 | 6.13 [1.11, 12.2] | 8.97 [7.47, 11.1] | NRS2 -18 [-47, 12] | 45.0 / 60 (0.93) | 3051 |
  | wasp80b_all (145704, 145942; shared MIRI errors) | 2.01 [1.16, 4.67] | 1.74 [1.02, 3.84] | 0.205 [0.110, 0.408] | 1.55 [0.69, 4.84] | 9.47 [8.33, 10.1] | F444W 10 [-39, 58], MIRI -46 [-195, 31] | 112.1 / 91 (0.066) | 3140 |
  | hatp26b_all (145445) | 33.2 [12.2, 69.0] | 29.7 [11.3, 61.1] | 0.374 [0.217, 0.563] | 0.89 [0.36, 2.65] | 9.94 [8.63, 10.9] | NRS2 -96 [-126, -63] | 70.0 / 60 (0.18) | 3123 |
  | gj3470b_all (145442) | 172 [73, 254]; 95 % above 21 | 161 [71, 244]; 95 % above 25 | 0.488 [0.219, 0.759]; 95 % below 0.88 | 0.82 [0.12, 3.35] | 9.96 [8.84, 11.2] | F444W -37 [-67, -5] | 73.2 / 71 (0.41) | 3049 |
  | hd209458b_all (145703, 145936; shared MIRI errors) | 4.67 [2.51, 8.19] | 3.37 [1.94, 5.69] | 0.067 [0.035, 0.154]; 95 % below 0.24 | 0.15 [0.02, 1.27]; 95 % below 3.2 | 8.77 [7.57, 10.2] | F444W -21 [-42, -2], MIRI -130 [-259, 64] | 86.2 / 91 (0.62) | 3021 |
  | hatp30b_all (145446, 145639) | 3.88 [0.76, 58.1] | 3.71 [0.64, 48.9] | 0.176 [0.054, 0.500]; 95 % below 0.70 | 2.42 [0.11, 17.7]; 95 % below 43, 95 % above 0.03 | 9.72 [8.07, 11.3] | NRS2 -34 [-92, 14] | 47.7 / 60 (0.87) | 3007 |
  | hatp12b_all (145443; MIRI errors without the shared count errors, which change nothing here) | 30.1 [16.1, 52.7] | 30.2 [17.4, 49.8] | 0.479 [0.317, 0.644] | 3.38 [1.20, 6.21] | 10.7 [10.1, 11.3] | G395M -28 [-67, 14], MIRI -230 [-293, -170] | 160.1 / 177 (0.81) | 3038 |
  | wasp39b_all (145454, 145638; MIRI errors as HAT-P-12b's) | 5.83 [4.79, 7.14] | 5.45 [4.53, 6.74] | 0.392 [0.300, 0.486] | 3.05 [1.93, 4.52] | 8.85 [8.12, 9.69] | F322W2 -38 [-87, 11], NRS1 125 [97, 152], NRS2 91 [49, 132], MIRI -131 [-190, -75] | 169.5 / 179 (0.68) | 3005 |
  | wasp107b_all (145451; old MIRI errors, to be replaced) | 106 [89.1, 124] | 81.7 [67.9, 95.7] | 0.170 [0.132, 0.218] | 0.19 [0.13, 0.30] | 8.95 [8.57, 9.23] | NRS1 167 [140, 196], F444W -116 [-153, -80], MIRI -413 [-456, -370] | 152.7 / 91 (5.5e-05) | 3155 |
- MIRI's shared errors [M, `sulfur_survey_paper/notes.md` "MIRI counts that depend on brightness"; logs `miri_shared_<case>.log` in that repo's `records/retrieval_method_checks/reweighting/results/`]: every fit in the table except WASP-80b's and HD 209458b's has the MIRI errors from before them, and its values are as fitted, not reweighted. Two shifts that all MIRI bins of a visit share are
  now in the matrix (together 228 ppm at 5.1 um on HD 209458b, 129 on WASP-80b). Reweighted to it, the finished fits keep 91 of 1,492 (HD 209458b) and 29 of 1,222 effective rows (WASP-80b), under the rule's 500 and 20 %, so both are
  fitted again from `runs/survey/<case>_all.yaml` with the new `data/survey/` files (retrieval `3c6296e`, vulcan3 and vulcan-forward as above; started 2026-12-25 at 16:10 PT from a second NAS
  checkout, `VULCAN_miri`, with its own environment; a run its governor stops is resumed once). Both are in (next two entries). Shifts by reweighting, in posterior widths, too few rows to trust [E]: HD 209458b O/H -0.4, C/O 0.0, S/O -0.55, enstatite -1.2; WASP-80b O/H -0.1, C/O 0.0,
  S/O -0.35, log Kzz -0.5, enstatite -2.9. WASP-39b, HAT-P-12b and WASP-107b ran on the old errors and were checked the same way before their ends, on about 1,440 rows each
  from their checkpoints [M, `miri_shared_early_<case>.log`, same folder]. WASP-39b and HAT-P-12b keep all their effective rows and no parameter moves by more than 0.07 widths, so they need no new fit. Both pass on their finished rows too [M, `miri_shared_<case>.log`]: HAT-P-12b keeps 1,197 of 1,193 effective rows and moves by at most 0.01 widths, WASP-39b 1,471 of 1,552 and at most 0.08 (enstatite; O/H, C/O, S/O and Kzz at most 0.04). WASP-107b keeps 29 of 777
  (4 %), so it is fitted again from `runs/survey/wasp107b_all.yaml` with the new `data/survey/w107b` files (retrieval `0846e80`, vulcan3 and vulcan-forward as above; job 145807 on gpu_long, started 2026-12-26 at 04:36 PT from a third NAS checkout, `VULCAN_miri2`, with its own
  environment). Its shifts by reweighting, too few rows to trust [E]: O/H -1.3, C/O -0.3, S/O +0.4, enstatite +0.9. Its finished fit on the old errors is superseded.
- WASP-80b with the shared MIRI errors [M; jobs 145704 and 145942, 22.2 h of sampling, 153,648 calls, n_eff 3140, logZ_box 707.028, against 706.506 before]. The spec and the depths are the first fit's; only
  the MIRI error matrix differs. The end check passes: all 1,484 rows certify cold, 10 of them on the second solve, and no judged mean moves by more than 0.008 sigma. Best chi-square 58.1 / 47 on F322W2, 33.6 / 24 on
  F444W and 20.5 / 20 on MIRI. Against the fit on the old errors (145455: O/H 2.25 [1.26, 5.59], C/O 0.211 [0.120, 0.393], S/O 1.78 [0.83, 5.73], log10 Kzz 9.78 [8.77, 10.3], MIRI offset -182 [-226, -137] ppm, chi-square
  113.8 / 91), the means move by -0.15 (O/H), -0.05 (C/O), -0.16 (S/O) and -0.37 (Kzz) of the old widths, and those widths change by at most 13 %. The mineral cloud and the MIRI offset are what
  loosen: log10 of the enstatite mass fraction goes from -4.39 [-4.79, -3.91] to -5.6 [-8.9, -4.3] with 31 % of the weight below -7, where the old fit had 0.03 %, and the offset's range is 2.5 times wider. In the rows below -7
  the best log L is 1.2 lower, and S/O is 1.30 [0.59, 4.10] against 1.70 [0.77, 5.14] in the others.
- HD 209458b with the shared MIRI errors [M; jobs 145703 and 145936, 24.6 h of sampling, 171,072 calls, n_eff 3021, logZ_box 793.960]. Only the MIRI error matrix differs from the first fit (145448, 145637: O/H 5.25 [3.19, 9.16],
  C/O 0.056 [0.033, 0.109], S/O 1.13 [0.18, 3.63], log10 Kzz 9.48 [7.82, 10.7], offsets F444W -49 [-70, -27] and MIRI -375 [-408, -337] ppm, chi-square 92.9 / 91). The end check passes: all 1,484 rows certify cold, 129 of them
  on the second solve, and no judged mean moves by more than 0.016 sigma. Best chi-square 36.0 / 47 on F322W2, 26.5 / 24 on F444W and 23.6 / 20 on MIRI. The means move by -0.28 (O/H), +0.29 (C/O), -0.97 (S/O) and -0.35 (Kzz) of
  the old widths. The new errors alone do it: 3,667 rows of the new fit weighted back to the old errors give the old fit again, with S/O at +0.05 +- 0.08 old widths, every parameter within 0.2, and a log evidence change of -2.61
  against the two fits' -2.55 (124 effective rows; the survey repo's `records/retrieval_method_checks/reweighting/`, `scripts/miri_shared_back.py`, `results/miri_shared_back_hd209458b.log`). S/O follows the MIRI level: at an offset of
  -400 to -300 ppm both fits give S/O 1.1, but the old errors held 97 % of the weight below -300 and the new ones 9 %, and above -100 ppm S/O is 0.07 to 0.10. The posterior now has a second cloud solution, large grains at
  offsets above -50 ppm (20 % of the weight), that the old errors excluded. S/O is flat down to its prior's lower end (43 % of the weight below 0.1 x solar, 12 % before), so its median depends on the prior.
  The run's gravity, 870 cm/s2, is 6 % below the transit's 928 (the mass and the star's radius come from different papers); with 928 O/H moves by -0.13, C/O +0.03, S/O +0.13 and Kzz +0.14 widths (survey notes, "Fresh search for problems in the 12 finished fits").
  Kzz leans on its lower prior end. Draws the chemistry rejects sit there: an estimated 3 to 6 % of the posterior's weight is missing [E, from the end check's 100 rejected rows], which would move O/H, C/O and S/O by at most 0.02 widths and log10 Kzz
  by at most 0.1 dex.
- What moved WASP-80b [M, the first fit's 9,818 rows rescored with one change at a time, no chemistry solved again; the survey repo's
  `records/retrieval_method_checks/reweighting/` (`scripts/wasp80b_split.py`, `results/wasp80b_split.log`)]:

  | Rows scored with | C/O | S/O, x solar | Effective rows |
  |---|---|---|---|
  | the first fit as run | 0.75 [0.51, 0.87] | 6.8 [2.5, 13.7] | 2161 |
  | exact gas mixing | 0.58 [0.28, 0.81] | 5.1 [2.2, 12.9] | 906 |
  | exact mixing, final MIRI | 0.34 [0.18, 0.58] | 2.1 [1.2, 5.6] | 146 |
  | exact mixing, final NIRCam | 0.32 [0.15, 0.64] | 3.4 [1.8, 10.6] | 473 |
  | exact mixing, all final spectra | 0.21 [0.14, 0.40] | 1.7 [1.0, 3.4] | 96 |
  | the same with the matrix of shared noise | 0.22 [0.14, 0.45] | 2.1 [1.0, 8.9] | 188 |
  | the new fit | 0.21 [0.12, 0.39] | 1.8 [0.8, 5.7] | 3082 |

  The mixing fix, the MIRI spectrum and the NIRCam spectra each lower C/O by a similar amount, and MIRI lowers S/O most. In
  NIRCam it is F444W: its depths tilt from +22 ppm at 3.95 um to -59 ppm at 4.97 um, under 0.6 of a bin error each but all in line. The
  removal of row-by-row detector noise gives most of that tilt (-53 +- 30 ppm/um on this visit; the survey notes' NIRCam row-noise entry).
  The cloud slope's wider prior does nothing here: below a slope of 6 the new fit gives the same C/O and S/O.
- HAT-P-30b against its first fit [M; in that fit's error bars]: O/H +0.25 (its 84 % point from 16 to 58 x solar), S/O +0.24, C/O 0.0, log10 Kzz -0.1.
- HD 209458b's fit on the old MIRI errors (145448, 145637) against its first fit, which stopped unfinished and failed its end check [M; in that fit's error bars]: O/H -1.4, the
  irradiation temperature -1.5, the enstatite amount -2.0, S/O -0.6, C/O -0.3. The first fit's rows rescored with the final spectra and the
  matrix of shared noise move the same way (O/H -0.9, S/O -0.7, C/O -0.1, temperature -0.9, enstatite -1.6; 82 effective rows, first
  engine's gas mixing; same record, `hd209458b_split`). The MIRI errors, 1.5 times larger now, give most of the enstatite and
  temperature shifts and the noise matrix most of O/H's; the mixing fix adds about -0.4 to the temperature.
- HD 209458b's MIRI misfit in the same fit: chi-square 29.5 for 20 bins (p 0.08), against 105 in the first fit (23.6 with the shared MIRI errors). What is left is 8.0-8.75 um,
  three bins 1.4 to 2.3 errors high.
- That fit's end check has 12 of 1484 rows whose cold log L is more than 5 lower (worst 20.7), probably the second steady state of
  the chemistry ("Low-Kzz hole") [I]. They move no chemistry mean by more than 0.025 sigma.
- Cloud slope, prior 0-12 [M]: WASP-96b 4.8 [3.4, 6.8], 26 % of the weight above 6 and none in the last twentieth.
- End check [M, 1484 posterior rows each solved cold]: certified 1484, 1475, 1481, 1484, 1484, 1481, 1472, 1484, 1481, 1479, 1484, 1483, 1484, 1484 and 1484 in the table's order (at most
  0.8 % of the weight not); worst chemistry mean 0.037 sigma (WASP-39b, C/O); no warning but WASP-107b's MIRI chi-square (next entry). On the first cold solve's rows alone the
  chemistry means move by at most 0.040 sigma.
- WASP-107b's MIRI misfit, the one warning on the 15 certificates [M]: MIRI chi-square 50.8 for 20 bins (p 1.7e-4). Three bins are 2.6 to 3.6 errors above the best row, at 6.62,
  7.62 and 7.88 um (+390, +181 and +241 ppm). The shared MIRI errors do not remove it (48.8 to 47.1 on the best row), so the new fit will
  probably show it too [I]. The four published reductions have the same three bins high, so it is not our reduction. In fits with free gases 10^-5.6 of CS2 fills the
  6.62 um bin and the near infrared asks for the same amount alone; this fit's chemistry makes 10^-9.9 to 10^-8.4 of it at 10-0.1 mbar. The other two bins are not settled: a mineral cloud with
  a top near 0.1 mbar (here it reaches the top of the atmosphere) explains part of them, and noise is not ruled out. Without these features in the data O/H would be up to 50 % higher and S/O 10 to 35 % lower,
  at most 2.3 and 1.1 of their errors [E]. The tests are in the survey repo's `notes.md`, "WASP-107b's three high MIRI bins".

### Survey: tres4b_all (job 146091), an added planet
- A planet added after the 15, reported apart from them and in none of their averages. Spec `runs/survey/tres4b_all.yaml`, data `data/survey/tres4b/` (NRS1 and NRS2, 60 bins), retrieval `052eddf`, vulcan3
  `b009c44`, vulcan-forward `2e3bd68`; from the `VULCAN_miri` checkout. Files: `output/survey/tres4b_all_nautilus/` (the run's `anchors/` only on the NAS).
- 12.35 h of sampling, 74,448 calls, n_eff 4983 (target 3000), logZ_box 461.331 [M, certificate]. 97.9 % of the calls warm; T-P out of the window 6.6 %, 3.1 % of the in-window draws rejected, all at the step cap.
- The end check passes [M]: all 1,484 posterior rows certify cold, 73 of them on the second solve; no judged mean moves by more than 0.001 sigma; no warning. Best chi-square 27.1 / 30 on NRS1 and 33.7 / 30 on NRS2, 60.8 / 60 together
  (p 0.45).
- Posterior [M; median and 16-84 %, bounds as in the table above]: O/H 0.87 [0.51, 1.45] x solar, total metals 0.78 [0.45, 1.32], C/O 0.375 [0.181, 0.591], 95 % below 0.71; S/O 0.44 [0.06, 1.52] x solar, 95 % below 2.7; log10 Kzz 9.80
  [7.91, 11.48], close to flat over its prior; Tint 383 [192, 588] K, flat over its prior; Tirr 2080 [1890, 2282] K; offset NRS2 -8 [-47, 30] ppm.
- Against the prediction fixed before the fit ("Survey: trends across the 15 planets"): S/O's 68 % range spans a factor of 26, more than the 10 the rule allows, so its S/O counts neither way. O/H was predicted at 6 [3, 13]; the fit's
  95 % upper bound is 2.1.

### Survey: sulfur that one mixing ratio per gas would miss
- Provisional until WASP-107b's new fit is in. In 28-36 solved posterior atmospheres a planet, the SO2 profile, then the H2S profile, was replaced
  by the constant whose spectrum is nearest the full one (chi-square in the data's errors; no fit was run). Total sulfur (mean over
  0.1-10 mbar) over the sulfur read that way [M, `scratch/visible_sulfur/`, runs of "Survey: the fits on the full-rerun spectra"]:
  WASP-166b 2.2, HAT-P-26b 2.7, HD 189733b 2.8, WASP-96b 3.8, HAT-P-1b 5.9, WASP-15b 7.5, and WASP-80b 2.0 with CS2 counted by its
  share of the sulfur (4.8 without). Median 3.1 [2.7, 3.6], 2.9-3.5 with any one planet left out. The rest is mainly S2 and atomic S.
- Changed chemistry [M, `scratch/visible_sulfur/variant.py`, `compare.py`; 6 draws a planet, HD 209458b added, parameters kept at the draw, all
  192 re-solves certified; limits set before the runs in `criteria.md`]. Median over 8 planets, and its lowest value with any one left out:

  | Chemistry | Total / read | One planet out | Without the three planets below |
  |---|---|---|---|
  | the survey's | 3.7 | 3.2 | 2.7 |
  | 8 missing HSO reactions added | 3.5 | 3.2 | 2.6 |
  | photochem's rates for 63 shared sulfur reactions, its 26 others added | 3.5 | 3.2 | 2.6 |
  | UV below 320 nm raised (x10 to x1.5) | 3.6 | 3.0 | 2.7 |
  | UV lowered by the same factors | 3.7 | 3.4 | 2.6 |
- Verdict: it survives these changes (limits: above 2 everywhere, moved by less than x1.5). Not settled: S2 is not seen, and every case shares
  the same thermodynamic data, mixing and one-column model. On HD 209458b (factor 28), WASP-96b and WASP-15b the median draw needs little or no SO2
  or H2S, so the factor there is mostly the data's insensitivity. WASP-80b loses 21 in ln L (median) under photochem's rates, not refitted:
  its CH4 survives higher up there ("Survey: sulfur and the methane of WASP-80b"); its CS2 hardly changes the fit (0.5).
- Simple fits of the same spectra [M, `scratch/free_fit/`; constant log-uniform amounts (1e-12 to 0.3) of H2O, CO2, CO, CH4, NH3, HCN, SO2
  and H2S in place of the chemistry, every other parameter and prior the survey's; nautilus, 1000 live, n_eff over 3000, one seed; limits set
  before the runs in `criteria.md`]. S/O x solar; total sulfur of the full fit over SO2 + H2S of the simple one, medians; best ln L simple / full:

  | Planet | S/O simple | S/O full | Total / counted sulfur (read test) | Best ln L |
  |---|---|---|---|---|
  | HAT-P-26b | 0.09 [0.04, 0.34] | 0.89 [0.36, 2.65] | 5.7 (2.7) | 490.6 / 490.2 |
  | HAT-P-1b | 0.65 [0.20, 1.42] | 6.13 [1.11, 12.2] | 1.8 (5.9) | 518.4 / 517.0 |
  | HD 189733b | 1.01 [0.45, 2.08] | 2.88 [1.19, 5.75] | 1.4 (2.8) | 643.8 / 641.5 |
- Seven more simple fits [M, `free_fit/compare10.py`]: HAT-P-30b, GJ 3470b, WASP-96b, WASP-15b, WASP-166b, NGTS-2b and TOI-1130b. None needs SO2 or H2S: both
  amounts sit below 1e-9 in 0.04-0.12 of the weight, against 0.07 in the prior. Their low sulfur is the prior's, so they do not test the counting. WASP-80b and
  HD 209458b were fitted with the shared MIRI errors and wait for full fits on the same data.
- Verdict: mixed. On the three planets that test it the median sulfur factor is 1.8 (above 2 was the limit for "holds"). S/O is low on all three, by 6 [2, 15] together (87 % above
  2). The read test does not predict a refit: the simple fits go 90-210 K cooler in irradiation temperature and higher in H2O (by 0.4-1.0 dex),
  and in H2S on HAT-P-1b and HD 189733b, which recovers part of the sulfur and overcounts oxygen.
- HAT-P-26b would read S/O 0.32 [0.10, 1.17] x solar against 0.89 [0.36, 2.65] in the fit; the free retrieval of Gressier+2025
  (arXiv:2509.16082) gives 0.19 [0.08, 0.56], our conversion of its O/S.

### Survey: the ten-giant averages under another set of sulfur reactions
- Random posterior draws solved again, cold, with photochem's rates for 63 shared sulfur reactions and its 26 others added (the network of the table above), each planet's shift read by reweighting and
  by the covariance of the change in ln L with the quantity [M, `scratch/rock_idea/today/phot.py`, `phot_new.py`, `net_means2.py`; 12-48 draws a planet, 11-32 effective; repeated with separate code].
  No refit.

  | Shift applied | Mean S/C, x solar | P(below solar) | Mean S/H, x solar | P(below solar) |
  |---|---|---|---|---|
  | none | 4.1 [2.7, 5.9] | 0.008 | 13.7 [9.0, 20.3] | 0.0003 |
  | reweighted (every planet has 10 effective draws) | 3.9 [2.6, 5.7] | 0.009 | 13.9 [9.2, 20.9] | 0.0002 |
  | the lower of the two on every planet | 3.6 [2.3, 5.4] | 0.012 | 13.9 [9.2, 20.9] | 0.0002 |
  | 0.5 dex lower on every planet | 1.3 [0.9, 1.9] | 0.27 | 4.3 [2.8, 6.4] | 0.008 |

- S/C by planet, dex, reweighted / covariance: WASP-39b -0.14 +- 0.05 / -0.23 +- 0.08 (median ln L change -3.7), HD 209458b -0.04 +- 0.07 / -0.03 +- 0.25, HAT-P-1b +0.13 +- 0.09 / +0.20 +- 0.21,
  WASP-80b +0.09 +- 0.07 / +0.50 +- 0.21 (median ln L change -2.3), WASP-15b +0.10 +- 0.06 / +0.08 +- 0.06; the other five move by less than 0.1 in both. An earlier reading from 5-22 draws a planet
  gave HD 209458b -0.24 / -0.32 and HAT-P-1b -0.10 / -0.40: too few effective draws.
- Verdict: the averages stay above solar. Not covered: both sets share the thermodynamic data, the photolysis and the carbon reactions, and a fit could move to parameters the draws do not reach.

### Survey: elements per hydrogen of the ten giants
- Means x solar [M, `formation.py`; recomputed by a second script], full chemistry: O/H 6.0 [4.4, 8.5], C/H 3.1 [1.9, 5.1], S/H 13.6 [8.8, 20.4] (P below solar under 0.001; 15 [9, 23] with each
  planet's own prior divided out). So the prior does not make the S/H result, and leaving out any planet keeps it (at most 0.003).
- Constant gases, nine giants: O/H 51 [34, 72] (cut by the grid's upper end), S/H 8.9 [2.8, 19] as is, but 6.2 [1.8, 15] with the prior divided out (P below solar 0.08). Most of those fits do not
  measure sulfur. So atmospheres of disk gas alone are disfavoured by oxygen under both models, and by sulfur clearly only with full chemistry.
- Arrived sulfur-poor in pebbles (S/C below 1/3 solar; arXiv:2303.17622 gives C/S and O/S of 3-20 x solar for pebble models, about stellar for planetesimals): under 0.001 with full chemistry, 0.08 with
  constant gases. Pebbles whose sulfur evaporated, and swallowed rock, are not ruled out [I].

- With TrES-4b (0.50 Jupiter masses, an added planet) as the eleventh giant [M, `scratch/fakes_full/eleven.py`]: O/H 5.1 [3.6, 7.4], C/H 2.6 [1.7, 4.2], S/H 9.8 [5.5, 15.7], S/C 3.7 [2.4, 5.2] (P below solar 0.0004, 0.027,
  0.0016, 0.009); the scatter in O/H goes from 0.29 to 0.40 dex. TrES-4b's own O/H is about solar, so the argument against disk gas alone holds for the giants on average, not for each planet.

### Survey: hidden SO2 bands, full chemistry against constant gases
- Tried: hide the nine MIRI bins at 7.0-9.25 um, fit the rest, score ln p(hidden | rest). Constant gases (nine, CS2 included) refitted without the bins; full chemistry from cold solves of the finished
  fits' draws, reweighted to leave the bins out [M, `scratch/rock_idea/today/hide.py`, `hide_draws.py`, `hide_more.py`, `hide_draws_read.py`, `hide_score.py`, `hide_none.py`; pass marks set before the runs in
  `criteria.md`; the first three planets repeated with separate code to 0.01].

  | Planet | Full chemistry (effective draws) | Constant gases | Difference | Constant gases, SO2 out of the hidden bins |
  |---|---|---|---|---|
  | WASP-39b | 61.57 +- 0.14 (47) | 63.84 +- 0.02 | -2.3 | 57.3 |
  | HD 209458b | 69.70 +- 0.15 (31) | 70.19 +- 0.01 | -0.5 | 70.3 |
  | WASP-80b | 67.75 +- 0.06 (78) | 68.28 +- 0.01 | -0.5 | 68.3 |
  | HAT-P-12b | 64.41 +- 0.09 | 63.50 +- 0.03 | +0.9 | not run |

- Verdict: failed (pass was a summed gain above 10; it is -2.4). Only WASP-39b's hidden bins hold SO2. There both models predict it, and the chemistry
  predicts these bins 100-500 ppm deeper than observed with errors of 165-285 ppm, the constant gases 80-210 ppm less so; both are acceptable fits (chi-square 12 and 8 for 9 bins). So the data do not
  choose between the two kinds of model here, and a sulfur result that needs the chemistry must be stated as resting on it.

### Survey: trends across the 15 planets
- Provisional until WASP-107b's new fit is in. Nine fitted quantities (O/H, C/H, S/H, C/O, S/O, S/C, Kzz, Tint, Tirr/Teq) against 13 planet and star properties, a line and the best two-group split each:
  234 tests, each planet's own prior divided out, intrinsic scatter free, 1000 shuffles of the planets [M, `scratch/angles/scan.py`, `look.py`, `extra.py`]. A second search of the table of medians and
  68 % ranges alone (3807 tests) agrees.
- Only O/H and C/H against mass stand out. O/H: slope -1.26 [-1.48, -1.03] dex per decade of mass, chance of so large a gain in ln L anywhere in the search 0.007. The direction is known (arXiv:2501.02081).
- S/H does not follow: slope -0.36 [-0.76, 0.00]. Means x solar, five planets below 0.2 Jupiter masses against the ten above: O/H 97 [67, 129] and 6.1 [4.5, 8.6], S/H 19 [10, 40] and 15 [9, 24], S/O 0.25
  [0.13, 0.55] and 2.5 [1.7, 3.6]. Verdict: inconclusive. S/O rises with mass at 0.92, the split's local p is 0.07 and about 0.9 after all sulfur tests; without WASP-107b and WASP-166b the slope falls from 0.7 to 0.2.
- Prediction for three added planets, fixed 2026-12-27 08:53 PST, before any of their fits was read [M, `scratch/angles/predict.py`; x solar, 68 % range for one new planet, mean and scatter both free]:

  | | O/H | S/H | S/O | Chance S/O is below solar |
  |---|---|---|---|---|
  | HAT-P-11b and LTT 9779b if the split is real (as the five small planets) | 97 [52, 160] | 19 [5, 75] | 0.25 [0.07, 1.0] | 0.84 |
  | the same two if S/O does not depend on mass (as all 15) | - | 17 [9, 30] | 1.0 [0.26, 3.7] | 0.49 |
  | TrES-4b (as the ten above 0.2 Jupiter masses) | 6 [3, 13] | 16 [6, 33] | 2.5 [1.4, 4.4] | 0.10 |

  - A planet counts only if its S/O is measured: 68 % range narrower than a factor of 10. Otherwise it says nothing either way, and is reported as such.
  - Score: how much better the first row predicts the S/O draws than the second (ratio of likelihoods, prior divided out), the two planets multiplied. Supported above 3, failed below 1/3, open between.
  - Also failed, whatever the score: a measured S/O above solar at 0.95 on either planet, or a measured O/H below 12 on both (the 2.5 % point of the first row).
  - The 0.2 Jupiter-mass cut stays where it is. No other cut is tried on the new planets. Neither planet is dropped after its fit.
  - Not blind: the published spectrum of HAT-P-11b shows CO2 and no SO2, and its forward models prefer clouds and under 50 x solar (arXiv:2612.27513), which leans toward low sulfur already. The same paper
    could not fix the composition from these two visits alone, so "says nothing" is a likely outcome. LTT 9779b's published spectrum is muted by clouds (arXiv:2609.36206).
  - Known bias: HAT-P-11 is an active star, and its spots could make the planet's sulfur read too high. A high S/O there is first tested with starspots in the fit; a low S/O is not explained by that bias.
- No total-sulfur ratio follows Teq (local p 0.19 to 0.63). The share of the sulfur in H2S and SO2 at 0.1-10 mbar does: 0.99 at 681 K, 0.5 near 1000-1275 K, 0.2-0.3 above 1350 K (rank correlation -0.85, 11 planets,
  7-36 draws each; WASP-107b, HAT-P-12b, WASP-39b and HAT-P-30b have no saved columns; `where.py`). It is a property of the chemistry model, not a measurement.

### Survey: sulfur and the methane of WASP-80b
- Provisional until WASP-107b's new fit is in. Posterior atmospheres solved again, cold, with a hundredth of their S/O, all else kept [M,
  `scratch/sulfur_methane/nosulfur.py`; 6 draws a planet, 4 on HAT-P-1b and 3 on GJ 3470b, all certified]. WASP-80b: at 1e-5 bar
  log CH4 is -11 to -19 with sulfur and -3.1 to -4.6 without. The sulfur-free CH4 profile alone moves the spectrum by 262-481 ppm and lowers ln L
  by 71 (median). On the other six planets it moves the spectrum by at most 55 ppm (HAT-P-26b, where sulfur keeps CH4 instead).
- One reaction decides it [M, `swap.py`, two draws]: CS + OH -> COS + H, 1.7e-10 cm3/s in the 2025 network and 2e-13 in photochem's. With the slow
  value alone CH4 stays at -3.2 and -4.4 at 1e-5 bar. Swapping the CH3 + SH, HCS or CS2 groups does nothing; the H2S/SH group also keeps the CH4 (one
  draw). The fast value is an estimate for 10-300 K from barrier-free ab-initio surfaces; "There is no experimental determination for this
  reaction" (arXiv:1201.4256, section 2.2.4).
- One steady state [M, `twostates.py`]: six draws started from the other network's converged column return to their own cold solution.
- The data do not tell the two rates apart [M, `slowall.py`: 36 posterior draws solved again with the slow rate alone, 35 certified]. The ln L falls by
  under 2 in 16 draws and by over 10 in 11; the mean ratio of likelihoods, slow over fast, is 0.60 [0.40, 0.80], so the fast rate is favoured by
  at most about 1.7 to 1. In the 16, hydrogen atoms destroy the CH4 under either rate [I]. All of the loss is CH4.
- Sulfur itself is needed on WASP-80b [M]: with S/O held at 0.01 a local search over every other parameter stops at ln L 703.7, and the run's own
  points with S/O below 0.05 reach 712.7, against 729.5 for the best fit. About 20 of the loss at fixed parameters is CS2. These use the run made
  before the shared MIRI errors.
- Prior art: sulfur lowering CH4 on hot Jupiters (arXiv:2108.01790, arXiv:2101.08327).

### Survey: S2 in near-UV Hubble spectra
- The G280 spectrum of WASP-39b below is a test only and is not used in the survey paper, which rests on published data [decided].
- Tried on the six public WFC3 G280 transits of WASP-39b (program 17162), which no published spectrum was found for. Verdict: inconclusive, neither
  seen nor ruled out. The code, the plan fixed before the spectrum was seen, the spectrum and the figure are in `scratch/nuv_s2/g280/`.
- The reduction recovers the published G280 spectrum of WASP-127b [M]: 59 bins of 10 nm, mean offset 39 ppm, chi-square 28 for 58 degrees of
  freedom (the same photons, so below 1 per bin is expected), median error 250 ppm against 240.
- WASP-39b [M]: 36 bins of 10 nm from 240 to 600 nm, errors 180-350 ppm above 330 nm except 570 and 390 ppm at 385 and 395 nm. The shape agrees with the published STIS spectrum
  (chi-square 21.8 for 21 bins after an offset of -364 +- 74 ppm). One frame with 35 % of the light was dropped from visit 306.
- The test compares the evidence with and without S2 (published hot S2 line list, line saturation kept) with these free: a power-law haze, SO2 and SH,
  neutral metals, Na and K, SiO, spots or faculae, scale height, depth offset. ln B = +0.24, and +0.19 +- 0.20 by nested sampling [M]; the seven checks (halves of the visits, apertures, first
  frames, one order, above 300 nm) give -0.15 to +0.52. "Seen" needed 5, and this column's S2 "disfavoured" needed -3; it gives +0.38. With an
  aerosol that has an absorption edge at 330-420 nm also free, ln B = +0.12. Models with and without S2 both fit (best chi-square 33 and 34, 36 bins).
- Why it cannot decide: the spectrum rises to the blue as haze does (haze opacity 10^-1.6 cm2/g at 400 nm, 16-84 % range 10^-2.2 to 10^-1.2, without S2),
  and such a haze hides most of the S2. Simulated with this haze and these errors, S2 at 0.5 to 2 times the predicted amount gives a median ln B of 0.1 with 6
  transits, 0.8 with 24 and about 2.4 with 48 [E; few effective samples at 48]. More transits of this kind do not settle it.
- An aerosol edge near 385-400 nm (as small TiO2 or MnS grains have) passes for S2 in simulations at ln B of 5 to 9, so a high ln B
  without that alternative would not have identified S2.
- The first forecast here, 4.4 sigma in moderate haze, was too optimistic, for these reasons [I; not separated]: it left out metals, spots and the scale height, held the other sulfur gases to
  one common scale, used 1 nm mean cross sections (which overstate saturated S2 lines), and quoted best-fit chi-square, not evidence.
- Other targets are weaker [E, same forecast]: HAT-P-1b 3.5 / 1.1 / 0.2 sigma for clear / moderate / thick haze, HAT-P-12b 2.5 / 1.5 / 0.5,
  HAT-P-26b 2.5 / 0.9 / 0.2, WASP-166b 1.1 / 0.3 / 0. Published blue spectra of HD 209458b, HD 189733b, HAT-P-1b and WASP-127b fit as well without
  sulfur as with it once haze is free.

### Survey: C/O against published eclipse spectra
- Provisional until WASP-107b's new fit is in. Of the eight giants with a finished fit, only two were found to have a published C/O from a JWST eclipse
  [M for ours, `scratch/eclipse_carbon/compare.py`; the rest from the papers]:

  | Planet | C/O, this survey | C/O, eclipse | Fraction of our draws above the eclipse value |
  |---|---|---|---|
  | HD 189733b | 0.22 [0.13, 0.36] | 0.43 +0.06 -0.05, equilibrium (arXiv:2410.22398; its transit 0.41 +0.13 -0.12) | 0.09 |
  | WASP-80b | 0.21 [0.12, 0.40] | 0.48 +0.06 -0.07, grid with mixing (arXiv:2506.01800); 0.14 +0.06 -0.03, equilibrium (arXiv:2511.13483) | 0.11; 0.72 |
- Mean S/C of the giants, x solar, with the S/C prior divided out: 4.7 [2.4, 8.3] with our C/O (0.97 above solar); 3.2 [1.6, 6.2] with the
  higher eclipse C/O for those two (0.94); 2.2 [1.1, 4.0] with the other six C/O also doubled (0.87) [M; S/O held at our fits, not refitted].
- The mean S/C keeping only draws with a cloud slope below 1 is 3.0 [1.2, 5.9] (0.89 above solar) [M, reweighting; not refitted]. Simulated with the present
  widths, 15 planets show a trend of S/O of 1 dex per decade of planet mass at 95 % in 87 % of trials and of 0.5 in 34 %, and a scatter of 0.6 dex in 80 %
  [E, `scratch/sulfur_power/power.py`].
- With the first fits of all 15 planets [M, `scratch/rock_idea/population.py`, same method; HD 209458b, WASP-80b and WASP-107b on the old MIRI errors]:
  the ten planets above 0.2 Jupiter masses give a mean S/C of 4.6 [3.1, 6.6] (0.995 above solar), 3.7 [2.4, 5.6] with the eclipse C/O for two and
  2.2 [1.5, 3.2] (0.95) with the other eight C/O also doubled. The five below give 0.62 [0.32, 1.14], and all 15 give 2.2 [1.3, 3.4] (0.94). The
  0.2 cut was chosen after the values were seen. Slope of log S/C with log mass: 0.8 [0.5, 1.2] (0.98 above zero), 0.5 [0.1, 0.8] (0.89) without
  WASP-107b and WASP-166b.
- Against the host stars' own values [M, `scratch/rock_idea/forecast.py`; [S/C] of WASP-39, WASP-96, HAT-P-1, HD 189733 and HD 209458 from Sun et al. 2024
  (arXiv:2402.08292, Table 3), 0 +- 0.15 dex for the five without both elements]: the ten-planet mean goes from 4.6 to 4.0 [2.7, 5.9] (0.994 above).
  Fixing every S/O to 0.15 dex, or every C/O to 0.06, leaves the error of the mean at 0.16-0.17 dex: scatter between planets sets it, so more planets
  shrink it and sharper spectra of the same ones do not.
- Prior art for S/C. No paper found claims it for giants as a group. Single planets: HD 189733b, "low oxygen-to-sulfur and carbon-to-sulfur ratios"
  (arXiv:2407.06163); AF Lep b, S/H 4.7 against C/H 2.9 x solar (arXiv:2608.10068). HR 8799 c, d and e have C/S of 1-3 x stellar (arXiv:2601.08227). WASP-121b has Si/C 3 x
  stellar (arXiv:2606.21855). Theory: pebbles give C/S of 3-20 x solar and planetesimals "nearly Solar" (arXiv:2303.17622), so 4.6 is above both.
  Rock evaporating within 0.3 au can enrich the gas in sulfur, 3-30 x solar (arXiv:2506.16060): a rival to swallowed rock.
- A cross-correlation fit of WASP-39b's G395H transit gives C/O 0.68 +0.10 -0.14 (arXiv:2607.18409) against our 0.39, and (C+O)/H 15 times solar. Reweighting our draws to both lowers its S/C
  from 4.3 to 2.8 [1.7, 4.3] and the ten-planet mean to 4.1 [2.7, 6.2] (0.994). Our own fit at that resolution gives less: "Survey: CO at the detector's own resolution (G395H)".
- Verdict: our C/O may be low by about 2, not established: each tension is mild and the two WASP-80b analyses disagree. It weakens a high mean
  S/C and does not remove it. HD 209458b has no JWST eclipse C/O; ground-based pre-eclipse spectra give below 1e-3 (arXiv:2508.09448).
- arXiv:2611.26548 (20 planets, transit) shows C/S and O/S against temperature, finds no significant trend, gives no mean S/C, and finds C/O to depend strongly on the retrieval.

### Survey: CO at the detector's own resolution (G395H)
- What was tried: the survey's G395H visits fitted at one depth per detector column (44-63 km/s) with free constant gases, one temperature and a grey deck,
  line by line [M, `scratch/native_co/`, pass marks in its `criteria.md`; one seed per fit; provisional while the survey is]. An independent light-curve
  fit, model and sampler repeated WASP-39b, WASP-15b, WASP-96b and the star's lines, and agree. C/O is median [16, 84 %], ln B is CO against no CO:

  | Planet | ln B | C/O | C/O, survey |
  |---|---|---|---|
  | WASP-39b, star's lines ignored | 8.3 | 0.45 [0.27, 0.61] | 0.39 [0.30, 0.49] |
  | WASP-39b, star's lines and the planet's motion included | 8.1 | 0.49 [0.31, 0.64] | |
  | WASP-15b | 2.0 (repeat 2.7) | 0.72 [0.29, 0.92] | 0.55 [0.28, 0.79] |
  | HAT-P-1b | 1.1 | no measurement | 0.28 [0.14, 0.45] |
  | NGTS-2b | 0.3 | no measurement | 0.46 [0.18, 0.77] |
  | WASP-96b | -0.4 | no measurement | 0.40 [0.23, 0.58] |
  | HAT-P-30b | -0.4 | no measurement | 0.18 [0.05, 0.50] |
- Only WASP-39b passes the mark of ln B 5. The other five neither confirm nor contradict the survey's carbon: the CO their survey fits imply is
  allowed in all of them, least in WASP-96b (ln L 1.4 below no CO, repeat about 2).
- The star's own CO lines [M, `star_effect.py`, `star_shift.py`, `star_carry.py`]: a column's or a bin's depth is weighted by the starlight in it, and the star's CO lines sit on the
  planet's, so the planet's CO looks weaker. The survey's forward model leaves this out. The planet's motion through the transit (up to 11 to 19 km/s either way) slides its lines off the star's
  and removes about two thirds of the effect. Mean change of the R = 100 depths over 4.45-5.0 um at log CO -2.5, planet still / moving, ppm: HAT-P-12b -36 / -16, WASP-39b -30 / -11,
  WASP-80b -12 / -7.5, WASP-96b -11.5 / -4, HD 189733b -8 / -3, HAT-P-1b -5.5 / -2, HD 209458b -4 / -1, and under 1 moving on HAT-P-30b, WASP-15b and NGTS-2b. An independent repeat
  on three planets gives -36 / -15, -30 / -10 and -10 / -3 (HAT-P-12b, WASP-39b, HD 189733b).
- What that does to the survey [E: saved draws reweighted, not refitted; where the present fit is newer than its saved spectra, a quadratic fit of the change in ln L carries it over]: C/O
  rises by 7 % on HAT-P-12b, 6 % on HD 189733b, 3 % on HD 209458b, 2 % on WASP-39b and HAT-P-1b, 0.5 % or less on the other four and falls by 2 % on WASP-80b; S/C changes by 7 % at
  most. The ten-planet mean S/C falls by 3 % (4.16 to 4.05 in the same code), and by 6 % if the effect were twice as large. Left out: the change of the star's lines from centre to limb,
  perhaps 10-30 % of the effect, and an error of 100 K in the star's temperature, about 10 %. In the columns WASP-39b's C/O goes from 0.45 to 0.49, at R = 100 from 0.39 to 0.41. With the planet
  held still it would be 0.59 and 0.50, which overstates it.
- The fine lines alone (each column minus the mean of its R = 100 bin), used to reweight the survey's draws, leave every planet's S/C within its error and the ten-planet mean at 4.6
  [M, `combine.py`, star's lines ignored, all carbon taken as CO].
- The method of arXiv:2607.18409, the Brogi & Line likelihood on each exposure of the baseline-divided light curves: ln B 31 (repeat 19) on our reduction. Its errors on the CO signal are 1.4
  (repeat, 160 injections) to 1.6 (analytic) times too small, because all exposures share the noise of the out-of-transit baseline and all columns get one noise size. It
  subtracts each exposure's mean, so the planet's radius is barely measured: two implementations gave a radius of 1.03 and 0.87 against 0.95 from the depths, and C/O 0.61 and 0.29;
  at the depths' radius both give 0.40-0.47. That its published C/O of 0.68 carries the same effects is an inference: its data were not refitted.
  At R = 100 CO is still preferred, by ln B 4.7 (repeat 3.7), where the paper finds 0.2; the cause of that difference is not known.
- Wavelength zero points [M, `pointing.py`]: WASP-15b and HAT-P-30b sit 0.9 and 2.7 columns from their published velocities because the target acquisition used a neighbour star
  whose assumed position was wrong, which left the planet's star 0.09 and 0.28 arcsec off the slit centre along the spectrum. The other four are within 0.02. Harmless at R = 100.
- Verdict: worked for WASP-39b, inconclusive for the other five. It finds no sign that the survey's C/O is wrong by 2. The star's lines make it too low, by 7 % at most.

### Survey: tests of the giants' mean S/C
- Provisional until the WASP-107b refit is in. With the final fits of WASP-80b (S/C 4.3 [2.1, 10.8]) and HD 209458b (1.3 [0.18, 11.4]; 12.4 [1.6, 29] before its larger MIRI
  errors) the ten-planet mean is 4.0 [2.6, 5.9] (0.993), nine without WASP-80b 3.9 [2.35, 6.1] (0.98), nine without HD 209458b 4.2 [2.7, 6.2] (0.99), all 15 1.9 [1.2, 3.0]
  (0.91), 13 without the two SO2-added 2.65 [1.55, 4.1] (0.95), the ten at C/O 0.55 2.4 [1.6, 3.4] (0.97). The lower limit of the S/O prior (0.01 x solar) hardly matters: with the
  likelihood held flat below it the ten-planet mean moves by less than 0.05 and its chance above solar by 0.003 or less. The numbers below are from before these two fits. Pass marks were written before the fits, `scratch/rock_idea/today/criteria.md`. "Giants" are the ten planets above 0.2
  Jupiter masses, a cut chosen after the values were seen. x solar throughout; [M] unless tagged. Quantiles are now read at cell centres, so the mean is 4.6 [3.1,
  6.8].
- With no cut, all 15 give 2.2 [1.4, 3.5] (0.94 above solar) and 3.0 [1.8, 4.7] (0.97) without the two planets added for their SO2 (WASP-107b, GJ 3470b). These are
  the numbers to lead with: the evidence for two groups is weak (ln B 0.8 averaged over the cuts, about 0 without WASP-107b and WASP-166b), and no published reason
  for a cut at 0.2 was found. S/O alone gives the ten 2.6 [1.9, 3.5] (0.985).
- Passed: leaving any one planet out (4.0 to 5.7, all above 0.98); the mass split against 50,000 shuffled masses with the cut scanned (p 0.035 to 0.037); a second
  set of sulfur reactions (mean 4.1, a factor 1.15 lower; under 10 effective draws on five planets, so weak).
- Which gas carries the sulfur: ln L lost when a gas is taken out of the light of the posterior's own draws, nothing refitted (`gastable.py`). HD 189733b H2S 27,
  HAT-P-1b H2S 32, WASP-39b H2S 47 and SO2 28 (one draw), WASP-80b CS2 25. All sulfur gases together: 2 or less on HD 209458b, WASP-15b, WASP-96b (2.3) and NGTS-2b,
  1 to 6 on HAT-P-30b. The last five add width, not evidence. The H2S loss falls to 0.2 (HAT-P-1b) and 4 (HD 189733b) if each instrument also gets a free quadratic
  trend.
- A second model (equilibrium gases with a quench pressure, free H2S scale, free SO2; petitRADTRANS) agrees within 0.5 sigma on six of the seven planets done and
  gives 0.07 [0.02, 0.4] on WASP-80b against 5.0 [2.3, 12.9]. HD 209458b gives 0.44 [0.13, 2.4] against 12 [1.6, 29], 1.2 sigma apart, both with its earlier MIRI errors; the full fit's
  final value is 1.3 [0.18, 11.4]. Cause there: the
  second model keeps H2S to the top. Raising its draws to S/C 12 costs 2.6 in ln L (median), and 0 once H2S is gone above 1 mbar, as photolysis leaves it; S/C 0.5,
  12 and 30 then fit equally well, so this planet hardly constrains S/C. The WASP-80b cause: carbon disulfide, which the second model lacked. Refitted with a free,
  constant CS2 amount and a free pressure above which CH4 is gone, its best ln L rises from 700.2 to 727.3 (the full fit: 726 to 729.5) and its S/C, CS2 counted, to
  9 [4, 21]. Refitted without CS2 it falls back to 702.2; without the CH4 loss it stays at 724.1. So CS2 carries the difference and the CH4 loss adds 3. CS2 is also
  reported in this planet's transit by another team (arXiv:2604.13168, which does not see it in eclipse). The second model's S/C above counts H2S and OCS only.
  Units: its gas table counts O/H from 8.7826 (the shipped preset) and the full fits from Lodders 2020's 8.73, with the same S/H. So S/C x solar is 10**log_s_o x 0.4867 / (C/O), not
  0.549 / (C/O), and O/H x solar is 1.13 times its log_z. Every second-model value here is on that basis; the best ln L quoted at set S/C values keep their physical S/C, relabelled.
- Mean S/C of the second model over the ten giants: 1.6 [0.8, 2.8] (0.74 above solar) as first run, against 4.0 [2.6, 5.9] for the full fits. With WASP-80b's CS2 fit, its
  CS2 counted and each planet divided by its own prior on S/C, 2.8 [1.6, 4.3] (0.95); also without HD 209458b 3.0 [1.8, 4.7] (0.96). So as first run it does not support an
  above-solar mean by itself, and two known gaps in it make most of the difference. Both were found after the disagreement was seen and only those two planets were
  changed, so the corrected values are the weaker evidence. HAT-P-12b gives 1.6 [0.6, 3.6].
- The second model's CS2-counted S/C of WASP-80b is not evidence of extra sulfur [M, `fair_second.py wasp80b_fake1`]. A fake WASP-80b from the full photochemical model at exactly solar S/C
  (O/H 1.4, C/O 0.35 absolute; one noise draw at the real errors) comes back at S/C 6.3 [2.8, 13.8], close to the real planet's 10.6 [4.4, 23], with O/H about 120 x solar, C/O 0.045 and a constant
  CS2 of 6e-4. Its oxygen is wrong by a factor of 80, so its CS2 and carbon are too. The S/C without CS2 is 0.85 [0.22, 4.1]. So neither the 9 [4, 21] nor the 2.8 mean above supports the full fits.
- The same additions (free CS2, CH4 and H2S removed above a free pressure) on every giant [M, `fair_read.py`, 800 effective draws each]: S/C without CS2 counted HD 189733b
  10 [4, 23], HAT-P-30b 2.0 [0.1, 20], NGTS-2b 1.9 [0.1, 22], HD 209458b 1.7 [0.3, 114], WASP-15b 0.27 [0.03, 2.3], WASP-80b 2.5 [0.3, 15], HAT-P-1b 24 [5, 100], WASP-96b 0.83 [0.1, 6.3],
  HAT-P-12b 6.8 [1.6, 34], WASP-39b 9.3 [5.6, 16.5]. Mean of the ten 7.3 [3.3, 16.4], 0.987 above solar, 5.3 to 9.2 and at least 0.96 with any one left out. That meets the mark set
  beforehand (0.95), and so does the control: the three fakes at solar S/C read 0.71 [0.12, 7.0] (HD 189733b), 2.6 [0.25, 47] (HD 209458b) and 0.78 [0.21, 3.7] (WASP-80b), mean 0.87 [0.23, 4.7],
  0.46 above solar; the same three real planets 9 [1.8, 38], 0.91. An independent repeat gives 7.5 [3.3, 17.2] (0.986). Counting the atoms in the model's gases instead, whose prior the free SO2 widens,
  gives 4.8 [2.1, 10.9] (0.963), and 0.90 to 0.98 with one planet left out, so the size is loose. The model does not recover the rest of the fakes' composition: O/H is 3, 6 and 80 times too high and
  C/O 0.045 against 0.35 on WASP-80b, and C/O sits on its lower bound of 0.025 on HD 209458b and WASP-80b. So it checks S/C on average, not planet by planet. With CS2
  counted the version fails its control on WASP-80b: do not quote it. This model shares the assumption that the gases follow chemistry, so it does not answer the constant-gas objection on WASP-39b.
- HD 189733b's eclipse gives C/O 0.52 [0.40, 0.61] from NIRCam alone and 0.21 [0.14, 0.28] with MIRI at 5-8 um. With 5-6 um alone added it is 0.49, with 6-8 um alone
  0.47, and with an offset of their own for each half 0.46 [0.39, 0.53]: the low value comes from the two halves of MIRI, which sit 168 [142, 189] ppm apart from any
  clear-sky model. Adding only that misfit to a fake spectrum of C/O 0.5 returns 0.2. A free temperature profile, a two-temperature dayside, a quartz cloud, extra
  water and SO2 do not remove it. It is not saturation: from the raw reads, the first two reads never saturate and the misfit there is about 285 ppm. The detector
  does act below 5.5 um, where the depth changes by 164 +- 43 ppm between the first two pairs of reads. Detector or planet above 5.5 um is open. Use the NIRCam
  value; it agrees with the published 0.43 +0.06 -0.05 (arXiv:2410.22398), and MIRI's authors state errors underestimated "by a factor of ∼2 − 3" (arXiv:2409.11395).
- Transit and NIRCam eclipse of HD 189733b combined: C/O 0.41, S/C 2.6 [1.3, 4.6] (54 effective draws, below the 200 asked for).
- WASP-80b's eclipse, all NIRCam and MIRI data to 11.9 um (second model, 281 effective draws, stopped early): C/O 0.155 [0.10, 0.21], O/H 6.4 [4.9, 8.6], S/C not constrained. It
  agrees with the transit's 0.20 [0.11, 0.41] and with the 0.14 of arXiv:2511.13483, not with the 0.48 of arXiv:2506.01800. MIRI pulled HD 189733b's value low, so this one stays open
  until a NIRCam-only fit. Transit and eclipse combined: C/O 0.14, S/C 5.6 [3.0, 9.2]. With NIRCam's eclipse of HD 189733b as well, the ten-planet mean is 3.6 [2.4, 5.1] (0.99).
- The full chemistry on both daysides [M, `runs/eclipse/`, NIRCam, `scratch/rock_idea/today/dayside.py`; repeated with separate code]. HD 189733b: S/C 1.1 [0.42, 2.3], C/O 0.56 [0.45, 0.67], O/H 9.4 [6.3, 14]
  (transit 7.4, 0.22, 3.9). WASP-80b: S/C 0.54 [0.07, 3.0], C/O 0.49 [0.30, 0.70], O/H 6.4 [3.2, 17] (transit 4.3, 0.20, 2.0); with MIRI 0.78, 0.61, 6.9, but MIRI fits poorly (chi-square 58 for 27 bins).
  No gap reaches 2 sigma, and both daysides want more carbon and less S/C than the transits. One composition for both sides: S/C 2.6 [1.4, 4.6] and 3.8 [2.1, 7.7], and the ten-giant mean goes from 4.0 to
  3.4 [2.3, 4.7] (0.991), which passes the mark set beforehand (median 2 or more, at least 0.977). With the daysides alone for these two it is 2.5 (0.93). Both WASP-80b fits stopped at the wall budget (1,607 and
  2,661 effective draws of 3,000); the HD 189733b fit finished. These replace the second model's eclipse values above in the average.
  Open: on WASP-80b's dayside the second model gives C/O 0.155 and the full chemistry 0.49; refits of the second model with the full fit's noise terms, one change at a time (`ecl_why80.py`), are not in yet.
- Decided: these two daysides are used in the paper, and two ground-based results are compared in the text, with no new fits: a tentative H2S signal on HD 189733b (arXiv:2603.17574) and a C/O below 1e-3 on
  HD 209458b (arXiv:2508.09448), against 0.07 [0.03, 0.15] here.
- Does the survey's own fit invent sulfur? Undecided [M, `scratch/fakes_full/`, marks in `criteria.md`; averages repeated with separate code before the last round]. 60 fakes a giant at the real errors: 24 with the survey's
  chemistry and 24 with constant gases, both at solar S/C, and 12 with the chemistry at 4 x solar. Each was fitted with the survey's model through an emulator of the spectrum trained on cold solves (four rounds, about 32 GPU hours). Rule:
  7 giants must give back their own real S/C within 0.1 dex through the emulator, with an ln L error of 1 or less. Six did (HD 189733b, NGTS-2b, WASP-15b, HAT-P-1b, WASP-96b, HAT-P-12b).

  | Mean S/C | True | All ten | The six |
  |---|---|---|---|
  | Survey chemistry | 1.0 | 0.94 [0.63, 1.35] | 0.55 [0.28, 1.13] |
  | Constant gases | 1.0 | 0.99 [0.61, 1.61] | 0.89 [0.44, 1.57] |
  | Survey chemistry | 4.0 | 3.2 [2.4, 4.3] | 2.3 [1.5, 3.5] |
  | Real, through the emulator | | 4.7 [3.0, 7.2] | 3.2 [1.5, 6.2] |

  None of 2,000 random ten-giant sets at solar S/C reaches the real mean; of the six, 0.3 and 0.8 %. So there is no sign that the fit invents sulfur on average, and it is not ruled out. By planet the errors are large and go both ways:
  constant-gas fakes of HD 189733b read 4.8 [2.9, 7.2], so its high value rests on the gases following chemistry; solar fakes of WASP-15b and WASP-96b read 0.2 to 0.3, whichever kind made them.
- Carbon: with C/O 0.55 on all ten the mean is 2.7 [1.9, 3.6] (0.986), and with the highest published C/O of each 2.4 (0.97). So above solar holds and the size, 2.4
  to 5, does not.
- WASP-39b against published fits, x Lodders 2020: S/H agrees (17.6 [12.6, 23.5] here; 13 to 30 over the five set-ups of arXiv:2403.04825, 5 to 36 over the eight of
  arXiv:2504.18815), C/H does not (4.0 [3.0, 5.6]; 17 to 28; 7 to 65), so S/C is 4.3 here against 0.6 to 1.5 and 0.1 to 1.7. Constant free gases on our own spectra
  (`scratch/free_fit`, cut off at 2,289 effective draws) give S/H 15.5 [5.4, 30], C/H 12.6 [4.3, 28] and S/C 1.1 [0.4, 3.5].
- Cause of most of that difference: constant free gases do not return the carbon and oxygen of a planet that has the full chemistry's profiles. Fitted to the
  noiseless spectrum of one draw of the full fit (row 112955; `free_fake.py`), they give, against a truth of O/H 5.75, C/H 5.5, S/H 29.6 and S/C 5.4: O/H 38 [23,
  58], C/H 25 [13, 44], S/H 21 [11, 37], S/C 0.83 [0.40, 1.67]. Draws with the true O/H and C/H fit nearly as well (1.3 below the best ln L, few draws), so those two
  are set by the log-uniform priors on each gas; the true S/C fits 6.2 worse, and the best free-gas fit is 7.9 below the true model. One fake; it assumes the full
  chemistry is right.
- The reverse test misses the other way by about the same factor. Truth: the noiseless spectrum of one constant-gas draw that fits WASP-39b (row 476690; `free_truth.py`), S/C 1.11.
  Fitted with the second model, whose gases follow equilibrium chemistry: S/C 4.2 [2.2, 7.7], O/H 43 [28, 63], C/O 0.09 [0.06, 0.125] (283 effective draws, stopped early). The true S/C
  fits 5 worse in ln L, and the best fit misses the fake by chi-square 7.9 over 179 bins. So on one spectrum constant gases give a solar S/C and equilibrium gases about 4, whichever
  made it: WASP-39b's S/C rests on the gases following chemistry. The real spectrum favours the full chemistry (best ln L 1425.7 against 1419.6 for constant gases in the same
  pipeline, ln Z higher by 11, one seed), and gases made by sunlight are not expected to be constant with height [I].
- Cause of that miss: methane [M, `scratch/fakes_full/why_fake39c.py`: least-squares refits with one gas at a time freed from equilibrium, S/C held at 1.11 or free; repeated with separate code]. The fake holds almost none
  (1e-11.4) and equilibrium at its temperature makes visible amounts, so the second model lowers C/O and raises water, with H2S and SO2 3 times too high beside it. With CH4 free the true S/C costs 0.5 in chi-square
  (0.1 in the repeat) instead of 4; with CO2, CO or H2O free it still costs 2.6 to 5.
- Two more constant-gas fakes read by the second model miss the same way [M, `simple.py`]: HD 189733b, true 1.22, reads 4.2 [1.4, 10]; HAT-P-1b, true 1.21, reads 6.1 [1.3, 14].
- Letting H2S and SO2 change once with height does not settle which is right [M, `step.py`, survey pipeline, noiseless WASP-39b fakes, 1500 effective draws each]: H2S may be up to 8 dex
  poorer above one free pressure and SO2 up to 8 dex poorer below it. Prior divided out, the full-chemistry fake (S/C 5.4) reads 20 [2.3, 290] and the constant-gas fake (1.11) reads 60 [2.8, 890].
  Both truths lie inside the 95 % ranges, but both ranges are wider than the factor 10 set beforehand as no information, because sulfur below the step is barely seen. So with sulfur free in height
  a WASP-39b spectrum does not fix S/C by itself, and the chemistry supplies the link [I]. The real spectrum and the other planets were not fitted this way.
- Constant gases against full chemistry on nine of the ten giants [M, `const_mean.py`: the fits of `scratch/free_fit` against the survey's, same spectra; one seed each; HAT-P-12b
  below]. Best ln L, chemistry minus constant: WASP-80b +19.7, WASP-39b +6.0, NGTS-2b +1.8, WASP-15b +0.2, WASP-96b -0.3, HAT-P-30b -1.0, HAT-P-1b -1.4,
  HD 209458b -2.2, HD 189733b -2.4. ln Z: +26.5, +11.0, +2.3, +5.5, +2.5, +1.3, +1.9, -0.7, +4.1, which also carries the eight wide priors of the constant fits. So seven planets do not
  tell the two apart. WASP-80b's gain is mostly its CS2, which the constant list lacks: with a constant CS2 added (`step.py wasp80b const`) the best ln L is 725.3 against 728.5 for chemistry
  and ln Z 701.2 against 707.0. So only WASP-39b still prefers chemistry by more than 5 in best ln L. An independent repeat gives the same differences for the fits without CS2.
- Mean S/C of those nine with constant gases, each over its own prior: 0.8 [0.2, 2.6] x solar without CS2, and 2.4 [0.6, 7.3] (0.74 above solar) once WASP-80b's fit holds CS2 (its S/C is then
  23 [13, 31], with an unlikely 16 % of H2O) [M, `const_mean2.py`; the other eight still lack CS2], against 4.0 [2.35, 6.2] for the full fits of the same nine. Most constant-gas fits hold no
  sulfur measurement (S/C over 2 dex wide on six of nine), so the constant-gas mean is too wide to test the result: it moves between 1.1 and 4.4 when one planet is left out.
- HAT-P-12b's constant-gas fit (CS2 included): S/C 0.8 [0.03, 2.5], best ln L 1404.8 against 1406.5 for chemistry. All ten giants with constant gases: 1.9 [0.6, 5.2] (0.73 above solar), 1.1 to 3.1 with one
  planet left out [M, `const_mean3.py`]. Same verdict: too wide to test the result.
- The second model on WASP-39b (finished) gives S/C 4.4 [2.7, 6.9] with O/H 36 [25, 55] and C/O 0.11 [0.08, 0.16]: the S/C agrees with the full fit's 4.3, the O/H
  (5.8) does not.
- The same model on the published NIRISS and PRISM spectra of WASP-39b (Carter et al. 2024, PRISM above 2 um) gives S/C 0.47 [0.27, 0.75]. Cause: the two bluest PRISM
  bins, 1.979-2.034 and 2.034-2.088 um, which overlap the saturated part of the detector. That paper puts its saturation at "~0.63-2.06 um", says it makes the transit too shallow, and
  cuts below 2 um; the first bin is 330 ppm (11 of its sigma) too shallow for the best model. `profile_sc*.py` refits everything else at each fixed S/C, for one mix of
  spectra at a time. Published NIRISS and PRISM, best S/C, chi-square, and ln L lost at 0.44 and 3.8: all 200 bins 0.44, 505 (0, 12.8); without the two bins 3.8, 343 (6.4, 0);
  without the next two instead 0.44, 497 (0, 12.4); PRISM from 2.2 um 3.8, 337 (8.7, 0); from 2.45 um 3.8, 277 (3.0, 0); from 2.87 um 7 (7.7, 2.7). Other mixes: all of ours 3.8
  (6.4, 0), published NIRISS and G395H 1.8 (1.1, 0.3), our NIRISS with published PRISM 0.44 (0, 15.3). The searches stop in local minima, so differences of a few are not
  meaningful. An independent fit with its own optimiser, at S/C 0.44 and 3.8 only, finds the same: 0.44 is better by 24 in chi-square with all bins, 3.8 by 32 without the four bins at
  2.0-2.2 um. The full fit with PRISM from 2.2 um (`w39prism22.py`, 800 effective draws) gives S/C 3.5 [2.5, 5.3], O/H 51 [34, 80], C/O 0.083 [0.063, 0.110].
  Without a model, the first bin is 3 sigma low against NIRISS. So a cut at 2.1 um, not 2.0, is needed on this spectrum.
- Constant gases on that same published spectrum (`const_second.py`, `const_cs2.py`, 800 effective draws each): S/C 0.13 [0.02, 0.32] with the two bins and 0.78 [0.50, 1.32] without them. So
  the two bins pull S/C down 6 to 7 times under either assumption, and without them constant gases alone return the 0.6 to 1.5 of arXiv:2403.04825 (NIRISS and PRISM above 2 um, gases
  free): its low S/C does not need the bad bins. Both models put the same sulfur in the gas (about 7e-4 by number); the second model holds 5 times less carbon (0.4 % against 1.9 %
  of CO), so the S/C of WASP-39b turns on the CO amount. On the 196 common bins the constant gases fit better, best ln L about 1498.6 against 1489.1, with 3 more parameters; chi-square is 311
  and 330, so neither fits to the quoted errors. The second model is equilibrium chemistry quenched at one height, not the photochemical model, which has not been run on this spectrum. An
  independent repeat agrees with all of these numbers.
- The gas table of the second model is interpolated in C/O between coarse nodes: the atoms counted in its gases give S/C about 12 % higher and C/O about 11 % lower than its parameters say
  [M, the independent repeat, at WASP-39b's values]. The S/C values quoted here are the parameters'.
- Free gases against the full fit on the giants where a sulfur gas is seen, S/C: HAT-P-1b 47 and 12, HD 189733b 3.1 and 7.4, WASP-39b 1.1 and 4.3. No steady shift.
  Full chemistry has the higher ln Z on WASP-39b (by 11), HAT-P-1b (1.9), HAT-P-26b (4.7) and HD 189733b (4.1), one seed each.
- Rock is not shown. Gas enriched by iron sulfide evaporating from drifting grains inside about 0.3 au (arXiv:2506.16060) fits O, C and S about as well as accreted
  rock. Silicon, magnesium or iron beside sulfur would tell them apart. No exoplanet found in the literature has sulfur and any of the three each known to a factor
  of 3: published sulfur is on planets below about 1,400 K, and published gaseous rock elements above about 2,300 K [I, a search, not exhaustive]. Published sodium
  and potassium point both ways: towards rock on HD 189733b, towards vapor on HAT-P-1b, split on WASP-39b.
- Our own fit of potassium, sodium and sulfur on WASP-39b (second model, published NIRISS from 0.63 um and G395H, `w39k.py`, 306 effective draws, stopped early) does not decide it: K/H 7.5
  [1.3, 23], S/H 19 [9, 34], K/S 0.46 [0.07, 1.3] x solar, no useful limit on sodium.
- The sheet of ingredients used for the rock test had rock holding 0.23 of the oxygen; 0.48 is right (Turrini et al. 2021, Table 2). The verdict does not change.

### Survey: does fitting one edge bias carbon or sulfur?
- Provisional until WASP-107b's new fit is in. Equilibrium gases with free S/O, power-law cloud, the survey's priors; limits set before the runs [M,
  `scratch/two_edge/`, `criteria.md`; nautilus, n_eff over 1000, one seed]. Two edges share composition; the morning is 0-700 K cooler with its own cloud.

  | Planet | Fit | C/O | S/C, x solar |
  |---|---|---|---|
  | HD 189733b | one edge | 0.17 [0.06, 0.38] | 8.3 [3.6, 19] |
  | HD 189733b | two edges | 0.20 [0.08, 0.40] | 8.1 [3.3, 18] |
  | HD 209458b | one edge | 0.050 [0.032, 0.088] | 0.57 [0.16, 2.8] |
  | HD 209458b | two edges, average spectrum | 0.051 [0.031, 0.088] | 0.79 [0.18, 4.2] |
  | HD 209458b | two edges, morning and evening spectra, errors correlated | 0.051 [0.032, 0.093] | 0.65 [0.17, 3.7] |
  | HD 209458b | two edges, the same, errors independent | 0.063 [0.033, 0.202] | 12 [0.3, 270] |
  | HD 209458b | one edge, the same, errors independent | 0.177 [0.057, 0.435] | 1.0 [0.1, 12] |
- Verdict: one edge does not bias carbon low (ratio 1.03 on HD 209458b, 1.13 on HD 189733b; the limit was 1.5). The published shift of HD 209458b, 0.12 to
  0.39 (arXiv:2609.16834), is not recovered (0.050 to 0.063).
- The mean of the published morning and evening spectra matches the average spectrum to 1 ppm, where independent errors would give 73 ppm: their errors
  are anticorrelated, and treating them as independent loses precision.
- Fake planets, noiseless, with solar S/O and C/O 0.55, fitted with one edge [M, `fake.py`, `fake2.py`]. S/C read back, x solar: HD 189733b 1.3 [0.6, 2.5]
  when its two edges are alike, 1.3 [0.6, 2.5] when they differ as fitted, 0.4 [0.05, 1.8] when the morning is 500 K cooler; HD 209458b 1.4, 1.4 and 1.0.
  C/O reads 0.41-0.48. Unlike edges do not invent a high S/C or the low C/O; a much cooler morning lowers S/C. Limits: equilibrium gases, and NIRCam wavelengths only.
- The same test for two planets outside the survey's limb cut (300 K), clear evening and cloudy, cooler morning at the published contrasts [M, `scratch/more_giants/fake.py`,
  one seed, pass limit set beforehand: median S/C within a factor 1.5 of the input]. S/C read back over the input: WASP-94A b (449 K apart, 13x solar, NIRISS + G395H) 0.53
  [0.17, 2.0] with unlike edges, 0.89 [0.46, 2.0] with two evening edges; Kepler-12b (664 K, PRISM) 0.43 [0.12, 1.7] and 0.82 [0.22, 1.9]. C/O 0.55 reads 0.06 and 0.07
  with unlike edges, 0.52 and 0.50 with matching ones, and WASP-94A b's metallicity reads 113x solar. Verdict: failed, and the matching-edge controls pass, so the edges are
  the cause: a one-edge fit is not used for either planet.
  These fakes and their read-back S/C share the gas table's units (1.13 times the Lodders 2020 ones used in the table above).

### Survey: corrected posteriors
- Superseded for WASP-96b, TOI-1130b, WASP-15b, HD 189733b, NGTS-2b, WASP-166b, HAT-P-1b, HAT-P-26b and GJ 3470b by "Survey: the fits on the full-rerun spectra".
- A finished run is corrected, not refitted, when it passes the rule in the survey's notes ("What the corrected code and spectra do
  to the runs"): every saved row gets its spectrum again from its saved chemistry with vulcan-forward 0.42.0, and its likelihood
  with the spec's spectra at the time of the correction (the reductions before the full rerun); the row keeps the sampler's weight times the ratio of the two likelihoods, the largest ratios
  Pareto-smoothed. No chemistry is solved again. The run's files stay as they were; the corrected set is a folder of its own
  (`<case>_corrected/run/`, readable by `nautilus_report`'s readers, with `correction.json` in place of the certificate).
- Corrected so far [M; 16/50/84 %; ESS is the effective rows, before and after]. The photolysis grid is the runs' own, 2 nm above
  240 nm; the finer grid, 2 nm from 360 nm, is not in these numbers and moves them by at most 0.1 sigma. The UV cross sections are the
  room-temperature ones (decided by the maintainer). Hot ones would move nine of these planets by at most 0.33 sigma; HAT-P-1b keeps too few rows
  under them to say (the survey's notes, "What the corrected code and spectra do to the runs").

  | Run | O/H, x solar | Total metals, x solar | C/O | S/O, x solar | log10 Kzz | Offset, ppm | Best chi-square / bins | ESS |
  |---|---|---|---|---|---|---|---|---|
  | wasp96b_all (superseded) | 17.3 [10.7, 28.5] | 16.2 [9.9, 26.7] | 0.439 [0.265, 0.600] | 0.52 [0.10, 1.95] | 10.81 [9.45, 11.52] | NRS1 56 [19, 93], NRS2 40 [-14, 98] | 165.1 / 158 | 2797, 2522 |
  | wasp166b_all (superseded) | 66.0 [32.2, 104.3] | 51.4 [25.5, 83.0] | 0.192 [0.120, 0.319] | below 0.29 (95 %) | 10.91 [9.59, 11.61] | G395M 46 [37, 55] | 158.4 / 158 | 2542, 1658 |
  | toi1130b_all (superseded) | 75 [5, 219], unconstrained | 67 [5, 187], unconstrained | below 0.79 (95 %) | 0.31 [0.03, 5.13], unconstrained | 9.91 [8.37, 11.36] | NRS1 -12 [-28, 2], NRS2 9 [-6, 24] | 144.4 / 158 | 2118, 2035 |
  | hd189733b_all (superseded) | 4.86 [3.60, 7.27] | 4.23 [3.10, 6.58] | 0.197 [0.122, 0.298] | 4.49 [2.17, 8.82] | 9.41 [7.86, 11.13] | F444W 69 [54, 85] | 42.7 / 71 | 3815, 2108 |
  | hatp26b_all (superseded) | 30.1 [10.5, 65.5] | 26.7 [10.1, 57.6] | 0.371 [0.212, 0.527] | 0.92 [0.36, 2.94] | 9.93 [8.67, 10.94] | NRS2 -81 [-108, -51] | 67.5 / 60 | 1813, 1190 |
  | wasp15b_all (superseded) | 16.2 [8.4, 39.6] | 16.3 [8.1, 39.9] | 0.558 [0.276, 0.785] | below 3.5 (95 %) | 9.49 [8.20, 11.06] | NRS2 28 [8, 51] | 38.8 / 60 | 2409, 2389 |
  | gj3470b_all (superseded) | 169 [69, 253] | 156 [71, 239]; quote above 25 (95 %) | 0.484 [0.210, 0.762], unconstrained | 0.55 [0.06, 2.49], unconstrained | 10.05 [8.86, 11.33] | F444W -47 [-66, -26] | 43.1 / 71 | 1402, 1135 |
  | hatp30b_all | 2.62 [0.74, 15.8] | 2.36 [0.62, 14.0] | below 0.70 (95 %) | 1.23 [0.07, 10.8], unconstrained | 10.06 [7.95, 11.51] | NRS2 -21 [-80, 20] | 49.0 / 60 | 2227, 2100 |
  | hatp1b_all (superseded) | 3.61 [2.65, 6.81] | 3.34 [2.46, 5.65] | 0.263 [0.123, 0.428], quote below 0.53 (95 %) | 4.16 [0.19, 9.82] | 9.61 [7.54, 11.30] | NRS2 11 [-16, 41] | 44.5 / 60 | 2287, 1900 |
  | ngts2b_all (superseded) | 2.87 [1.41, 5.93] | 2.80 [1.28, 6.10] | 0.400 [0.156, 0.704], unconstrained | 0.80 [0.05, 7.8], unconstrained | 9.27 [7.77, 11.17] | NRS2 -62 [-90, -29] | 66.8 / 60 | 2333, 1976 |
- The best chi-square is the best saved row with its radius and offsets refitted. HD 189733b's fell from 54.0 because its F322W2 and
  F444W errors now hold the detector-column part [I].

### Survey: measured, limit or unconstrained
- One rule for every planet in the figure of our values against published ones, on C/O, total metals and S/O. Take the
  posterior density in the first and last twentieth of the prior range, over its peak (C/O linear, the others in the log).
  - Above 0.25 at neither end: measured, drawn as the median with its 16-84 % range.
  - At one end only: a one-sided 95 % limit, if it rules out at least a third of the prior range.
  - Otherwise unconstrained: the 16-84 % range, dashed, with no median.
- On ten finished runs [M; their corrected values, "Survey: corrected posteriors"; superseded for WASP-96b, TOI-1130b, WASP-15b and HD 189733b by "Survey: the fits on the full-rerun spectra"]:
  - S/O is below x3.5 solar on WASP-15b and below x0.29 on WASP-166b, and unconstrained on TOI-1130b, GJ 3470b,
    HAT-P-30b and NGTS-2b.
  - On TOI-1130b C/O is below 0.79 and total metals are unconstrained. On GJ 3470b total metals are above x25. C/O is
    unconstrained there and on NGTS-2b. C/O is below 0.70 on HAT-P-30b and below 0.53 on HAT-P-1b.
  - The rest is measured. For S/O: WASP-96b x0.52 [0.10, 1.95], HD 189733b x4.5 [2.2, 8.8], HAT-P-26b x0.92 [0.36, 2.94], HAT-P-1b
    x4.2 [0.19, 9.8].
- The cuts are choices. The first six runs' edge densities, as run, are all below 0.17 or above 0.44, so any cut between gives the same
  figure. Two calls are close: WASP-96b's S/O (0.15 at the low end, 0.17 corrected) and TOI-1130b's C/O (rules out 35 % of the prior).

### Survey: the grey-deck fits (withdrawn)
- Eight fits of the second campaign's model, 10 sampled parameters, at vulcan3 `9f75015` and vulcan-forward `f7aca28`,
  each one job with no resume and its report job done: the six planets at retrieval `77382c1` (jobs 127918, 127919,
  128171, 128287, 128573 and 128622: HD 189733b, HD 209458b, WASP-39b, -107b, -96b, -166b), `hd189733b_so_wide` (128959,
  `c2b2ba9`) and `wasp39b_soss` (129226, `d2d26da`; both the same `src/`). Their posterior numbers and every reading
  built on them are withdrawn and are not to be quoted ("Superseded designs", the grey-deck survey fits). The first
  campaign's submissions (retrieval `49badf9`) were stopped before any finished.
- How they ran, kept because it does not rest on the cloud [M, each certificate]. Calls / n_eff / T-P out of window /
  in-window draws rejected / spot-check rows certified cold of 200 / the spot-check's worst shift in sigma: HD 189733b
  104,544 / 5399 / 3.8 % / 5.8 % / 192 / +0.004; its 100x twin 104,544 / 6245 / 3.5 % / 6.0 % / 191 / -0.003; HD 209458b
  178,992 / 5007 / 3.4 % / 5.7 % / 176 / -0.057; WASP-39b 148,896 / 5088 / 3.2 % / 4.9 % / 180 / +0.034; WASP-107b
  302,544 / 5042 / 2.0 % / 7.0 % / 156 / -0.135; WASP-96b 74,448 / 5421 / 4.7 % / 7.3 % / 185 / -0.010; WASP-166b 88,704
  / 5248 / 4.6 % / 6.4 % / 194 / -0.021; `wasp39b_soss` 136,224 / 5031 / 3.8 % / 7.2 % / 8 % of its weight not certified
  / +0.090. Both HD 189733b fits took 66 batches; the 100x twin ran 10.63 h and `wasp39b_soss` 15.4 h of nautilus time.
  Almost every rejection is a cap exit: stalled rows are 0.09 % and 0.17 % of the in-window draws on the two HD 189733b
  fits, and none is non-finite. Only WASP-107b warned (156 of 200 and -0.135 sigma; "Warm starts"); 53 % of the
  in-window draws of its lowest Kzz bin were rejected, and 17 % of HD 209458b's. In the 100x twin the share of rows with
  zero likelihood (out-of-window rows included) is 0.04-0.13 for S/O between 4x and 25x in each of three Kzz ranges
  (below 10^9, to 10^10.5, above) and 0.11-0.36 above 25x. The first cold batch of the six certified 70-72 % of its
  in-window draws (867 of 1229, 729 of 1016, 726 of 1021, 799 of 1130, 742 of 1047 and 725 of 1029, in the job order
  above), against 63-73 % in the pre-launch check ("Design records").
- The cold spot-checks' rejected rows [M, each certificate's spot-check block]: of 100 rows the warm run rejected, 21-39
  certify cold and 7-12 of them have a log L above the posterior's 1 % point (19 on WASP-107b and on `wasp39b_soss`). So
  each warm run rejects some draws that belong in its posterior; the size of the effect on a posterior is not measured.
  The largest warm-cold difference in log L on a posterior row is 12.56 on WASP-39b (median 0.0017), 4.79 on
  `wasp39b_soss`, 1.84 on WASP-107b, 1.52 on HD 209458b and at most 0.25 on the others.
- HSO, which has no opacity table, reached VMR 2.4e-4 (WASP-39b) and 1.4e-4 (`wasp39b_soss`) in the photosphere of those
  fits' re-solved draws [M, the certificates], and 3.3e-4 on `wasp15b_all` (4 % of draws above 1e-4; "Survey:
  wasp15b_all, first run"); it is unchecked on the other sloped-cloud fits, whose report jobs are owed.

## Low-Kzz hole

- conv_gate: the notch came from capped solves failing only in layers 45-50 (4e-7..6e-8 bar), far above the photosphere
  (> 5e-5 bar). Every gate relaxation (pressure mask, cap-exit acceptance, error-norm mask) DROPPED.
- lowkzz_fix (8.3 GPU-h). Root causes [M]: (A) photolysis every 5 ticks triggers stiff transients (100% of reject
  cascades start on a photolysis tick, dt collapses a median 6.9 dex); (B) at lnKzz < -2 and rtol <= 0.05 one near-atol
  cell (atomic S at 1e-9 bar) sets the step while a C2H4/C2H2 drift at ~5e-3 bar needs 19-23k steps; (C) at 62 layers
  two states really exist (see bistable_policy).
- The presolve chain ("Superseded designs"): stage A chemistry-only presolve at rtol 0.2, photolysis every step, cap
  3000, never kept; stage B re-solves every in-window draw at rtol 0.05, photolysis every step, cap 5000, warm from A's
  exit column, and only its VULCAN certificate keeps a draw.
  - Hard set: 263/264 certified vs 99 (production pass 1), 183 (retry), 203 (direct rtol 0.05, cap 15000); error vs
    reference median 0.027, p90 0.25 (retry 0.26 / 1.24).
  - Representative set: 264/264; median 0.008, p90 0.072 (production 0.022 / 0.126).
  - Production path (job 93676, 792 lanes, 2 real batches): in-window rejection 2.5% vs 6.1% (Retry C).
  - Dropped: direct rtol 0.05 (2.8x per batch on this hard set, 4 h faster over a full run, "Runs", v4_nopresolve_test),
    master's adaptive rtol (4.1x), master's photolysis cadence, Ros2 polish start, stage A at rtol 0.1 (1.7-2.2x).
    Flagged: nz 150 certifies 65/66 vs 48/66 at 2.36x per tick; the 2025 network changes none.
- What a capped survey draw does at the cap [M, `scratch/early_stop/` histories: 25 capped of 261 gated solves, six
  planets, nz 111, 10 bar bottom]: over its last 2000 accepted steps t grows by 0.05-0.4 dex (median about 0.1), dt sits
  near 1e-4 t (2e-6 to 4e-4) and 0-77% of trials are rejected (median about 45%); 10 of the 25 also fail the actinic-flux
  term, with aflux_change above 0.1 on 50-100% of those steps. So a capped draw is held at a small dt, not short of model
  time. A WASP-39b survey column solved cold with the error estimate filtered through (I - gamma dt J)^-1 took 4-5x
  larger steps and still ended on the 10000-step cap (longdy 0.43, aflux_change 0.76), against 1698 steps unfiltered
  [M, daw CPU, VULCAN-JAX `scratch/bottleneck/`].
- The capped draws on current code [M, daw CPU, VULCAN-JAX `scratch/fewer_steps/`: 12 of the early-stop rows replayed
  at nz 100 from 100 bar]: 9 now certify; 3 cap. Two low-Kzz stage-2 solves end at longdy 1.0 and 1.8 with under 100
  rejections: layers 80-99 (1e-7 to 1e-8 bar) are nearly pure atomic H, and trace C, O and H2O there (1e-10 to 4e-13 of
  the gas, 0.8-300 cm^-3, above the 0.1 cm^-3 `atol`) set 40-50% of the step sizes at an error ratio of 0.16 of 0.2: they
  are still draining. The step control and the certificate keep VULCAN 2's floors for them (the maintainer decided;
  VULCAN-JAX notes "Decided by the maintainer, not to be re-opened"). The third caps on the actinic-flux term alone,
  with an H2S cell at layer 71 reversing on 67% of steps; under-relaxed photolysis does not change it (VULCAN-JAX notes
  "Approaches tried").
- bistable_policy (3.7 GPU-h): the two low-Kzz states differ by where the photochemical front (1e-7..1e-6 bar) sits, by
  whole grid layers; they merge at 100 (35/40) and 150 (40/40) layers: a 62-layer artifact. 11% of posterior mass has >=
  2 states (none above lnKzz -0.7). Largest |dmu|/sigma median 0.35, p90 1.08, in the SO2 band at 4.0-4.1 um. Start
  policies: warm (status quo, 581 s/batch), cold2 chain 1.77x, eq chain 1.47x, eqd 4.10x; every parameter shift <= 0.06
  sigma, |dlnZ| <= 0.01. Kept: warm start + presolve.

## Grid resolution (resolution_study, 10.4 GPU-h)

- Only SO2/SO change with resolution (VULCAN3 notes); in the spectrum the 4.05 um band moves a median 1.5 sigma per draw
  (62 vs 300 layers); L(300) - L(62) median -2.8. The 67-layer RT grid and the 1e-9 bar top are converged.
- Worst science-parameter error vs the 284-layer reference, in sigma (SE ~0.12-0.20 at nz <= 100): 62: 0.45 (lnZ, c_o);
  75: 0.45; 100: 0.43 (c_o median; 0.26 by mean); 125: 0.28; 150: 0.24; 200: 0.13; 300: 0.07.
- 93269 reweighted to 284 layers (ESS 187): lnR0 -0.58 sigma, Tirr +0.29, c_o +0.19, log10kappa +0.18.
- Moving the bottom to 47 bar changes ~10% of Tint >= 180 K draws, 8% uncertified: not worth it as is.
- v4 and v5 run uniform 100 layers (the maintainer's choice; `nz: 100` in the case's vulcan3 config).
  Lane probe (job 94050): 528 lanes peak 64.4 GiB (cold presolve) of 85.6, 4.78 draws/s; 396 lanes 50.9 GiB, 4.59
  draws/s; 660 compiled at ~79 GiB, never timed.

## Sampler

- Production: the stock nautilus-sampler 1.0.6 package (83b2980), 4 default ReLU networks, no spreading; settings n_live
  1000, n_update n_live/2, f_live 0.03, enlarge_per_dim 1.3, n_batch 3 x lanes, discard_exploration True.
- nautilus_relu_test (surrogates of the real posteriors, n_eff 5000, 8-24 seeds):
  - fork (2 ReLU + 2 SiLU, spread_batch): 124.9k calls, logZ -0.023 +/- 0.016 vs truth.
  - stock 1.0.6, no spreading: 202.0k calls (+62%), logZ -0.001 +/- 0.011.
  - SiLU vs ReLU: same calls (-0.6 +/- 1.2%), logZ, marginals and mode weights.
  - Spreading biases logZ ~0.02 low (SE 0.003): optimistic adaptive-allocation bias (Shin, Ramdas & Rinaldo 2019); it
    also overstates n_eff (reported 5274, true ~1509 in one replay). So 93269's logZ may be ~0.02 low.
- Live points in the field [M, a text search of 73 saved JWST papers, 42 of which state a count; MultiNest,
  dynesty or UltraNest]: 1000 in 27 papers, 2000 in 12, 500 in 8, 400 and 5000 in 6 each, 4000 and 2500 in 2
  each. None states an effective sample size. What their runs give [M, row counts of the 142 MultiNest
  `post_equal_weights` files in the BOWIE-ALIGN Zenodo records 14779026, 15430203, 17092001 and 23244472; eight
  planets, one collaboration]: free chemistry (13-18 columns) 5608-17157 equal-weight samples, median 7364;
  equilibrium chemistry (7-8 columns) 2671-7202, median 3526, 11 of 68 under 3000; BeAR 5681-7474. Sampler
  defaults [M, the installed code]: nautilus `n_eff` 10000, dynesty's dynamic sampler max(10000, ndim^2). So
  `n_eff` 5000 is inside the published range, 3000 at its low edge, and 1000 below every published run found.
- Decided by the maintainer: the survey's final runs stop at `n_eff` 3000, the lowest value inside that range
  (the spec template of the survey's builder). The fifteen specs in `runs/survey/` are built on the survey's own
  reductions and state 3000.
- Why nautilus (stand-in bake-offs on daw CPU, 11-D, exact truths, 5-8 seeds): nautilus |lnZ error| <= 0.03 and
  posterior bias <= 0.01 sd on every stand-in; the production MALA-SMC failed the funnel (|lnZ error| 2.02) and was off
  +0.31..+0.85 on the spectrum stand-ins; pocoMC missed the funnel's width; NUTS found one mode of the bimodal and gives
  no evidence. The settings above came from a real-posterior stand-in (an MLP of log L on 81542's 83,160 points):
  enlarge 1.3 cut the mean error from 0.10-0.14 sd to 0.02-0.08 sd; 1000 live points were the most accurate row.
- smc_mala_ab: SMC + MALA dropped. MALA costs 2.9x an RWM sweep for 3.1x the ESJD; gradient memory caps it at ~300
  lanes; chemistry convergence, not the kernel, drives the cost (36-45% of warm mutation solves hit the cap).
- sampler_options (17-D stand-in of v5 on daw CPU: a 9% narrow second mode, mass piled on the Kzz-like floor, a -inf
  hole, a banana; exact truth; 4 seeds) [M]: stock nautilus at production settings found the mode in 0 of 4 seeds (lnZ
  -0.093 +/- 0.003, the seed spread hid it; 158k calls); with the 2 offset and 3 noise dims integrated out (12-D) in 4
  of 4 (lnZ +0.003 +/- 0.004, means within 0.03 sd; 121k calls). Adaptive-tempered SMC (untuned: fixed move counts, ESS
  0.5) came within +-0.1 in lnZ only with 30-60 moves per stage, at 1.12-3.84M calls (~30x 12-D nautilus), and 4
  independent populations (the 4-GPU recipe) scattered to +0.183 at 12-D: the family is untested, not beaten. Gradient
  moves on a schedule are exact; a warm start inside an MCMC move is not (the likelihood depends on the path).
- Sampler choice (the maintainer decided, with two independent outside surveys): nautilus stays; no gradient sampler. At
  12-D one SMC population already costs ~240k calls before gradients, twice 12-D nautilus's whole run, and an
  evidence-grade SMC needs ~400-500 sequential sweeps, while a GH200 runs ~330 primal or ~100 gradient sweeps a day
  whatever the population size (a sweep is one lane wave). Width (4 GPUs) does not buy depth. A gradient sampler would
  pay above ~25-30 dimensions, on a posterior nautilus fails, or without the evidence.

## Priors and the T-P profile

- evidence_noise_priors (job 92980): evidence stable (cold target 1159.53 +/- 0.02 vs warm 1159.60). NIRISS drove the
  misfit -> per-instrument noise (4581e78). log10gamma lower bound -3 adopted; lnKzz kept at [ln 0.1, ln 1000] (no
  validation solve below).
- Tint prior (tint_prior), v4: uniform 50-600 K (8bc1425; was 100-500). v5 retrieved T at 1 bar instead; the survey
  samples Tint, 100-700 K.
  - Literature: heated-interior estimates 300-360 K (Thorngren+2019 1907.07777, 316-356 K but calibrated above 0.5 MJ;
    Tsai+2023 adopt 358 K; Wilkinson+2024 2410.04470 150-320 K, 297 +9/-17 K with G395H; Komacek & Youdin 2017 ~370 K).
    Cold floor ~55-75 K for 7-9 Gyr (Fortney+2020 2010.00146, extrapolated). Alderson+2023: 100-400 K grids fit equally;
    Kawashima & Min 2021: ~110 K, weak.
  - Why v4's posterior sat near the floor: the window rejected profiles outside [320, 2980] K down to 7 bar. Guillot is
    radiative with one constant kappa: deep T^4 ~ 3/4 Tint^4 kappa P/g. At the preferred kappa (~1 cm2/g) tau(7 bar) ~
    1.6e4, so Tint 358 K gives ~4400 K and Tint ~280 K hits the 2980 K edge; Tsai's GCM with Tint 358 K is ~1600 K at 1
    bar. Tint is a knob for the 1-7 bar temperature, degenerate with kappa (Tint ~ kappa^-1/4), and the pile-up is a
    window / prior-volume effect ("Runs", baseline_v4).
  - Induced prior [M, outside review, 1e6 Guillot draws over the v3/v4 prior box]: 67.58% of draws pass the window;
    Tint's median moves 325 -> 278 K, 16-84% 121-481 K. At 7 bar and kappa 1 cm2/g the deep term alone caps Tint at ~282
    K. Read a Tint posterior against this effective prior, not the uniform one.
  - Fix options: (A) the window only above ~1 bar (lets 4000 K deep layers into the chemistry); (B) T at 1 bar in place
    of Tint: adopted for v5, dropped for the survey ("Design records", second campaign); (C) the review's imposed
    adiabat below a free boundary: dropped unrun ("Design records").
- Earlier prior edges and why they moved: "Superseded designs".

## Rate sensitivities (adjoint_w39b, 5.4 GPU-h)

- Method: VULCAN3 adjoint of log L through the RT for every rate row (~1150) on 21 posterior columns of 93269, tight
  rtol-0.05 solves (`vulcan3.steady_state_grad`: `_adjoint_solve_core`, `steady_state_reaction_sensitivity`). Validated
  against forward-mode jvp on 212 directions: median error 0.57%, signs 100%; directions with > 10% of their sensitivity
  above 1e-6 bar are not trustworthy.
- Ranking, median |dlogL/dln k|: R607 OH+S->H+SO 1.66; J(SO) 1.14; J(SH) 1.03; J(S2) 1.03; R1011 H+S2+M->HS2+M 0.94;
  R875 H+H+M->H2+M 0.90; R37 OH+CO->H+CO2 0.88; R1025 HSO+M->SO+H+M 0.50; then R691 SO+OH->SO2+H 0.18. The spectrum
  tracks the sulfur partitioning feeding SO and H recombination more than the SO2-forming step.
- The data prefer a faster H+S2+M (dlnZ/dln k +0.99 +/- 0.28) and slower SH photolysis (-0.99 +/- 0.30).
- A factor-2 rate error biases mostly the lnR0-lnZ direction (R607: lnR0 +0.92, lnZ -0.52 sigma); c_o moves <= 0.17
  sigma. With factor-2 thermal / 1.5 photolysis uncertainties, sigma_rate/sigma_post: lnZ 0.69, lnR0 1.24, lnKzz 0.42,
  Tirr 0.26, c_o 0.25: rate uncertainty is comparable to the statistical error on metallicity.
- JWST constrains at most two rates (J(SO), R607) to a factor of ~4-5.
- Caveats: 11 random draws; linear factor-2 numbers off up to 0.24 sigma; photolysis sensitivities omit shielding.

## Pipeline speed

- What VULCAN 3.0's step rules cost a survey draw [M, daw CPU, one row per process, `scratch/step_diag/`: 36
  WASP-96b draws of the second campaign's GPU run (30 kept, 6 capped), each solved cold through the production
  two-stage route at the survey settings and with one rule changed]. Without the geometry term 3 of 26 draws more
  certify (capped -> 770, 2850, 3743 steps), 2.2% fewer steps, |dlog L| <= 0.010 on the rest. Without the element-budget
  term nothing moves. With VULCAN 2's zeroing of gas negatives (`nega_cut: -.inf`) 4.0% fewer steps, one draw 2313 ->
  880 steps (494 negativity rejections), one 1321 -> 898, |dlog L| <= 0.011; one capped draw had 4512 negativity
  rejections. Photolysis every 5 steps in place of every step: 22% more steps and 3 fewer certified. Two kept draws
  ended stage 1 with a non-finite column under the survey rules, so their stage 2 had no start: one solves with
  zeroing, one without the geometry term (8 more rows of those workers were not reached). A restart from the draw's own
  converged column takes 121 steps (the `count_min` floor) in 8 of 19 and a median 144.
- The same draws after the two step-rule fixes [M, vulcan3 `f3e82fd` on PYTHONPATH, `scratch/step_diag/compare_fixed.py`;
  33 rows every variant finished]: certified 17 -> 27 (the old rule left 9 kept draws with no physical stage-2 start;
  each certifies now), |dlog L| <= 0.005 against the old code where both certify. The populated-gas rejection costs
  some draws steps against plain zeroing (1883 against 898; 2151 against 880). Geometry refreshed every step
  (`update_frq` 1, the check kept): 29 certified, 22% fewer steps and 13% less CPU time than every 100 steps,
  |dlog L| <= 0.005; without the geometry term 30 certified, |dlog L| <= 0.040; `update_frq` 10 in between. The GPU
  cost of a refresh on every tick is not measured.
- Where a warm run's steps go [M, the first campaign's six `batches.jsonl`, 1.55 M warm solves]: the median solve
  under the cap takes 258-1022 steps (10th percentile 128-280); draws that reach the 5000-step cap and are rejected
  take 14-32% of all steps. The 121-step floor (`count_min` 120) binds 0.1-4.0% of solves, so a floor of 30 would
  save at most 0.5% of the steps. A solve started from its own converged column still takes 121-654 steps (WASP-39b)
  and 121-1577 (HD 209458b) [M, daw CPU, `scratch/warm_cold/path/`]: what sets that floor above 121 is not measured.
- Warm starts on run 90302 (growing anchors): 507 steps per certified warm column against 1,119 cold (the first batch's
  prior draws), 2.21x [M]. The batch time follows the capped columns: a batch with any
  column at the cap runs the full cap, so a tick costs the same whether its lanes are busy or done.
- v4 batch profile (job 94946, batch 3, warm, nz 100, 528 lanes, nsys-jax) [M]: 843 s = presolve 397 + certify 438 +
  nautilus update 8. The GPU is active 95.7% of the chemistry wall and the host waits 813 s in `cuStreamSynchronize`:
  launch cost is not the limit. The 132-lane compaction tails take 370 s at ~3,950 lane-steps/s against ~5,050 at 528.
- v5 batch profile (1 h v5 run, batch 2, 528 lanes, kernels matched to HLO source lines) [M]: of 899 s chemistry GPU
  span, block-Thomas 41%, device copies 10% (the y ring, gone since VULCAN3's deferred ring write: v5 warm batch 848 ->
  768 s, results byte-identical), photolysis ~20%, Jacobian 6%, RHS 4%. Factor waves step at 264 lanes, solve at 396.
- v5 queue replay (that run's four batches, per-draw steps, GH200 ticks) [E]: perfect packing would make the chemistry
  1.22x faster, known-length longest-first 1.14x; capped draws hold 20-37% of a warm batch's accepted steps (64% cold);
  rungs 66/33 1.03x; n_batch 3168 1.10x per draw before its sampler cost; 792 lanes ~5% (memory unmeasured); each batch
  split over 2 / 3 GPUs (stock nautilus `pool` splits a vectorized batch) 1.68x / 2.24x wall for +19% / +34% GPU-hours.
- Survey floors at cap 10000 (WASP-39b survey spec, one GH200, 528 lanes, trajectories of three batches; VULCAN-JAX
  `scratch/speed_gh200/`) [M]: stock warm 0.74-0.75 s/call, cold 1.53 (compile 322 s of it). The tick costs
  T(w) = 17.6 ms + 0.132 ms w; at width 1 the factor and solve latency are about 84% of it. The longest warm lane runs
  18,235-19,058 lane-ticks alone, so the tail alone costs 0.22-0.23 s/call; the cold tail (two stages, 112 rows capped
  in both) 0.44 s/call and the cold bulk at the best per-lane cost 0.77 s/call. Capped lanes take 36-44% of warm and
  55-66% of cold lane-ticks; 82-97% of rejections fail on the step error, the rest on negative densities. So warm
  0.15 and cold 0.5 s/call are out of reach by packing or roundoff changes; they need a faster single-lane tick, fewer
  tail steps, or another start (seeding the cold batch is declined: "Design records"). 792 lanes and rungs down to 64/32 measured 1-3% faster, within
  noise, with 1 certificate flip each in 1538 rows. A two-feature early-stop rule fitted on one batch stops certified
  draws on another at every threshold (warm and cold) and saves at most 0.02 s/call warm.
- The tick on current VULCAN-JAX (same spec and GPU, 528 lanes) [M, VULCAN-JAX notes "Efficiency program"]: 90.2 ms
  at the floors' code, 69.6 ms with the projection, the Pallas column, the reciprocal divides and the in-place gate
  (1.30x). Per call that gives about warm 0.60 and cold 1.25 s (1.07 with the compile cached) [E, from the tick ratio,
  no timed batch]. The remaining headroom per tick is small: perfect fusion of the XLA part caps at 1.29x, clean fused
  designs gave 1.00-1.09x, and the CUDA solve's own at 528 lanes is about 1.15x [E]. The limit is the steps a lane
  takes in sequence, not the cost of a step.
- Seeding the cold first batch (`scratch/seed_cold/`): only batch 1 is cold, so the most any seed can save is the
  excess of batches 1 and 2 over two warm batches, 1.2-6.2% of the first campaign's runs [M, their batch logs] and
  about 0.7-0.9% of a 46 h survey run [E]. A library seed from an earlier run's certified columns took 974 s of chemistry
  against 2345-2383 s cold on the probe's batch (618 certified against 613; 26 lost at the cap, 31 gained) [M]; over
  the 587 rows certified both ways the largest bin difference is median 0.47 ppm, 90% 6.3, max 314 [M, daw RT]. A
  staged batch (a space-filling subset cold, the rest warm from it) costs at least the all-cold batch [replayed], as
  capped rows set the tail of both stages; a step-budgeted subset needs a per-call cap and a second program (a full-run
  A/B under "Design records").
- Sampling-phase fan-out (not built and not tracked: dropped from the todo by the maintainer): after exploration the shells are fixed and each batch is an
  independent draw from one, so N jobs can draw and solve their own batches and a merge pools the per-shell counts
  (nautilus sampler.py: `add_bound` only while exploring, the estimator per shell). Replay of 10 finished NAS runs [E]:
  2 GPUs WASP-39b 64 -> 36 h (1.76x), HD 209458b 1.77x, WASP-107b 1.50x, short runs 1.3-1.5x; 4 GPUs 2.0-2.9x;
  exploration (13-49% of wall time) stays serial. Extra GPU-hours +1-6% [M toy, E real]: worker startup ~6 min and
  allocation on stale data (+1% calls at 2 workers, +6% at 4). Toy: logZ and mode weights match one run. On resume
  nautilus restores its RNG and each bound's cached draws, so each worker must reseed and clear them. Scratch:
  `scratch/multi_gpu/` (laptop and NAS).
- `Anchors.nearest` shortlists with a k-d tree and ranks the shortlist by the exhaustive search's own squared
  distances and tie rule; a shortlist is kept only when every anchor left out is farther than the k-th, so the start
  choice is bit-identical (`test_the_tree_search_is_the_brute_force_search_bit_for_bit`). One 1,584-row batch, 8 keys,
  5,000 duplicated: 5.6 -> 0.12 s at 213,000 anchors, 13.8 -> 0.25 s at 500,000, the GPU idle meanwhile [M, Mac CPU].
- The survey shape on the GH200 (WASP-39b survey spec: `ffi`, grouped RHS, 528 lanes, n_batch 1584, nz 100 from
  100 bar, cap 10000, warm starts) [M, NAS probe jobs]: cold batch 1.53 s per call (compile about 350 s, execution
  1.31 s), warm batch 2 0.81 s and batch 3 0.75 s of execution per call. The v5-era run (cap 5000, 10 bar bottom) took
  0.41 s per warm call: the cap doubled, and the 100 bar bottom adds about 1.5x steps per draw (mean 1868 against 1229).
  Tick time against carry width (ms): 1: 19.4, 8: 20.5, 33: 23.1, 66: 26.1, 132: 32.1, 264: 48.2, 528: 90.2, so a tick
  is mostly latency until about 132 lanes and the cheapest lane-tick is 0.171 ms at 528. Batch 2: 21,923 ticks, 41% of
  lane slots busy, 1.33 lane-ticks per accepted step; at perfect packing and the 528-lane cost it would take 0.51 s per
  call (batch 3 0.43), and 0.39 / 0.32 / 0.26 s at caps 5000 / 3000 / 2000 [E, replay].
- The compile cache: the evaluators embedded the 14 k-tables as constants, so the compiled program (2.89 GB on the
  GH200, 2.76 GB on CPU) passed protobuf's 2 GB limit and was never written to the persistent cache: every run
  recompiled. With the tables passed as an argument (vulcan-forward 0.39.0, `rt.jit`) the cache entry is 61 MB (44.5 MB
  on CPU) and the RT is bitwise; the GH200 compile itself takes as long (318 s against 321 s) [M].
- Lane layout is a roundoff-class change [M, GH200, 20 warm jobs of 200-3000 steps, one code state]: the same width
  twice is bitwise; width 1 against 33 against 528 leaves 4-5 of 20 step counts equal (median |d acc| 18-27), every
  certificate the same, and moves the depth by a median 0.009-0.012 ppm (max 2.6 ppm), the same as a pure roundoff
  patch of the step (5/20 equal, median 16.5, 0.020 ppm, max 2.8 ppm). Widths 1 and 33 compile to other programs:
  at the queue's own widths, a full warm batch (1538 rows) at 396 lanes against 528 keeps 1530 rows bitwise and every
  certificate; ordering the batch by Kzz keeps 1487 bitwise and flips 1 certificate; the entry-table projection keeps
  none bitwise and flips 16 one way and 18 the other [M, GH200, `scratch/speed_gh200/flip_cmp.py` in VULCAN-JAX]. Any
  bit change reaches the convergence scale (median about 2% in some cell): the evidence behind the rule that a
  lane-count change is a target change.
- T-P-invalid draws take no chemistry step and no RT from baseline v4 (the maintainer's choice; manifest_version 4).
  32.4% of the box prior is out of window [M, outside review]; the saving sits in the exploration phase and the first
  batches (the shells hold far fewer [I]). Not bitwise for the kept draws: fewer jobs on the lane queue shift the shared
  tick cadence. `batches.jsonl` records acc 0 for those rows.

## Warm starts

First campaign, six warm runs (1000 live points, cap 5000, one GH200) and their cold re-solves of 1000 weighted
posterior rows; second campaign, two cold runs stopped after 12.7 h (2000 live points, cap 10000).

- Cost [M, the runs' logs]. Warm: 7,300-11,400 likelihood calls per hour (WASP-107b lowest), a batch of 1584 in
  500-650 s. Cold: 2,000-2,200 calls per hour, a batch in 2,400-3,500 s. A cold batch is two queue runs
  (`chem_solve_cold_diag_batch`: the baseline composition from equilibrium, then the draw's composition from that
  column), each under the cap, and the logged step count is the second's [I, from the code]; the cap was also 10000
  against 5000. The second campaign's cold runs were at 14 bounds and n_eff 1-3 after 24-27 thousand calls.
- Calls a run needs [M, nautilus's status lines]. Exploration ended at 36, 59, 51, 103, 52 and 82 thousand calls
  (WASP-96b, HD 189733b, WASP-166b, WASP-107b, HD 209458b, WASP-39b; 22-37 bounds). After it n_eff grew in proportion
  to the calls: 9.3, 13.6, 20.1, 43.0, 74.1 and 100.3 calls per effective sample. Wall time to n_eff 5000: 9.0, 11.1,
  16.5, 43.7 and 43.1 h, and WASP-39b 46.1 h to n_eff 3,692 (about 66 h to 5000, over two jobs). To n_eff 3000 at
  those rates [E]: 7, 9, 12, 32, 28 and 39 h. The second campaign's priors, cloud and data may move the calls: not
  measured.
- What the 0.1 sigma gate measured [M, `scratch/warm_cold/decompose.py` on the five saved re-solves]. The cold
  re-solve (cap 5000) lost 4.3-8.6% of the rows (43-86 of 1000). Worst median shift, then the shift from the lost
  rows alone and from the change in log L alone: WASP-39b -0.104 / -0.111 / +0.002 (log10 kappa; lnKzz +0.093),
  HD 209458b +0.113 / +0.111 / +0.001 (lnKzz), WASP-107b +0.066 / +0.061 / +0.011, WASP-166b -0.041 / -0.041 / -0.002,
  WASP-96b -0.036 / -0.036 / 0.000. Over the rows certified both ways the median |L_cold - L_warm| is 0.0002-0.007;
  |dL| above 0.5 in 0, 0, 1, 7 and 44 rows (WASP-107b, largest 3.2). The lost rows sit low in Kzz on WASP-39b and
  HD 209458b (-1.3 sigma). So the gate's failures were the rows the cold re-solve lost, not a change in log L.
- The lost rows are real [M, daw CPU, `fast`, one row per process, the first campaign's specs at cap 30000]: of 19
  distinct lost draws (10 rows each of WASP-39b and HD 209458b) 17 certify cold, at the warm run's log L (median
  difference +0.005 and -0.001, largest 0.065); two do not certify by 30000. Two control rows per planet reproduce the
  GPU cold log L to 0.008. Not separated: whether the cap, the batch or the GPU solver lost them.
- A warm solve that certifies gives the cold answer [M, daw CPU, `fast`, one row per process, cap 30000,
  `scratch/warm_cold/path/`]: 12 posterior draws each of WASP-39b and HD 209458b solved cold, then warm from the
  nearest, the median and the farthest of the other draws' cold columns (unit-cube distance 0.17-1.46). 63 of 72 warm
  solves certify, with |L_warm - L_cold| median 0.0009 and 0.0001, 90% 0.017 and 0.018, largest 0.022 and 0.142. Warm
  takes 1.1-1.5 times the cold solve's second-stage steps from the nearest column and 2.1-2.7 times from the others;
  5 certify only past 5000 steps, where the cold solve took at most 1573.
- A warm start can fail where the draw is good [M]. 9 of the 36 WASP-39b starts end at 0 steps, not finite: the
  composition guess from the other draw's column has a repair factor that is not positive, and the engine then fills
  the column with NaN (vulcan-forward `_chem_model._physical_start`) [I, the code]. The runs did the same: in the last
  12 chunks of the WASP-39b and HD 209458b runs every "stalled" row took 0 steps, 522 and 896 of 19,008 calls (2.7%
  and 4.7%); over each whole run the stalled class is 1.9-4.6% of the calls and the exhausted class 2.2-6.7%. Of 24
  such rows solved cold alone (10 stalled and 2 exhausted per planet, `scratch/warm_cold/rejected/`), 21 certify, 20
  of them within 5000 steps, and 8 at a log L inside the posterior's own range (above its 1% point). So a warm run
  rejected draws a cold solve keeps, and a re-solve of the run's posterior rows cannot see it.
- What solving again cold, inside the batch, every row a warm solve would reject costs [M, one GH200, WASP-96b at the
  second campaign's settings, the first five batches]: a cold batch 1,959 s; four warm batches 1,733, 1,474, 1,523 and
  1,491 s, of which the cold re-solve of 254-294 rows took 812, 776, 839 and 829 s (+88%, +111%, +123% and +125% on the
  rest of the batch); it kept 450 of 1,099 rows. The time follows the slowest row, which runs to the cap in both stages,
  not the row count [I]. At the first campaign's rates a doubled batch time leaves WASP-107b, HD 209458b and WASP-39b
  near n_eff 1,500, 2,300 and 1,400 at 46 h [E].
- The two warm rejection classes, first campaign [M, each run's `rejected/` logs]: every run has both in every phase.
  Of the in-window draws of the sampling phase, the step-zero class is 2.2-4.9% and the exhausted class 2.2-7.3%
  (exploration: 1.8-4.2% and 2.7-6.9%); a batch holds 60-146 such rows, 23-76 of them step-zero; no other class
  occurs. So a re-solve in the sampling phase alone pays the same per batch, on 68-88% of the slow planets' calls.
  The step-zero draws sit low in Kzz (mean unit-cube lnKzz 0.23-0.29 against 0.64-0.77 for the kept draws, three runs).
- What the rejected draws cost the posterior [E, `scratch/warm_cold/cheap_patches/posterior_effect.py`]: a warm
  solve's outcome depends on the eight chemistry and T-P parameters alone, so each kept draw of the sampling phase is
  weighted by 1 / (1 - r), r the share of its 100 nearest in-window draws (those eight coordinates) that the warm
  solve rejected. A sensitivity estimate, not a bound: it takes every such draw to certify cold (17 of 20 and 4 of 4
  did), and it misses a region that kept no draw (the weights stand for 0.65-0.93 of the rejected draws). Worst
  shift of a 16th,
  50th or 84th percentile, both classes / step-zero alone / exhausted alone, in sigma: WASP-96b 0.14 / 0.12 / 0.03,
  HD 189733b 0.93 / 0.59 / 0.19, WASP-166b 0.18 / 0.16 / 0.04, WASP-107b 0.07 / 0.05 / 0.02, HD 209458b 0.15 / 0.09 /
  0.04, WASP-39b 0.43 / 0.32 / 0.06; the lower edge of lnKzz except WASP-39b (the cloud opacity) and HD 209458b (the
  lnKzz median). lnZ, c_o and s_o move by 0.10 sigma or less in every run, and the lnKzz median by 0.15 or less.
  Deleting kept draws at the same local rates and recovering them, the estimate is within 0.04 sigma
  of the true shift (0.48 against 0.50, 0.16 against 0.20, 0.33 against 0.33). The run's cold re-solve of posterior
  rows cannot see any of this.
- A step-zero failure belongs to the pair of draw and column [M]. Path test (`scratch/warm_cold/path/`, WASP-39b):
  the 9 failed starts are 7 posterior draws, each of which certified from another draw's column; 3 low-Kzz columns
  gave all 9. The cost test's own draws, the engine's guess and repair applied with no solve
  (`scratch/warm_cold/anchor_check/`, three warm batches): 6.0-6.8% of the in-window draws have no physical start
  from the nearest column (a finite guess with a negative density in 72-84% of them, a repair factor at or below
  zero in 10-23%, the rest not finite); 97-98% of those have one from one of the 4 nearest columns (78-86% from the
  second), at a median 1.12 times the nearest distance. 30 such draws solved on daw CPU (`fast`, one row per
  process, cap 5000): from the nearest column all 30 stop at step zero; from the first physical column 25 certify
  (338-4,819 steps, median 1,137) and 5 run out of steps; cold alone 25 of 30 certify. Over the 23 certified both
  ways |L_warm - L_cold| has median 0.001 and is above 0.05 in 4 (0.08, 0.17, 0.28, 0.58). Two draws certify warm
  where the cold solve stops at step zero, and two certify cold where the warm solve runs out of steps. Built:
  `make_loglike` starts a warm solve from the nearest of `WARM_START_TRIES` columns whose repaired start is physical
  (`Anchors.nearest_physical`, the engine's `warm_start_ok`); the cold re-solve inside the batch is for frozen rows
  only, as before. Run on the GPU: the next entry.
- The rejected draws solved cold, measured [M, one GH200 each, the first campaign's tree and cap;
  `scratch/warm_cold/deferred/`]: every sampling-phase draw the warm run rejected, put back at nautilus's own weight
  (its shell's volume over the shell's point count, times the cold likelihood). HD 189733b: 1,711 of 3,678 certify
  (step-zero 61%, exhausted 34%) and hold 2.5% of the corrected posterior. WASP-96b: 1,912 of 3,966 (77%, 34%), 7.0%.
  WASP-39b, 26,928 of 28,275 in random order (the job's 16 h ran out): 64% (76%, 48%), 6.7%. Worst shift of a 16th, 50th
  or 84th percentile, both classes / step-zero alone / exhausted alone, in sigma: HD 189733b 0.52 / 0.43 / 0.08 (lnKzz,
  16th); WASP-96b 0.29 / 0.27 / 0.04 (lnKzz, 16th); WASP-39b 0.40 / 0.30 / 0.05 (the cloud opacity, 16th; resampled
  spread 0.08 / 0.08 / 0.035; lnKzz 0.14 at the 16th). lnZ, c_o and s_o move by 0.07 or less. The posterior's effective
  size goes from 5,373 to 5,218, 5,341 to 4,028 and 5,008 to 5,037. So the estimate above had the class and the place
  right and the size within a factor of two, and the exhausted class alone stays under the 0.1 sigma gate. A CPU sample
  of 246 of HD 189733b's draws (daw, `fast`) gave 0.84 +- 0.28. The cold solve of 1,584 such draws takes 47-56 min (part
  times, the step cap 5000): 2.1-2.3 h for the two short runs, about 16 h for all of WASP-39b's (measured: 17 parts in
  16 h).
- The start from the nearest physical anchor on the GPU [M, one GH200, WASP-96b at the second campaign's settings, 2.5
  h]: a cold batch 1,656 s, then 11 warm batches of 577-756 s. 1,077 of 17,424 warm rows took another anchor than the
  nearest, 7 had no physical start among the 8 tried, and those 7 are the only rows that ended at step zero. 158 rows
  per warm batch ran out of steps (10% of the in-window rows). The cost test's warm batches, the same case and settings
  on another node, took 643-921 s before their cold re-solve (its cold batch 1,959 s against 1,656 s here: the two nodes
  differ by about 15%). Rebuilt from the saved anchors with the tracked code, the run's own start choice moves the same
  1,084 rows the tally counts.
- A moved start gives the cold answer [M, one GH200; `scratch/warm_cold/anchor_check/moved_compare.py`]: the 1,084 rows
  of the starting-column test that took another anchor than the nearest (890 the second, 147 the third, 46 further, 7
  none) and 883 unmoved kept rows, solved cold alone at cap 5000. Kept both ways: 710 moved, 818 control. |L_warm -
  L_cold| median 0.0016 and 0.0005, 90% 0.074 and 0.036, above 1 in 9 (1.3%) and 13 (1.6%) rows; the largest are on
  unmoved rows (989.6, 117.2), so a rare warm-against-cold split predates the change. The cold solve is not the
  reference either: of the rows the warm run kept and the cold solve lost, 69 and 14 ended cold at step zero and 104 and
  51 at the cap, at a warm log L like the others'.
- Decided by the maintainer: the survey runs warm, 1000 live points, cap 10000 and n_eff 3000 ("Sampler"; the first
  campaign ran at cap 5000 and n_eff 5000), one job per planet ("HPC (NAS GH200) and daw", Queues); a
  run the wall budget stops once every shell is sampled again after exploration writes the posterior it has (`finished:
  false`), which at the first campaign's rates is WASP-39b near n_eff 3,700. A warm solve starts from the nearest anchor
  whose start is physical. The maintainer replaced the post-run warm-against-cold check (`e2e_check.py warmcold`, which
  a report needed before it would run) with checks inside every warm run, so that no user has to run a check after it: a
  guard on the tally (warm rows with no physical start) and a cold spot-check at the run's end of up to 100 warm rows
  rejected at the step cap and posterior rows that fill the rest of one batch (1484 at `n_batch` 1584; never fewer
  than 200) (`warm_checks`; `docs/method.md` "Warm starts"). The maintainer decided that a check that does not pass
  is a loud stop, then an investigation, never a flag in a report: a guard past its limit, or a spot-check that
  crashed, passed a limit or was skipped by a finished run, ends the run, and its report, with an error once their
  files are written. A run the governor stopped is resumed anyway and its resume makes the check, so a check it had
  no time for is only recorded; a finished run's resume only makes the check, with the whole wall budget. Two
  survey runs made before this rule would have stopped on it: `wasp39b_soss_powerlaw` (lnR0 16th percentile -0.116 sigma
  against 0.1) and `wasp39b_all` (both limits); `hd189733b_all` passed (C/O 84th percentile -0.009). The maintainer first kept
  the 0.1 sigma limit on the percentile shift after seeing the -0.116, then replaced the statistic on an outside review: the check now
  judges the largest shift of the reweighted mean of a chemistry parameter (lnZ, c_o, lnKzz, s_o) at 0.125 sigma,
  and reports the percentile shift and the reweighting's effective-sample share. The largest of 3 x n_dim
  percentile shifts is mostly noise: a percentile of weighted points jumps to the next point when one row gains
  weight. On the `wasp39b_all` posterior with its 200 measured cold-warm differences drawn at random (1484 rows
  a trial, lost rows included, 3000 trials), the percentile statistic passes 0.1 in only 22 % of trials with no
  bias; the mean statistic passes 0.125 in 98.6 % and fails in 93 % of trials with a 0.2 sigma tilt in s_o (at
  0.1: 95.3 % and 99 %) [M, the survey folder's
  `records/retrieval_method_checks/pre_final_review/mean_shift_sim.py`; the review's own simulation gave 99.1 %
  and 94 %]. With 8 % of the rows lost at random, so that the 15 % guard does not fire, and tilts of both signs
  [M, the same script]: 1.0 % false alarms; a 0.2 sigma tilt in s_o fails 95-100 % of trials, a 0.1 sigma tilt
  15-33 %, so a bias of 0.1 sigma mostly passes (an outside review of the change measured a -0.1 sigma tilt that
  moved the mean by -0.114 sigma and the 16th percentile of s_o by -0.170 sigma, 9.4 % in the S/O bound). Judging
  s_o's own percentiles at 0.15 as well would find 34-55 % of the 0.1 sigma tilts at 3.8 % false alarms; it is not
  adopted. The same review found that one row with a large gain can carry the comparison while the means
  stay under the limit, so the check also fails when the reweighting keeps less than 10 % of the certified rows
  as effective rows (`SPOT_CHECK_MIN_ESS_FRAC`); in the bias-free trials that share was 0.45 at the median and
  0.31 at the 1 % point [M]. The null assumes the differences do not depend on the parameters, and rests on one
  planet's rows. On those 152 certified rows the mean statistic is +0.145 sigma (lnZ), inside the noise of 152
  rows [M].
  The rows went from 200 to a full batch because at 200 rows one
  two-state row failed `wasp39b_all` ("Runs"): with a full batch the shift's own noise is under the limit, so a run that still
  fails it very probably has a warm-against-cold bias (1 % false alarms, above). The saved `wasp39b_all` posterior
  passes the mean shift in two full batches and fails the lost-rows limit in both ("Runs"); two batches give the
  same shifts to 0.02 sigma, so the check stays at one batch. Each solved row is
  saved (`spot_check_rows.npz`), so a failed check can be traced without a second job. The check's cost is
  estimated as the run's first cold batch (2035 s on `wasp39b_all`): its 300 rows took 1183 s, 1000 posterior rows
  on the same 528 lanes took 2301 s [M], so a full batch is about 2850 s [E] and can pass the estimate, inside
  `SPOT_CHECK_END_MARGIN_S`. `nautilus_report` on a run made before these rules ends with the same error if
  its summary holds a warning, a guard since dropped included. The report carries both
  checks; the cold re-solve's 30000-step cap and its effective-sample-size gate went with the check. The
  maintainer then dropped a second guard, warm step-cap rejections against cold: a warm run's cold rows are its first
  batches, drawn from the whole prior, and its warm rows sit near the posterior, so it compared prior with posterior
  [I]; the spot-check's cold solve of rejected warm rows asks the same on matched draws. The spot-check's shift is taken
  over the posterior rows certified cold alone, with the same weights on both sides, and the rows that do not certify
  cold are counted apart with their weight share: at weight 0 they re-created the lost-row shift above ("What the 0.1
  sigma gate measured"). The maintainer decided a 15 % limit on that share (`SPOT_CHECK_LOST_WARN_FRAC`): past it the
  shift rests on few rows, and the check fails. The first campaign's cold re-solve at cap 5000 lost 4.3-8.6 % of the
  posterior rows, and 15 % is about 3 sigma of the 200-draw binomial noise above the worst [E]. A column frozen at
  `dt_min` in the spot-check counts as a row that does not certify, and is counted, instead of failing the check.
  The maintainer then decided that a row counts as lost only after a second cold solve of the lost rows at a higher
  step cap, with the 15 % limit unchanged: on `wasp39b_all` 19-21 % of the rows did not certify at the run's cap
  ("Runs", job 141996), and of the 19 rows the first campaign's cold re-solve at cap 5000 lost on WASP-39b and
  HD 209458b, 17 certify at cap 30000, solved one per process on CPU, so the cap is not separated from the batch and
  the GPU solver (the "lost rows are real" entry above). Built (`warm_checks`, `chunks.cold_log_l_at_cap`): the
  posterior rows lost at the run's cap, frozen ones included, are solved cold again at `SPOT_CHECK_SECOND_CAP_FACTOR`
  (3) times the case's `count_max` and at the looser floor of the next entry, on a second build in the run's process from the run's
  copy of its vulcan3 config with those two keys alone changed (`spot_check_vulcan_cfg.yaml`), given the run's own observations; nothing is built
  when no row was lost. The factor gives 30000 at the survey's cap of 10000, the cap of the rechecks above; those runs
  were at cap 5000, so they did not measure how many rows lost at 10000 certify by 30000 (17 of 51 on
  `hd189733b_all`, "Runs", jobs 143998 and 144271). The second build must be the
  run's in all but the cap and the floor: before it, the run's case files and its config copy are checked against its manifest
  (`provenance.check_case_file`), and the second config must parse to that copy with those two keys alone changed;
  after it, the config it loaded must have the sha256 checked, its cap must be the one asked for, and its target
  manifest must equal the run's but for the config's name, path and sha256 (those three keys alone, so a key added
  under `case_inputs.config` later is compared); a difference refuses the check, naming the keys. The code state stays
  in, since it binds the data packaged under a repository's `src/` (vulcan3's network, NASA9 and cross sections),
  which the second build reads again; on a checkout edited while the run ran it refuses: the smoke case's two builds
  on CPU differed in `code.vulcan-forward.src_diff` alone beyond the config, with that repository being edited [M,
  `scratch/cold_check/identity_build.py`]. Each check first removes an earlier attempt's
  rows file and second config, and writes the rows of its first solve before the second build, so a crash there leaves
  them. Every posterior row's weight and parameters must be finite: they all enter the posterior's sd, a zero-weight
  row too, and a NaN sd would drop its parameter from the judged ones unseen. A row certified in the second solve
  joins the reweighted comparison with its second cold log L: the 15 % limit exists because the shift then rests on
  few rows, and the lost rows are not a random subset (low Kzz). This is a choice of the population the shift and
  effective-sample gates judge, not only of the lost count: in a constructed 200-row sample with 10 % lost at the first
  cap, the mean shift over the first-cap rows fails at 0.129 sigma and passes at 0.116 sigma once the lost rows are
  rescued at the run's log L [I, an outside review's construction]. A rescued row's log L comes from another build and
  batch, and a cold solve is not the same number in two batches (the cap 5000 and 10000 entry below: median 0.004, up
  to 0.955), so that scatter enters the shift as any row's does [I]. The record keeps both counts
  (`second_rows_sent`, `second_rows_certified`) and each row's second log L, so the shift without the rescued rows can
  be recomputed. Cost [E]: 3 times the run's first cold batch per batch of rows, since a batch lasts as long as its
  slowest row and these rows ran to the cap; on `wasp39b_all` about 6100 s. The one second-cap batch measured, the
  45 min WASP-107b 200-row job at cap 30000, build and compile included (job 131536, below), is another planet and
  load, so whether the estimate errs high or low is not measured. The second build adds a compile (318-350 s on a
  GH200, "Pipeline speed") and a second copy of the opacity tables in GPU memory, not measured. Both solves must fit
  before the first starts (the second as if every posterior row were lost), and the second must fit again after the
  first, each against what is left after the time the check has spent. The check must end `SPOT_CHECK_END_MARGIN_S` (30 min) before the
  job's wall, which is `JOB_HEADROOM_S` past the governor. On `wasp39b_all` (first cold batch 2035 s [M]) the first gate needs about
  8141 s; with the saved full batches' first solves of 3349 and 3263 s [M], the second gate needs about 9455 s [E].
  The maintainer closed the question of keeping both gates.
  The headroom is 4 h (the maintainer decided), cut from 8 h, so a job samples 4 h longer. On the survey's 12 checked runs both solves took
  2569-7774 s, longest on `hd209458b_all` with 420 rows solved again, against estimates of 7757-9226 s; WASP-107b's first batch asks for the
  longest estimate, 9409 s. The runs ended at most about 760 s past their governor (nautilus stops only between batches) [M, `spot_check.json`,
  `batches.jsonl`, run.log]. At 2 h (1 h for the check) a run had to end 98 min before its governor. The posterior is written before the check, and the
  resume of a finished run makes the check alone: `toi1130b_all`'s second job took 76 min [M]. A run that still skips
  (a slower planet) records the skip; an unfinished run's resume makes the check, while a finished run that skips
  ends with the error and needs a resume, which makes the check with the whole wall budget [I]. The
  WASP-96b cold twin (`runs/survey/wasp96b_cold.yaml`, one comparison of the whole posterior run both ways) is dropped.
  The draws a warm run rejects at the step cap are a stated limit, not solved cold per run beyond the spot-check's
  sample: in three first-campaign runs, solved cold and put back, they moved no 16th, 50th or 84th percentile by more
  than 0.08 sigma and the lower Kzz edge by 0.07 dex at most (log10 Kzz at 1 mbar; they lie at 10^10-10^11, inside the
  posterior), against 0.20-0.37 dex for the step-zero draws the start choice removes
  (`scratch/warm_cold/deferred/kzz_values.py`).
- The spot-check's second solve takes `atol` 1e4 cm^-3 (`SPOT_CHECK_SECOND_ATOL`) in place of the case's 0.1 (the
  maintainer decided). At 0.1 the check of `hd209458b_all`, a run stopped by the governor, failed: 19.3 % of the weight was lost
  (287 of 1484 rows; 420 sent to the second solve, 133 certified), against at most 5.3 % on the eleven finished runs [M,
  `spot_check.json`]. Cause: at Kzz near 1e7 cm^2/s trace gases near the photochemical front hold a cold start at tiny
  steps, so it meets the cap far from steady state. Carried on at the looser floor, 12 such cold columns came to within
  0.32 in ln L of the run's own columns, so the run's columns hold [M]. Tested cold on daw's GPU at cap 30000 against
  the run's own columns, on rows that the first solve had lost [M]: 100 of 102 certify on `hd209458b_all` (mean ln L difference
  -0.09, largest 0.90; no trend toward low Kzz), 38 of 38 on `hatp1b_all` (+0.05, 0.65), 18 of 18 on `wasp15b_all`
  (+0.01, 0.17). The check on `hd209458b_all` would lose about 1 % with a judged shift near 0.03 sigma [E, resampled from
  the 102 rows]. The floor stays out of the first solve and of the run: of 18 `hd209458b_all` rows that certify at 0.1,
  4 moved by 1.1 to 2.5 in ln L at 1e4 [M]. Rows rescued by the second solve join the judged shift and can dilute a
  shift of the others, so read the shift over the first solve's rows alone beside it (`log_l_cold` and
  `log_l_cold_second` are apart in `spot_check_rows.npz`). A checkpoint made before this change refuses `--resume`, since the constant
  is part of the target. Record: the survey folder's `records/retrieval_method_checks/starts/hd209458b_end_check/`.
- WASP-107b's spot-check rows solved cold at a 30000-step cap [M, NAS job 131536, one GH200, 45 min;
  `scratch/w107b_recheck/`, the run's code and spec with `count_max` 30000]. The survey run (job 128287) warned twice:
  44 of its 200 spot-check rows did not certify cold at 5000 (limit 15 %), and the 156 that did moved lnZ's 16th
  percentile by -0.135 sigma (limit 0.1). The same 200 rows (`default_rng(seed + 3)`, as `warm_checks`; the row with the
  spot-check's largest |dL| gives 1.83811805 against its 1.83811804), solved cold in one batch: 191 certify. The 9 that
  do not have warm log L inside that withdrawn fit's posterior (495.6-502.9; its 1 % point 493.5). Over the 191, |L_cold
  - L_run| has median 0.007 and is above 0.5 in 7 rows; reweighted by the cold likelihood the worst shift of a 16th,
  50th or 84th percentile is +0.071 sigma (log10 gamma, 84th); lnZ's 16th moves -0.002. One row (lnKzz -3.36) certifies
  cold at 2623 steps with log L 634 below the run's (L_run 503.7). The step counts do not predict a smaller cap: 173
  rows certify within 5000 steps here against the spot-check's 156, and that row is not among the 156, since their
  largest |dL| was 1.84. Over the 173 the lnZ 16th-percentile shift is -0.042, not -0.135. A batch at a lower cap
  differs in more than its cutoff [I: the first stage also stops at the cap; the lane queue refills in another order].
- The same 200 rows solved cold at 5000 and at 10000 [M, NAS jobs 131726 and 131727, one GH200 each, 52 min; the
  recheck's code, with `count_max` alone changed; `scratch/w107b_recheck/cap5000`, `cap10000`, `analyse_cap.py`].
  At 5000: 155 certify (the spot-check: 156), 22.5 % lost, past the 15 % limit; the worst reweighted shift is +0.078
  sigma (log10 kappa, 50th) and lnZ's 16th percentile moves -0.051, so this batch repeats the spot-check's count
  and not its -0.135. At 10000: 182 certify, 9.0 % lost, worst shift -0.076 sigma (log10 P_deck, 84th), lnZ's 16th
  -0.011: neither limit is passed. The 18 lost rows have warm log L 497.6-503.7, inside the posterior. In the
  10000 batch 177 rows certify within 5000 steps, against 155 in the 5000 batch, and 5 more by 9318. The 155 rows
  certified in both batches differ in cold log L by a median of 0.004, by over 0.1 in 6 rows and by 0.955 at most,
  and 45 of them take the same number of steps: a cold solve of one row is not the same number in two batches, so
  a 200-row shift carries that scatter. Not measured: the same cap twice, which would separate the cap from the
  batch.
- Nearest-certified start against cold on random rows of an early exploration batch [M, WASP-39b survey spec, daw
  CPU, `fast`, 41 of 48 held-out rows certified both ways, Gaussian log L at the spec's observations, not the run's
  nuisance-integrated one; `scratch/ml_start/`]: |dlogL| median 1.25, p90 45, max 255, above 10 in 8 rows; max-bin
  depth difference median 0.31 ppm, max 69. The four rows at 39-69 ppm are two certified states each: a restart of
  either column recertifies in 120-2100 steps and moves its depth by 0.01-0.31 ppm. They differ in the H/H2 and H2O
  front at 1e-6 bar (lnKzz 3.4 and 2.6, 0.8-2.8 dex) or in CH4, S and C2H6 at 1e-4 to 1e-3 bar (lnKzz -0.7 and -3.3,
  3-8 dex); species named by network order [I]. They are two steady states, not a slow drift [M, daw CPU,
  `scratch/two_state/`]: each column continued at its own theta for 8,000-10,000 more accepted steps (7-25x its model
  time, to 1e8-4e10 s) recertifies and moves at most 0.02 dex in any cell above 1e-8 of the gas, and the largest gap
  between the pair stays 4.66, 2.80, 0.80 and 8.38 dex; the depth gap stays 38.8, 54.0, 69.4 and 54.1 ppm (each column's
  depth moves 0.01-0.19 ppm). Which state a draw gets depends on its start. Among the 8 rows with cold log L above -3000: median 0.23, max 1.49. Not
  like-for-like with the posterior-weighted figures above; a comparison on posterior-like rows is not done.

## HPC (NAS GH200) and daw

- `PROJECT_ROOT` is the parent of the submission directory (`tools/run_nas.pbs`); an entry-point change needs the
  bootstrap again. Rsync a run home, excluding `anchors/` and, unless the conditioning map needs it, the checkpoint.
- Queues: the GH200 queues (`gpu_long` 120 h, `gpu_normal` 24 h, `gpu_devel` 2 h) are served by `pbs05a` and take jobs
  only from `cghfe01`/`cghfe02`; `cfe` answers `Unknown queue`; `qsub -q gpu_long@pbs05a` is rejected; `submit.py`
  submits to `gpu_long` unless `--queue gpu_normal` is given; survey planets go one per job on `gpu_normal` with a
  20 h governor (the maintainer decided: no idle GPU in a shared job), but HAT-P-12b and
  WASP-107b on `gpu_long`, as their files say. The 15 were started together on 2026-12-24. At 16:34 PT on 2026-12-25 twelve had
  finished, HD 209458b and HAT-P-30b among them after a restart each. HD 209458b and WASP-39b had reached their time limits and were restarted automatically (09:31, from 1426 effective samples; 09:47, from 1).
  HAT-P-30b was restarted at 10:33, from 1331. HAT-P-12b finished in its first job at 04:35 on 2026-12-26 (37.8 h of sampling, 3038 effective samples). WASP-107b finished in its first job (38.8 h, 3155) and WASP-39b in its second (18.8 h more, 3005), both by 05:57.
  A run its governor stops before n_eff 3000 is resumed on `gpu_normal`, at most twice, once its checkpoint, anchors,
  nuisance files and tally are copied; a run that crashed, failed its end check or needs `gpu_long` again waits for the
  maintainer (decided). Each spec's header gives its command. A `gpu_normal` job asks for 24 h and a
  `gpu_long` one for at most 72 h, a 68 h governor (the maintainer decided; `submit.py` refuses more). Limits [M, `qstat -Qf` and `pbsnodes -a` on a front end]:
  `gpu_long` runs 2 jobs per user and 8 in all, with at most 8 nodes in a job; `gpu_normal` shows no per-user run limit
  and takes 100 nodes in a job; `gpu_devel` takes 2 queued jobs per user and 2 nodes. Every GH200 node holds one GPU and
  72 cores (804 nodes), so a job's GPUs are its nodes, and a node is charged whole whatever the request names [I, the
  NAS guide "PBS on Cabeus"]. So one user's most is 16 GPUs: two jobs of 8 nodes. Login: SSH passthrough to
  `cghfe02` through the sfe proxy (`ProxyCommand ssh sfe ssh-proxy %h`; the public key registered with `ssh-key-init`
  on the sfe and in the front end's `authorized_keys`; the NAS guide "Setting Up SSH Passthrough"), one sfe passcode a
  day; cghfe01 has at times been unreachable from the sfe.
- A job of several runs (`submit.py <specs> --nodes N`, N 1 unless given and at most 8; the maintainer asked for it):
  each node makes one run at a time, the i-th spec on node i modulo N in the order given, and the wall is the longest
  node's sum of each governor plus the headroom. `run_nas.pbs` starts itself once per run with that run's spec, digest
  and output directory, so every run has the single run's preflight, log and checks; a failed run does not stop the
  next, and the job fails if one failed. The job's own PBS log holds two lines per run and what the launch reports. A
  node whose runs end early stays idle and charged until the job ends. On one node the script starts the runs itself; on
  several it starts them through `ssh` to each node of `$PBS_NODEFILE`. Covered by `tests/test_run_spec.py` with a
  stand-in for `ssh`. What the launch needs of a node holds [M, NAS job 137198, a two-node `gpu_long` probe, 10 s]: `ssh
  -o BatchMode=yes` from the job reaches each of its nodes, its own included; a login shell there has `module`; and
  `nvidia-smi` there lists the node's GH200. The login prints the site banner and a conda warning on stderr, which the
  job's log carries once per run. Not yet run: a job of several runs itself, and whether `qdel` stops the runs on the
  other nodes. The NAS guide's own GH200 example starts work on a second node with `mpiexec --machinefile`, which needs
  an MPI module in the job.
- A `qsub` from the repo root without `-o` drops its PBS log (`<name>.o<id>`) at the root, which `.gitignore` does not
  cover: the checkout reads dirty, a certificate written then records it, and a resume watcher that requires a clean
  checkout stops. Pass `-o` with a path under a gitignored directory (`scratch/`, `output/`).
- A `cloud_model: mie` run also needs its condensate table in `data/aerosol/`: build it on the front end with
  `python3 -m vulcan_forward.fetch_aerosol --species <the spec's mie_species> --ln-sigma <its mie_ln_sigma>` (one
  0.2 MB download and about 100 s of CPU a species).
- Data is not in git: seed `data/opacity_cache/` (CIA) and `data/exomolop/`. Fetch the k-tables on the front end with
  `python3 -m vulcan_forward.fetch_exomolop --molecules <the spec's molecules>` (`module load python3`,
  `VULCAN_FORWARD_DATA` and `PYTHONPATH` set to the repo data and vulcan-forward/src); scp from home ran at 140 KB/s.
  Other files: `scp -r` through the sfe proxy. `unset https_proxy http_proxy` for git on the front end.
- Pinning a node (`-l select=...:host=<node>`): pick one with no `queue` in `pbsnodes`; a node assigned to another queue
  (`queue = app_test`) gives "Can Never Run". A node failing every start (exit -16, "job held, too many failed attempts
  to run" after 21 tries; cgh11n04) holds the job: `qdel` and resubmit pinned. Node cgh10n04 has a broken GPU.
- nvcc is the shared `/nasa/arm/software/cuda/bin/nvcc` (`run_nas.pbs`); `/usr/local/cuda-12.6` exists on the front ends
  and cgh14n19, not on cgh23n15 [M], and both print the same build, so the kernel stamp does not move. The kernel test
  rebuilds its two converged states (`gpu_kernel_test.pbs`): older networks' states failed on array shapes [M].
- cghfe01 can lose its route to the internet while cghfe02 keeps it; both share the home folder, so tools installed in `~/.local` from cghfe02 serve both.
- Env `pyt2_8_gh`, caches under `/nobackup/$USER/.vulcan`; jobs are read-only on the env (a per-job `pip install --user
  -e` raced, 64961). The bootstrap installs `exogibbs==0.6.0` with `--no-deps` (its `pyfastchem` fails on aarch64).
- Profiling (not part of `run_nas.pbs`: a profiling branch there would change `XLA_FLAGS` after the runtime export,
  which `export_runtime` refuses). One batch by hand on a GH200 node in the job's environment: nsys first on PATH (a
  one-file bin dir linking `/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys`; cuda-12.6's nsys wrapper
  is not on the nodes), `VULCAN_PROFILE_BATCH=k` (`batch_profiler.BatchProfiler`: cudaProfilerStart before likelihood
  batch k; 3 is a fresh run's first steady warm batch), `JAX_TRACEBACK_IN_LOCATIONS_LIMIT=10` (nsys-jax sets -1 only
  when unset, which changes the programs), then `nsys-jax --trace=cuda,nvtx,osrt --sample=cpu --cpuctxsw=process-tree
  --capture-range=cudaProfilerApi --capture-range-end=stop -f --output=<dir>/profile -- python -u -m
  retrieval_framework.run_nautilus <spec>`. XLA dump flags (`--xla_dump_to=<dir> --xla_dump_hlo_as_text=true
  --xla_dump_hlo_as_proto=false`) go in a throwaway spec's `runtime.xla_flags`, with a fresh
  `JAX_COMPILATION_CACHE_DIR`. nsys-jax is a python3.12 venv at `$VULCAN_SCRATCH/tools/nsysjax_venv` (`pip install
  "git+https://github.com/NVIDIA/JAX-Toolbox.git@f9d55b6#subdirectory=.github/container/nsys_jax"`); it exits 1 when
  only its source-file gathering failed (the archive is complete then). Lessons: nsys masks the exit code (64604), a
  full trace hits the 100 GiB cap after ~340 s (66476), a windowed nsys can orphan the app with its 90% preallocation
  (78814), ncu's lock file cannot live on the /nobackup TMPDIR (80076). The `.nsys-rep` is written to nsys-jax's
  `${TMPDIR}/tmp*/` when the window stops, the zip only at exit (94946); the front end exports it
  (`.../target-linux-sbsa-armv8/nsys export --type sqlite`: 43 s for 14.6 M events). In that trace the RT pass shows 0.5
  s of kernels in 37 s while the host waits on the stream (kernels inside CUDA-graph conditional bodies not traced per
  node, probably [I]), and CUPTI's device-to-device byte counts are unphysical (238 MB per 66 us copy): use copy
  durations, not bytes. Match kernels to HLO by the sqlite's `demangledName`.
- daw lane benchmark [M, GPU 0 RTX 6000 Ada; `fast` solver; the v4 config (nz 100, the presolve program at rtol 0.2);
  150 accepted steps per lane, no refill, compaction off, compile excluded]: 142 lanes 459 accepted lane-steps/s, 11.4
  GiB peak; 284 lanes 522, 23.4 GiB; 426 lanes 464, 33.4 GiB (274.6, 477.3 and 787.8 ms per tick). 568 lanes projected
  at 44.6 GiB against the 42.8 GiB pool, not run. A fixed per-call cost of ~58 ms per lane is unprofiled. CPU, one lane
  single-threaded: 57.3 ms per accepted step, so 32 such processes give ~559 lane-steps/s [E], about the GPU's best.
- CPU cores [M, daw]: a process that imports scipy before the engine (`run_nautilus` does, through nautilus) starts
  scipy's OpenBLAS with one thread per visible core; the solver's LU and triangular solves use them, and they busy-wait
  between calls. Alone the run is faster (two smoke draws 70.8 s on 8 cores against 105 s with one thread on 4; a
  job-path warm chunk 6.9 against 12.3 min). Sharing cores it collapses: two such solves on 8 cores did not finish in
  490 s (104 and 227 s with one thread), and a job-path run sharing 2 of 12 cores took 55 min for a warm chunk.
  `OPENBLAS_THREAD_TIMEOUT` 4 costs 145 s alone. Pin a CPU run to unshared cores or start it with `OMP_NUM_THREADS=1`;
  the tests set one thread, except in the job-path test's job; `run_nautilus` logs a chunk `constants.SLOW_CHUNK_FACTOR`
  times slower than the run's best (CPU only, never a stop).
- daw batched run (`fast`, no nvcc, so the lanes are `cold_lanes`): a copy of `wasp39_test1.yaml` with `runtime:
  {solver: fast, xla_flags: null}` and `config: {cold_lanes: 284}`, with `XLA_PYTHON_CLIENT_PREALLOCATE=true` in the shell
  (the lane count is in the target, so it is its own run). At 284 lanes the v4 ladder's 264 and 132 rungs stay active;
  their effect at that width is unmeasured.

## Evidence behind the rules

One entry per CLAUDE.md rule; "no measurement" marks one that rests on a maintainer decision or on design alone.

Sampler and policy
- Stock nautilus, warm by default, evidence claims cold: "Sampler"; warm vs cold on 93269's posterior rows ("Runs",
  postrun_93269) and the bistable_policy start policies ("Low-Kzz hole"). The warm default is the maintainer's decision.
- One chemistry program (rtol 0.05, cap 5000): the full-run A/B ("Runs", v4_nopresolve_test) and the maintainer's
  decision ("Design records", the chemistry program); the presolve chain's hard-set numbers: "Low-Kzz hole".
- Certifying cap 5000: job 64575 (192 draws) 27.1% uncertified at 5000, 12.5% at 12000 (p50 2525, p75 5420); 40000 steps
  rescued 0/4 (failure_diag); stage B at 8000 rescues 1 of 9 prior-edge hard lanes for ~+11% chemistry; 384 warm
  nautilus solves replayed on CPU: "Approaches tried". Caps of 3e4 / 1e4 gave open-ended init tails (64073, 64163); 29%
  stayed censored at 20000.
- Config keys enter the target digest (`provenance.TARGET_FREE_KEYS` lists the exceptions): no measurement. The manifest
  (`manifest_version` 14) binds what CLAUDE.md's run-target rule lists (not every bound solver variable moves results:
  design) and the sha256 of the case's vulcan3 config, of the atm and stellar-flux files it names and of the
  boundary-flux and start-column files (`top_BC_flux_file`, `bot_BC_flux_file`, `vul_ini`) when vulcan3 reads them
  (`provenance.case_inputs`; a path-style case, the survey's, lives outside every tree the code state binds), and the
  exogibbs release among the versions; it records each repository's `dirty` without hashing it. Every path in it is
  relative to the repo root, so the same trees under another root are the same target. vulcan3's code state binds the packaged network, NASA9 folder
  and abundance preset. Each field, changed alone, moves the digest (`tests/test_provenance.py`).
- Quote from the weighted points: `nautilus_posterior.npz`'s `samples` come from `sampler.posterior(equal_weight=True)`
  (`run_nautilus.main`), which draws about sum(w)/max(w) samples (256 for 90302) [M].
- Report from the certificate. Runs use one seed (the maintainer decided), and nautilus 1.0.6 gives no logZ error, so a
  run's logZ is quoted as one seed's; the stock sampler's seed spread on the surrogates is in "Sampler"
  (nautilus_relu_test).

Convergence and the chemistry map
- VULCAN's own criteria: every gate relaxation dropped (conv_gate). `yconv_cri` 1e-3 costs thousands of steps for no
  gain. `conv_step` 300 cut cold steps 4484 -> 2885 but certified a state 0.072 dex away (7x the tolerance). yconv_min
  0.1 / 0.03 / 0.01 certify 8 / 7 / 4 of 16 draws; worst depth slop at 0.1 13.4 ppm (0.19 sigma). Every shipped config
  exits on the LOOSE branch (W39b longdy 0.099 against yconv_min 0.1): quote the realised longdy, not the criterion.
- `dt_max = 1e11 s`: master's default (1e17) lets Ros2 dt balloon to ~1e16 at high Kzz; the cap converges them (64523,
  draw d19: > 11000 -> 986 steps); any cap in [1e9, 1e12] changes only tightness (truth solve bitwise at 4275 steps).
- Final-stage gate and equilibrium seed: the old max(stage 1, stage 2) count rejected 5 of 9 certified columns; from the
  seed, a draw censored from the baseline start certifies (stage 1 8012, stage 2 3126; upstream 8103).
- One certificate for every likelihood entry point: job 65200 died with 16/864 proposals finite in L, non-finite in the
  gradient under an accept-count-only gate; a constant "healthy" ConvDiag left the gradient path ungated for two weeks.
- Chemistry f64: rate constants span ~50 dex.
- T-P reject, never clip: clipping into [300, 3000] K gave silently wrong finite-likelihood states.
- Elemental map only: the retired masks map leaked ~0.6% of H per e-fold of Z; the elemental map gives d ln(X/H)/d lnZ =
  +1.0000 for O, C, N, S, 0.0000 for He.
- `prior_c_o` above C/O = 1 (the survey's upper edge is 1.20, the maintainer decided): the engine adds a carbon
  increase as CH4 (vulcan-forward 0.41.0, its notes "Cold start, abundance map, carbon repair"), so the old ceiling
  (the fixed-O rescale's b_z > 0, +0.566 on the 10x-solar column) and `build_retrieval_forward`'s refusal of a prior
  that reached it are gone. Measured on 24 prior draws per planet, each solved at C/O 0.1 to 1.5 [M,
  `scratch/co_wide/`]: of the draws a one-stage cold solve certifies at C/O 0.55, it certifies 65/71 at 0.95, 58/70
  at 1.05 and 52/70 at 1.20 (WASP-39b, HD 209458b, WASP-107b, WASP-15b pooled; the losses are step-cap exits, mostly
  at low Kzz), so rejections thin the prior near 1.2 by about a quarter. The stage-2 step from the C/O 0.55 column
  certifies 26 of 28 rows at 1.20 (HD 209458b, WASP-107b) in a median 1117 steps against 1190 for the one-stage cold
  solve, so the two-stage cold solve costs 1.7 times a one-stage one there. Between certified columns at C/O 0.1 to
  1.5 a warm start is physical on 2004 of 2010 pairs. Two HD 209458b draws, at 158 and 253 times solar metallicity,
  certify on different columns from the two starts (above 0.1 mbar; 20 to 39 ppm in the binned spectrum on the one
  measured); the old step differs from cold on the same draw (7 to 39 ppm), so this is start dependence of the
  certificate, which the run's cold spot-check judges ("Warm starts"). Its size [M]: on 19 HD 209458b pairs at 120
  to 300 times solar and C/O 1.05 or 1.20 with both starts certified, the binned spectra differ by at most 5.6 ppm
  (0.24 sigma of the data, median error 23 ppm; one pair), under 1 ppm on the other 18; the finished WASP-15b run's
  own spot-check (1484 posterior rows, C/O 0.026 to 0.70) certifies 1473 cold, with median |d logL| 0.002, 1.2% of
  rows above 0.5 and no posterior mean moved by more than 0.003 sigma. The production cold path
  (`validation/e2e_check.py`, `solo_cpu`) at C/O 1.0 to 1.2 [M]: 17 of 24 random WASP-107b prior draws certify (6 of
  the 7 lost have ln Kzz below -2), against 23 of 24 WASP-15b draws at C/O 0.60 to 0.70; on the designed low-Kzz
  corner draws 0 of 17 (WASP-107b) and 7 of 16 (HD 209458b) certify, all cap exits. The HAT-P-26b run's own
  spot-check (1484 rows): 1471 certified cold, median |d logL| 0.003, no mean moved by more than 0.005 sigma. A
  WASP-15b run on a GH200 with the 1.20 edge and C2H4, stopped after three batches [M]: of the solved draws 83.1%,
  90.9% and 92.7% certify (cold, warm, warm) against 82.0%, 91.3% and 92.7% for the same batches at the 0.70 edge,
  in 1937, 1446 and 1396 s against 1922, 1196 and 1537 s; in the cold batch 107 of 119 solved draws at C/O 1.0 to
  1.2 certify, against 81 to 82% in the ranges below. Opacity leave-one-out on certified WASP-39b
  columns at C/O 1.05 and 1.20, clear sky (18 columns, largest binned change in ppm, median / max): CH4 1365-1421 /
  1723, C2H2 184-537 / 1871, HCN 87-96 / 386, C2H4 27-58 / 268 (the maximum near 9.9 um; up to 49 below 5.3 um), so
  C2H4 joined the survey's molecules (+5% spectrum time, +0.5 GB on one CPU thread). C6H6 and C2H6 reach 1e-3 and
  3e-4 in the photosphere at C/O >= 0.9 and have no table. The chemistry holds no graphite, which at a bulk C/O of
  1.2 would keep the gas at 1.00-1.08 at 1 mbar and 1000-1400 K (Tsai et al. 2017; Moses et al. 2013): a posterior
  above 1 is reported only as carbon-rich (the maintainer decided).
- The positional chemistry block `[lnZ, c_o, lnKzz, <extras>]`: no measurement (a dropped entry mislabels it).

Opacity and the RT
- Correlated-k only: sampled line-by-line at nu_pts 1652-13216 stayed 667-857 ppm rms from the reference with a 1.30x
  feature contrast while adjacent rungs agreed to 719-798 ppm.
- FD vs AD, on vulcan-forward before 0.42.0: central FD disagreed with the jvp at ~1e-2 in directions that reshuffled the
  g-ordering in `ckd.overlap` (lnKzz 1.7e-3, Tirr 2.8e-3 end-to-end; lnR0 / cloud 9e-8), whose node reading jumped at an
  order exchange. Transmission has not used that mixture since 0.42.0 (vulcan-forward notes "Opacity: correlated-k on
  ExoMolOP"); the end-to-end numbers are not remeasured. `jax.jvp` and `jax.vjp` agree to 1.6e-16, `_interp_logk`
  FD-checks to 1e-10. Compare two AD routes by max|dg|
  / max|g|: dL/dc_o is ~2500x smaller than the dominant components.
- `art_nlayer = 67`: at 60 the Jacobian gate failed (1.345% > 1%); at 67 1.02 ppm / 0.933%. Model top 1e-9 bar: 1e-8 vs
  1e-9 14.65 ppm (FAIL), 1e-9 vs 1e-10 1.14 ppm.

Lanes and batching
- Lane width: a one-block-per-SM kernel runs the primal 1.69x faster at 132 lanes than at 144 (one wave against two,
  79666); the ffi one-buffer kernel keeps 3 blocks per SM; the 100-layer probe fits 528 lanes (94050). `cold_lanes` is
  the number of lanes that run, under every solver: the WASP-39b and survey bases state 528 (the former code multiplied
  a stated 176 by 3 under `ffi`, so their runs are unchanged). `validation/opacity_leave_one_out.py` builds from the
  spec: on those bases it now runs 528 lanes where it ran 176 [I, code]. `posterior_forward_check.py` and
  `nautilus_report` rebuild from config.json, which recorded 528 (the archived v5 config.json [M]).
- One route per config, regenerate across a lane change: a refilled draw enters at the tick its lane was freed at, so
  its column moves at the convergence scale (CPU A/B: one of 4 draws flipped certification; the refilled row
  moved |dlogL| 1.02e-3). Every batch through `_chem_batch_route`, no per-row vmap of solves: the photolysis and geometry
  cadences follow the loop tick the batch shares (design, no measurement).

Evidence semantics and condensation
- `logZ_box` depends on the solver settings (no measurement). No T-P-window-corrected evidence field: "Approaches tried".
- Inference with condensation is refused by default: whether condensing columns certify, and how they depend on their
  start, is untested. The gates read `use_condense` alone (a `run_inference` flag they also read let
  `run_inference=False` pass them while nautilus still sampled, so it was removed). Gradients matter only to a gradient
  sampler: through the pinned state the pinned-species tangent is order-unity wrong (0.91 relative, FD ~ 1/dT);
  the gas + condensate reservoir matches to 18-22% on aarch64 and misses the 35% gate on x86 (rel. 0.407, xfail there).

HPC
- `module load cuda` in a JAX process breaks the compile (78981, 80074) and hides the pip CUDA plugin.
- Command buffers on: the 1.9x primal gain (~255 -> 132 ms per step) compared XLA's default set with the WHILE set
  (78991 vs 78995), not off with on; with no flag jaxlib 0.6.2 keeps the default set, so off needs the empty value.
- ugrep honours `.gitignore`: it once hid 16 of 86 engine imports.
- The GPU validation set at the maintainer's call, the full tier before production: the maintainer's decisions.
- Kept names (`runs/w39b_smc_retrieval`, `smc_rt_chunk`): no measurement; `nautilus_report` rebuilds a run's Config from
  its `config.json`.

## Design records

- Shared noise (the maintainer decided, for every survey planet): a spec's `obs_correlation` names the correlation matrix of the bins'
  errors, after Holmberg & Madhusudhan 2023 (MNRAS 524, 377, section 6.3). The survey's spec builder measures it from light-curve
  residuals; its reasons, tests and numbers are in the survey's notes.md "Error matrix from the light-curve residuals". Here the matrix is
  zero between groups, an inflation scales it whole, and it enters the target digest, so a checkpoint of independent bins is not resumed.
  All 15 files name their matrix. An independent review with its own code
  found the marginal likelihood equal to a brute-force integral to 7e-7 and the matrices of 14 cases equal to its own to 5e-7 [M].
  Known limit: `validation/e2e_check.py` still sums its `D_sigma` over independent bins, up to 1.42 times too small on HD 209458b [M,
  the review]; its log L gate uses the run's likelihood.
- The maintainer decided: capped draws get neither an early-stop rule nor a lower cap. A lower cap would drop
  posterior draws: at batches 2-4 of the GH200 probe checkpoint, 45-55% of the draws that certify after step 2000,
  3000 or 5000 score above the next bound's threshold (nautilus's `shell_log_l_min`), some near the batch's best (log L
  834-920) [M]. A stop rule saves little and is not safe: the best two-feature rule fitted on warm batch 2 (N
  500-5000) stops no certified draw there but 1-4 on batch 3 at every N, and saves at most 0.020 s/call (0.009 on
  batch 3), since the other capped lanes still run to the cap [M]. Evidence: "Pipeline speed" (the survey floors),
  "Ideas not adopted" (abort doomed lanes), "Low-Kzz hole".
- The maintainer decided: a cold batch is not seeded from the certified columns of another batch, because the
  likelihood would then depend on the evaluation order across batches. The gain is at most about 1% of a survey run,
  since only batch 1 is cold ("Pipeline speed", the seeding line). The GH200 bench of the budgeted and baseline-column
  arms (NAS job 139765) ran out of memory in its RT step before any result and is not rerun.
- The maintainer decided: the target digest keeps the kernel release. `provenance._versions` records
  `platform.platform()` (kernel release and glibc), so a chained `--resume` on a node with another kernel, or after a
  reboot that changes it, is refused (`run_nautilus._check_resume`; `tests/test_run_nautilus.py`). The kernel release
  does not move the likelihood; the CPU architecture can ("Approaches tried", the platform-dependent jvp). Whether the
  NAS nodes differ in kernel between chained jobs is not measured.
- The maintainer decided: a run whose code state git cannot give (git missing, an unsafe directory, a timeout) is not
  refused; its certificate carries a caveat for the unknown state. `provenance._repo_states` records that repository
  as None and the target digest then binds no code for it, so two chained jobs that both lack git resume against each
  other across a solver change. A refusal would stop a production run at its start on a node with a broken git.
- The maintainer decided: a run holds an exclusive lock on its directory for its whole life. `run_nautilus.main` takes
  a non-blocking `fcntl.flock` on `run.lock` (`run_setup.lock_run_dir`) after `check_run_dir` and before its first
  write (`run.log`). A second launch on the same directory (two direct launches of one spec, a hand-run `run_nas.pbs`,
  two submits inside qsub's latency, one spec given twice to a multi-node job) is refused, naming the directory and the
  holder's host, pid and PBS job id. The kernel drops the lock when its holder exits or dies, so `--resume` of a dead
  run starts. Runs in different directories, as the nodes of a multi-node job run, do not touch each other's lock. A
  file system without flock refuses every run at that point, and one that keeps locks per node (Lustre `localflock`)
  does not stop two nodes [I]. The NAS run tree's Lustre is mounted `flock` (cluster-wide), and a non-blocking
  flock works there on the front end and on a GH200 compute node [M]. Pinned by
  `tests/test_run_spec.py` (a second process, then killed) and `tests/test_run_nautilus_main.py` (refused before any
  write).
- The maintainer decided: the target digest binds every data file the case reads, the exogibbs release and no absolute
  path (`manifest_version` 14). `provenance.case_inputs` hashes `top_BC_flux_file`, `bot_BC_flux_file` and `vul_ini`
  under vulcan3's own conditions for reading them (`use_topflux`, `use_botflux`, `atm_type` or `ini_mix` of
  `vulcan_ini` or `table`); no shipped case reads one. `_versions` records exogibbs, which makes every cold start, since
  `validate_env` checks only its floor. The manifest's paths (`config.obs_dir` and each case, composition and
  chemistry-input file) are relative to the repo root, and each file's sha256 binds its content. The change moved every
  digest, so no checkpoint written before it resumes after it. vulcan3's packaged composition table is named inside
  the package (`vulcan3/...`), so the vulcan3 clone's folder name is no part of the target; a case that reads a file it
  does not name is refused by key.
  Pinned by `tests/test_provenance.py`; all 16 shipped specs load and build a manifest with no absolute path [M].
- The maintainer decided: the survey configs' pressure comment says 100 bar, as the grid does. The edit changed
  every survey case's config bytes and so its target digest; a run started before it resumes only from the
  checkout it started on.
- The maintainer decided: a setting is assigned in one place, and its absence is refused. A run file is whole (no
  `base:`, no `unset:`). No `Config`, `Runtime` or `Sampler` field has a default. A chemistry setting lives only in the
  vulcan3 config the spec names: a spec holds no `cfg_overrides`, `nz`, `count_min`, `count_max`, `dt_max`, `use_photo`,
  `yconv_cri`, `network`, `atom_list` or `art_ptop_bar`, and the model top is the file's `P_t`. The change moved no
  run [M]: the engine-resolved vulcan3 config (147 keys) of all 19 run files is the same before and after, and each
  engine profile differs only by the removed keys. Cost: a case that differs in one chemistry number is a second whole
  vulcan3 file (the six `_cap10k` survey files, `W39b_smoke.yaml`, `W39b_test1.yaml`). A run finished before the change
  has the moved keys in its `config.json`: `nautilus_report` refuses it and names the last commit that reads it
  (`9e9c310`).
- The maintainer decided: `art_nlayer` 100 in every survey spec, ExoJAX's default (was 67, then 101, the ladder's
  second rung from 67). The ladder on the survey WASP-39b case [M, cold nominal column, daw CPU, vulcan3 `ae17ec8`]:
  100 against 150 layers moves the binned depth by 2.55 ppm (gate 5) and the lnZ Jacobian by 1.127% (gate 1%), so the
  depth gate passes and the Jacobian gate does not. No count passes it for a reason: against 225 layers the figure is
  1.095% (100), 0.943% (101), 1.125% (120) and 0.925% (180), and 100 against 101 layers differ by 1.476%, in bins at
  0.33-0.78 of the peak response. It has a floor near 1% that the layer count does not lower; the depth is within 2.83
  ppm at every count. `oracle.md` "The RT grid is converged" asks for both gates, so it is met for the depth only;
  `prior_noise_inflation` [1.0, 3.0] in both bases (was [0.5, 3.0]; finished runs put NRS1 at 0.899 and G102 at 0.88-0.89,
  "Runs").
  Also decided: the inflation floor stays at 1.0 against those sub-unity values (a run never claims more precision than
  the reduction gave), and `run_nautilus`'s slow-chunk report stays a warning on a CPU, never a stop ("HPC (NAS GH200)
  and daw", CPU cores: a stop could fire only after the slow chunk has run).
- WASP-39b v5, the maintainer's decisions after the external science review. Each model option is a Config switch, so
  the v4 target is unchanged at the defaults.
  - v5's deep T-P parameter was T at 1 bar, not Tint, which the survey samples (why v5 changed: "Priors and the T-P
    profile"; Guillot's deep gradient 0.25
    against the H2-He adiabat 0.28-0.29; Tint in closed form: docs/method.md). The window applies on the chemistry grid
    to 7.6 bar as well as the RT grid (through v4 only to the RT bottom, 7 bar: 0.7% of prior draws passed it but
    exceeded 2980 K at the chemistry bottom [M, outside review]). Through v4 Tint was free (Khorshid et al. 2024, arXiv
    2405.12061, retrieve it log-flat).
  - The planet mass is a nuisance about M0 = 0.2785 MJ (g = 422 cm/s^2 at 1.279 RJ; W39b.yaml `Mp`; fixed through
    v4), so gravity trades with metallicity through the scale height. v5 ran it as ln(M/M0) ~ N(0, 0.11) in the RT only,
    the chemistry's column at M0. The maintainer then decided that it act on the chemistry too, with a normal prior in
    the mass itself cut at zero: M/M0 ~ N(1, `prior_lnM_sigma`) on M > 0 (prior type `exp_gaussian`; docs/method.md
    "Parameters"). The chemistry (vulcan-forward 0.40.0, `CHEM_EXTRAS` "lnM") and the RT both scale GM by e^lnM, from
    one theta entry; their radius anchors differ (the config's radius near 1 bar against R_ref e^lnR0 at `p_ref_bar`),
    so equal lnM is equal GM, not equal g(P), and the Guillot optical depth keeps M0 ("Physics assumptions and
    limitations"). An outside review of the change found the prior, its density, the layout, the warm starts
    and the cold check correct, and the prior map without a mass bitwise unchanged; from it: the full-chain depth
    (`native_depth_aux`) takes the RT's mass from the chemistry entry and has no mass argument; the map is clipped at
    the cut (rounding gave NaN at z below 1e-20 for sigma 0.17 and above); a run whose manifest has no `exp_gaussian`
    prior is refused by the certificate; `e2e_check` compares parameter names; the forward checks' mass variant moves
    the mass to M0 (1 +- sigma). The physical response of the mass is tested in the engine
    (`test_lnm_scales_the_chemistry_gravity_as_a_heavier_planet`,
    `test_lnr0_and_lnm_are_the_model_rebuilt_at_that_radius_and_mass`); this repo's tests cover the routing.
    On the WASP-39b test case 6 of 16 seeded prior draws certify cold, as before the change (other draws, since the
    entry moved in theta); the other ten exit at the step cap, and the two of lowest mass among them cap with the mass
    set to M0 too [M].
  - Sulfur is a free ln(S/O) on top of lnZ (the engine side is vulcan-forward's).
  - Nitrogen scales with lnZ at the baseline N/O, with no free knob (the maintainer decided): NH3 and HCN are weak on
    hot planets, so a free N/O would be a parameter the data barely constrain; VULCAN 2 sets each X/H separately.
  - The certifying cap stays at 5000; the Kzz headline prior is x0.1 to x30 (x10 is the full H w_rms of the Tsai+2023
    GCM; v4 ran x0.1 to x1000). A longer step budget at low Kzz was declined ("Ideas not adopted"). Kzz is reported
    truncated at x10 with the weight at the x0.1 floor, and as an upper limit if that weight grows. The Kzz bounds are
    confirmed by the maintainer; the paper states that the x1000 ceiling was set after seeing the data.
  - The four sensitivity runs the external review asked for (the Kzz prior to x1000, the grey deck, a Kzz power law, an
    adiabat below a free boundary) were dropped unrun, with the Kzz power-law and adiabat options (the maintainer
    decided).
  - Kzz is one constant in height, scaled by one free multiplier, in every survey case (the maintainer decided): Kzz
    is poorly known, and a height profile would add parameters the data cannot constrain. Its effect on S/O and C/O
    against a rising profile is untested (the v5 entry under "Runs").
  - The chemistry program: every draw is solved once, at rtol 0.05 within 5000 accepted steps with photolysis every
    step, and only its VULCAN certificate keeps it; the presolve chain is removed (the maintainer decided, on the
    full-run A/B "Runs", v4_nopresolve_test; it also needs no second compile).
- Integrated nuisances (`integrate_nuisance`, v5; the maintainer decided, with an outside design review): per instrument
  group the offset integral is closed form and the inflation one a trapezoid over 2049 nodes in log10 b
  (`nuisance.make_nuisance_marginal`), at the sampled model's priors, so the evidence and the physical posterior are the
  sampled model's and nautilus samples 12 dimensions. Go/no-go on the real v5 bins (NIRISS 91, NRS1 30, NRS2 29) against
  brute force [M]: <= 5e-5 nats on realistic spectra at 257 nodes; the worst case (b on its floor) 3.6e-3 at 513,
  falling as h^2; an offset past its prior edge exact (4.6e-7 once the brute-force grid is refined); the jax version
  1.4e-7 at 2049. The run logs each certified row's group statistics (R, S) with the log L nautilus sees (`nuisance/`),
  and the posterior file gets one conditional draw per row (`nuisance`, `samples_nuisance`; b on the node grid, then the
  offset's truncated normal), joined by (z, log L) so a replayed row matches; the report's spectrum and predictive band
  use those draws. Chosen over drawing them from the report's re-solved rows (32 cold rows of a warm run: noisy and not
  the run's conditional). `tests/test_nuisance_integral.py` pins it.
- Work order (the maintainer decided): checks and changes that make the model right in general come first; WASP-39b
  result work (sensitivity runs, how a number is quoted) waits for the paper plan, which designs those tests.
- v5 model options (0.28.0; the chemistry block's order is a CLAUDE.md rule): the warm references and the anchors are
  three wide (lnZ, c_o, s_o; an anchor file of another width is refused) and stage 1 zeroes all three composition
  knobs. `lnM` is the chemistry block's last entry, after `s_o` (v5 had it after `lnR0`, Gaussian in ln M), so the
  anchors, which key on the chemistry block, hold it;
  `cloud_model="deck"` replaces the two power-law entries by `log10P_deck` (an opaque grey deck below a free pressure).
  `make_loglike(rejects=)` writes every rejected draw with its class (`rejected/`); the certificate's `derived` block
  (docs/method.md "Report") reads Kzz at 1 mbar on the case's own profile, its floor weights at 1.5x and 2x the prior's
  floor (v5: x0.15 and x0.2), and, when the spec states `report_kzz_ceiling_x`, the posterior truncated there: the
  WASP-39b case states x10. The key is target-free (`provenance.TARGET_FREE_KEYS`): only the report reads it, so a
  resume may change it. An archived config.json without it gets no truncated block (logged).
- Storage convention (the maintainer's, with an outside design review): `output/<case>/` holds the run directories
  (`run_setup.output_base`) and `validation/` (`_artifact.emit`). Rejected: renaming `runs/` to `cases/` (the kept
  names), moving the observed spectra out of the engine's data root (`forward/config.py` uses them as the tracked
  marker). The old `runs/<case>/data/` and `logs/` outputs are deleted (the maintainer decided) except a copy of the
  wide run's results on daw, so the legacy ignore rules stay.
- The chemistry bottom (the maintainer decided): every survey case runs the chemistry from 100 bar to 1e-8 bar on
  nz 100 (the maintainer decided; it was 111, the 10 bar grid's spacing), with `count_max` 10000 (kept over 5000: at
  5000, 45-56% of the lowest-Kzz bin's in-window draws were rejected on three planets, a cut on the parameter the
  survey measures; "Warm starts"; on the GH200 probe's warm batch 2 a cap of 5000 / 3000 / 2000 would have lost 60 /
  161 / 277 of its 1584 draws that certify [M, replay of the per-draw counts]; the cap is a compute budget with no
  published value: VULCAN 2 ships 1e4 in its HD 189733b and Jupiter examples, 2e4 for Earth and 3e4 in its default
  config [M, the pinned clones]; eight public VULCAN configurations on GitHub have 1e4 (two, one of them a
  WASP-39b model), 2e4 (two), 3e4 and 1e5 (two), none below 1e4 [M, a code search of `vulcan_cfg.py` files]; a
  WASP-39b model in VULCAN takes 4475 steps to steady state, Wogan et al. 2025, arXiv:2509.25578 [M, the paper's
  text]; on `wasp39b_all` 7.1% of the 285,120 warm draws ran to the cap, 2.1% ended between 5001 and 9999 steps, and
  a 5000 cap would cut 21% of the steps [M, its `batches.jsonl`]; and FRECKLL's retrieval stops at 1e30 s of model time with no step limit and does not
  say how a model that never converges is treated, Al-Refaie et al. 2024, arXiv:2209.11203 [M, the paper's text]), with Guillot Tint in [100, 700] K for the final specs (decided on the two tests under "The Tint floor" below; the fourteen interim specs ran
  with [200, 700] K, the grid floor of Welbanks et al. 2024, "The survey model after the prior review", and before that [300, 700] K); the RT grid stays at 10 bar. 1000 bar was rejected as too deep;
  the cold corner's error below is accepted as a known limit, as retrievals with a 100 bar bottom accept it (Welbanks
  et al. 2024). The opacity window [220, 2980] K
  binds only on the ART grid, where the k-tables are read; the chemistry grid needs [220, `T_CHEM_MAX_K` = 6000 K],
  the top of the NASA-9 fits' upper segment (the vulcan3 thermo files state no range: inferred from McBride et al.
  2002). Evidence [M, `scratch/deep_bottom/`, clear sky, R100 1-12 um, lnZ 0]:
  - 10 against 100 bar at Tint 100-300 K: WASP-39b 43-583 ppm, TrES-4b 4-89, TOI-1130b 11-52; at Tint 700 K <= 2 ppm.
  - 100 against 1000 bar at Tint 300 K: <= 9.7 ppm on HAT-P-12b, TOI-1130b, WASP-39b and TrES-4b, Kzz 1e9 and 1e12.
  - 100 against 1000 bar at Tint 100 K: WASP-39b 111-388 ppm, HAT-P-12b 38-170, TrES-4b 120 (NH3 at 10.5 um; the
    CH4/CO and NH3 quench sits at 100-800 bar). The error between them is measured under "The Tint floor" below. The maintainer accepts that the cold corner of the 100 bar bottom is somewhat wrong, rather than
    run a deeper grid.
  - The Tint floor [M, `scratch/tint_floor/summary.txt`, today's survey inputs, R100, max |difference| with the band
    median removed]: 100 against 1000 bar for a cold deep column (log10 kappa -2, log10 gamma -0.5; T(100 bar) 994 /
    1152 / 1403 / 2013 K on WASP-39b and 843 / 1005 / 1246 / 1807 K on HAT-P-12b at Tint 100 / 150 / 200 / 300 K).
    Kzz 1e12, WASP-39b then HAT-P-12b: 2.8-5.2 um 74 and 91 ppm at 100 K, 110 and 61 at 150 K, 83 and 146 at 200 K,
    <= 6 at 300 K; 1.0-2.8 um 138 and 111 at 100 K, 29 and 36 at 150 K, 37 and 10 at 200 K; 3.9-4.2 um <= 29 at every
    Tint; 5-12 um 121 and 94 at 100 K, <= 33 above. Kzz 1e9: HAT-P-12b <= 26 ppm at 100 K and <= 11 above; WASP-39b
    16-50 ppm at 150-300 K, of which the 300 K pair has equal deep abundances (0.01 dex) and so is two certified
    states of one column ("Warm starts"), the noise floor of this comparison; its 100 K pair did not certify at
    100 bar. The hot deep column `wasp39b_all` prefers (log10 kappa -0.38, log10 gamma -2.16), at Tint 100 K and Kzz
    1e9: <= 0.4 ppm (T(100 bar) 2219 K). So the 200 K floor did not protect the 2.8-5.2 um band, and a 100 K floor
    costs about 100 ppm more only at 1.0-2.8 um and 5-12 um, for a cold deep column with strong mixing. The floor is
    100 K because `wasp39b_all` is flat in likelihood below 250 K and its cold solves certify below 200 K ("Runs").
    The prior's own corner (log10 kappa -4) is colder and costs more: 398-628 ppm at the old 300 K corner, next item.
    Each result still reports its posterior weight at T(100 bar) below 1450 K.
  - The cold corner of the old [300, 700] K prior (Tint 300 K, log10 kappa -4, gamma 2, Tirr at its floor; T(100 bar)
    590-755 K), 100 against 1000 bar: Kzz 1e12 WASP-39b 628 ppm (106-567 at 0.1x and 300x solar), HAT-P-12b 398 (not
    converged in depth even at 1000 bar), TrES-4b 57; Kzz 1e9 6-14 ppm [M, `scratch/deep_bottom/round3/`]. The corner
    then moved to Tint 200 K: T(100 bar) 365-644 K over the fourteen survey specs, WASP-39b 502 K and HAT-P-12b 437 K
    (against 662 and 591 K at 300 K) [M, `scratch/bottom100/cold_corner_tint.py`, the Guillot profile alone, which
    gives round 3's 300 K corners to 3 K]; its 100 against 1000 bar error is unmeasured, and with the 100 K floor the corner is colder still. "The Tint
    floor" above tests a warmer column (log10 kappa -2), not this corner. Window-kept prior draws with
    T(100 bar) < 1450 K on the [200, 700] K prior: 6-7% on the six hottest planets (HAT-P-30b, Kepler-12b, NGTS-2b,
    WASP-15b, WASP-94Ab, WASP-127b), 9-24% on the other eight (WASP-39b 10%, HAT-P-12b 15%, HD 189733b 17%,
    TOI-1130b 24%); on the old prior 3-5% and 7-22% [E, `scratch/bottom100/kappa_floor.py`, Guillot over the prior,
    no chemistry].
  - Deep columns above 2980 K certified up to 4637 K (10 columns), except Tint 700 K with Kzz 1e9 at 4432-4637 K
    (WASP-39b, TrES-4b): stage 1 ends at the cap with the column's sulfur 4.4-6.2x its start and H2S 16-80% of the gas
    at 15-100 bar, so stage 2's start is refused (rejected draw). The same columns certify at Kzz 1e12. Cause: the stage
    solves at 4000-4432 K (block condition 8e17-9e19) lose a layer's sulfur balance and the repair's H2S correction,
    larger than its cell where H2S is a minority carrier, is dropped (VULCAN-JAX notes "Stage repair and element
    budget"). The element-budget certificate refuses these columns, so such draws are rejected and counted (the
    maintainer decided: the deep atmosphere matters less than the top). Measured at vulcan3 `bc718ef`; since the
    repair's cap applies only to trace reservoirs (vulcan3 `a7ff046`) the TrES-4b column certifies (2157 steps, S
    budget within 8.1e-9) [M]; WASP-39b is not re-measured.
  Precedent: VULCAN's own configs run 1000 to 1e-8 bar; Konings et al. 2025 (WASP-107b, VULCAN) went to 300 bar for
  cold interiors to capture the CH4 and NH3 quench.
  - The kappa prior stays log10 kappa in [-4, 1] (the maintainer decided; the upper atmosphere matters more than the
    deep column, whose Kzz is not constant anyway): Line et al. 2013 bound kappa_IR to 1e-4-10, the floor being the
    Planck mean of an all-hydrogen atmosphere. A floor at -3 would cut the cold share to 1.6-9.4% but has no published
    reason, keeps fewer draws (31-62% against 43-69%) and raises the share above 4000 K at 100 bar (15-22% against
    11-16%) [E, same script, on the [200, 700] K prior]; the gas Rosseland mean at 1-100 bar is 1e-2-0.5 cm2/g at solar (the Freedman et al.
    2014 fit), so no single floor below that is physical for every layer. Report the posterior mass with T(100 bar)
    < 1450 K, at any Kzz (start dependence below), beside each result.
  - Start dependence lives in the same corner and is accepted with it (the maintainer decided: no new rejection
    rule) [M, `scratch/start_dependence/`, vulcan-forward `c1982c6`, 14 draws from
    the TOI-1130b, HAT-P-12b, WASP-39b and WASP-17b priors, 12 certified on both routes]: the two-stage route and a cold
    start at the draw's own composition agree to <= 0.4 ppm (R100) on every draw with T(100 bar) >= 1506 K, and differ
    by 1.7 and 9.9 ppm (NH3 and HCN 0.03 and 0.14 dex, the same from 100 bar up to 1e-4 bar; misfit-free chi 0.03
    and 1.2) on the two TOI-1130b draws at 963 and 1071 K. There the NH3/N2 split relaxes with an e-folding time of
    about 7e13 s [E]: VULCAN's certificate passes it, each route keeps the split it started from, and continuing 5-100
    times past certification moves both the same way without joining them, so no choice of route fixes it. On the
    old 10 bar bottom the same mode gave up to 354 ppm on 3 of 14 draws; the 100 bar bottom shrank it to the cool
    corner. A floor on T(100 bar) (somewhere in 1071-1506 K) would remove it, as a new rejection rule; not adopted.
- TrES-4b is not one of the 15 planets (the maintainer decided); it is fitted as an added planet and reported apart ("Survey: tres4b_all"): the fixed-mass rule needs one published mass, and the
  published masses differ by a factor 1.85 (0.498 M_J, Bonomo et al. 2017; 0.92 M_J in older solutions), which sets the
  gravity and so the scale height the retrieval reads.
- Two-stage solve. With a moving T-P the hydrostatic density rebuild makes the fixed point forget the initial inventory
  (dL/dlnZ ~ 1e-20, FD agreeing). Stage 1 converges at (T(theta), Kzz(theta)) with baseline composition; stage 2 scales
  metals and C/O on that column and re-converges warm (+5% lnZ -> +5.29% CO; ~1.2-1.4x one solve). Any code that moves T
  and uses the composition knobs perturbs a T-converged column. The starting column is repaired on He/H2O/CO/N2/H2S so
  column ratios hit their targets to ~1e-15; atom_ini is rebuilt from it.
- Certification: `ConvDiag` rides the runner's primal carry; usable = valid & conv_normal; stalled exits are a rejection
  class. Healthy warm proposals certify on the LOOSE branch, so a tight-only predicate (P2) rejects everything, and P0
  (longdy < yconv_min at exit) is a no-op for the failing class. No accept-count clause, from baseline v4 (the
  maintainer's choice; manifest_version 4): the runner stops on `accept_count > count_max` with convergence first, so a
  lane can certify at cap or cap + 1, and `conv_normal` is False on every cap exit. The former `accept_count < cap`
  clause rejected those certified draws (~3e-6 of draws [I, from one count in 384 replayed solves]); the tally's
  exhausted class is `~conv & (acc >= cap)`.
- Cold start: the in-graph Gibbs equilibrium (`vulcan3.ini_abun.eq_seed`, ExoGibbs); zero tangent, lnZ / c_o tangents
  enter through the elemental projection.
- Lane queue and growing anchors (docs/method.md "Sampler" and "Warm starts"): every chemistry batch is one call of
  `vulcan_forward.converged_y_queue`; only the RT is chunked. The spec's `cold_lanes` are the lanes that run: 792 for
  v2, 528 for v4, v5 and the survey (one GH200 kernel wave is 132 SMs). The maintainer accepted the evaluation-order
  dependent likelihood of the anchors.
- Fixed-mass geometry (vulcan-forward 0.28.0, a16188e): `transmission_depth_r` scales (rp_cm, g) at p_ref to (rp_cm
  e^lnR0, g e^(-2 lnR0)), so GM = 422 rp_cm^2 (0.2785 MJ) holds at every level (`test_e2e_rt_reference.py`). p_ref = 1
  mbar (continuum depths give lnR0 ~ +0.028). The chemistry Rp is overridden to 1.21 RJ (the fixed-GM 1-bar radius on
  the 90302 posterior).
- Split G395H offsets: Sarkar+2024 (arXiv:2405.06737 §5.2) find 40-50 ppm between the detectors of this visit; a step
  between the H2O (NRS1) and CO2/SO2 (NRS2) bands lands on Z. The offset reference is NIRISS (wavelength-first).
- Run specification (the maintainer asked for one clear file; with an outside design review): one YAML file in three
  blocks, never the PBS job; the format is `run_setup`'s docstring. `runtime` is the import-frozen engine environment:
  every variable is stated or required unset, and a disagreeing environment value is refused, so a shell export cannot
  move the target. `sampler` stays out of `Config` (n_eff is a stopping rule a resume may change); the resume identity
  is the target digest plus the sampler string, never a byte compare of the file. `config` takes the dataclass as the
  schema; text where a number belongs is refused with the `1.0e+11` hint, since YAML reads `1e11` as text. A variant
  is a whole second file (the first record of this section; a `base:` merge was tried first and removed). Rejected: job settings in the `#PBS` header
  (walltime and the governor in two files), a `job` block in the spec (it named one allocation, so another user edited
  the run file to submit it), YAML anchors (one file,
  one run name), renaming the case directory (the archived paths). The last tree with case.py presets, JSON overrides
  and per-run `qsub -v` lists is `8e3a21c`.
- End-to-end check of the production stack (`validation/e2e_check.py`, GPU rungs by `tools/check_nas.pbs`; the
  maintainer asked for whole-pipeline checks against another route's final results, with an outside review): the rungs,
  the compared quantities (the six photospheric log-VMRs are H2O, CO, CO2, CH4, SO2 and H2S) and the provisional gates:
  docs/method.md "e2e_check". Against VULCAN 2: the CPU port's W39b column is within 0.003 dex on those six species (CH4
  worst; VULCAN-JAX `output/W39b.vul` against the stored VULCAN 2 columns, `VULCAN-JAX/tools/compare_vul.py`) [M].
  Results on v5 (NAS GH200, 1584 in-window prior draws, cold) [M]: command buffers off, no XLA flags and the codegen RHS
  are bitwise the production rung (908 certified, every metric 0), so the ladder no longer has those rungs. The noise floor (production vs shuffled, 17-D): worst
  bin 0.050 sigma, 4 certificate flips, good-fit |dlogL| <= 0.118. ffi vs fast: p95 9e-6 dex, good-fit |dlogL| <= 3e-4,
  3 flips; one poor fit (row 1352, 171 nats below the best; lnZ 1.25, lnKzz 3.13, T1bar 979 K) differs by 1.24 sigma in
  one bin and 0.14 dex. The W39b and HD189 configs through the CLI under ffi + grouped against the CPU port: W39b 4.6e-8
  dex, HD189 1.6e-7 dex, both at their gate step counts (1202, 1495). The one-at-a-time GPU rung was dropped
  unrun, and the daw CPU rungs and a replay of row 1352 under ffi and fast are not run (the maintainer decided). On the survey's
  WASP-39b spec (NAS job 104972, 1584 in-window prior draws, cold, rtol 0.2, the survey's pins) [M]: 1204 certify. The
  noise floor: 59 certificate flips, worst bin 0.254 sigma, D 0.529, 0.199 dex worst (p95 2.3e-4), good-fit |dlogL| <=
  0.039. ffi vs fast: 65 flips, worst bin 0.757 sigma, D 1.73, 0.295 dex worst (p95 2.9e-4), good-fit |dlogL| <= 0.021.
  Both exceed the bin, D, dex-worst and flip gates. The flipped draws are poor fits (median 2000-2500 nats below the
  best; 2 of the noise floor's and none of ffi-vs-fast's within 50 nats, where 25-26 draws certify on both). Why the
  flips rose from v5's 4 and 3 is not separated (rtol 0.2 vs 0.05, newer engine code). The maintainer decided to launch
  on this and rely on the after-run re-solve and warm-vs-cold check. Rerun on `wasp39_test1.yaml` at vulcan-retrieval
  `eee64ab`, vulcan3 `a146609` (NAS job 140339, 1584 in-window prior draws, cold) [M]: 946 certify on the production
  rung. The noise floor: 940 on both, 8 flips, worst bin 0.062 sigma, D 0.254, p95 1.5e-5 dex, worst 0.0074 dex,
  good-fit |dlogL| <= 2.0e-4. ffi vs fast: 944 on both, 3 flips, worst bin 0.057 sigma, D 0.227, p95 1.3e-5 dex, worst
  0.0086 dex, good-fit |dlogL| <= 2.2e-4. Only the flip gate is exceeded, and every flip is at the cap: one side
  certifies in 4363-4998 accepted steps, the other exits at count_max 5000, at least 630 nats below the best. Since
  the noise floor itself flips such draws, the maintainer decided that a mismatch fails the check only within 50 nats
  of the best (the good fits of the |dlogL| gate); both comparisons pass under it. The W39b
  and HD189 configs through the CLI under ffi + grouped against the CPU port (daw, vulcan3 `3c8cf6e`, which differs
  from `a146609` in input checks and a log line only): W39b 1.4e-7 dex, HD189 2.2e-7 dex.
  Before the survey was launched at `79bfa4f` (vulcan3 `b009c44`, vulcan-forward `2e3bd68`), the production rung alone ran
  on the five specs with MIRI, the largest models (1584 in-window prior draws each, cold, NAS GH200) [M]: 1338 certify on
  WASP-39b, 1339 on HD 209458b, 1337 on HAT-P-12b, 1279 on WASP-107b and 1306 on WASP-80b, every certified draw with a
  finite log L; 47-52 min each, and at most 72.3 GB of the 91.9 GB the process may use. The other ten were not run.
- Cold certification of in-window v5 prior draws at count_max 5000 [M], measured before vulcan3 `e32dc86` and not
  remeasured since: 57% (885-908 of 1584); every failure is a cap exit, worst where the column is cool and metal-rich
  and weakly mixed (lowest T1bar quintile 21%, highest lnZ quintile 24%, lowest lnKzz quintile 36%, against 81-86% at
  the other ends). 81% of uniform v5 box draws leave the T-P window (v5's first nautilus batch: 1277 of 1584), against
  ~4% for v4. The first 16 in-window draws of `sample_prior_u(PRNGKey(0))` [M] (cold, `fast`, daw CPU), also before
  `e32dc86`: 5 certify on the 2021 file and 6 on the 2025 file, the same draws within 3% in steps (the extra one at
  4997); every failure is a cap exit on both, so not the network. The production-case test (`test_set_observations`,
  slow) evaluates draw 3 and draw 7, the most strongly mixed of those 16, which certify in both stages.
- The step floor and the frozen draws. Same 16 draws, stage 2 from the same stage 1 column, `fast`, CPU, one thread,
  rtol 0.05, solved solo [M]. vulcan3's floor, `dt_min`, is 1e-15 s; at 1e-14 s a stage 2 column froze on 5 of them
  (draws 0, 5, 7, 13, 14), since a force-accept keeps the state (VULCAN3 notes "Parity ledger"). Cause, on all five:
  `_guess_y0` scales S2 and S4 by one factor f = e^(lnZ + s_o), but S4 balances S2^2, so it starts f times below balance
  in the bottom layer, and S4 + M -> S2 + S2 + M lives 4e-14 to 8e-14 s there (J_ii -1.3e13 to -2.5e13 s^-1; the next
  eigenvalue 2e10 to 3e10 on draws 5 and 7). Putting S4 alone at balance, or removing the pair of slots, takes the ratio
  at 1e-14 s from 0.069-0.155 to under 0.005. The estimate does scale as dt^2 (slope 2.00 at 1e-18 s), and saturates at
  0.37 by 1e-11 s; the first passing halving was 6.1e-15 s on four draws and 1.5e-15 s on draw 14 (f 43), so the floor
  stopped the step, not the masks (S4 at vmr 2e-18 to 9e-18, y 47-160 cm^-3). VULCAN3 notes "Differences from VULCAN
  master" has the closed form. At 1e-15 s and the top of the window (2979 K, L 2.5e13) it passes at any f, with L 1.9
  times to spare. Draw 7 no longer freezes at 1e-14 s once the collision limit caps S4 + M [M, the full tier on daw].
- What that floor does [M]: no draw freezes; draw 7 certifies in 543 steps at log L -1413.461 (HPC pins 547, -1413.46),
  so 6 of 16 certify as before `e32dc86`; 0, 5, 13, 14 exit at the cap (long dy 2.6e6, 0.40, 0.071, 0.094). Of the 11
  others 10 are bitwise, and draw 12, which had force-accepted once, moves |dlogL| 8e-8, |dln y| 7e-6 (here and below,
  cells with vmr above 1e-12). Queue (3 lanes, refill), batch and the jitted evaluator agree: draw 7 574 and 551 steps,
  log L within 0.003. A warm jump from draw 12 to lnZ = s_o = 2.3 freezes at 1e-14 s (ratio 0.174), not at 1e-15 s, and
  back returns within 2.5e-2 in ln y. `jvp` runs on all five, finite, with the primal's exit: it certifies draw 7 at h
  0.01, where it reads a median 2 % from FD and a free draw 0.25 %; the same draw at s_o 0, never near the floor, reads
  63 %, and at h 1 neither settles in 5001 steps (a free draw does, in 2890): so the floor is not the only cause [I],
  and the tangent certificate scales with h. Gradient accuracy on that column is not shown. GPU `ffi` not run.
- The reach of the gate [M]: restarting a certified column at its own theta moves it |dlogL| up to 0.10, |dln y| up to
  2.4e-2; 3000 more steps move it up to 1.41 and 0.28, so two certified paths to one draw can differ by this much. The
  survey at rtol 0.2 and 1e-14 s would have cleared by 1 % at its hot, sulfur-rich corner (`runs/survey/wasp39b.yaml`:
  lnZ 3.40, s_o 2.30, 2976 K, 10 bar: ratio 0.198); its 3 draws solved did not freeze.
- A frozen warm draw is re-solved cold (the maintainer decided, after four warm rows froze in the first survey
  runs): the warm start, not the path, froze each of them, and cold none did [M]. The cold result stands: certified, or
  an ordinary rejection. The count is the certificate's `starts.warm_frozen_resolved_cold`; such a row stays in the warm
  counts (`n_warm`, `warm_certified`), by its cold verdict. Pinned by `tests/test_run_nautilus.py` (a stub, the routing
  only); not yet run on the real solver.
- Launch guards (the maintainer decided: no check or pre-run a user must know to run; errors as early as possible).
  `load_spec` refuses a value no run can use (a prior that is not two finite bounds lo < hi, a Gaussian sigma <= 0, a
  negative seed or `obs_max_bin_R`, a memory fraction outside (0, 1], a group named twice in `combo` or a product file
  twice in one group, which would count every bin twice) and a run with no data source that injects none. A product CSV
  with fewer than two data rows is refused by file name (`read_rprs_csv`), and the first chunk of a synthetic run refuses
  a truth outside a uniform prior or whose T-P profile leaves the window the draws are held to (`generate_observations`).
  `load_spec` also mirrors three engine refusals that used to fail at the build: `art_nlayer` below the engine's
  minimum, `infer_s_o` on a case whose `atom_list` has no S, and a `p_ref_bar` off the RT grid (the case's model top to
  `art_pbtm_bar`). `validate_env` loads the spec from the repo root, as the job runs it, and refuses a planet or star
  the case file does not describe (the engine's own comparison of `Mp`, `r_star`, `gs_cgs`, `rp_cm`, `rstar_cm`).
  `submit.py` and `validate_env --spec` refuse missing inputs (`run_setup.check_inputs`) and a job whose spec or
  vulcan3 config was edited after submission (`run_setup.spec_digest`); `submit.py` and `run_nautilus` share one run-directory check
  (`run_setup.check_run_dir`; an empty `anchors/` left by a startup refusal does not block a fresh resubmit, but a resume
  of a warm run with no `anchors_*.npz`, or of an integrated-nuisance run with no `nuisance_*.npz`, is refused), and `submit.py`
  refuses a fresh submit into a directory a job PBS still holds writes to, which that check cannot see before the
  job's first checkpoint; the full tier
  runs `run_nautilus.main` on the smoke case end to end. A fresh run's first chunk is its startup check
  (`startup_check`, docs/method.md "Startup check"; 0 of 30 bounds a decade's certified fraction below 10% at 95%).
  Basis: WASP-107b kept no cold draw below log10 Kzz 7 and its posterior's lower edge sat on that cut ("Runs"). It
  refuses a region with no certificate, not a draw fraction (the 10% rule stays in "Approaches tried"). Limits: the chunk
  samples the box prior (v5's first had 307 of 1584 in window), so a thin decade is "too few to judge"; it sees cold
  support only. `e2e_check`'s designed corners start from the in-window prior draw nearest the prior midpoint (the
  midpoint left the T-P window for five of the six survey planets) and log the corners still dropped.
- Run certificate (`nautilus_report.certificate`, version 1): provenance (target digest and manifest, code commits,
  dirty flags and `src_diff`, which hashes untracked files under `src/`, versions, per-file k-table + CIA sha256, and
  the same for the code now), the sampler settings, `logZ_box`, `n_eff`, `n_like`, `logZ_err` null, the start mode, the
  rejection tally as fractions of the in-window draws, the chemistry settings and plain-English caveats. No verdict and
  no gates: a dirty tree, moved code and a manifest that does not hash to the digest are caveats, not refusals; no
  prior-rail check, no attrition threshold. The resume refusal (target digest, start mode, sampler settings) runs in
  `run_nautilus.main` before the identity files and the digest are written (only `run.log` comes earlier).
- Engine split: the chemistry and RT engine moved to vulcan-forward, bit-identical on the planner's W39b spectrum (the
  gate for engine surgery).
- Condensation with a live T(P): static `make_conden_spec` + per-proposal `build_conden_profile`. The certified recipe
  (whole-column pin, `mtol_conv` 1e-15, `conver_ignore` + S/S2/S3/S4, `trun_min = stop_conden_time`) is pinned by
  `tests/test_condensation_live_tp.py`, which starts from the cfg's const_mix column.
- Performance scope (the maintainer's): a full retrieval in about 48 h on one GH200 at >= 50% GPU utilisation. The
  metric is unnamed: the ffi kernels sit at 9.4% achieved occupancy and ~2% of FP64 peak while `nvidia-smi` reads ~100%;
  name the metric before claiming progress. Production solver `ffi` (79954: gradient 151.8 ms per step at 132 lanes;
  primal 1.24x `fast`). Custom CUDA kernels are in scope and live in VULCAN-JAX. Rejected: cyclic reduction (cond up to
  6.7e23), a Pallas LU, Tridigpu / TBD-GPU, multi-GPU nodes. Networks: no minichem, no self-made or pruned network
  (every shipped sulfur network has >= 89 species).
- Validation artifacts: none in the tree, nothing reads them automatically, and neither ladder has run at the current
  config (gates: depth 25 ppm and Jacobian 1% for `art_nlayer`, a one-decade extension for the model top). Run figures
  (the maintainer decided): `plots/corner.png`, `plots/tp_posterior.png` and `plots/spectrum_fit.png`, from the `plot`
  extra, pinned by `tests/test_nautilus_report.py`.
- WASP-107b case (removed; the last commit with `runs/w107b/` and `data/w107b/` is `f1a881a`): v5's model and solver
  settings, to test Welbanks+2024 (arXiv:2405.11018; a 1D-RCPE grid with constant log10 Kzz 7-10 fit to WFC3 + NIRCam +
  MIRI: 8.6 +0.4/-0.2, ~12x solar, C/O 0.33, Tint > 345 K at 3 sigma) against Sing+2024 (arXiv:2405.11027; an ATMO grid
  with log10 Kzz 11-13 fit to five abundances retrieved from G395H: 11.6 +- 0.1, 43x, Tint 460 K). The grids do not
  overlap; the prior spans both. Three runs, one model: the joint fit, G395H alone (`w107b_g395h`) and Welbanks's bands
  alone (`w107b_welbanks`); a statement about either paper needs the three to agree.
  - Data: Sing+2024's G395H (Zenodo 10891400) binned per detector to R 100; Welbanks+2024's NIRCam (Zenodo 10780449, 2
    or 3 native bins merged) and WFC3 G141 and G102 as published. Six groups, G102 the offset reference; offsets (+-800
    ppm) and inflations integrated out. Level differences between the products [M]: NRS1 - F322W2 +71 ppm, NRS2 - F444W
    +267 ppm, F444W - F322W2 -83 ppm (Welbanks applied -81 ppm). MIRI is left out (the maintainer decided): its 6.5-11
    um aerosol excess (+300 to +630 ppm, chi2/N ~10 [M]) needs an absorber this model lacks.
  - The binning operator refuses only bins under two model bands (R > 500): its trapezoid average stays within 0.16
    sigma per bin and 0.15 in sum (D/sigma)^2 per product of the exact k-band overlap average on native NIRCam and R300
    G395H bins at 8 certified joint columns [M].
  - System and priors: `runs/w107b/*.yaml` at `f1a881a` (Piaulet+2021; Tirr = sqrt 2 Teq = 1038 K; edges Tirr 600 K, C/O
    0.10, log10 Kzz 13 under Sing's sound-speed bound 13.5); UV the MUSCLES v22 HD 85512 SED (Welbanks's proxy).
  - Chemistry bottom 10 bar. The T window (<= 2980 K) applies on the chemistry grid, and a deep Guillot column warms as
    ~P^0.25: a 100 bar bottom would cap T(1 bar) near 940 K and reject Welbanks's profiles (1100-1300 K at 0.25-0.65
    bar); 10 bar caps it near 1680 K. A quench below 10 bar is truncated at the bottom. It is not confined to Kzz >~ 1e12:
    a 10 against 100 bar bottom (clear sky, R100, 1-12 um; nz 100 against 111 at the same spacing) moves the spectrum
    at Tint 300 K by 147-176 ppm at Kzz 1e9 and 309-567 ppm at 1e12 on WASP-107b and HAT-P-12b, and 25-45 ppm on
    TOI-1130b (high gravity), with CH4, CO or NH3 shifted 0.6-1.4 dex in the photosphere; the deep column's CH4/CO
    leaves equilibrium at 10-28, 23-66 and 66-81 bar. Under 10 ppm only at Tint 550 K on WASP-107b (2.8 ppm, the null
    pair); at Tint 100 K neither bottom reaches equilibrium [M, `scratch/deep_bottom/summary.txt`, 34 certified pairs].
  - Not modelled: the resolution-linked bias Sing corrected CO for (-0.2 dex; needs line-resolved transits); the ~29x
    NH3 enhancement and patchy clouds of Welbanks's fit; stellar contamination differing between epochs beyond a grey
    offset per group.
  - Why rtol 0.2 [M] (`fast` solver, cold): at rtol 0.05 a Welbanks-like column (10^8.6, 12x, C/O 0.33, T1bar 1450 K)
    hits the cap, its step set by trace cells near the atol density at the top (H2O at 1.7e-7 bar; at 10^9.0 NCO at 4e-9
    bar), and converges only in 13085 steps (longdy 0.0999, loose branch); warm starts do not rescue it. At rtol 0.2 it
    certifies in 3867 (longdy 0.016), and the two converged columns give spectra within 0.057 sigma in every one of the
    161 bins (rms 0.014, max 2.9 ppm at 4.29 um; photospheric VMRs within 0.006 dex); at 10^9.0 they differ by at most
    0.081 sigma (rms 0.018). rtol 0.1 does not certify 10^8.6 within 5000. At rtol 0.2 10^9.0 certifies (2714) and
    10^8.0, 10^7.0, 10^6.5 do not: the reachable floor is ~10^8.3-8.6. A Kzz rising as P^-0.5 above 0.1 bar certified
    none of the four columns tested: not adopted. Cold map at rtol 0.2 (`e2e_check.py solve --rung production`, 568
    in-window prior draws, daw `fast`) [M]: 71% certify, median 616 steps (p90 2347); by log10 Kzz 6-7 0%, 7-8 24%, 8-9
    88%, 9-12 96%, 12-13 100%, with no T1bar or metallicity hole inside a bin (8-9: 7/9, 29/33, 49/55 across T1bar
    400-900-1300-2000 K); 33% of raw prior draws are in the T window. The runs' first five batches (warm, in-window)
    certify 2-4%, 44-48%, 88-90%, 90-92%, 93-94%, 96-97%, 99-100% per Kzz decade. The rtol-0.2 columns sit 0.28-0.35 nat
    from rtol 0.05 on WASP-39b ("Runs", baseline_v2): a quoted number needs the same re-solve of the posterior rows.
- Sulfur survey case (`runs/survey/`, inputs in `data/survey/<case>/`; the recipe is "Rules", "Data" and "NIRCam pair"
  below, the builder script not kept, the maintainer decided): one S/O across warm giants or not, with the
  photochemistry in the likelihood. Prior work: Fu+2025 (arXiv:2501.02081, eight planets at 2.7-5 um: band indices
  against equilibrium isothermal grids, and PICASO + photochem forward grids at constant Kzz 1e10 for the SO2 trend),
  Gressier+2025 (arXiv:2509.16082, the SO2-metallicity trend, WASP-107b off it), Crossfield+2025 (arXiv:2509.14318, the
  SO2 shoreline: weak Kzz, UV and Tint dependence above ~1000 K). The maintainer decided: one standard for every planet,
  one JWST observation each, then added HD 189733b and HD 209458b as a NIRCam pair (two visits each).
  - Engine pin [M, daw CPU, `fast`, the first six prior draws of the WASP-39b spec]: with and without VULCAN3's
    collision limit on dissociations the same three draws certify (2112 steps; 1010 against 1026; 703 against 843) and
    the same three end on the cap; certified depths agree to 0.002 ppm, and each certified column, held to 1500 more
    steps, certifies again within 0.006 ppm on both. The maintainer decided the survey runs on the pin with the limit.
    Not covered: `ffi` on a GH200 (the end-to-end check) and more draws.
  - Standard, first campaign (the "Second campaign" entries below replace its data window, data products and priors).
    One NIRSpec transit (G395H; WASP-166b G395M, one group), the authors' R100 product per detector, fitted on
    2.87-5.10 um, `obs_max_bin_R` 200. One model and one prior set, the same in every planet's
    file; a planet file differs only in its system numbers, data files, Tirr prior [0.4, 1.4] x sqrt(2) Teq and lnM's
    sigma. Machinery as the WASP-107b case (2025 network, rtol 0.2 within 5000, constant Kzz 1e7-1e13 about 1e9, 10 bar
    bottom, 83 deg; the maintainer decided the 1e7 floor from the pre-launch check below, run at 1e6); no re-solve of
    the posterior rows at a tighter rtol follows a run (the maintainer decided): the rtol 0.2 map is a stated limit;
    T1bar over the whole window (this campaign only: Tint since the second); the schema-default cloud, offset
    and inflation priors are stated in the base.
  - Rules. System: NASA Exoplanet Archive composite table (`pscomppars`, queried once; R*, a, Mp and its error,
    Teq, Teff). rp_cm = sqrt(median depth in the window) x R*; vulcan3 Rp = R(1 bar), hydrostatic below it on a nominal
    Guillot column (kappa 0.01, gamma 0.4, Tint 300 K, mu 2.4). Stellar flux (the maintainer decided: what each host's
    published photochemistry used): WASP-39 Tsai+2023's spectrum (vulcan3's packaged file, as v5); WASP-107 MUSCLES HD
    85512 (Dyrek+2024, a copy of the earlier case's file); HD 189733 Moses+2011's (eps Eri STIS 115-283 nm, solar / 10
    above; Fu+2024 ran VULCAN on it; vulcan3's packaged file, ending at 800 nm); HD 209458 the solar analog
    (Moses+2011), and WASP-166 (F9V) and WASP-96 (G8V), whose published photochemistry names no spectrum, the same:
    Gueymard solar x (Teff / 5772 K)^4.
  - Stellar flux at the planet [M]. The engine dilutes a file by (`r_star` / `orbit_radius`)^2 and refuses an `r_star`
    that is not `rstar_cm`, so a file must state its flux at the surface of the case's star. The packaged Moses+2011
    file is that paper's 1 au spectrum on the surface of a 0.805 R_Sun star (above 283 nm it is 0.1543 = 0.1 /
    0.805^2 of Gueymard's solar file at every wavelength; upstream's config pairs it with `r_star = 0.805` and calls
    it "the flux density at the stellar surface"). `HD189b.yaml` states `r_star: 0.75`, so the first survey run of
    HD 189733b had 0.868 of the published flux at every wavelength. The case now reads the packaged file times
    (0.805 / 0.75)^2 (`data/survey/hd189b/sflux-Moses11_hd189b.txt`). Measured on that first run [M, 1000 posterior
    rows solved cold with each file]: the largest bin shift is 9.1 ppm (0.49 sigma), the median row 1.4 ppm, and the
    reweighted posterior medians move by at most 0.05 sigma; the same rows solved twice in another lane order differ
    by at most 0.21 ppm.
  - Second campaign [M] (the maintainer decided, after an audit of every choice against the papers). Data: each planet
    is fitted on the product its paper adopts for its main result, as published. WASP-96b: the R = 300 files of the
    same reduction (the paper sets its R = 100 retrieval aside, "the SO2 feature is not fully resolved at this
    resolution", arXiv:2604.05049 Sec. IV.2; 164 bins fitted). WASP-166b: the constant 0.01797 um bins (Eureka! v81,
    arXiv:2501.00609 App. A.4; 124). HD 189733b: the 139 published bins, split at the file's one wavelength reset
    (114; the first survey's file was binned here and ran R 75-184). WASP-39b, WASP-107b and HD 209458b as before.
    WASP-107b stays binned here from R 950 to R 100: the R 1000 tables take bins up to R 500 (`LSF_R_SAFETY`). Its
    native points scatter about their R 100 bin means as noise does from 3.3 um on (chi2 40.3 for 38 dof at 3.95-4.15
    um) but not at 2.87-3.3 um (168.9 for 112, +3.8 sigma): structure in the bins or errors too small, open. So
    `obs_max_bin_R` is 500, the model's own limit, and rp_cm is the median depth of the fitted bins. The conversion
    (units, half-widths to edges, nothing else) is `scratch/survey_data/build_products.py`, with the originals and
    their checksums in `scratch/survey_data/raw/`. Deep temperature: Tint uniform in place of T at 1 bar
    (100-550 K in this campaign, 100-700 K in the final specs, the top from Thorngren et al. 2019's hottest interiors;
    the maintainer decided).
    In the papers read, Tint is fixed or sampled within 30-550 K; one data paper samples a deep temperature, at 10
    bar, in another profile (POSEIDON's gradient profile, WASP-166b) [I, the audit's readers]. With T at 1 bar the window and the Guillot solution kept
    13-27% of the T-P box, and 31-59% of it had no solution; with Tint (measured at 100-550 K) they keep 62-77% [M, 2e5 draws per planet],
    the rest lost above 2980 K at depth. A 3380 K ceiling (the k-tables end at 3400 K; it needs another H2-H2 CIA
    table) would keep 70-83%: not done. Each case file now states the P_t, step cap and photolysis cadence that run.
  - Second campaign, shared choices (the maintainer decided: the published or default choice wherever one exists;
    sources and sizes in the audit of the first survey, the git-ignored `scratch/survey_audit/survey_choices.md`).
    System: R*, Mp and Teff from one published solution per planet (Mancini+2018, Piaulet+2021, Hellier+2014,
    Hellier+2019, Stassun+2017 for both HD planets); a/R* from the JWST data paper's own fit (11.390, 18.0923, 8.9890,
    11.57, 8.88, 8.84), so a = (a/R*) R* and Teq = Teff / sqrt(2 a/R*). No data paper states a full set of system
    numbers, so this is the nearest rule to "the paper's own values". The mass is fixed (`infer_lnM: false`): it acted
    in the RT only. Stellar flux: the three Sun-like hosts read upstream's solar file with their own radius and no Teff
    scaling (upstream's HD 209458b recipe); WASP-39's file is scaled by (0.932 / 0.939)^2, the rule of the HD 189733
    file. Data: every published bin the model band covers (2.30-5.25 um in the spec; 59, 61, 176, 132, 139 and 69 bins);
    HD 209458b is the Eureka! columns as published, one group and no offset, as its authors fitted it (no row is
    assigned to a visit here). Cloud: the grey deck with a free top pressure, 1e-8 bar to the RT bottom (every data
    paper has a top pressure or a cloud fraction); this choice is withdrawn with the fits made under it ("Superseded
    designs", the grey-deck survey fits). Sampler and step cap: 1000 live points, n_eff 5000, cap 5000 and warm starts
    ("Warm starts"). Priors: metallicity 0.1x to 1000x solar (a published WASP-96b value is 0.23x; a cold nominal solve
    at 0.1x certifies on WASP-96b in 1076 steps and on HD 209458b in 1250 [M, daw CPU, the first campaign's case
    files]), radius -18% to +22%; the Kzz and C/O edges stay, and a posterior that piles at the Kzz 1e7 floor is
    reported as an upper limit, with no rerun (the maintainer decided). WASP-107b stays binned to R 100, the one
    exception to "as published", with no side run at R 500. Offsets and error inflation are one rule for every planet,
    though WASP-107b's paper fits neither: its fitted offset is reported. The planet numbers and the nominal atmosphere
    files come from `scratch/survey_data/build_cases.py`, whose recipe rebuilds the first survey's atmosphere files byte
    for byte and its 1 bar radii to 1e-6.
  - Second campaign, two choices kept with their measured size (the maintainer decided). Network: the survey keeps
    vulcan3's `N + CS -> S + CN` row. Against upstream's `S + CN -> N + CS` on 528 cold prior draws [M, GH200, vulcan3
    `ae17ec8`, `e2e_check.py compare`]: WASP-39b 415 draws certified on both, worst bin 2.69 sigma, columns to 1.61
    dex (p95 0.0035), |dlogL| of good fits to 0.56; WASP-107b 424, 10.3 sigma, 2.78 dex (p95 0.0068), 1.05. Most
    draws do not move and a tail does: an uncertainty in HCN to state beside any result that rests on HCN, with no
    re-solve on upstream's row (the maintainer decided). The other rewritten row (`CN + HNCO`) moves nothing, and vulcan3 `d3855be` against
    `ae17ec8` is identical on the same draws. Stellar UV: the three Sun-like hosts keep the plain solar file. HST
    spectra of HD 209458 and WASP-166 put the measured flux at 1.8-3.0 times the solar file at 125-300 nm. On the
    nominal columns [M, cold solves, daw CPU, the solar file with its 114-400 nm rows replaced by the measured ones]
    that moves SO2 by up to 1.2-1.3 dex near 5e-6 bar, and the R = 100 depth by at most 18.1 ppm on HD 209458b (2.9
    um; SO2 band -3.3 ppm mean; median data error 30.5 ppm) and 6.4 ppm on WASP-166b (4.3 um; SO2 band -1.1 ppm;
    median error 52.4 ppm). No retrieval with the measured files is planned; they are an in-house splice, kept
    untracked.
  - Data [M]: WASP-39b Carter & May G395H (`data/cm24_wasp39b`, 53 bins in the window); WASP-107b Sing+2024 G395H
    (copied into `data/survey/w107b` with its stellar flux: the maintainer decided the survey uses no file of the
    earlier WASP-107b case; 55); WASP-96b Zenodo 17065171 (exoTEDRF / exoUPRF, PriorLD_Slope, R100; 55 fitted, the cap
    drops a 3.712 um remnant at R 269); WASP-166b Zenodo 15122285 (Eureka! v79 R100; `bin_width` is a half-width, the
    rp^2 errors averaged; 58). The converted files match the raw ones to the printed digits. The window drops 5 blue and
    1 red bin of each WASP-39b and WASP-107b product the earlier runs fitted.
  - NIRCam pair [M]: F322W2 and F444W are separate visits, the F322W2 group the offset reference. Both published files
    merge the filters without a label; each lists the F322W2 block, then the F444W block (one wavelength reset), and the
    block is the visit; the ~3.9-4.0 um overlap bins stay in both groups (a split at 3.90 um puts seven HD 189733b bins
    in the wrong visit). HD 189733b: Zenodo 11459715 (Fu+2024), 83 + 56 bins of ~0.02 um binned to R100 within each
    block (51 + 25; mean depth and total inverse variance kept); 58 in the window. The file is the spectrum Fu+2024
    fitted, after their unocculted-spot (2.7% / 1% dimming, 4250 K) and nightside (1011 K) corrections [M]: 139 points
    as their Fig. 2, chi2/N 1.057 against the archive's free-retrieval model (theirs 1.06), and its F444W - F322W2 level
    sits -8 ppm from that model where the visit-dependent spot dilution they removed is ~+126 ppm [E, blackbody
    estimate; the nightside term, 4-28 ppm, is not separable]; the record's zip holds no other spectrum. Their VULCAN
    used Moses+2011's spectrum (their ref. 86), this case's file. HD 209458b: Zenodo 10557924 (Xue+2024, Eureka!, the
    reduction their retrievals use), 41 + 28 channels of 0.04 um (Xue+2024 Sec. 2, 69 channels) with the SPARTA channel
    edges; the Eureka! edges differ on rows 37-43 only, as display labels, and those rows' errors are 0.04 um errors
    (Eureka!/SPARTA 1.04-1.14, against 1.089 +- 0.039 on the 62 rows with equal edges; a 0.02 um channel would be ~1.54)
    [M]. Row 37 is the F322W2 3.84-3.88 channel (labelled 3.86 +- 0.01); rows 38-43 are both visits' overlap channels
    interleaved at centre -/+ 0.01, the -0.01 row F444W and the +0.01 row F322W2: that order puts all six error ratios
    within 1.4 sigma of the 62 rows, the other order four at 5-7 sigma. All 69 kept, 56 in the window. Pairing rows
    38-43 in SPARTA's row order biases the F444W offset by up to ~18 ppm; dropping them loses the overlap that ties the
    two visits. NIRCam ends at 5.0 um, and the window cuts its 2.4-2.87 um H2O band, the published C/O driver for both
    NIRCam planets.
  - Left out (the maintainer decided). HAT-P-1b: no public reduced spectrum (MAST raw only). WASP-80b: CS2
    (arXiv:2604.13168), no opacity table. WASP-52b: its G395H spectrum needs stellar contamination (arXiv:2609.21810).
    HIP 67522b: young host, disputed mass. HAT-P-26b: added and submitted (104992), then dropped before its run started;
    its spec and inputs are last in `fc0c838`. Reserves: WASP-127b (~10% of the flux in the slit), HAT-P-12b (G395M; its
    CH4 depletion meets the 10 bar bottom). GO 5924 (the Grand Tour, 25 giants, one homogeneous reduction) would replace
    the per-paper products once its spectra are public.
  - An independent review of the setup found no conversion or unit error. Kept and disclosed: the archive's a/R*
    disagrees with the transit fits (WASP-96b 9.28 against 8.989, WASP-166b 11.30 against 11.83): R*/a sets the UV
    dilution (6-10%) and R* moves rp_cm 3-5%, inside the lnR0 prior; for the three solar-analog hosts the solar flux
    keeps the solar UV shape (enhanced FUV depletes SO2, Tsai+2023; HD 189733 is an active K2V), and a UV bracket is a
    sensitivity run, not done. With the first campaign's T at 1 bar prior the window and the Guillot solution accepted
    ~16, 25, 15, 15, 20 and 13% of the T-P prior
    box for WASP-39b, -107b, -96b, -166b, HD 189733b and HD 209458b [E, two reviews' replays; the WASP-39b batch on daw
    kept 96 of 672, 14%]: report the accepted joint prior.
  - Pre-launch check [M] (daw CPU, the `solo_cpu` rung of `validation/e2e_check.py`, 96 in-window draws per planet at
    seed 0, the decided priors and UV, `count_max` 5000, rtol 0.2; 4.8 h at 16 processes, ~10 GB each): certified 60,
    65, 66, 60, 70 and 63 of 96 (WASP-39b, -107b, -96b, -166b, HD 189733b, HD 209458b), every certified draw with a
    finite log L. By log10 Kzz: 6-7 kept 0 of 12-16 on the four G395 planets and 1 of 14 on each NIRCam planet; 7-8 kept
    4-12 of 14-17 (27-75%); 8 and above 70-100%. Designed corners (from the prior-midpoint origin since replaced,
    "Launch guards"): on WASP-107b every low-Kzz corner and the C/O 0.027 corner exhausted the cap.
  - Independent review. Science [verified against the papers]: the C/O floor 0.10 sat inside the 1-sigma range of HD
    209458b (0.11 +0.12/-0.06, Xue+2024) and HD 189733b (0.12 +0.02/-0.01, Fu+2024) and under WASP-107b's Welbanks-bands
    fit; the 1x metallicity floor sat near HD 209458b's 3 +4/-1x; the bolometric solar scaling keeps the solar UV shape,
    3-5x above a 5052 K photosphere's ratio at 170-230 nm (HD 189733) and ~0.7x at 6050-6091 K (WASP-166, HD 209458), a
    host-temperature-correlated UV in the SO2-destroying band, and HD 189733's Ly-alpha in the solar-scaled file is ~5x
    below its measured value [I, review]. The maintainer decided: the C/O floor 0.025 and, for the first campaign,
    the metallicity floor 0.3x solar (the second campaign's is 0.1x), and each host's published UV ("Rules"). Inferred, disclose: the G395H detector gap
    (3.72-3.82 um) removes part of the H2S band for the three G395H planets, which NIRCam and G395M keep.
  - Absorber screen [M] (`validation/opacity_leave_one_out.py --spec runs/survey/<planet>.yaml`, the 13 tabled species
    the survey's 12-molecule list left out, gate min(5 ppm, 0.1 sigma) per bin; daw CPU, retrieval `33ba761` with
    uncommitted edits; logs in `scratch/absorber_screen*/`). `--states 4 --seed 0` screened 2, 3, 1, 2 and 2 certified
    states on WASP-39b, -107b, -96b, -166b and HD 209458b and none on HD 189733b; `--states 3` at seeds 1-3 on HD
    189733b screened 2, 1 and 3. Over the gate: H2CO on WASP-107b (6.39 ppm at 3.553 um, 0.188 sigma, 3 of 55 bins) and
    CS on HD 189733b (3.18 ppm at 3.910 um, 0.152 sigma, 6 of 58 bins, seed 1); every other species on every planet, and
    H2CO and CS on the other four, below it. The maintainer decided one list for all six planets: every survey spec
    adds H2CO and CS (14 molecules), a new target for every survey run. Cold certification limited the screen: 15 of the
    25 first states (the nominal state where it is in the window, and prior draws) and 3 of the 9 HD 189733b draws did
    not certify; the 3 stopped at the 5000-step cap (stop reason 3 after 5001 steps), and the first screen's logs do not
    record the 15's stop reason.
  - The gate is a flat 10 ppm per bin (the maintainer decided), not min(5 ppm, 0.1 sigma). The screen on the 15
    final survey specs (11 omitted species, `--spec runs/survey/<planet>_all.yaml`; daw CPU, retrieval `64127c9`)
    [M]: NS on HAT-P-12b 5.46 ppm (0.029 sigma, 8.125 um, 1 of 178 bins), CN on WASP-107b 4.66 ppm (0.109 sigma,
    1.097 um, 1 bin), NS on WASP-80b 4.00 ppm, C2H4 at most 2.93 ppm (WASP-80b), every other species under
    2.6 ppm. NS and CN failed the old gate by one bin each; the maintainer decided to leave both out. All 15 pass
    the new gate. This screen drew C/O up to 0.70 only; the prior now reaches 1.20, and C2H4 has been added since.
    Above C/O 1 the gate fails [M, leave-one-out of CN, CH3, C2, CH and NS, clear sky, on the ten certified cold
    columns (three planets, C/O 1.05 and 1.20) picked for the largest photospheric abundance of one of them; daw
    CPU, `scratch/co_wide/co_loo_omitted.py`]. CN 334 ppm at 1.10 um on WASP-39b (6.6 bin errors, 15 of 180 bins
    over the gate; Tirr 2223 K, C/O 1.05) and 14 ppm on WASP-15b; C2 115 ppm at 2.78 um on WASP-15b (1.6 bin
    errors, 25 of 60 bins; Tirr 3153 K, C/O 1.20) and 31 ppm on HD 209458b; CH3 27 ppm at 9.88 um on WASP-39b (0.15)
    and CH 15 ppm on WASP-15b (0.3); NS at most 2.8 ppm. Only hot columns: CN passes a VMR of 1e-7 in the
    photosphere in 2 of WASP-39b's 26 certified columns at these C/O. NO, NH, OH, N2O and H2O2 were not run: none is
    more abundant above C/O 1 than below it, NH excepted, which stays under 1e-8. The maintainer
    decided: CN and C2 join every survey spec (18 molecules); CH3 and CH stay out although over the gate, each under
    0.35 of a bin error. Cost [M, the WASP-39b spec's RT on 32 certified columns in chunks of 16, one 48 GB RTX 6000
    Ada, FP64]: 9.81 against 8.49 s (+16 %), peak 39.24 against 38.42 GiB; not measured on a GH200.
  - Sensitivity specs beside the six (the maintainer decided; each is its own spec, restating its planet's keys, and
    changes one thing). `hd189733b_so_wide.yaml`: the S/O ceiling at 100x solar. `wasp39b_soss.yaml`: the NIRISS SOSS
    orders of the same Carter & May product added as the bluest group (the offset reference), the window's blue edge at
    1.02 um, the survey's model and priors otherwise; `obs_max_bin_R` 500 keeps the two masked-gap remnant bins (R 252
    and 464) that the earlier case's 200 dropped. Both ran under the grey deck and are withdrawn with the six.
    `wasp39b_soss_powerlaw.yaml` and `hd189733b_so_wide_powerlaw.yaml` are their twins under the power-law cloud
    ("Runs", wasp39b_soss_powerlaw; the HD 189733b cloud test below). Short-wavelength spectra are not added to the
    other planets: the survey would then not have them for every planet (the maintainer's first reading, not yet a
    decision).
  - The 10000-step campaign (the maintainer decided): the six planets again with `count_max` 10000, the step cap alone
    changed (`runs/survey/<planet>_cap10k.yaml`, each restating its planet's keys; n_eff, live points, rtol and warm
    starts as the base). The maintainer accepts up to 72 GPU-hours per planet, so a run the 46 h governor stops is
    resumed once. Why the cap: the low-Kzz rejections ("Warm starts"; the certificates' Kzz caveat [M]: 45-56 % of the
    lowest Kzz bin's in-window draws rejected on WASP-39b, -96b and -166b, 17-21 % on HD 189733b and HD 209458b) and the
    posterior rows a cold solve loses at 5000 (17 of 19 certified at 30000, "Warm starts"). Cost [E]: a batch waits for
    its slowest row, which runs to the cap, so about 1.5-2x per batch: 12-36 h for five planets and 60-80 h for
    WASP-107b against 8-18 h and 40 h at 5000. Its one run (`wasp107b_cap10k`, NAS job 131881, retrieval `93e438c`) was
    stopped after 22 h and its output deleted.
  - The paper's question (the maintainer decided): a census of elemental S/O across the giant planets with a public JWST
    transmission spectrum, as a test of how giants got their heavy elements (sulfur in solids, oxygen mostly in ice and
    gas; Crossfield 2023, arXiv:2303.17622, predicts about stellar O/S from planetesimals and more often superstellar
    O/S from pebbles). WASP-39b and HD 189733b are its benchmark: the S/O measurement is shown sound on them first. Not
    decided: the planet list, the data window, the S/O prior edges and solar against host-star ratios. On the window two
    reviews differ: one would headline a common 2.40-5.00 um window with the broad fit as a sensitivity run, one the
    reverse. A common window exists for both benchmark planets: WASP-39b's NIRCam F322W2 (2.43-3.99 um, in
    `data/cm24_wasp39b/`) with G395H against HD 189733b's NIRCam pair, and that NIRCam spectrum covers G395H's detector
    gap, which sits on the H2S band [M, the files]. JWST GO 5924 is not a 25-planet G395H set: its programme file lists
    4 targets on G395H, 3 on the prism and 9 on NIRISS SOSS alone (0.6-2.8 um, no sulfur band) [M, the public programme
    PDF]. The common-window spec for WASP-39b is `runs/survey/wasp39b_common.yaml`, not submitted: every grism and
    grating bin of the Carter & May product with its centre in 2.40-5.00 um, 119 bins in four groups (NIRISS order 1 14,
    NIRCam F322W2 49, NRS1 30, NRS2 26), three offsets and four error factors, the survey's model and priors [M, the
    loader]. HD 189733b needs no new spec: its survey specs already select all 139 of its bins (2.405-4.974 um), so they
    are its common-window specs [M, the loader]; its two fits, under the grey deck, are withdrawn. Whether NIRISS's 14
    bins (2.41-2.81 um, two of them the masked-gap remnants) belong in the window is open. Planets beyond the six with a
    public reduced transmission spectrum over 2.4-5 um [I, each paper's abstract page and data record, opened; the flags
    are the papers' own]. NIRSpec G395H: WASP-94Ab (Ahrer+2025, arXiv:2505.11224; Zenodo 15430203), WASP-15b (Kirk+2025,
    arXiv:2410.08116; Zenodo 14779026), TrES-4b (Meech+2025, arXiv:2503.24280; Zenodo 15097695), NGTS-2b (Fairman+2026,
    arXiv:2603.18332; Zenodo 18864528; a muted spectrum), KELT-7b (Ahrer+2025, arXiv:2509.12479; Zenodo 17092001; weak
    features), WASP-52b (Pan+2026, arXiv:2609.21810; Zenodo 18734230; starspots, modelled in the paper). G395M: TOI-199b
    (Bello-Arufe+2026, arXiv:2511.15835; Zenodo 17653116). In the record of Fu+2025 (arXiv:2501.02081; Zenodo 13366851),
    beside four of the six: WASP-127b (part of the star's flux outside the slit), WASP-121b (ultra-hot), HIP 67522b (a
    17 Myr host, a disputed mass) and GJ 3470b (under 15 Earth masses). NIRSpec prism: six giants of M dwarfs (Zenodo
    24296970; HATS-6b is Guzman Caloca+2026, arXiv:2608.16990), with stellar contamination. So a census of 15 is
    reachable now only with flagged planets: WASP-94Ab, WASP-15b and TrES-4b carry no flag, and every spectrum is its
    own team's reduction. HAT-P-26b (Gressier+2025, arXiv:2509.16082: SO2 at ln B 13.5 on G395H) has no public reduced
    spectrum that was found. Not opened: the contents of the records' archive files.
  - The sulfur census (the maintainer decided): one survey that replaces the six-planet survey, its
    sensitivity runs and the 10000-step campaign as the paper's data. Question: how much sulfur, relative to oxygen, hot
    giant planets carry. Why a new sample, as reasoned then: S/O was taken to be measured only where the water bands
    below 2.8 um are fitted and the cloud slope is free (on WASP-39b with NIRISS the cloud law alone moved S/O from
    x0.17 under the grey deck to x2.70 under the power-law cloud, "Runs"; that S/O returns its prior on G395H alone was
    seen under the deck only, in a withdrawn fit, and is not tested under a sloped cloud). Sample rule: mass above 0.05
    Jupiter masses; equilibrium temperature 600-2000 K (the model has no metal-oxide opacity); published JWST transit
    spectra in both NIRISS SOSS and NIRSpec G395H or G395M, with the reduced spectra public; a host whose JWST papers
    needed no starspot correction (the model has no term for one). Seven planets pass today: WASP-39b, WASP-96b,
    WASP-107b, WASP-166b, HAT-P-12b, HAT-P-14b and WASP-94Ab; the masses and temperatures of the three new ones are not
    yet read from their papers. Left out: HD 189733b and HD 209458b (NIRCam only, nothing below 2.4 um), WASP-52b and
    the giants of M dwarfs (starspots), KELT-7b (an ultra-hot Jupiter whose paper reports TiO, arXiv:2607.06708),
    TOI-1130b (a mini-Neptune, arXiv:2605.02036) and WASP-17b (no reduced G395H transmission table was found then; it
    was later dropped from the survey, "The survey model after the prior review"). Reduced spectra [I, the NASA Exoplanet Archive `spectra` table, the files
    not opened]: rows for both instruments of WASP-39b (Carter+2024), WASP-107b (NIRISS Krishnamurthy+2026, NIRSpec
    Sing+2024), WASP-166b (Mayo+2025), HAT-P-12b (NIRISS Heinke+2026, arXiv:2604.01219; NIRSpec Crouzet+2025,
    arXiv:2507.18722), HAT-P-14b (Liu+2025, arXiv:2504.08903) and WASP-94Ab (NIRISS Mukherjee+2026, arXiv:2505.10910;
    NIRSpec Ahrer+2025); for WASP-96b NIRISS only (Radica+2023, arXiv:2305.17001), its G395H (Radica+2026,
    arXiv:2604.05049) being in Zenodo 17065171, whose description lists a transmission-spectra folder. Data rule: one
    reduction per instrument, the one its paper adopts for its main result, as published, every bin inside 1.02-5.25 um,
    bins finer than the model takes binned to R 100. Model, the same for every planet: the first campaign's with the
    power-law cloud (the priors of `wasp39b_soss_powerlaw.yaml`), the S/O prior x0.01-100 (x0.1-10 was pressed at both
    ends in the withdrawn grey-deck fits), the blue edge at 1.02 um and `count_max` 10000; warm starts kept; one offset
    and one error factor per instrument; at most four runs at a time. A planet's file holds its own facts only.
    Literature [I, abstract pages opened]: no elemental S/O for a sample from retrievals with the kinetics
    solved in the fit was found; the multi-planet sulfur comparisons are an SO2 band index for 8 planets (Fu+2025,
    arXiv:2501.02081), compiled SO2 abundances for 11 (Gressier+2025, arXiv:2509.16082) and free retrievals of 20 with
    tentative C/S and O/S (Dubey+2026, arXiv:2611.26548). The sample is set by which planets have the data, not by a
    target count. Not in the census (the maintainer decided): sloped-cloud twins of the old runs, photochemistry-off
    fits, cold three-seed fits and a mid-infrared prediction test. Not decided: a recovery test on synthetic data with a
    known S/O. Stated limits: the ratios are against solar (no host sulfur abundance was found for these stars), and the
    model is one-dimensional.
  - The maximalist survey (the maintainer decided): one fit per planet on every published reduced JWST transit
    spectrum of it inside the model band, MIRI LRS included, with one offset per instrument or detector. A split into
    a 1.0-5.3 um fit and a separate MIRI fit, and a common 2.8-5.2 um window, were both proposed and not adopted.
    This replaces the census's data rule (bins inside 1.02-5.25 um). As Dubey et al. (2026, arXiv:2611.26548) do:
    the published spectra as they are, the published errors with no inflation factor
    (`infer_noise_inflation: false`, and no rerun at the earlier factor), offsets within +/-500 ppm (now +/-600). Ours: one
    reduction per instrument (the one its paper adopts for its main result), and the mass fixed at that time (`infer_lnM:
    false`; every spec now samples it), which overrode two outside reviews; Dubey et al. free the gravity for some planets. No H- and no CS2
    opacity is added, and no starspot term is fitted: a planet whose own paper fitted one is kept with that named
    (the maintainer decided; WASP-107b, HAT-P-26b and HAT-P-12b), and the one-dimensional terminator is a stated limit.
    Coverage in population papers [M, the papers' text]: Dubey et al. (2026) fit every published spectrum of a
    planet, HST included, with no common range ("We did not require continuous wavelength coverage"), on one baseline
    set-up with extensions "only when motivated by wavelength coverage, retrieval statistics, or previous dedicated
    analyses", the SiO2 cloud of WASP-17b among them. For "a small number of targets" they "exclude overlapping
    spectral segments": WASP-39b is fitted on NIRISS SOSS, G395H and MIRI, with NIRCam F322W2 and the PRISM left
    out (G395H kept "because it extends to the chemically important 5 um region"), and WASP-107b's MIRI is left
    out for its tension with the HST and NIRCam spectra (reduced chi-square 1.60 without it, 2.59 with). Ahrer et al. (2026, arXiv:2612.07155) fit seven hot Jupiters on
    G395H alone with a grey deck, an isothermal profile and a detector offset.
    The planets [M for the wavelength ranges of the files; I for the papers' data links, read once]: WASP-107b,
    TOI-1130b, HAT-P-12b, HAT-P-26b, WASP-39b, HD 189733b, WASP-166b, WASP-96b, WASP-127b, HD 209458b, NGTS-2b,
    WASP-94Ab, HAT-P-30b, WASP-15b and TrES-4b, fifteen with a public table over 2.8-5.0 um, and Kepler-12b (below);
    WASP-17b was a sixteenth until the maintainer dropped it ("The survey model after the prior review"). The four
    above 1500 K of the fifteen are kept though their S/O may be a limit only. HAT-P-1b passes the rules and has no
    public table (its paper links the MAST observations only). Zenodo 23244472 [M, the files opened] holds the data
    of Ahrer et al. (2026) and Kirk et al. (2026, arXiv:2612.07154): Eureka! and Tiberius spectra at R 100 and R 400
    per detector for HAT-P-30b, KELT-7b, NGTS-2b, TrES-4b, WASP-15b, WASP-17b and WASP-94Ab (bin centre, full width,
    depth, error). Left out: WASP-80b (its public table ends at
    4.06 um; the paper with its 2.4-10 um spectrum, arXiv:2604.13168, gives no data link and fits occulted starspots
    in its light curves [M, the paper's text]; CS2 has only room-temperature line data [I]), WASP-69b (nothing
    published at 4 um), KELT-7b (above 1800 K [I]).
    The cloud. `cloud_model` takes one value, so one fit has one cloud. `mie` is the Mie extinction of one condensate
    from a table (SiO2, MgSiO3 or Mg2SiO4; vulcan-forward notes "Aerosol") with two free numbers, the amount and the
    median grain radius, uniformly mixed; it replaces the power-law cloud, so a spectrum that needs both a slope and
    a feature has no model here. The width 0.5 of the tables is the value Mullens et al. (2024, arXiv:2410.19253)
    assume throughout. Priors in the specs: log10 X from -11 to 0, the SiO2 mass-fraction prior of Dubey et al.
    (2026), and log10 radius from -3 to 1, the whole table and the size range of Mullens et al.'s database, whose own
    fits of HD 189733b sampled -3 to -1 [M, both papers' text]. What each MIRI paper reports [M, the papers' text,
    but for WASP-39b]: WASP-17b quartz at 8.6 um (Grant et al. 2023, arXiv:2310.08637); HD 209458b magnesium
    silicates, "most likely" amorphous Mg2SiO4 or its mix with MgSiO3 (arXiv:2606.00177); WASP-107b silicate clouds
    with no material singled out: alone, against a featureless cloud, SiO 7.8 sigma, MgSiO3 6.6 and SiO2 5.1 (Dyrek
    et al. 2024, arXiv:2311.12515, its supplementary table 3); WASP-39b no known aerosol
    feature ("Literature (WASP-39b comparison set)" [I]). The feature
    overlaps SO2's 8.7 um band, and under the power-law cloud the model left a +300 to +630 ppm excess at 6.5-11 um
    on WASP-107b ("Design records", WASP-107b case). The first cloud rule (the maintainer decided; replaced below): the power-law cloud
    for every planet, and `mie` in its place only where the planet's own MIRI paper reports a silicate feature, with
    that paper's material: WASP-17b SiO2 (since dropped), HD 209458b Mg2SiO4, and WASP-107b MgSiO3, the best-ranked material with a
    table here, with its MIRI data in (Dubey et al. leave them out); WASP-39b and HAT-P-12b keep the power law.
    Four more rules (the maintainer decided, each over the alternative named). Overlap: where two instruments cover
    the same wavelengths one is fitted, the one Dubey et al. fit: G395H on WASP-39b (NIRCam and the PRISM out), NIRCam
    on WASP-107b (2.46-5.04 um, against G395H at 2.74-5.16 um); no other planet of the sample has such an overlap
    [M, the downloaded files' ranges]. Over: every instrument with its own offset. Missing opacity (the maintainer
    decided): only the wavelengths where the planet's own paper needed an opacity the model lacks are left out, the
    planet only if they are the whole spectrum. Its one case was WASP-17b's NIRISS bins below 1.6 um, where Louie et
    al. 2025 place the H- continuum ("0.4 to 1.5-1.6 um"; H- preferred at 5.1 sigma), and WASP-17b has since been
    dropped ("The survey model after the prior review"). Neither the WASP-94Ab NIRISS paper, arXiv:2505.10910, nor the
    Kepler-12b paper mentions H- [M, text search]. Over: leaving the whole spectrum out.
    Kepler-12b is in, on the limb-averaged PRISM spectrum its paper (arXiv:2611.41912) publishes, the mean of two
    visits, at OSF T654A [M, the record's file list], with the visit difference named beside its result: its
    limb-averaged retrieval agrees with its two-limb one and disfavours a starspot term (ln B = -1.6), but a cloud
    that varies between the visits is preferred at ln B = 6.5, H2S is detected in the first visit only, and its
    likelihood uses the full covariance where ours is diagonal [M, the paper's text]. Over: leaving it out for the
    visit difference. Host UV: the host's own MUSCLES spectrum where one exists (HAT-P-12, HAT-P-26, WASP-127 and
    WASP-17 are among the eleven stars of the v23-v24 release [M, the archive's directory]), else the composite the
    planet's own photochemistry paper used (WASP-39, HD 189733), else the MUSCLES star nearest in effective
    temperature (HD 85512, HD 149026, WASP-77A, WASP-17) [I for the assignments]; under it HD 209458, WASP-166 and
    WASP-96 leave the solar file. Over: keeping the files in use. The case files follow a later rule instead [M, the case
    configs' comments and the files]: the host's own MUSCLES spectrum, else the MUSCLES star nearest in Teff, so
    HD 189733 reads MUSCLES HAT-P-26 and WASP-39 reads MUSCLES TOI-193. That later rule stands (the maintainer decided): no composites.
    Likewise the cloud: the specs give every planet the power law and add one Mie condensate (`powerlaw_mie`) on the
    five with MIRI data, MgSiO3 on all of them (the maintainer decided; the survey repository's extensive_methods.md
    "Clouds" holds the reasons and what Mg2SiO4 does instead). The HD 209458b runs so far used Mg2SiO4. This replaces the
    rule above. Against vulcan3's packaged
    files (Moses+2011 at r_star 0.805, Tsai+2023 at 0.932), at each case's own stellar radius, the band-integrated
    surface flux is, for HD 189733, 0.18x at 10-121 nm, 0.15x at Lyman alpha, 0.26x at 122-200 nm, 0.63x at
    200-300 nm and 1.27x at 300-400 nm; for WASP-39, 2.4x, 0.65x, 0.65x, 0.69x and 0.72x. The sample was then seventeen planets with data;
    it is fifteen now ("Current state").
    The band is the spec's `nu_min`/`nu_max`, not the engine's: vulcan-forward accepts 1-15 um
    (`constants.check_band`). In the code [M, the tests named]: the spec states `mie_species`, `mie_ln_sigma` and the
    two priors; a radius prior outside the table is refused at load and at the build (`tests/test_run_nautilus.py`,
    `tests/test_retrieval_forward_stub.py`); the run target holds the table's hash (`tests/test_provenance.py`).
    The first spec at these settings: `runs/survey/wasp39b_all.yaml`, WASP-39b on NIRISS SOSS, G395H
    and MIRI LRS (the set Dubey et al. fit), 1.02-12.05 um, the band to 826 cm^-1, the power-law cloud, the
    10000-step config and the S/O prior x0.01-100. It passes `--dry-run` (528 lanes), and
    on a CPU it builds on the real data (180 bins, 2483 bands) and two prior draws solve cold, both certified with
    finite spectra, the cloud adding up to 3852 and 271 ppm [M, solver `fast`, vulcan-forward `feb075d`; 766 s].
    The MIRI file, `data/cm24_wasp39b/MIRI_LRS_Powell2024.csv`,
    is the Eureka! reduction of Powell et al. (2024, 2024Natur.626..979P; its fiducial one by "Literature (WASP-39b
    comparison set)" [I]) as the NASA Exoplanet Archive serves it (`WASP_39_b_3.11466_5352_3.tbl`): 28 bins of 0.25
    um over 5.0-12.0 um, the depth in percent converted to Rp/Rs with the error divided by twice the ratio. On a CPU
    the same data and band under each of the three Mie tables (specs of the withdrawn two-fit plan, since deleted)
    builds (180 bins, 2483 bands) and two prior draws solve cold, both
    certified with finite spectra; the cloud adds up to 1661 (SiO2), 1596 (MgSiO3) and 1591 ppm (Mg2SiO4) in the
    cloudy draw and under 2 ppm in the other [M, retrieval `3b66f33`, vulcan-forward `feb075d`, before the amount
    prior changed; about 745 s each]. Not run: any GPU batch at this band, the RT ladder gates past 5.26 um.
    The whole survey, built (the maintainer asked for it ready to go): one spec per planet, `runs/survey/<planet>_all.yaml`
    (seventeen then, fifteen now, WASP-39b's above among them), each passing `--dry-run` and loading its bins on the model grid [M]. The
    inputs come from `scratch/survey_build/` (git-ignored; the planet table is `planets.py`). Its nominal atmosphere
    recipe rebuilds five of the six earlier atmosphere files byte for byte and their 1 bar radii to 1e-4 to 4e-4, not
    the 1e-6 the lost script reached [M]. Shared choices beyond the rules above (the maintainer asked for the minimum
    method, copied from population papers): one reduction per instrument, the one its paper adopts; for a planet in
    Zenodo 23244472 its Eureka! R100 files per detector (NGTS-2b, HAT-P-30b, WASP-15b, TrES-4b, and WASP-94Ab's
    G395H), the homogeneous reduction of Ahrer et al. 2026; a single-file G395H spectrum split at 3.78 um
    into two detector groups; data from 1.02 um (no Na or K opacity); a file whose width column is half the bin
    spacing read as half widths (WASP-107b's Welbanks et al. 2024 files) [M]. Kepler-12b's error is the square root of
    its covariance's diagonal, within 0.3% of its independent errors at the median ; the bins' correlations are small (mean off-diagonal 0.0055, none above 0.1), mostly a
    common shift the free radius absorbs (a uniform 1-sigma shift scores chi-square 106 on the full matrix, 174 on the
    diagonal) [M]. No planet gets a parameter of its own beyond one offset per extra instrument group. Host UV: a MUSCLES
    adapt-const-res SED scaled so its flux plus a blackbody tail past 5.5 um is sigma Teff^4 of the host, the recipe
    of the WASP-107b file, which it reproduces to 1e-3 [M]; assignments in each config's comment. The T-P profile stays
    the four-number Guillot profile (the maintainer decided; isothermal not used): petitRADTRANS's Guillot function is this profile, and its modified six-number
    profile (Molliere et al. 2019) is in no population paper read. Dubey et al. use an isothermal profile, which beat
    Guillot on evidence for every planet in their free-chemistry fits [M, the paper's text]; Guillot is kept because
    Kzz rests on the deep temperature through quenching, as both outside reviews argued. On a CPU two new cases build on
    their real data and two prior draws each solve cold, all certified with finite spectra [M, solver `fast`,
    `scratch/survey_specs/prove_build.py`]: `wasp17b_all`, since dropped (144 bins, 2483 bands, the SiO2 cloud adding up to 179 ppm;
    985 s) and `toi1130b_all` (104 bins, 1650 bands; 776 s). Not run: any GPU fit, the RT ladder past 5.26 um, a CPU
    build of the other new cases. Candidates not yet in, with what stops each, against the sample rules
    (0.05-1.5 Jupiter masses, 700-1800 K) [I: the papers' text, quotes checked word for word; data records not opened]:
    WASP-52b (0.46 MJ, ~1300 K, G395H, Zenodo 18734230): its paper prefers unocculted spots (ln B 5.7) and calls the
    atmosphere-only fit reasonable, so it passes the starspot rule with a note; only the download is missing.
    WASP-80b (0.54 MJ, 825 K): CS2 at 4.6 and 6.5 um (ln B 17.9, arXiv:2604.13168, whose 2.45-10 um spectrum is not
    public); its public NIRCam F322W2 table (on disk) ends at 4.06 um, outside both CS2 bands, but holds no CO2 or SO2
    band. HAT-P-14b (1624 K, NIRISS + G395H, arXiv:2504.08903): 3.44 MJ, above the mass rule. KELT-7b (1.39 MJ, its
    BOWIE-ALIGN files on disk): 2048 K, TiO reported. HATS-6b (0.32 MJ, ~713 K, PRISM, Zenodo 21500595): M-dwarf host,
    spot and no-spot fits both kept, CS2 a free species with no stated need, an unexplained 3 um excess. TOI-5205b
    (1.08 MJ, 733 K, PRISM): spots dominate below 3 um; the spectra are the journal's data behind the figure. HAT-P-1b:
    no public reduced spectrum. HATS-75b (0.49 MJ, 770 K, PRISM): no public spectrum, spots preferred. WASP-69b:
    NIRISS to 2.82 um only. HIP 67522b: 0.045 MJ, disputed, a young host. Out on temperature: WASP-121b and LTT 9779b
    (hot), TOI-5293Ab (~680 K). TrES-4b, in the sample, has Teq 1826 K by the survey's formula (Teff/sqrt(2 a/R*)),
    above the 1800 K rule [M]. The ladders past 5.26 um (`resolution_ladder.py`
    without `--jacobian` and `top_pressure_ladder.py`, the five MIRI specs, cold nominal column, laptop CPU, retrieval
    `fcf3ffd`, about 3-5 min each) [M]: `art_nlayer` 100 against 150, gate 5 ppm: WASP-39b 4.12, HD 209458b 0.74 (pass);
    WASP-17b 5.17, WASP-107b 5.59, HAT-P-12b 23.10 (fail); 150 against 225: 4.09, 0.33, 1.01, 1.70 and 16.23. Model top
    one decade higher: WASP-39b 3.95, WASP-17b 1.44 (pass), WASP-107b 11.11 ppm (fail), HD 209458b 0.34 (pass),
    HAT-P-12b 6.64 (fail). The layer count stays 100 in every survey spec (the maintainer decided), the count of the
    population papers: Dubey et al. 2026 (100 layers, 1e2-1e-7 bar), Ahrer et al. 2026 (100, 1e2-1e-8 bar), and the
    single-planet papers of TrES-4b, KELT-7b, NGTS-2b, WASP-52b, HD 209458b and Kepler-12b read here (all 100) [M, the
    papers' text]; ours spans 7 to 1e-9 bar, about the same 10 layers per decade. Then the grid of every survey case (the maintainer decided): 100 RT
    layers from 10 bar (`art_pbtm_bar`, then also the chemistry bottom `P_b`, which is now 100 bar) to 1e-8 bar (`P_t`, which the engine makes the
    RT top), chemistry `nz` 100, and a ladder gate of 25 ppm for every case (`validation/_artifact.GATE_PPM`; the
    opacity leave-one-out check keeps its own 5 ppm). The ladder numbers above are on the earlier 7 bar / 1e-9 bar
    grid. On the current grid (10 bar to 1e-8 bar, chemistry from 100 bar, `resolution_ladder.py` without `--jacobian`,
    daw GPU, retrieval `5b03e34`) [M]: 100 against 150 layers moves the binned depth by at most 8.94 ppm (HAT-P-26b),
    then HAT-P-12b 6.76, WASP-127b 2.65, Kepler-12b 1.83, HD 189733b 1.26, WASP-94Ab 1.05, WASP-39b 0.96, HD 209458b
    0.69, WASP-96b 0.53, NGTS-2b 0.52, WASP-166b 0.49, WASP-15b 0.34, HAT-P-30b 0.26, TOI-1130b 0.04 ppm: all 14 pass the
    25 ppm gate. The maintainer accepts 100 layers with this error. The model top one decade higher (1e-8 against 1e-9 bar,
    `top_pressure_ladder.py`, same grid, daw GPU) [M]: WASP-39b 19.44, HAT-P-12b 18.44, WASP-127b 11.14, HAT-P-26b 10.75,
    Kepler-12b 4.64, WASP-166b 1.62, HD 189733b 1.47, WASP-94Ab 1.41, HD 209458b 0.97, WASP-15b 0.72, NGTS-2b 0.66,
    HAT-P-30b 0.39, WASP-96b 0.22, TOI-1130b 0.10 ppm: all 14 pass the 25 ppm gate. The earlier campaigns' configs are deleted ("Current
    state"). The three Mie tables are on the NAS front
    end and daw, copied from the local build (identical SHA-256); the front end's `python3` module has no numpy, so
    `fetch_aerosol` does not run there.
  - The HD 189733b cloud test (the maintainer decided): one planet before the census, HD 189733b. Why: both
    its fits used the grey deck and are withdrawn, and on WASP-39b the cloud law alone moved S/O from x0.17 to x2.70
    ("Runs", wasp39b_soss_powerlaw). Spec: `runs/survey/hd189733b_so_wide_powerlaw.yaml`, `hd189733b_so_wide.yaml` with
    the power-law cloud and the cloud priors of `wasp39b_soss_powerlaw.yaml`. The resolved settings differ from the
    twin's in the cloud keys alone (11 sampled parameters against 10) [M, the loader on the two specs]; the retrieval
    `src/` differs from the twin's in the report code alone (`fit_quality.py`, `nautilus_report.py`), and vulcan3
    `9f75015` and vulcan-forward `f7aca28` are still the heads [M, `git diff --stat`]. Read: S/O above solar under both
    clouds, or not. Its bins span 2.405-4.974 um, so nothing below 2.4 um constrains the cloud slope. Two outside
    reviews, each asked alone, put the census last; one puts HD 189733b first and one WASP-39b. Not decided: if S/O
    stays above solar, fits of the second reduction of the same two transits (Zhang+2025, "Literature") under both
    clouds. The maintainer stopped the run inside its first batch, so the test is not done; the spec stays.
  - The survey model after the prior review (the maintainer decided). One fit per planet: no
    unocculted-spot term and no cloud fraction in the main fit, as the two population
    retrievals (Dubey et al. 2026; Ahrer et al. 2026, arXiv:2612.07155). Changed since (the maintainer decided,
    on an outside review saved in the survey folder's `records/retrieval_method_checks/spots/`): every planet
    also gets a spot sensitivity test beside its main fit, reported as the change in each result; its form
    (`stellar_contamination`, one `f_het` per visit) was never built into the survey specs. Dropped since (the
    maintainer decided): no spot term is fitted for any planet (WASP-107b is back by the survey's sulfur rule, with a caveat:
    "Physics assumptions and limitations"). A planet whose own JWST paper needs a spot term
    on the data used is dropped: WASP-107b (Krishnamurthy et al. 2025, spots at 5.2 sigma on NIRISS; at their spot
    parameters the signal a per-group offset cannot absorb on the survey's WASP-107b bins is chi-square 125 over 318
    bins [M, PHOENIX grid of `stellar.py`]) and WASP-52b (Pan et al. 2026). WASP-107b's survey spectra, configs and run files are deleted (the maintainer decided; the last commit with `data/survey/w107b/` and `runs/survey/wasp107b*.yaml` is `0ee7e38`); it came back on its in-house reductions (`07591fb`). The earlier campaigns' run files are deleted too (the maintainer decided): every `runs/survey/` spec but the fourteen `*_all.yaml`, with the vulcan3 configs, `Kzz` atmospheres and published UV files only they used; the last commit with them is `d17be33`. No H- continuum in any fit: the maintainer
    decided to remove it from both repos (vulcan-forward notes "Superseded designs"), which ends the earlier rule of H-
    only on a planet whose own JWST paper detected it (Dubey et al.'s rule). WASP-17b, the one planet that rule gave H-,
    is dropped from the survey with it (the maintainer decided), and no planet replaces it, also not as the second
    planet of the injection tests, which keep WASP-39b alone (the maintainer decided), so the sample was then fourteen planets: HAT-P-12b,
    HAT-P-26b, HAT-P-30b, HD 189733b, HD 209458b, Kepler-12b, NGTS-2b, TOI-1130b, WASP-15b, WASP-39b, WASP-94Ab,
    WASP-96b, WASP-127b and WASP-166b. WASP-94Ab, Kepler-12b and WASP-127b were removed later (`81d9036`), and HAT-P-1b, WASP-80b,
    WASP-107b and GJ 3470b added (`07591fb`): fifteen planets (`runs/survey/*_all.yaml`). A Saha estimate puts equilibrium log10 X(H-) near -14 at 1500 K and
    -20 at 1000 K, against about -12 for a 3 ppm effect [E]. C/O uniform in the ratio (`c_o_prior_shape: linear`), as
    Ahrer et al. 2026; edge 0.70, raised to 1.20 with the CH4 carbon step ("Evidence behind the rules"). Metallicity 0.1-300x solar (Ahrer et al. use 0.1-100x; room for the Neptune-mass
    planets) and Tint 200-700 K, later 100-700 K (200 K was the floor of the 1D-RCPE grid of Welbanks et al. 2024,
    Nature 630, 836,
    arXiv:2405.11018, 200-550 K in 50 K steps; the top the hottest interiors Thorngren et al. 2019 predict; the
    maintainer decided, the chemistry bottom's cold corner below). log10 kappa_IR -4 to 1. A single bin more than 5 of its errors from the median of its six
    neighbours is dropped (the two bins it dropped were WASP-17b's, both in the published tables [M]). Kept: no error inflation, and at that time the fixed mass
    (every spec now samples it).
    Rebuilt and dry-run under these rules, before the H- removal: WASP-17b, WASP-94Ab, NGTS-2b, HAT-P-30b, WASP-15b, TrES-4b [M]. The ten
    planets whose in-house reduction was then missing ran the same model, priors and chemistry on their published spectra
    (interim specs, the builder's data keys kept from the published-data spec); WASP-80b and HAT-P-1b have none.
    After the runs, S/O is compared by spin-orbit alignment: of the sixteen planets (the fourteen plus WASP-80b and
    HAT-P-1b) 7 are aligned, 4 misaligned and 5 unmeasured or unclear [M, `scratch/survey_decisions/obliquity/
    obliquity.csv`], compared within the F-star hosts since cool hosts are mostly aligned; BOWIE-ALIGN (Ahrer et al.
    2026) found no clear C/O or metallicity difference, and no published study compares S/O.
  - The in-house HAT-P-30b reduction checked against its published spectrum (Ahrer et al. 2026's Eureka! R100 files):
    with a fitted error multiplier (1.29 / 1.33) the bins agree to 0.25 / 0.32 sigma, the sampler floor is 1.2-1.6
    ppm and an injection is recovered unbiased [M]. The remaining +12 ppm on both detectors (NRS2 - NRS1 -0.06 ppm)
    comes mostly from the white-light orbit (a/R* 6.800, i 82.71 deg against the paper's 6.819, 82.75; 1 sigma of its
    errors): the paper's orbit with limb darkening to mu_min 0.10 leaves +1 / +6 ppm [M]. A shift common to both
    detectors is absorbed by the free radius, so nothing changes. The two bins that moved under a jwst 1.12.2 rerun
    (3.596 um 3.1 sigma, 4.736 um 1.0 sigma) are one hot pixel per detector that the older bad-pixel reference file
    (CRDS pmap 1253) leaves unflagged; the current context (pmap 1535) flags it, and our bins match the published ones
    (0.12 / 0.17 sigma) [M, the survey repository's `records/reduction_checks/HAT-P-30b_checks/`: `testA_offset/`, `testB_version_bins/`].
- Eclipse mode (`eclipse: true`): the engine's dayside flux over the star's PHOENIX flux times the area ratio. `lnR0` scales the emitting
  area only, not gravity, and bins are photon-weighted (at most 6.4 ppm from flat weights) [M]. It refuses a patchy cloud, starlight
  contamination, a free mean weight and the Mie cloud. Against a separate petitRADTRANS model of HD 189733b at one parameter set the ratio
  is 1.010 in the median with 0.7 % scatter [M]. The same 1-D profile stands for the whole dayside. HD 189733b's two MIRI visits are
  separate groups: they disagree beyond their errors (chi-square 27.7 for 12 bins, 21.3 after an offset) [M].

## Physics assumptions and limitations (read before publishing a number)

- v4 is never quotable: its outputs were deleted before a cold re-solve of its posterior rows (the maintainer decided).
- With the v5 posterior, report: the accepted joint prior of T1bar (the irradiation term and window reshape the uniform
  prior); the certificate's `derived` block; that lnM acts in the RT only while the chemistry column keeps M0; the
  warm-vs-cold check (500-1000 weighted posterior draws re-solved cold, production chain, same tolerances); the forward
  checks below. logZ_box is comparable only between runs with the same chemistry and rejection rule.
- Guillot T-P, f = 1/4, no convective adjustment: (Tirr, kappa, gamma, the deep parameter) shape one 1D limb; the deep
  parameter is a deep-temperature knob (Tint through v4 and in the survey, T at 1 bar in v5 and the WASP-107b runs). One
  profile drives both grids.
- With a free mass (`infer_lnM`, after v5) the chemistry and the RT share GM e^lnM, but the chemistry holds the config's
  radius near 1 bar and does not follow lnR0, while the RT holds R_ref e^lnR0 at `p_ref_bar`: equal lnM gives equal GM,
  not equal g(P). The Guillot optical depth keeps the case's gravity (M0), so the T-P does not follow lnM. Gravity
  enters that profile only through kappa P / g, and kappa is sampled, so a mass ratio m is the same profile at kappa
  times m: a shift of at most 0.08 dex in log10kappa for a 17 % mass error, which matters only at a kappa prior edge
  (an outside review's check: compensated profiles agree to 4e-13 K) [I]. The anchor difference is
  the RT's gravity e^(-2 lnR0) times the chemistry's at matched GM. On the posteriors it is small: v5's lnR0 0.0275-0.0347
  (95%) makes the chemistry's g 5.5-6.9% above the RT's, so its mixing time H^2/Kzz is that of a Kzz 1.12-1.15 times its
  own at the RT's gravity, about 0.1 sigma of v5's lnKzz; `hd189733b_all`'s lnR0 [-0.0022, 0.0008] gives under 1% [M, weighted points of
  each `nautilus_posterior.npz`, code state 2a80108]. The prior's ±20% would be up to 2.4 times in Kzz, but the data
  pin lnR0 to a few percent. Per-draw T-P differences from the nominal column behind the 1 bar Rp ("Design records",
  survey rules) are not included.
- Closed column; lnZ / c_o (and s_o from v5) are exact column-ratio directions; a C/O decrease keeps the column's oxygen
  and an increase adds CH4, so neither moves oxygen out of the column. Everything is rebuilt per proposal. The UV cross sections are the room-temperature files at every
  temperature: `T_cross_sp` is empty in every config, as upstream's own default is. A list turns the hot files on
  (vulcan-forward 0.43.0).
- Size of the room-temperature choice [M; posterior rows solved again at both settings, `T_cross_sp` empty and with all eight gases
  that have hot files (CO2, H2O, SH, H2S, SO2, COS, CS2, NH3); hot minus room, in each run's own sigma; k is the Pareto
  shape of the largest weights]:

  | Planet | Rows (effective) | k | O/H | C/O | S/O | Kzz | T_irr |
  |---|---|---|---|---|---|---|---|
  | HAT-P-12b (stand-in rows) | 410 (201) | 0.87 | -0.14 ± 0.07 | -0.07 ± 0.05 | -0.58 ± 0.08 | -0.34 ± 0.08 | +0.03 ± 0.05 |
  | WASP-166b | 382 (80) | 0.64 | -0.08 ± 0.07 | +0.33 ± 0.10 | +0.04 ± 0.06 | -0.08 ± 0.08 | +0.11 ± 0.08 |
  | WASP-15b | 211 (126) | 0.32 | -0.02 ± 0.05 | +0.16 ± 0.05 | +0.12 ± 0.06 | -0.07 ± 0.05 | +0.33 ± 0.05 |
  | HAT-P-30b | 188 (89) | 0.61 | +0.17 ± 0.09 | -0.14 ± 0.07 | -0.03 ± 0.07 | +0.09 ± 0.06 | -0.27 ± 0.06 |
  | NGTS-2b | 164 (83) | 0.47 | +0.11 ± 0.09 | -0.12 ± 0.07 | +0.24 ± 0.05 | -0.06 ± 0.07 | -0.18 ± 0.05 |
  | WASP-96b | 154 (137) | 0.38 | -0.06 ± 0.03 | +0.12 ± 0.03 | +0.18 ± 0.03 | -0.05 ± 0.03 | +0.24 ± 0.03 |
  | HD 209458b (unfinished run) | 186 (131) | 0.73 | -0.21 ± 0.07 | +0.11 ± 0.03 | +0.20 ± 0.06 | -0.06 ± 0.03 | -0.06 ± 0.03 |
  | HAT-P-26b | 221 (70) | 0.49 | -0.19 ± 0.10 | -0.08 ± 0.10 | -0.04 ± 0.07 | +0.17 ± 0.06 | +0.17 ± 0.08 |
  | WASP-80b | 219 (165) | 0.58 | +0.11 ± 0.03 | -0.05 ± 0.05 | -0.07 ± 0.05 | +0.15 ± 0.03 | +0.07 ± 0.06 |
  | HD 189733b | 153 (139) | 0.25 | -0.02 ± 0.03 | 0.00 ± 0.02 | -0.07 ± 0.03 | +0.09 ± 0.03 | -0.06 ± 0.03 |
  | GJ 3470b | 42 (41) | 0.50 | +0.04 ± 0.05 | 0.00 ± 0.01 | -0.01 ± 0.02 | 0.00 ± 0.02 | -0.01 ± 0.02 |
  | TOI-1130b | 37 (37) | 0.58 | +0.02 ± 0.01 | -0.02 ± 0.01 | -0.04 ± 0.02 | 0.00 ± 0.02 | -0.01 ± 0.02 |

  WASP-39b (359 rows, 11 effective, k 1.35), WASP-107b (307, 2, k 2.35) and HAT-P-1b (314, 2, k 1.01) cannot be reweighted and
  need a fit. On HAT-P-1b one row of 314 holds 74 % of the weight: hot data favors a corner of the posterior with high O/H and
  Kzz that the rows barely sample. WASP-39b's mean spectrum moves by -104 to +56 ppm, up to 491 ppm in single rows.
- Which hot gases matter [M; largest change of a row's spectrum, median over the rows solved at all three settings]: CO2, H2O and
  SH alone change it by 117 ppm on WASP-39b, 10 on WASP-107b, 11 on HAT-P-12b and 13 on HAT-P-26b; the other five add 29, 24, 30
  and 32. One gas at a time, SO2 is most of that on HAT-P-26b and WASP-107b, H2S on HAT-P-12b. So the three-gas list
  is not enough on the cooler planets. On WASP-39b CO2 lowers its own band at 4.3 um and H2O raises SO2.
- Quality of the hot files against the room ones [M from the files; both sets are VULCAN 2's, byte for byte]. Better than room: CO2 (Venot
  2018, about 10 % stated error, 0.03 nm spacing against 0.1; the room file is 100 times or more too low above 195 nm at 600 K), H2O,
  SH (ExoMol, the room file's own line list), H2S, COS and CS2 (Grosch 2015; the S2 contamination of H2S above 250 nm is outside the
  dissociation columns, which are zero there). Worse: SO2, one file at 800 K with 12 points 10 to 20 nm apart from 190 nm (Hippler
  1988). Its 190-219 nm mean is half the room file's, and reading the room file at those 12 points alone loses 29 %; its dissociation also
  runs on to 230 nm, past the 219 nm threshold. Unclear: NH3 "562 K", which the ExoMol 2020 paper lists at 289 and 296 K over the same
  range. Solving with hot SO2 left out, estimated from the single-gas solves of 7 or 8 rows a planet [E], lowers the median largest
  change from 21 to 9 ppm on WASP-107b and from 20 to 7 on HAT-P-26b, and hardly on WASP-39b, HAT-P-12b and NGTS-2b.
- SO2 alone against the other six [M; the same 16 posterior rows a planet solved at room temperature, with only SO2 hot, and with only CO2,
  H2O, SH, H2S, COS and CS2 hot; 15 certified rows on HAT-P-12b]. Largest change of a row's spectrum in ppm, median (range):

  | Planet | Only SO2 hot | Other six hot | Median bin error |
  |---|---|---|---|
  | WASP-39b | 16 (5-105) | 136 (41-409) | 74 |
  | WASP-107b | 20 (8-55) | 11 (3-18) | 42 |
  | HAT-P-26b | 24 (8-43) | 11 (6-50) | 54 |
  | HAT-P-12b | 7 (1-18) | 29 (9-93) | 75 |

  Hot SO2 raises the SO2 peak above 0.01 bar by 1 to 8 % (median of each planet). On WASP-39b the other six lower the 4.3 um CO2 band
  by 121 ppm in the median row, against an 82 ppm error in that bin. No other planet's largest change passes its bin's error in any row.
- Limits of the hot H2O files. The 423 K file is above the 573 K one at 195-210 nm, so its tail there is not trusted. H2O between 573 and
  1540 K covers only 190-215 nm, and its rate may be off by 2-3 times [E]; reading only the cooler or only the hotter side of that
  gap moves a WASP-39b row by 9 or 22 ppm (median; at most 117 and 291), WASP-107b's by 4 or 1, WASP-15b's by about 1 [M].
- Why WASP-39b reacts more than the published models [M, native vulcan3 solves with single ingredients exchanged]. Its retrieved
  upper atmosphere is at 610-650 K at 1e-5 bar, against 784 K in the 2023 model intercomparison's evening profile. Hot CO2 files raise the
  CO2 photolysis rate there by 500 times or more in both. At 784 K, OH + CO remakes CO2 about ten times faster than that; at 620 K it is far slower,
  so CO2 falls. The published model with the retrieved temperatures loses 0.69 dex of CO2 near 1e-6 bar and gains
  1.0 dex of SO2 near 3e-4 bar with hot H2O; with the retrieved Kzz instead, 0.37 and 0.2. The H2O and CO2 effects on SO2 in one
  row are the same after 1e11 s of integration.
- Tsai et al. 2021 (VULCAN 2.0) use such files; Tsai et al. 2023 and Powell et al. 2024 left them out of the WASP-39b SO2 models for
  simplicity (Powell: less than 50 % of the SO2 abundance), and de Gruijter et al. 2024 use room temperature. The maintainer decided: room
  temperature for every gas in the survey (`T_cross_sp` empty), the simplest defensible rule and the better data for SO2. It is a stated
  limitation, not a claim that every hot file is worse. Cost of all eight: 26 % more CPU time a row [M]; memory in vulcan-forward notes "Hot cross sections", so a
  GH200 would hold 396 lanes, not 528 [E].
- Photolysis grid: every survey case and the survey template bin photolysis at 0.1 nm to 360 nm (`dbin_12trans`), 2 nm
  above, because SH's narrow lines sit at 315-345 nm; `W39b_smoke.yaml` and `W39b_test1.yaml` keep vulcan3's 240 nm on
  purpose. Effect on the finished runs, by solving posterior rows again on both grids and reweighting [M; shift in each
  run's own sigma, over O/H, C/O, S/O, Kzz and T_irr]:

  | Planet | Rows | Largest shift |
  |---|---|---|
  | WASP-15b, WASP-96b, TOI-1130b, WASP-166b, HD 189733b, GJ 3470b, WASP-39b, HAT-P-30b | 48, 21, 15, 12, 18, 3, 45, 24 | 0.05 |
  | HAT-P-26b | 57 | 0.07 (its error 0.11) |
  | HAT-P-12b | 11 | 0.10 |
  | HD 209458b | 6 | 0.13 ± 0.10 |
  | WASP-80b | 81 | S/O -0.38 ± 0.17 |
  | WASP-107b | 99 | not settled: 10 effective rows, spread of log L 2.2 |

  WASP-80b and WASP-107b are to be fitted on the new grid, not reweighted. 0.1 nm at every wavelength gives the same
  spectra as 360 nm from cold starts: 3 rows each of HAT-P-26b, WASP-107b, WASP-39b and HD 189733b, at most 3.9 ppm
  apart [M]. CH4 profiles can move by up to 3 dex in single WASP-15b rows, so redraw a published profile on the new grid. Cost: 3727
  bins against 2587, 1.1-1.2 times the time per step and 1.18 times the compiled memory per lane [M].
- T-P window [220, 2980] K: vulcan-forward's opacity window 200-3000 K (`T_OPA_MIN_K`, `T_OPA_MAX_K`: both CIA tables
  start at 200 K, the H2-H2 table ends at 3000 K) less the 20 K inset (`constants.T_EDGE_INSET_K`); the ExoMolOP tables
  span 100-3400 K. Every run so far had the [320, 2980] K window. The new floor bounds the RT only: vulcan3's
  equilibrium start is known to break down below about 225 K [I, vulcan-forward `constants.T_OPA_MIN_K`], so a draw that
  cold raises or comes back uncertified and is rejected. The `prior_T1bar` lower edge of `wasp39_test1.yaml`, the one
  spec with that key, stays at 320 K.
- Baseline C/O: the report's C/O and the banner's range are e^c_o times the case's C_H / O_H, read from its vulcan3
  config (`provenance.baseline_c_to_o`). A case on vulcan3's solar preset, or whose start is not
  the equilibrium one (`ini_mix` other than EQ, whose start column carries its own C/O), is refused; every shipped case
  is EQ (vulcan3's default). The stated `baseline_metallicity_solar` must equal the case file's O_H over the Lodders
  (2020) O within 1 % (`constants.BASELINE_METALLICITY_RTOL`; the files round to three figures): 0.00537 / 5.370e-4 =
  9.9994 for every shipped case, which states 10.0 [M]. For the WASP-39b configs 0.00295 / 0.00537 = 0.54935, where the
  code held 0.549: a reported C/O moves by +0.063% [M, arithmetic]. Every survey config holds the same C_H and O_H [M].
- He/H fixed at 0.0838 (present-day photospheric; the vulcan3 .dat header cites Lodders 2019 Table 8), not retrieved and
  not scaled with Z (d ln(He/H)/d lnZ = 0).
- The metastable helium triplet at 1.0833 um, made by escaping gas, is not in the RT. The survey's builder leaves out the one bin that
  holds it, NIRISS at 1.0806-1.0914 um (the maintainer decided; the reasons are in the survey's extensive_methods.md "Building the
  fit input"). The finished runs had it: without it no parameter of WASP-96b, WASP-166b or TOI-1130b moves by more than 0.14 sigma [M].
  The five run files that fit NIRISS no longer hold it since they carry the spectra of the full rerun (WASP-107b's NIRISS spectrum is not fitted).
- Absorbers the RT leaves out: HSO, which the 2025 sulfur network makes, has no opacity in the RT (no k-table or cross
  sections), so a fit carries none of its absorption. On `wasp15b_all` it passes 1e-4 only in the high-S/O, low-Kzz
  part of the posterior ("Survey: wasp15b_all, first run"). The check for species with no table runs only when `nautilus_report`
  is run on a planet; it is not automatic (the maintainer decided).
- The 2025 sulfur network has few reactions that destroy HSO: thermal breakup, and the reverses of four that make it, of which only O + HSO is fast.
  It may therefore hold sulfur that should be in SO2. The network is unchanged (the maintainer decided; oracle.md asks for a published upstream
  network). Sizes: the survey's extensive_methods.md "Limitations to state in the paper".
- RT bottom [M] (the survey WASP-39b planet at its nominal state: its own T-P, every chemistry entry 0, no cloud; one
  cold CPU solve, certified, 1680 steps; 53 G395H bins in 2.87-5.10 um; a scratch script
  (`scratch/rt_bottom/`) with its own binning and log-P interpolation, not the pipeline's): 67 layers to 10.0 bar
  (the chemistry bottom, the engine's deepest) against 67 to 7.0 bar moves the binned depth by up to 22.8 ppm at 4.346
  um and 0.263 sigma at 4.303 um (median 1.6 ppm). 68 layers at the 7.0 bar spacing, down to 9.87 bar, move it by <=
  7.7e-5 ppm (1.3e-6 sigma): the layers below 7 bar do not matter, and the 22.8 ppm comes with the 1.6 % wider spacing
  (0.1492 to 0.1515 dex). It is the vertical resolution of the CO2 band core on this column: 101 against 67 layers moves
  the depth by 5.03 ppm at 4.346 um to 7.0 bar (0.055 sigma) and 18.3 ppm to 10.0 bar, while at 101 layers the 7.0 and
  10.0 bar bottoms differ by 0.71 ppm; on a uniform (well-mixed) column of the same mean T and mmw every one of these is
  under 1.5 ppm. So `art_nlayer` 67 sits at the 5 ppm ladder gate in the CO2 band of the survey's WASP-39b column, where
  the WASP-39b case's ladder measured 1.02 ppm ("Evidence behind the rules"; that ladder used the case's own column and
  band). The maintainer decided 100 for the survey, with its ladder ("Design records"). `art_pbtm_bar` 7.0 stays in
  the WASP-39b case; the survey specs state 10.0.
- RT of the WASP-39b v5 case (a survey spec has 18 molecules): 12 molecules, H2-H2 / H2-He CIA, power-law clouds uniformly mixed, H2/He Rayleigh, inverse-square gravity (+1.5
  ppm against -102 ppm for constant g on a test slab). 13 produced species with installed tables are out of the RT (CS
  N2O NO NS NH CN OH CH3 H2CO C2H4 CH C2 H2O2). Screened on v5 [M] (`--states 8 --from-posterior`, 11 certified states:
  3 prior + 8 posterior): all below min(5 ppm, 0.1 sigma) in every bin; the largest OH 2.82 ppm (0.049 sigma) at 3.13
  um, CN 0.48, NO 0.45, the rest <= 0.012 ppm. Drop an RT molecule only with a recorded `--states` bound below the gate.
- Forward checks at v5's draws [M] (`posterior_forward_check.py`, 16 weighted draws, seed 0): one change at a time
  against the base model at the same theta, so a shift at fixed parameters, not a posterior shift. Band means: SO2
  3.95-4.15 um, CO2 4.20-4.45 um, in ppm and in sigma of the band mean (median over the draws certified on both sides).
  - The 2025 network against v5's 2021 one (12 draws): worst bin 1.05 sigma, median over draws 0.014; both bands <= 0.4
    ppm. Negligible. The variant is removed: every base names the 2025 network.
  - Dayside geometry (sl_angle 60 deg, f_diurnal 0.5, against W39b.yaml's 83 deg and 1.0; 14 draws): SO2 -122 ppm (max
    253; 3.8 sigma), CO2 +11 ppm (0.3 sigma); worst bin 5.2 sigma.
  - Two limbs (Tirr -/+ 150 K, depths averaged; only 4 of 16 draws usable on both): SO2 -98 ppm (3.7 sigma), CO2 -35 ppm
    (1.0 sigma).
  - Mass +1 sigma in the RT (lnM + 0.11 at frozen chemistry; 14 draws): CO2 -131 ppm (3.9 sigma), SO2 -15 ppm (0.5
    sigma). The posterior already marginalizes this through lnM; the chemistry's gravity (M0) is not varied.
  - Spot (3% covering, 400 K below a 5400 K photosphere; 14 draws): +64 ppm SO2 and +66 ppm CO2 (2.0 sigma each), nearly
    grey across the two bands.
  - The photochemistry geometry and a limb asymmetry each move the SO2 band by several band sigma: v5's S/O and SO2
    assume one 83 deg terminator column. A fit with either change is a sensitivity run, not done.
- Clouds parametric; no stellar contamination; Gaussian likelihood, with per-group inflation in v5 and none in the survey. Bins are
  independent in every finished run; the survey's spec files now name a correlation matrix ("Design records", shared noise).
- WASP-107b may need a spot term, which no survey fit has (the maintainer decided: no spot fit for one planet, a caveat instead). Its
  NIRISS paper finds unocculted spots at 5.2 sigma on the visit the survey fits, and about 40 times too much water without them
  (Krishnamurthy et al., arXiv:2505.20588). So the survey's O/H for it may be too high; the size with NIRSpec, NIRCam and MIRI in the fit is
  not known. State this beside any WASP-107b abundance. Reasons: the survey's extensive_methods.md "Starspots".
- Data of v5: Carter & May 2024 fixed-LD NIRISS SOSS + G395H, 150 bins in 1.02-5.24 um after `obs_max_bin_R = 200` drops two
  truncation remnants (0.069% of the weight); sigma 37-436 ppm (median 70); trapezoidal binning, no LSF (bins near the
  model R refused).
- 194 of 513 thermal rates run outside their documented T range in >= 1 layer (SO + OH is a smooth power law): disclose.
  Rate uncertainty matches the statistical error on metallicity ("Rate sensitivities").
  - The one-sided clamp (each forward Arrhenius term of the 345 ranged rates at min(T, its upper edge)) at v5's T
    extremes [M] (daw CPU, cold, the 2021 network v5 ran): the 4 coolest and 4 hottest of a 4000-row weighted resample
    in T1bar (1336-1396 K, 2650-2776 K) and in Tirr (737-809 K, 1233-1283 K); 13 of 16 certify with and without (the
    other 3 with neither). Worst bin 0.034 sigma (median 0.007), SO2 band <= 0.059 band sigma, CO2 band <= 0.012; SO2 at
    its peak -0.16% to +1.43%, at most 0.24 dex in one layer. Negligible at the edges, as on the nominal column (VULCAN3
    notes "Parity numbers").
- k-table floor 1e-5 bar: <= 1.53 ppm per node. T-P table constant fill above 5.35e-6 bar: a +-200 K ramp moves the
  depth 17.5 / 68.0 ppm (a bracket).
- Known and deliberately untracked:
  - A sigma prior (`gaussian`, `exp_gaussian`) accepts a non-finite synthetic truth (`check_truths` tests a box
    only), and a unit-cube point of exactly 0 or 1 maps to an infinite theta, as it always did for `gaussian`.
  - `validation/elemental_audit.py` draws every composition entry uniformly between its bounds, so a C/O prior
    uniform in the ratio (`exp_uniform`) is audited on draws uniform in its log.
  - Anchors and tallies are written before nautilus checkpoints the batch: a crash between them redraws that batch,
    which starts from its own columns, and the tally counts it twice (`docs/method.md`, "Warm starts").
  - A full checkpoint write of nautilus 1.0.6 deletes the old file before it writes the new one, and an update writes
    into the file in place (`Sampler.write`, `write_shell_update`): a job killed in that moment can lose the run. Copy the
    checkpoint, `anchors/`, `nuisance/` and the tally after each clean governor stop, before `--resume`.
  - `opacity_leave_one_out.py` reads an archived run through the current names and priors: use it on the run it came
    from. The ladder scripts build the RT inputs by hand (no `gas_mask`, `_artifact.bin_trapz`).
  - Rebuilding an archived run (`nautilus_report.config_from_json`) fills no key: a Config key its config.json lacks
    is refused, and so is a chemistry setting it records, naming the commit that reads it ("Current state", Network).
    It also refuses a vulcan3 config, atmosphere or stellar-flux file that differs from the run's.
  - The report's `nautilus_spectra.npz` carries the sha256 of the posterior it was drawn from (one read of that file): a certificate ignores
    a file of another posterior (a resume rewrote it), `--spectra 0` removes a `spectrum_fit.png` it cannot match, and
    `--spectra N` stops when the data files' bin centres, edges or groups differ from `observations.npz`. The recorded `obs_dir` is absolute: a
    run copied to another machine needs that path, and otherwise the report stops with a missing file.
  - `art_pbtm_bar` above the k-tables' pressure ceiling (100 bar) is refused only at the RT build, after the job has
    started: the ceiling is in the table's own grid, which spec load does not read.
  - A run that started where git could not run records no code state (`code` entries null, a dirty flag of None); its
    certificate says so in a caveat. The run itself is not refused (the maintainer decided: "Design records").
  - The data loader (`observations.read_rprs_csv`) drops rows with a non-finite wavelength or sigma and repairs reversed
    bin edges, and logs the counts: published products carry padding rows.
  - The synthetic bin grid's R = 200 and 120 ppm (`constants.SYNTH_R`, `SYNTH_SIGMA_PPM`) are fixed constants of the
    test grid a spec with no data source runs on, not case settings.
  - `validate_env` lets exogibbs 0.6.0rc1 pass the 0.6.0 floor for a fresh run (the target digest records the release,
    so a resume across releases is refused); `tools/gpu_kernel_test.pbs` installs on the shared userbase with no lock.

## Literature (WASP-39b comparison set)

arXiv ids for comparing the WASP-39b results: ERS 2208.11692; Rustamkulov 2211.10487; Alderson 2211.10488; Feinstein
2211.10493; Tsai 2211.10490 (Kzz only x0.1 and x10 tested); Espinoza 2407.10294; Carter & May 2407.13893; Thorngren &
Fortney 1811.11859 (interior ceiling 54.5x); Fu 2507.15854 (limb averaging biases T low, mu high). Unverified: Powell
2024 MIRI 7.1-8.0x (a search snippet). Full kinetics inside the sampler on real JWST data with AD gradients: no
precedent found (searches through 2026-12, not exhaustive).

Kinetics in a retrieval, and the sulfur comparison set (each page opened, some read only in part) [I, from the
papers]: Al-Refaie+ FRECKLL (arXiv:2209.11203) runs the Venot 2020 network with photodissociation inside TauREx on
simulated JWST spectra of HD 189733b; Bardet+2025 (arXiv:2506.12806) applies it to HST WFC3 spectra of ten hot
Jupiters (C-H-N-O only, no sulfur, no JWST data). So the precedent-free part here is sulfur photochemistry per draw
on JWST data, not kinetics per draw. Fu+2024 on HD 189733b (arXiv:2407.06163): a 4830-model Sc-CHIMERA + VULCAN
grid with H2S scaled independently, S/H 10.48 (+3.25/-2.4) x solar, [M/H] 0.51 +/- 0.06, C/O 0.12 (+0.02/-0.01),
H2S at 4.5 sigma, SO2 below log10 VMR -7.0 (99%); the paper names no solar table. Taylor+2026 (arXiv:2607.06491)
fits the same spectrum with free quench pressures on FastChem profiles and reports no S/H. Dubey+2026
(arXiv:2611.26548) fits 20 planets with free chemistry and with interpolated VULCAN grids and finds the population
trends depend on the assumption. Powell+2024 (arXiv:2407.07965): SO2 at 7.7 and 8.5 um in WASP-39b's MIRI LRS
spectrum, 0.5-25 ppm, not fitted here.

Data choices in the two benchmark planets' papers [I, from the papers' text]. WASP-39b, Carter & May+2024: for
model fits use the R = 100 fixed-limb-darkening spectra of the higher-resolution modes and the native PRISM
spectrum; PRISM is saturated below 2 um (they rely on NIRISS SOSS there) and sits -177 ppm from the model; after
the joint light-curve fit NIRISS SOSS and NIRCam F322W2 agree (11 +- 49 ppm), G395H sits 138 +- 16 ppm from NIRCam
F322W2 (343 +- 16 before the joint fit) and 372 +- 170 ppm from NIRISS SOSS (482 +- 132 before), by the Methods
and the offset table (the main text gives 343 and 138 +- 16 as the G395H-SOSS overlap), so "uniform offsets
during model fitting ... may be necessary"; spectra at Zenodo 10161743. Powell+2024
(MIRI LRS, DD-2783, one transit, three reductions, Eureka! fiducial): a grey cloud to low pressures is largely
ruled out, no known aerosol feature fits, and the depth falls beyond 10 um with no explanation. HD 189733b, Zhang+2025
(arXiv:2410.22398, PLATON; the same two GO 1633 NIRCam transits as Fu+2024, re-reduced, plus two eclipses): no
transit-light-source or nightside correction is applied, and an offset between the two transits is fitted in
its place (Fu+2024's stellar correction lowers F444W by ~120 ppm against F322W2); its bins are 50 nm, and it
corrects a NIRCam wavelength-calibration error of ~30 nm that the SPARTA spectrum in Fu+2024 carries (whether
Fu+2024's fiducial spectrum, from another pipeline, carries it is not stated); the F322W2 transit had a spot
crossing masked. Its two eclipses differ by 4.3 sigma in the 3.95-4.00 um overlap bin, at the edge of F322W2's
throughput; no such number is given for the transits. JWST has observed HD 189733b ten times in five programmes
(NIRCam, MIRI LRS, MIRI MRS); the paper names no NIRSpec or NIRISS visit.

## Superseded designs

- Adaptive-tempered SMC with MALA or RWM moves (`397d8bb` is the last commit with it; its lessons are in "Approaches tried"): matched BlackJAX over 24 seeds (bias +0.009 +/- 0.015); dropped for nautilus (smc_mala_ab and the stand-in
  bake-offs, "Sampler"). Lost with it: the cold accept-count distribution above `count_max`, the fixed-step step-cost
  bench and the compile-only XLA memory probe.
- Gradient samplers scored on CPU stand-ins, never built into the pipeline: Fisher-metric MALA-SMC (lnZ error
  -0.03..-0.16), best fit + Laplace + importance sampling (wrong on the funnel and banana), multi-path Pathfinder (30-39
  GH200-h, less accurate than nautilus). Anchored warm starts for the SMC moves: designed, not built.
- The nautilus fork `imalsky/nautilus` (2 ReLU + 2 SiLU networks, spread_batch; runs 90302 and 93269): retired at
  83b2980 (why: "Sampler"). Its branches are tags `archive/vulcan-multishell-2026-10-19` and
  `archive/per-network-kwargs-silu-2026-10-19`; the GitHub repo is archived.
- Unused paths removed at `76148c2` (CPU smoke A/B bitwise [M]; not compared on the GPU), among them the lockstep
  chemistry batch (`cold_lanes = 0`) and the `infer_lnZ` / `infer_c_o` / `infer_lnKzz` switches; an old config.json
  still loads (`nautilus_report.config_from_json` drops unknown keys).
- Retry C two-pass chemistry (82a0130, baseline_v2): retry columns not converged at 0.1 nat ("Runs", baseline_v2);
  replaced by the presolve chain (cdcffd1).
- The presolve chain (cdcffd1 to `0a2dbf3`; baseline_v3_presolve, override at `397d8bb`, and baseline_v4, override at
  `8e3a21c`; "Low-Kzz hole"): replaced in v5 by one program at rtol 0.05 ("Design records", the chemistry program),
  Removed with it: `chem_presolve`, `chem_retry`, `chem_retry_rtol`, `chem_retry_count_max`, the retry program and
  evaluators, the two-pass branch of `run_nautilus.make_loglike` and `tests/test_chem_retry.py`; a chain run's
  certificate records its `chem_retry` block as run. A chain-off manifest's config block is byte-identical before and
  after [M]. A v4 config.json still loads, so `validation/posterior_forward_check.py` refuses a chain run.
- RT anchored at 7 bar with fixed g (90302 and earlier): the model's GM was e^(2 lnR0) of the planet's (g ratio 0.83 /
  0.87), scale heights 15-21% too large; replaced by fixed GM at 1 mbar. 90302's lnR0 is not comparable to later runs.
- Prior edges: Tint fixed 150 K -> free 100-500 K (a16188e) -> 50-600 K (8bc1425) -> T(1 bar) in place of Tint (v5) ->
  Tint again (the survey, now 100-700 K); Kzz
  x0.01..x100 -> x0.1..x100 (52ad7be; 12 of 15 draws below x0.03 rejected at 5000) -> x0.1..x1000 (18da2a0; the 81542
  posterior piled against x100) -> x0.1..x30 (v5); Tirr floor 1100 -> 800 (18da2a0) -> 700 K (a16188e); one G395H offset
  -> NRS1/NRS2 (a16188e); one noise inflation -> per instrument (4581e78, opt-in).
- FastChem cold seed -> in-graph ExoGibbs (0.18.0, d549f34); the baseline-composition cold start and `cold_seed` went in
  0.26.0. Abundance `masks` mode -> elemental only (0.26.0, 75cceff). Block-MALA schedule (0d56afa, deleted d549f34);
  `Stage1Cache` (removed cd96136); `warm_extrapolate`; single-stage cold solve (removed 7a1c2e1).
- Sampled line-by-line opacity and the Mie deck: retired with vulcan-forward 0.11.0.
- The grey-deck survey fits (the six planets of the second campaign, `hd189733b_so_wide` and `wasp39b_soss`; NAS jobs
  127918, 127919, 128171, 128287, 128573, 128622, 128959 and 129226): withdrawn by the maintainer. The deck is grey, so
  those fits had no cloud slope, and on the one planet fitted under both clouds on the same bins the sloped cloud fits
  18.1 better in best log L and moves S/O from x0.17 to x2.70 ("Runs", wasp39b_soss_powerlaw); none of the other seven
  was repeated under a sloped cloud. Withdrawn with them: every posterior number of those runs and the readings built on
  them (S/O informed on one planet of six, the shared-S/O Bayes factor, the O/H-mass slope, the likelihood drops per
  parameter, HD 189733b's Kzz branches, sulfur carriers and S/H against the published value, the residual bands). That
  text is last in `e11a8d8`; how the runs ran is kept in "Runs", and their files are on the NAS without their
  `anchors/`.
- The H- continuum option (`infer_hminus`, `prior_log10X_hminus`, `truth_log10X_hminus`: a free constant H- number
  fraction, last in the cloud block) and the WASP-17b survey case (`runs/survey/wasp17b_all.yaml`,
  `data/survey/w17b/`), the one case that used it: removed because the maintainer decided to drop H- from both repos.
  Last in `8ca4938`.

## Ideas not adopted

- An early stop on the element-budget drift (stop a gated solve when max |budget_drift| > 10 x `element_budget_tol`):
  0 false stops in 236 + 90 certifying solves, but it catches 7 of 25 capped rows, for 1.09-1.10x on warm chemistry
  [E, a queue replay]; a perfect stop of every capped row would give 1.36-1.48x [E]. Post hoc and not safe by
  mechanism (the drift is a signed sum: one certifier peaked at 0.235 and ended at 4.8e-3). No statistic read at
  1000-9000 steps separates slow certifiers (up to 9530 steps) from capped rows [M, `scratch/early_stop/`].

- The deep T-P parameter drawn between its own bounds (the temperature at the chemistry bottom, uniform between the Guillot value with no internal heat and the window's ceiling, Tint derived from it), so that every draw is inside the window at depth: on the WASP-39b survey box at constant gravity 82 % of draws are inside, against 64 % for Tint uniform 100-550 K and 16 % for T at 1 bar uniform (50 % with no solution), the rest lost to the irradiation term at small gamma [E, `scratch/deep_temperature/guillot_box.py`, 2e5 draws]. The profile's gradient at 0.1-10 bar never exceeds 0.25 there, under the H2-He adiabat's 2/7, so a convective adjustment would change nothing. No published retrieval with this construction was found; ARCiS (Min+2020, arXiv:2006.12821; Kawashima & Min 2021, arXiv:2110.13443) samples Tint in the Guillot profile, as the survey does, and POSEIDON and Piette & Madhusudhan 2020 (arXiv:2007.15004) sample a temperature at 10 and 3.2 bar in other profiles [I, a literature search's reading, the pages not re-opened]. The maintainer decided: the survey keeps the four-parameter Guillot profile with Tint uniform.
- An injection-recovery test under 10 minutes on daw (inject with `pipeline.generate_observations` on the smoke case, run `run_nautilus`, the truth inside each 95 % interval): not built, the maintainer dropped it; the smoke case's run time was never measured.
- Abort doomed lanes early (dt < 1e4 s and reject fraction > 0.3 at step 801: 64/75 caught, 1 false positive): a new rejection rule, declined by the maintainer ("Design records", capped draws). At the 100 bar, 10000-step shape capped draws hold 34-42% of a warm batch's accepted steps and 66% of a cold batch's stage 2 (164 of 1584 cold draws capped) [M, GH200 probe replay]. Two outside reviews proposed the same shape of rule: checked from step 2000-2500 every 250-500 steps, stopping only a lane whose t and dt have stalled with longdy far above its threshold (or a certificate flag failing for 1000 steps), fitted on one batch with zero false stops and tested on others, run first in shadow mode, with a few percent of would-be stops left to run to the cap. Their ceiling [E]: 1.4-1.5x warm, about 2x cold.
- One pressure grid for the chemistry and the RT (the RT bottom at 100 bar, not 10): the opacity window [220, 2980] K would then bind at 10-100 bar and reject 28-41% of the prior draws in the window today, on every survey planet (45-70% of draws kept now, 27-50% with one grid), ordinary draws (median Tint about 450 K) rather than corners [E, `scratch/one_grid/window.py`, Guillot at each planet's surface gravity, 2e5 prior draws]. Not adopted (the maintainer).
- Refill across batches (a nautilus subclass plus a re-entrant queue, 300-1000 lines [E], up to 1.22x) and a multi-GPU batch split (MPI across nodes, 150-200 lines [E]): declined by the maintainer as not simple enough ("Pipeline speed", v5 queue replay).
- AD warm-start polish (-8 to -16% wall [E]); halving the host update.
- Gradient samplers for the 12-D v5 problem (the outside surveys' top picks, none tested): flow-assisted MCMC (flowMC) with bridge-sampling evidence, persistent sampling with scheduled MALA, gradient-guided nested sampling (its own scaling puts the crossover with region nested sampling near 32-D), parallel tempering + stepping stones.
- A learned-harmonic-mean evidence (arXiv:2405.05969) from nautilus's posterior as a free second lnZ, with the flow's mass in the rejected regions measured and removed.
- A batched cold gradient evaluator (one jvp of the lane-queue chemistry over the chemistry directions + an RT vjp per row; smoke CPU: log L equal to the production evaluator to 1e-13, RT-only directions 1e-7 against central FD, chemistry 2e-4..4e-2 where above the FD noise): built and removed with the study; a kept row with a non-finite gradient keeps its log L (rejecting it changes the support).
- nautilus (nautilus_improve, upside-only): bootstrap logZ error within shells plus per-shell diagnostics; parallel network fits (`pool=(None, Pool(4))`, -10 to -18 min per run); n_live 700-800 / f_live 0.05-0.1 after a surrogate test; allocation from exploration-phase shell statistics if spreading ever returns (unbiased, 25-32% fewer calls than stock).
- RT: unrolled searchsorted interp (bitwise, ~4% faster); CUDA fold.
- Non-uniform pressure grid support in VULCAN3 (a 284-layer non-uniform grid matched uniform 600 to <= 0.06 sigma at ~55 h).
- A fixed anchor set hashed into the manifest (Alquier et al. arXiv:1403.5496): warm starts that stay a deterministic function of theta, ~2.7x [I].
- A per-draw chemistry geometry shared with the RT (the 1.21 RJ override leaves a few % in H).
- Krylov on the stage system: untested; needs matched GPU time against the pivoted Thomas solve on large-dt states (cond ~6.7e23) at equal accuracy.
- A Kzz-dependent or longer certifying cap in place of the x0.1 floor (the external science review): the cap measurements ("Evidence behind the rules", certifying cap; "Low-Kzz hole", lowkzz_fix and the presolve chain's hard set) cut the uncertified fraction but rescue no hard lane, the low-Kzz failures needing 19-23k steps for one ultratrace cell: numerics, not physics. The floor stays a stated prior cut, reported with the weight at it.

## Approaches tried

- A learned start (PCA 64 + an MLP from the 8 chemistry and T-P parameters, trained on 3459 certified WASP-39b survey
  columns) [M, the set of the nearest-start comparison in "Warm starts"]: the guess is 0.17 dex off in the photosphere
  against 0.42 for the nearest column and stage 2 needs 990 steps against 1240, but the answer moves with the guess:
  |dlogL| against cold median 17 (max 736) against 1.25 (255) for the nearest column, depth up to 137 ppm, and a
  restart from its column moves the depth a median 1.5 ppm against 0.13. The certificate stops at the guess's error.
- A first-order Taylor start from the nearest column's certified sensitivities (`converged_y_jvp`, 8 stacked
  directions, log-space extrapolation) [M, 20 of the same rows]: the tangent certifies for a median 374 steps, but
  trace cells extrapolate by e^1e5 or more, so `warm_start_ok` refuses 17 of 20 starts; limited to cells above atol it
  certifies 11 of 16 at 1192 steps (cold stage 2 on those rows: 809) with |dlogL| median 8.6. A clipped variant is
  untested.
- The equilibrium fallback for an unphysical stage-2 or warm start (vulcan-forward `8065f52` reverts it): of 11 draws
  it restarted 2 certified and 9 ran to the 10000-step cap, holding a lane where the old start ended at step 0; where
  both routes certify, 7 of 14 draws differ by |d ln L| >= 0.1 (worst 720, deep NH3 0.6 dex) [M, `scratch/co_fix/`].

One line each: what was tried, the measured reason, what stands instead. Not repeated here because "Evidence behind the
rules" holds them: raising the cap, relaxing VULCAN's gate, `yconv_cri` 1e-3, `conv_step` 300, `dt_max` 1e17, the
accept-count-only gate and P0/P2 predicates, the constant ConvDiag, T-P clipping, the c_o edge 0.6, fp32, `XLA_CMDBUF=0`
without a flag.

Convergence and solver
- Moving a batch's slow rows to the GH200's 72 Grace cores [M, NAS jobs 121008 and 121013, survey WASP-39b spec,
  `solo_cpu` path]: one core runs 49.8 ms per accepted stage-2 step alone but 108-118 ms with 64-70 running (3.6-3.9 GB
  each), so a capped row (5000 steps) takes ~590 s, longer than a whole GPU batch (556-586 s); the cores together reach
  0.20-0.24 of the GPU's lane-step rate, and loading them slows the GPU batch 1.7% (585.5 -> 595.3 s). A replay of 410
  WASP-39b batches gives 0.63x at the loaded rate [E]. NAS has no multi-GPU node: all 816 pbs05a nodes are one GH200.
- Raise if > 10% of cold draws fail: wrong for a real ~27% minority; reject with log L = -inf.
- A separate primal diag solve for the accept count: doubled chemistry wall; it rides the jvp carry.
- Single-stage cold solve with the eq seed: 2/4 production draws certify against 3/4 for two stages.
- Gustafsson PI step controller: 11-17% slower net.
- Frozen setup-time vm (upwind moldiff): up to 1.7 dex bias on depleted traces; in-loop refresh.
- Hybrid vm_mol defaults consumed unexamined: unbound warm cap and upwind phase-0 restarts; per-solve carry re-seeding, warm pinned to central (f05e537).
- Naive two-stream particular-solution pole fix: breaks master parity (W39b's 83 deg is safe).
- Fixing inherited master defects unilaterally (unweighted atom diagnostic, condensate mass in mu, stale table entries): rejected for parity; documented.
- Init-scaling lnZ / C-O under a moving T-P, or a snap-to-baseline continuation: inventory erasure (dL/dlnZ ~ 1e-20); the two-stage solve.
- `warm_extrapolate` seed max(Y + DY dC, 0) and its per-cell repair: manufactured the badgrad class (3/11 vs 0/11 plain; repair fails 2/3).
- A chemistry gradient through vulcan-forward's stacked `converged_y_jvp` or a per-particle `vmap` of jvps: a tangent-certified stop is a different map and cannot carry the single-chain `warm_y` tangent, and under `vmap(jvp)` the primal carry stays unbatched (jaxpr); the SMC path used one `jax.jvp` per direction through the batched runner (code at `397d8bb`).
- A carried cache with no consumer (`Stage1Cache`, ~32 MB per checkpoint): re-add a cache only with its consumer.
- Picking the chemistry program on a hard set alone: the 264-draw low-Kzz hard set made the plain rtol-0.05 program look 2.8x slower per batch; the full-run A/B ran it 4 h faster ("Runs", v4_nopresolve_test). Decide a program on a full run or a representative set.

Gradients, adjoints and precision
- A direct steady-state (IFT) derivative or a tangent tail as the gradient: 50-500x off the re-converged FD even at yconv 1e-3; at production tolerance the slowest mode (tau ~3e10 s) is frozen at ~2e7 s, so FD and IFT differentiate different states.
- Adjoint-solver variants (residual-IFT custom_vjp, the Krylov families, a fixed `body_dt` in place of the run's final step, `solver_map` "bare", `renorm_td`, frozen photolysis): recorded in VULCAN3's notes, which owns the adjoint; deflated LGMRES is the only bounded solver, host-side, ~27 min per gradient.
- JAX compilation cache for the ~20-min adjoint step-vjp compile: no help, broke the warm in-process path.
- All-particles vmap gradient in one program: 1.52 TiB request, then 120.9 GiB at 4-particle chunks and launch-bound (63886-63997); the staged evaluator (at `397d8bb`).
- Two-call chemistry gradient (dir-0 + n-1 lanes): ~2x wall when latency-bound; one vmapped jvp.
- ~1.3 GB/lane chemistry-tangent estimate: wrong by ~60x (~20 MB per lane-pair, 64144).
- Tirr through Heng+14 `expn` in forward mode: pathologically slow; differentiate the Tco leaf.

Opacity and RT
- Sampled line-by-line opacity at any affordable nu_pts (nu_pts 16500: 343 GiB RT vjp, 64601) and the Mie deck: non-convergent, 857 ppm rms / 1.30x contrast; correlated-k only.
- A constant-VMR clamp above the chemistry top (73.47 ppm) or truncating the RT grid there (80.82 ppm): chemistry extended to the RT top.
- `XLA_PYTHON_CLIENT_MEM_FRACTION` 0.98: broke executable-constant allocation; 0.90 (pool ~81 GiB). A compiled program can stack stage peaks beyond the component sum (195 vs ~123 GiB at a failed setting); RT vjp memory was 4.32 GiB per lane after `ckd.fold`.

Evidence
- An f_tp-only evidence field (`logZ_box_physical = logZ + ln f_tp`): retracted the day it shipped (toy counterexample, `tests/test_evidence_semantics.py` at `397d8bb`); `logZ_box` stays the zero-filled box evidence.

Condensation
- Naive condensation-on solves (1 um: dt ~0.4 s, longdy 10.4; 50 um: longdy 1.55), a cold-trap-level pin on isothermal columns (S8 re-supersaturated 2560x), `conver_ignore` or `mtol_conv` alone: only the full recipe converges.
- Any total derivative through the pinned condensation state (Fisher, MALA, input sensitivity, Hessian), middle paths (criterion-gated pin, frozen-branch differentiation, smooth surrogate), a `custom_jvp` wrap of `_runner`: refused at the AD entry points.
- Route B smooth open-system rainout + deep H2S reservoir: no cold steady state in 15000 steps, sulfur-flux non-closure 26.4%; its trilinear H2S boundary C0 only (21% derivative error); the anchor-scale BC zeroes the T and c_o derivatives.
- Photo-off Fisher forecasts on the WIDE profile: no steady state on defaults, tangent 25% to 2x off.
- Isothermal condensation escape hatch: unsafe for W39b; the on-graph per-proposal rebuild.
- sign(jvp) == sign(FD) per pinned species: measures the FD step (FD ~ 1/dT); the conserved-reservoir check.
- jvp == FD through the pinned state on x86 CI: platform-dependent since VULCAN-JAX 5427cd1; strict on aarch64, xfail on x86 (open in VULCAN-JAX).
- The engine's cold equilibrium seed as the condensation test's start: S8 ~1e-66 VMR, nothing condenses; start from the const_mix column.

Sampling (nautilus and stand-ins)
- NUTS: the lockstep batch pays the maximum tree depth, ~50x; one mode on the bimodal stand-in, no evidence.
- Keeping nautilus's exploration phase: logZ -0.206 on the surrogates (81542: n_eff 2,843 against 1,557, log Z 1151.60 against 1151.82); discard it.
- nautilus settings that lost on the real-posterior stand-in: 1500 live points, tanh, 8 networks, (64, 32, 16) networks, enlarge_per_dim 1.05, n_update = 2 n_live, and 500-600 live points without enlarge 1.3 (0.5-2.7 million calls).
- A nautilus warm cap below 5000: 1 certified column in (3000, 5000], 2 in [5000, 10000), 15 never by 10,000; the refilling queue removes the wait instead.
- Longest-first batch order by a pre-solve predictor: the anchor distance (rank correlation with the steps 0.13-0.23) and the mean steps of the 10 nearest earlier draws (0.57-0.66) both replay at 0.99x on v5 (known lengths 1.16x): a batch ends with its worst-placed long draw.
- Seeding a new run's anchors from 90302's 213k columns: no measurable gain (0.79 s per call in exploration, 0.77 in sampling) and a different box and geometry.
- A learned initializer (an emulator of y*(theta) as the warm start): the draw's own converged column still costs 191-1321 steps, so no start beats cold by more than 4.4x; the nearest anchor gives 2.13x, PCA+GP 2.05x; no start rescues a censored draw.
- A spectrum emulator with nested sampling and an importance correction: not pursued, the maintainer's decision (the forward model is too complicated to emulate).
- Importance sampling from a log L emulator (off by 0.79 nats out of sample, efficiency 0.000) or from Gaussian, Student-t or mixture fits to the 81542 posterior (~0): the posterior is far from Gaussian and piles against prior walls.
- MCMC on a fitted stand-in without bounding its inputs: walkers ran to |logit z| ~ 37 where the MLP extrapolates to log L 1304; truncate any sampler on a stand-in to its training range.
- Tint fixed at 358 K in the Guillot profile: the cool lobe's 7 bar level goes to 3847-4786 K (99% of the weight past
  2980 K); the deep T-P parameter is retrieved (T at 1 bar in v5, Tint in the survey).

SMC path (removed; code at `397d8bb`; the lessons apply to any rebuilt gradient sampler)
- MALA preconditioner shape-only (accept 0.019) or diagonal-only (blind to the Z / C-O / cloud / lnR0 / offset degeneracies), or re-estimated before every sweep (lnZ +1.1 at N = 132): the full-covariance Cholesky, fixed per stage.
- Split-chain RNG across stages: replayed the killed job's randomness on resume; `fold_in(seed, absolute stage)`.
- Init phase 2 capped at `warm_count_max` (5/96 healthy survivors gated, 64854) or with no spares (3/96 died, 64897); `calibrate()` at hard-coded beta / step / scale (8/144 bad gradients, 64961).
- Warm mutation with no cap (> 3 h in stage 1, 64745) or a cap of 800 (the conv_step window needs ~780); 1500.
- MH-rejecting the badgrad class or a zero-tolerance raise (~1%/sweep, 65789): theta-dependent, biases metallicity; zero-drift MALA with the same drift in both proposal densities, backstop 0.25.
- More particles than lanes at the same move budget (lnZ spread 0.38 -> 0.67); Fisher-metric MALA with an unfloored prior curvature (lnZ errors 1-3); BlackJAX as the core (not in the NAS env).

Operations
- `gpu_devel` for short jobs: longer waits than `gpu_long` with a short walltime.
- A commit that changes source in any of the three trees between a run's jobs: the target digest binds each tree's committed `src/` tree (`manifest_version` 11; before it, the HEAD commit, so docs-only commits refused the resumes of hd189733b and hd209458b, 105516 and 105517). Hold the source at the run's state until it ends.
- Comma lists in `qsub -v` (`XLA_FLAGS`): the commas split the variable list; the flags live in the spec's `runtime.xla_flags`, read inside the job.
- nsys `--cuda-graph-trace=node` under command buffers: `CUDA_ERROR_ILLEGAL_ADDRESS` mid-capture (79666); profile with command buffers off or graph-level tracing.
- Chaining jobs on `afterok` of a kernel test: one missing module deleted five benches; chain on `afterany` and let `validate_env` refuse.
- Merging a file without `ruff check`: an undefined `log` killed five GH200 jobs after their compile; CI now lints every push and the full tier runs the job path end to end (`test_run_nautilus.py`).
- A 24 h multi-arm calibration chain as a profiling vehicle: a MALA calibrate arm costs ~11 h, so the profiling arms never ran; profile in short bounded jobs.
- Expecting `LuPivotsToPermutation` count 0 as the perm-cache check: `lax.linalg.lu` reports its permutation through that kernel; 1:1 with getrf is correct.
- Shrinking the slow tests' memory (2 probe particles, `jax.clear_caches()` between compiles): wall -13% or peak 28.6 -> 23.9 GB in one file only; the peaks are single XLA CPU compiles.
- Curing the frozen draws in the guess, S species at f^(n_S): moves certified draws by up to 2.1 in log L and 0.34 in ln y, draw 7 takes 1215 steps, and S2 reaches a vmr of 0.15 at f 43 (S4 is under the collision limit now: VULCAN3 notes "Parity ledger").
- Curing the frozen draws with stage 2 in two sub-stages: draw 14 still freezes, 1.5x the steps on certified draws, 0.38 in log L.
- Curing the frozen draws with one relaxation of the fast cells: cures them, moves free draws 1e-4 in log L, adds a Jacobian and a cutoff to every prep.
- Taking a failed trial at the floor when it is non-negative and conserves: cures the same draws, but the estimate stops bounding the step there, and it also fires above the floor on an exhausted retry. The lower floor stands instead.
