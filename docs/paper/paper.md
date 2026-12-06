---
title: 'Rhombus: Fail-Closed Scientific Evidence Verification, Real-Time Physics Interception, and Certified Two-Stage FinOps Cascade Routing'
tags:
  - Python
  - computational materials science
  - machine learning interatomic potentials
  - selective prediction
  - finite-sample risk control
  - reproducibility
authors:
  - name: Wontae Kim
    orcid: 0009-0008-2776-7486
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Research Software Engineering
    index: 1
date: 05 December 2026
bibliography: paper.bib
---

# Summary

`Rhombus` (`v1.0.6`, Apache-2.0) is a fail-closed Python verification SDK, CLI (`rhombus`), GitHub Action (`action.yml`), and read-only `stdio` MCP server for computational materials science and agentic workflows. It combines zero-label dataset forensics, leak-free crystal splitting, a certified two-stage fast-to-slow FinOps cascade router with exact Clopper-Pearson and Conformal Risk Control bounds, a real-time physics trajectory interceptor with non-conservative force detection and SHA-256 hash-chained ledgers, and C-vectorized outward-rounded interval segment and 3D periodic homology kernels.

# Statement of Need

MLIPs such as MACE [@batatia2023mace] and benchmarks such as WBM/Matbench Discovery [@riebesell2025matbench] and FP-DeErr [@fpdeerr2025] suffer from three recurring failure modes: (1) observable conflation—treating regular NEB perpendicular-force convergence (`||F_perp||`) as Climbing-Image NEB (`LCLIMB=.TRUE.`) saddle barriers, or conflating thermodynamic hull stability with kinetic ion-migration barriers; (2) uncertified fast-to-slow routing lacking finite-sample risk bounds; and (3) unguarded relaxation trajectories wasting steps on steric collisions, Lipschitz-infeasible barriers, or non-conservative force hallucinations. Unlike general-purpose atomistic libraries such as `pymatgen` and `ASE` [@larsen2017ase] (which provide structure and calculator primitives without finite-sample selective routing), benchmark leaderboards such as Matbench Discovery [@riebesell2025matbench] (which evaluate static accuracy rather than online trajectory interception), or domain-agnostic conformal prediction packages (which lack VASP `LCLIMB`/force-curl audits and crystal deduplication), `Rhombus` unifies domain-specific physical forensics with fail-closed finite-sample routing inside a zero-dependency-capable (`stdlib-core`) verification control plane.

# Architecture and Key Capabilities

1. **Universal FinOps Cascade & Sample-Size Gate (`universal_cascade.py`, `sample_size_planner.py`):** Pure-stdlib routing (`1.72 us/op` single, `8.27 ms`/10k batch; NumPy `10.80 ms`), exact Clopper-Pearson bounds [@clopper1934], Conformal Risk Control [@angelopoulos2024conformal], Kish cluster design-effect planning approximations alongside conservative independent-cluster Clopper-Pearson upper bounds (defaulting to worst-case min(k, G) unless caller-supplied sample-to-cluster mappings are hashed and checked for exact group-count consistency), Neyman-Pearson calibration, Ville/Hoeffding e-process drift monitors, and `< 120`-token `compact_agent_digest`.
2. **Real-Time Physics Interceptor (`physics_interceptor.py`):** `TrajectoryEarlyStopper` (`5x`–`20x` step savings with lattice-reduced 27-neighbor triclinic minimum-image steric checks and explicit separation between caller-supplied global-Lipschitz lower bounds (conditional on unverified external bounds) and heuristic local-force extrapolation aborts), trapezoidal line-integral non-conservative force gate (`|dE + int F.dx| > tol`), ASE [@larsen2017ase] `RhombusCascadeCalculator`, `@cascade_guard`, and `TamperEvidentHashChainLedger`.
3. **Vectorized Transport & Epistemic Qualification (`rhombus/transport/`, `epistemic_qualification.py`):** `171.1x` per-edge 3D-tensor outward-rounded `nextafter` segment bounds, `7.0x` faster `csgraph` 3D periodic homology (`not_first_gate`), chunk-streamed $O(|T|)$ `v2` composition-bucket overlap auditing over `.jsonl`/`.jsonl.gz` (rejecting legacy `v1` SQLite), and bidirectional VASP `INCAR`/`OUTCAR` `LCLIMB=.TRUE.` qualification.
4. **CI & Deterministic Reproduction (`cli.py`, `reporting.py`, `paper_repro.py`):** Global `--format {json,markdown,sarif}` (SARIF `2.1.0`), `< 140 ms` cold start, and `rhombus reproduce-paper` verifying canonical SHA-256 receipts (`0207`–`0228`) to regenerate Tables 1–4 and optionally execute live single-machine Table 5 microbenchmarks with hardware metadata and explicit optional-dependency skip reporting (`run_benchmarks_live=True`).

# Reproducible Benchmarks and Finite-Sample Status

- **WBM Convex-Hull Cascade (`0228`, `THERMODYNAMIC_CONVEX_HULL_STABILITY_CLASSIFICATION`):** `256,963` crystals = **`41,475` excluded** (`unique_prototype=False`) + **`215,488` unique** (`107,829` `CALIBRATION_DEV` [`107,120` groups] + `107,659` sealed `HELDOUT_EVAL` [`107,003` groups, `0` overlap]). One-shot `HELDOUT_EVAL` (`MACE-MP-0` -> `MACE-MPA-0`) achieves `88.52%` coverage (`95,303/107,659`), skips `69.32%` slow calls (`49.32%` 1:5 cost saved; `57.77%` vs always-both), lowers empirical risk from `12.16%` (fast) / `4.56%` (slow) to `4.50%`, and certifies 95% `U_CP = 4.6156% <= 5.0%` (`READY_FOR_FINITE_SAMPLE_DISCLOSURE`).
- **FP-DeErr NEB (`0207`–`0216`, `DIRECTIONAL_DISCRETE_BARRIER`):** `154` pathways = **`48` excluded** (`45` Na + `2` `EXCLUDED_ORIENTATION_UNRESOLVED` [`19991|1`, `247216|199`] + `1` `EXCLUDED_COLLAPSED_DFT_ENDPOINTS` [`32326|103`, `0.0235 A`]) + **`106` eligible Li hops** (`98` clean + `8` concerted; `53` cal + `53` heldout). Raw-force auditing disqualifies `CONVERGED_DFT_NEB_FORWARD_BARRIER` (`2/109` raw `||F|| <= 0.055 eV/A` vs `107/109` `||F_perp||`). On `HELDOUT_EVAL` (`0212`), `vs_SMALL: DEMONSTRATED`, `vs_MEDIUM: NOT_DEMONSTRATED`, domain `U_CP = 20.04% > 10%` (`n=43, k=4`). Two-stage routing (`0216`, `q=0.35`) saves `30.4%` CPU vs medium on `CALIBRATION_DEV`.

# Epistemic Guardrails and Limitations

All outputs preserve `claim_authorized = False`, `unseen_generalization_claimed = False`, `hamiltonian_physics_qualified = False`, and `scientific_status = "SCIENTIFIC_NO_GO_ABSTAIN"`. Upstream `MPTrj`/`sAlex` training lineage is unattested.

# AI Usage Disclosure

In accordance with JOSS editorial policy, generative AI assistants (large language models) were used during software engineering iterations, regression test drafting, red-team code auditing, and manuscript editing. All scientific specifications, epistemic guardrails, statistical invariants, local test executions, release packaging, and final editorial decisions were independently reviewed, verified, and approved by the author (Wontae Kim), who assumes full responsibility for the software and manuscript.

# References
