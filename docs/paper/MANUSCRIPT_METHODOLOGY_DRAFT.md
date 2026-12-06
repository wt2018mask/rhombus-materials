# Fail-Closed Verification and Finite-Sample Certified Two-Stage Cascade Routing for Atomistic Materials Screening (`Rhombus v1.0.0`)

> **Epistemic Status & Non-Conflation Notice:** All benchmarks preserve `claim_authorized = False`, `unseen_generalization_claimed = False`, `hamiltonian_physics_qualified = False`, and `scientific_status = "SCIENTIFIC_NO_GO_ABSTAIN"`. Upstream `MPTrj`/`sAlex` training lineage is unattested. Thermodynamic convex-hull stability (`THERMODYNAMIC_CONVEX_HULL_STABILITY_CLASSIFICATION`) is strictly separated from kinetic ion-migration proxies (`DIRECTIONAL_DISCRETE_BARRIER`) and disqualified saddle barriers (`CONVERGED_DFT_NEB_FORWARD_BARRIER`). Tables 1–5 are deterministically reproduced via `rhombus reproduce-paper`.

## 1. Strict Observable Taxonomy & Cohort Exclusion Accounting

### Table 1. FP-DeErr (`0207`, `10.6084/m9.figshare.33332610.v2`, CC BY 4.0) Cohort & Force Forensics

| Metric | Value | Epistemic Note |
|:---|:---|:---|
| Total provider pathways | `154` | Target energies scrubbed unread (`1,078` entries) |
| Excluded pathways (total) | `48` | `45` Na + `2` `EXCLUDED_ORIENTATION_UNRESOLVED` (`19991\|1`, `247216\|199`) + `1` `EXCLUDED_COLLAPSED_DFT_ENDPOINTS` (`32326\|103`, `0.0235 A`) |
| Eligible direct Li hops | `106` | `98` clean + `8` concerted (`53` `CALIBRATION_DEV` + `53` sealed `HELDOUT_EVAL`) |
| Perpendicular vs raw force pass | `107/109` vs `2/109` | `||F_perp|| <= 0.055 eV/A` illusion; `CONVERGED_DFT_NEB_FORWARD_BARRIER` disqualified |

### Table 2. G0-G1 (`0208`/`0224`) Diagonal-Edge Counterexample

Discrete 26-neighbor voxel percolation underestimates continuum diagonal barriers; `rhombus segment-bound --counterexample` and `rhombus reproduce-paper` reproduce the exact outward-rounded `CERTIFIED_ANALYTIC_SUBDOMAIN` hidden-barrier lower bound (`hamiltonian_physics_qualified = False`).

## 2. Selective Gate & Certified Two-Stage FinOps Cascade

### Table 3. FP-DeErr (`0212` & `0216`, `DIRECTIONAL_DISCRETE_BARRIER`) Selective & 2-Stage Results

| Evaluation | Metric | Result |
|:---|:---|:---|
| `0212` One-shot `HELDOUT_EVAL` | Coverage / Empirical Risk | `81.13%` (`43/53`) / `9.30%` (`k=4`) |
| `0212` Paired Comparisons | `vs_SMALL` / `vs_MEDIUM` | `DEMONSTRATED` / `NOT_DEMONSTRATED` |
| `0212` Finite-Sample Gate | Exact 95% `U_CP` (`n=43, k=4`) | `20.04% > 10%` (`HOLD_PUBLIC_RELEASE_INSUFFICIENT_SAMPLE_SIZE`) |
| `0216` 2-Stage Cascade (`q=0.35`) | `CALIBRATION_DEV` CPU Saved | `30.4%` vs always-medium (`heldout_eval_accessed = False`) |

### Table 4. WBM (`0228`, MIT, `THERMODYNAMIC_CONVEX_HULL_STABILITY_CLASSIFICATION`) Large-N Cascade

`256,963` WBM crystals = **`41,475` excluded** (`unique_prototype=False`) + **`215,488` unique** (`107,829` `CALIBRATION_DEV` [`107,120` groups] + `107,659` sealed `HELDOUT_EVAL` [`107,003` groups, `0` overlap]).

| Metric (`HELDOUT_EVAL`, `MACE-MP-0 -> MACE-MPA-0`) | Value |
|:---|:---|
| Coverage (`accepted / planned`) | `88.52%` (`95,303 / 107,659`) |
| Slow relaxations avoided | `69.32%` (`49.32%` 1:5 cost saved; `57.77%` vs always-both) |
| Empirical false-accept risk | `4.50%` (vs `12.16%` fast / `4.56%` slow) |
| Exact 95% Clopper-Pearson `U_CP` | `4.6156% <= 5.0%` (`READY_FOR_FINITE_SAMPLE_DISCLOSURE`) |

## 3. Kernel Performance Summary (`0222`–`0226`)

### Table 5. Verified Runtime & Qualification Kernels

| Module | Metric | Verified Performance |
|:---|:---|:---|
| `universal_cascade` (`0222`) | Single / 10k batch | `1.72 us` / `8.27 ms` (stdlib), `10.80 ms` (NumPy) |
| `physics_interceptor` (`0223`) | Early-abort step savings | `5x`–`20x` (`20.0x` on infeasible relaxation) |
| `certified_segment_bound` (`0224`) | 3D tensor & 3D homology | `171.1x` per-edge / `7.0x` `csgraph` MST |
| `cli` & `reporting` (`0225`) | Cold start & formats | `< 140 ms` / JSON, Markdown, SARIF `2.1.0` |
| `epistemic_qualification` (`0226`) | `v2` overlap & CI-NEB | $O(|T|)$ streaming `v2` + `LCLIMB=.TRUE.` qualifier |
