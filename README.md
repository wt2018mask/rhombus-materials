# Rhombus

Fail-closed scientific verification SDK, real-time physics trajectory interceptor, and mathematically certified two-stage FinOps cascade router (`claim_authorized = False`, `SCIENTIFIC_NO_GO_ABSTAIN`).

| Capability | CLI / Python API | Verified Guarantee |
|:---|:---|:---|
| **FinOps Cascade & Power** | `rhombus cascade-gate` / `sample-size-plan` | `1.72 us` gate (`8.27 ms`/10k), exact Clopper-Pearson & Kish bounds |
| **Physics Interceptor** | `rhombus audit-trajectory` / `RhombusCascadeCalculator` | `5x-20x` step savings via steric/Lipschitz abort, curl gate, SHA-256 ledger |
| **NEB & CI-NEB Audit** | `rhombus audit-neb` / `qualify-vasp-neb` | Zero-label scrub; catches `||F_perp||` illusions & checks `LCLIMB=.TRUE.` |
| **Split & v2 Overlap** | `rhombus split-structures` / `audit-overlap-v2` | Multi-ID graph split & streaming v2 composition audit (rejects v1 SQLite) |
| **Path & 3D Bounds** | `rhombus segment-bound` (`--polyline-json`) | Outward `nextafter` interval B&B (`171x` batch) & `csgraph` MST 3D bounds |
| **Paper Repro & CI** | `rhombus reproduce-paper` / `--format {json,markdown,sarif}` | Verifies 8 SHA-256 receipts & reproduces Tables 1-5; SARIF `2.1.0`, `action.yml` |

## Quickstart

```bash
python -m pip install .   # Zero-dep: pip install --no-deps . | Extras: .[mcp], .[science]
rhombus reproduce-paper --format markdown
rhombus sample-size-plan --audit-0228 data/development/wbm_0228_oneshot_heldout_evaluation_v1.json
rhombus cascade-gate --contract data/development/wbm_0228_universal_cascade_contract_v1.json --input cand.json --compact-digest
```

## Benchmarks & Epistemic Guardrails

- **WBM Convex-Hull Cascade (`THERMODYNAMIC_CONVEX_HULL_STABILITY_CLASSIFICATION`):** `256,963` crystals = **`41,475` excluded** (`unique_prototype=False`) + **`215,488` unique** (`107,659` sealed `HELDOUT_EVAL` [`107,003` groups]): `88.52%` coverage (`95,303/107,659`), `69.32%` slow calls skipped (`49.32%` 1:5 cost saved), `4.50%` empirical risk, 95% `U_CP = 4.6156% <= 5.0%` (`READY_FOR_FINITE_SAMPLE_DISCLOSURE`).
- **FP-DeErr NEB (`10.6084/m9.figshare.33332610.v2`, `DIRECTIONAL_DISCRETE_BARRIER`):** `154` pathways = **`48` excluded** (`45` Na + `2` `[19991|1, 247216|199]` + `1` `[32326|103, 0.0235 A]`) + **`106` eligible Li hops** (`2/109` raw `||F|| <= 0.055 eV/A` vs `107/109` `||F_perp||`). Domain `U_CP = 20.04% > 10%` (`n=43, k=4`); `MPTrj`/`sAlex` unattested; `hamiltonian_physics_qualified = False`.

## License

**Apache-2.0** ([`LICENSE`](LICENSE)); third-party notices in [`NOTICE`](NOTICE).
