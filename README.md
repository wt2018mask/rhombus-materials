# Rhombus (`rhombus-materials`)

Fail-closed scientific verification SDK, real-time physics trajectory interceptor, and finite-sample calibrated two-stage FinOps cascade router for computational materials science (`claim_authorized = False`, `SCIENTIFIC_NO_GO_ABSTAIN`).

## Statement of Need

Machine-learning interatomic potentials (MLIPs) and high-throughput crystal screening workflows frequently suffer from silent data leakage (supercell/polymorph overlap), perpendicular-force NEB convergence illusions, non-conservative direct-force hallucinations, and uncalibrated fast-to-slow model routing. **Rhombus** provides an auditable, fail-closed verification layer that catches these failure modes before compute is wasted or invalid scientific claims are made.

| Capability | CLI / Python API | Verified Guarantee |
|:---|:---|:---|
| **FinOps Cascade & Power** | `rhombus cascade-gate` / `sample-size-plan` | Exact Clopper-Pearson (item & conservative cluster-level) + Kish planning disclosure |
| **Physics Interceptor** | `rhombus audit-trajectory` / `RhombusCascadeCalculator` | Lattice-reduced 27-neighbor triclinic MIC steric check, certified Lipschitz vs. heuristic abort, curl gate, SHA-256 ledger |
| **NEB & CI-NEB Audit** | `rhombus audit-neb` / `qualify-vasp-neb` | Zero-label scrub, lattice-reduced 27-neighbor triclinic MIC; catches `||F_perp||` illusions & verifies `LCLIMB=.TRUE.` |
| **Split & v2 Overlap** | `rhombus split-structures` / `audit-overlap-v2` | Multi-ID graph split & O(|T|) streaming v2 composition audit (rejects legacy v1 SQLite) |
| **Path & 3D Bounds** | `rhombus segment-bound` (`--polyline-json`) | Outward `nextafter` interval B&B & `csgraph` MST 3D bounds (`hamiltonian_physics_qualified = False`) |
| **Paper Repro & CI** | `rhombus reproduce-paper` / `--format {json,markdown,sarif}` | Verifies 8 SHA-256 receipts, reproduces Tables 1-4 & live-benchmarked Table 5; SARIF `2.1.0` |

## Installation Profiles (Python 3.11+)

| Profile | Command | Dependencies | Supported Surfaces |
|:---|:---|:---|:---|
| **Standard (Full Atomistic)** | `pip install rhombus-materials` | 6 core (`numpy`, `scipy`, `pymatgen`, `ase`, `spglib`, `pyyaml`) | Full CLI & SDK (`audit-neb`, `split-structures`, `segment-bound`, `audit-overlap-v2`, `qualify-vasp-neb`, `cascade-gate`, `reproduce-paper`) |
| **Zero-Dep Core (`stdlib-core`)** | `pip install --no-deps rhombus-materials` | **0 external deps** (Python 3.11+ stdlib only; matches `action.yml`) | `cascade-gate`, `sample-size-plan`, `audit-trajectory` (non-PBC), `roadmap-status`, `reproduce-paper --skip-g0g1-live`, JSON/Markdown/SARIF |
| **Optional Extras** | `pip install "rhombus-materials[mcp,science,dev]"` | `mcp`, `pydantic`, `pandas`, `scikit-learn`, `pytest`, etc. | Read-only stdio `mcp-serve` server, extended data pipelines, and test suite |

## Quickstart & Example Usage

```bash
rhombus reproduce-paper --format markdown
rhombus sample-size-plan --audit-0228 data/development/wbm_0228_oneshot_heldout_evaluation_v1.json
rhombus cascade-gate --contract data/development/wbm_0228_universal_cascade_contract_v1.json --input cand.json --compact-digest
```

## Running Automated Tests

```bash
pip install -e ".[dev]"
pytest -q
```

## Verified Benchmarks & Epistemic Guardrails

- **WBM Convex-Hull Cascade (`THERMODYNAMIC_CONVEX_HULL_STABILITY_CLASSIFICATION`):** `256,963` crystals = **`41,475` excluded** (`unique_prototype=False`) + **`215,488` unique** (`107,659` sealed `HELDOUT_EVAL` [`107,003` groups]): `88.52%` coverage (`95,303/107,659`), `69.32%` slow calls skipped (`49.32%` 1:5 cost saved), `4.50%` empirical risk, 95% `U_CP = 4.6156% <= 5.0%` (`READY_FOR_FINITE_SAMPLE_DISCLOSURE`).
- **FP-DeErr NEB (`10.6084/m9.figshare.33332610.v2`, `DIRECTIONAL_DISCRETE_BARRIER`):** `154` pathways = **`48` excluded** (`45` Na + `2` `[19991|1, 247216|199]` + `1` `[32326|103, 0.0235 A]`) + **`106` eligible Li hops** (`2/109` raw `||F|| <= 0.055 eV/A` vs `107/109` `||F_perp||`). Domain `U_CP = 20.04% > 10%` (`n=43, k=4`); `MPTrj`/`sAlex` unattested; `hamiltonian_physics_qualified = False`.

## Community Guidelines (Contributing, Issues & Support)

- **Bug Reports & Feature Requests:** Open an issue on [GitHub Issues](https://github.com/wt2018mask/rhombus-materials/issues) with a minimal reproducible example and environment details (`python --version`, OS, install profile).
- **Pull Requests:** Fork the repository, add regression tests under `tests/`, verify `pytest -q` passes, and preserve all fail-closed epistemic invariants (`claim_authorized = False`).
- **Support:** Questions regarding usage or JOSS review inquiries can be raised via GitHub Issues or Discussions.

## Citation & License

If you use Rhombus in your research, please cite it using [`CITATION.cff`](CITATION.cff) (Author: **Wontae Kim**, ORCID: `0009-0008-2776-7486`).
Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)); third-party software (`ASE` LGPL-2.1) and dataset (`CC BY 4.0`, `MIT`) notices are documented in [`NOTICE`](NOTICE).

## Documentation & Provenance
- **API & Tutorial:** [`docs/API_AND_TUTORIAL.md`](docs/API_AND_TUTORIAL.md)
- **Release Provenance:** Clean Apache-2.0 open-core export from private R&D verification checkpoints (`0207`–`0231`).
