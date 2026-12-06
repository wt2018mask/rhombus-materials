# Rhombus API Reference & Tutorial

## 1. Two-Stage FinOps Cascade (`universal_cascade`)
```python
from pathlib import Path
from rhombus.validation.universal_cascade import load_frozen_cascade_contract, decide_universal_cascade_single
c = load_frozen_cascade_contract(Path("data/development/wbm_0228_universal_cascade_contract_v1.json"))
print(decide_universal_cascade_single(c, item_id="c1", fast_score=-0.25, fast_uncertainty=0.15, compact_digest=True))
```

## 2. Finite-Sample & Cluster Readiness (`sample_size_planner`)
```python
from rhombus.validation.sample_size_planner import audit_cohort_sample_size_readiness
print(audit_cohort_sample_size_readiness(cohort_id="demo", observed_total_n=200, observed_accepted_n=180, observed_severe_errors_k=4, observed_disjoint_groups=90))
```

## 3. Physics Interceptor, Forensics & Paper Reproduction
- `TrajectoryEarlyStopper` & `RhombusCascadeCalculator` (`rhombus.validation.physics_interceptor`)
- CLI: `rhombus audit-neb`, `rhombus audit-overlap-v2`, `rhombus reproduce-paper --format json`
