from __future__ import annotations
from itertools import product
import numpy as np, pytest
from rhombus.validation.pathway_forensics import _mic_disp_fast
from rhombus.validation.sample_size_planner import audit_cohort_sample_size_readiness

def test_independent_bruteforce_1331_oracle_and_manifest_sha256() -> None:
    sh = np.array(list(product(range(-5, 6), repeat=3)), dtype=float)
    rng = np.random.default_rng(77)
    for _ in range(50):
        lat = np.array([[4.0, 0.0, 0.0], [rng.uniform(-3.0, 3.0), 2.5, 0.0], [rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), 3.0]])
        f0, f1 = rng.uniform(0, 1, (1, 3)), rng.uniform(0, 1, (1, 3))
        oracle = float(np.min(np.linalg.norm(((f1 - f0)[0] + sh) @ lat, axis=1)))
        assert abs(float(_mic_disp_fast(lat, f0, f1)[0]) - oracle) < 1e-10
    with pytest.raises(ValueError, match="INVALID_DATASET_MANIFEST_SHA256"):
        audit_cohort_sample_size_readiness(cohort_id="bad", observed_total_n=100, observed_accepted_n=80, observed_severe_errors_k=2, observed_disjoint_groups=80, dataset_manifest_sha256="bad")
