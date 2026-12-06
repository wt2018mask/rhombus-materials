"""Offline metadata screening. Hashes bind bytes; they do not establish trust.

This interface accepts caller supplied bytes only. It never reads targets, opens
files, contacts a source, freezes a benchmark, or authorizes execution.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from .tier_a_preregistration import parse_json, digest

OBSERVABLES = frozenset({'DISCRETE_IMAGE_SPAN', 'DIRECTIONAL_DISCRETE_BARRIER',
                         'CONVERGED_DFT_NEB_FORWARD_BARRIER'})
SCHEMA = 'rhombus-reference-evidence-v1'
FIELDS = frozenset({'schema', 'claim', 'source', 'license', 'path', 'calculation',
                    'groups', 'exposure', 'evidence'})


# Trust is injected out of band by the application after independent review.
# Never construct this from the candidate manifest or untrusted input.
@dataclass(frozen=True)
class TrustedReview:
    manifest_sha256: str
    reviewer: str
    criteria: frozenset[str]
    evidence_sha256: frozenset[str]

COMMON_REVIEW = frozenset({'source_authenticity', 'claim_license',
    'image_order_and_direction', 'migrating_li_mapping', 'group_and_split_independence',
    'model_training_exposure'})
FORWARD_REVIEW = frozenset({'saddle_and_neb_convergence', 'dft_settings'})


def validate_reference(raw: bytes, evidence: dict[str, bytes], *, trusted_review: TrustedReview | None = None) -> dict:
    """Screen a manifest and explicitly supplied evidence bytes, fail closed.

    Supporting evidence is not authenticated by a digest. External authority,
    rights and scientific interpretation require independent review.
    """
    m = parse_json(raw)
    def finite(value):
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, list):
            return all(finite(v) for v in value)
        return True
    if not finite(m):
        raise ValueError('NONFINITE_NUMBER')
    if type(m) is not dict or set(m) != FIELDS or m['schema'] != SCHEMA:
        raise ValueError('INVALID_MANIFEST_SCHEMA')
    if type(evidence) is not dict or any(type(k) is not str or type(v) is not bytes for k, v in evidence.items()):
        raise ValueError('INVALID_EVIDENCE_INPUT')
    for key in ('claim', 'source', 'license', 'path', 'calculation', 'exposure'):
        if type(m[key]) is not dict:
            raise ValueError('INVALID_' + key.upper())
    if type(m['groups']) is not list or type(m['evidence']) is not dict:
        raise ValueError('INVALID_GROUPS_OR_EVIDENCE')
    if any(type(v) is not dict for v in m['groups']):
        raise ValueError('INVALID_GROUP')
    allowed = {'claim': {'observable','definition','unit','basis'}, 'source': {'title','doi','publisher','revision','file_evidence_id'}, 'license': {'status','scope','evidence_id'}, 'path': {'image_ids','initial','final','saddle_image','migrating_li'}, 'calculation': {'neb_converged','convergence_evidence_id','method','cutoff','kpoints','spin','force_criterion'}, 'exposure': {'status','evidence_id'}}
    if any(set(m[k]) - v for k, v in allowed.items()):
        raise ValueError('UNEXPECTED_MANIFEST_FIELD')
    if any(set(g) - {'split','material','structure','prototype','source','split_evidence_id','target','label'} for g in m['groups']):
        raise ValueError('UNEXPECTED_GROUP_FIELD')
    c = m['claim']; p = m['path']; source = m['source']; lic = m['license']; calc = m['calculation']
    observable = c.get('observable')
    if type(observable) is not str or observable not in OBSERVABLES:
        raise ValueError('INVALID_OBSERVABLE')
    failures = []; unknown = []; satisfied = []
    def check(name, condition, *, contradiction=False):
        (satisfied if condition else failures if contradiction else unknown).append(name)
    check('claim_definition', c.get('definition') == {'DISCRETE_IMAGE_SPAN': 'max(E_images)-min(E_images)', 'DIRECTIONAL_DISCRETE_BARRIER': 'max(E_images)-E_initial', 'CONVERGED_DFT_NEB_FORWARD_BARRIER': 'E_saddle-E_initial'}[observable], contradiction=True)
    check('energy_unit_and_basis', c.get('unit') == 'eV' and c.get('basis') == 'per_cell', contradiction=True)
    check('source_identity', all(type(source.get(k)) is str and source[k].strip() for k in ('title','doi','publisher','revision')))
    check('license_scope', lic.get('status') == 'VERIFIED' and lic.get('scope') == 'REFERENCE_EVALUATION' and type(lic.get('evidence_id')) is str and bool(lic['evidence_id']), contradiction=lic.get('status') == 'DENIED' or (lic.get('scope') not in (None, 'UNKNOWN', 'REFERENCE_EVALUATION')))
    ids = p.get('image_ids')
    ordered = type(ids) is list and len(ids) >= 3 and all(type(x) is str and x for x in ids) and len(set(ids)) == len(ids)
    check('ordered_images', ordered)
    endpoints = ordered and p.get('initial') == ids[0] and p.get('final') == ids[-1] and ids[0] != ids[-1]
    check('endpoint_direction', endpoints, contradiction=ordered and not endpoints)
    check('migrating_li_identity', type(p.get('migrating_li')) is str and bool(p['migrating_li'].strip()))
    if observable == 'CONVERGED_DFT_NEB_FORWARD_BARRIER':
        check('saddle_identification', ordered and p.get('saddle_image') in ids[1:-1])
        check('neb_convergence', calc.get('neb_converged') is True and type(calc.get('convergence_evidence_id')) is str and calc.get('convergence_evidence_id') in m['evidence'])
        check('calculation_settings', all(type(calc.get(k)) is str and calc[k].strip() for k in ('method','cutoff','kpoints','spin','force_criterion')))
    check('training_exposure', m['exposure'].get('status') == 'NO_OVERLAP_EVIDENCED' and type(m['exposure'].get('evidence_id')) is str and m['exposure'].get('evidence_id') in m['evidence'], contradiction=m['exposure'].get('status') == 'OVERLAP_CONFIRMED')
    seen = {k: {} for k in ('material','structure','prototype','source')}; evaluation = 0
    for group in m['groups']:
        split = group.get('split')
        if split == 'TEST' or 'target' in group or 'label' in group:
            failures.append('sealed_or_target_data_forbidden'); continue
        if split not in ('TRAIN','EVALUATION'):
            unknown.append('split_provenance'); continue
        if split == 'EVALUATION': evaluation += 1
        for k in seen:
            v = group.get(k)
            if type(v) is not str or not v.strip(): unknown.append('group_' + k); continue
            if v in seen[k] and seen[k][v] != split: failures.append('cross_split_' + k)
            seen[k][v] = split
    check('evaluation_groups', evaluation > 0)
    check('split_provenance', bool(m['groups']) and all(type(g.get('split_evidence_id')) is str and g['split_evidence_id'] in m['evidence'] for g in m['groups']))
    for key, expected in sorted(m['evidence'].items()):
        if type(key) is not str or type(expected) is not str or re.fullmatch(r'[0-9a-f]{64}', expected) is None:
            failures.append('invalid_evidence_digest'); continue
        if key not in evidence: unknown.append('missing_evidence:' + key)
        elif hashlib.sha256(evidence[key]).hexdigest() != expected: failures.append('evidence_digest_mismatch:' + key)
        else: satisfied.append('digest_match:' + key)
    for key in (lic.get('evidence_id'), source.get('file_evidence_id')):
        if type(key) is not str or key not in m['evidence']: unknown.append('source_or_license_evidence_missing')
    # A trusted review is an out-of-band authorization from the caller, bound to
    # the canonical complete manifest and the exact evidence digest set. This
    # does not verify the reviewer, their independence, or the underlying facts.
    required = COMMON_REVIEW | (FORWARD_REVIEW if observable == 'CONVERGED_DFT_NEB_FORWARD_BARRIER' else frozenset())
    manifest_hash = digest(m)
    hashes = frozenset(v for v in m['evidence'].values() if type(v) is str)
    if trusted_review is None:
        unknown.append('independent_evidence_authentication_and_scientific_review')
    elif (type(trusted_review) is not TrustedReview or
          type(trusted_review.reviewer) is not str or not trusted_review.reviewer.strip() or
          type(trusted_review.criteria) is not frozenset or
          type(trusted_review.evidence_sha256) is not frozenset):
        raise ValueError('INVALID_TRUSTED_REVIEW')
    elif (trusted_review.manifest_sha256 != manifest_hash or
          trusted_review.evidence_sha256 != hashes):
        failures.append('trusted_review_binding_mismatch')
    else:
        for criterion in sorted(required):
            check('review:' + criterion, criterion in trusted_review.criteria)
    status = 'INADMISSIBLE' if failures else 'INSUFFICIENT_EVIDENCE' if unknown else 'ADMISSIBLE_FOR_SPECIFIED_CLAIM'
    return {'schema':'rhombus-reference-screen-v1', 'manifest_sha256':manifest_hash,
            'claim':c, 'status':status,
            'failed':sorted(set(failures)), 'unknown':sorted(set(unknown)),
            'satisfied':sorted(set(satisfied)), 'supporting_evidence':sorted(m['evidence']),
            'reviewer': trusted_review.reviewer if status == 'ADMISSIBLE_FOR_SPECIFIED_CLAIM' else None,
            'benchmark_freeze_authorized':False, 'production_authorized':False}
