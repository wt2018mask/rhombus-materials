"""Synthetic-only discrete-hop contract exercise; never an authorized benchmark.

No file I/O, model evaluation, target retrieval, or scientific qualification.
Callers must supply explicitly synthetic cases and preregistered toy thresholds.
"""
from __future__ import annotations
import math
from .tier_a_observable_diagnostic import inspect_profile
from .tier_a_preflight import conditional_false_acceptance_risk

OBSERVABLES=('discrete_span','forward_discrete','reverse_discrete','reaction_delta')
KEYS={'discrete_span':'span_eV','forward_discrete':'forward_discrete_eV',
      'reverse_discrete':'reverse_discrete_eV','reaction_delta':'reaction_delta_eV'}


def _profile(profile):
    fields={'schema','energy_unit','image_ids','endpoint_start','endpoint_end','protocol_id','energies_eV'}
    if type(profile) is not dict or set(profile)!=fields or profile['schema']!='synthetic-discrete-profile-v1' or profile['energy_unit']!='eV':
        raise ValueError('INVALID_PROFILE_SCHEMA_OR_UNITS')
    ids=profile['image_ids']; energies=profile['energies_eV']
    if type(ids) is not list or not 3<=len(ids)<=10000 or any(type(i) is not str or not i for i in ids) or len(set(ids))!=len(ids):
        raise ValueError('IMAGE_IDENTITIES_INVALID')
    if type(energies) not in (list,tuple) or len(ids)!=len(energies):raise ValueError('IMAGE_COUNT_MISMATCH')
    if any(type(profile[k]) is not str or not profile[k] for k in ('endpoint_start','endpoint_end','protocol_id')) or profile['endpoint_start']==profile['endpoint_end']:
        raise ValueError('ENDPOINT_OR_PROTOCOL_INVALID')
    return inspect_profile(energies)


def align_profiles(reference, prediction, *, reference_observable, prediction_observable):
    """Compare exactly corresponding toy observables, never infer continuous NEB."""
    if reference_observable not in OBSERVABLES or reference_observable != prediction_observable:
        raise ValueError('REFERENCE_INADMISSIBLE_OBSERVABLE_MISMATCH')
    r=_profile(reference);p=_profile(prediction)
    if any(reference[k]!=prediction[k] for k in ('image_ids','endpoint_start','endpoint_end','protocol_id')):
        raise ValueError('REFERENCE_INADMISSIBLE_PROTOCOL_OR_ORIENTATION_MISMATCH')
    key=KEYS[reference_observable]
    return {'observable':reference_observable,'reference_eV':r[key],
            'prediction_eV':p[key],'signed_error_eV':p[key]-r[key],
            'continuous_neb_claim':False,'convergence':'NOT_ASSESSED'}


def compare_toy_cases(cases, *, threshold_eV, severity_eV, budget):
    """Paired denominator, cost ceilings and conditional false-acceptance risk.

    Synthetic thresholds and cases cannot authorize or freeze a real benchmark.
    Each arm must report one row for each input case, including failures.
    """
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in (threshold_eV,severity_eV)):
        raise ValueError('TOY_THRESHOLDS_INVALID')
    keys=('cpu_seconds','wall_seconds','evaluations')
    if type(budget) is not dict or set(budget)!=set(keys) or type(budget.get('evaluations')) is not int or any(type(budget[k]) not in (int,float) or not math.isfinite(budget[k]) or budget[k]<0 for k in keys):
        raise ValueError('TOY_BUDGET_INVALID')
    if type(cases) is not list or not cases:
        raise ValueError('TOY_CASES_REQUIRED')
    seen=set(); summary={arm:{'accepted':0,'false_acceptances':0,'severe':0,'abstained':0,'failed':0,'budget_exceeded':0,'cost_totals':{k:0 for k in keys}} for arm in ('baseline','candidate')}
    for case in cases:
        if type(case) is not dict or case.get('synthetic') is not True or type(case.get('case_id')) is not str or not case['case_id'] or case['case_id'] in seen:
            raise ValueError('UNIQUE_SYNTHETIC_CASES_REQUIRED')
        seen.add(case['case_id'])
        if set(case.get('arms',{})) != set(summary):raise ValueError('PAIRED_ARMS_REQUIRED')
        for arm,row in case['arms'].items():
            if type(row) is not dict or row.get('status') not in ('OK','ABSTAIN','FAILED','TIMEOUT'):
                raise ValueError('INVALID_ARM_STATUS')
            cost=row.get('cost')
            if type(cost) is not dict or set(cost)!=set(keys) or any(type(cost[k]) not in (int,float) or not math.isfinite(cost[k]) or cost[k]<0 for k in keys) or type(cost['evaluations']) is not int:
                raise ValueError('INVALID_ARM_COST')
            for k in keys:summary[arm]['cost_totals'][k]+=cost[k]
            over_budget=any(cost[k]>budget[k] for k in keys)
            if over_budget:summary[arm]['budget_exceeded']+=1
            if row['status'] in ('FAILED','TIMEOUT'):summary[arm]['failed']+=1
            if over_budget or row['status'] in ('FAILED','TIMEOUT'):
                summary[arm]['abstained']+=1;continue
            if row['status']=='ABSTAIN':summary[arm]['abstained']+=1;continue
            aligned=align_profiles(case['reference'],row['prediction'],reference_observable=case['observable'],prediction_observable=row.get('observable'))
            if aligned['prediction_eV']<=threshold_eV:
                summary[arm]['accepted']+=1
                if aligned['reference_eV']>threshold_eV:summary[arm]['false_acceptances']+=1
                if abs(aligned['signed_error_eV'])>severity_eV:summary[arm]['severe']+=1
            else:summary[arm]['abstained']+=1
    for row in summary.values():
        row['coverage']=row['accepted']/len(cases)
        row['false_acceptance_risk']=conditional_false_acceptance_risk(accepted=row['accepted'],severe=row['false_acceptances'])
        row['severe_accepted_error_risk']=conditional_false_acceptance_risk(accepted=row['accepted'],severe=row['severe'])
    return {'status':'SYNTHETIC_ONLY_NOT_BENCHMARK','cases':len(cases),'arms':summary,
            'cost_policy':'identical per-case ceilings; totals and external costs not attested',
            'risk_definition':'prediction <= threshold and reference > threshold; equality accepted',
            'severity_definition':'absolute prediction error > severity threshold, reported separately',
            'independent_groups_proven':False,'benchmark_status':'BENCHMARK_NOT_FROZEN',
            'scientific_status':'SCIENTIFIC_NO_GO_ABSTAIN','production_status':'OFF'}
