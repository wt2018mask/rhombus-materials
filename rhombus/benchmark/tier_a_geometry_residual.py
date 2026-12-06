"""Two-stage, geometry-first TRAIN diagnostics; no archive or model access."""
import hashlib
import json
import math
from pathlib import Path

from rhombus.benchmark.tier_a_relaxed_geometry_audit import analyze_geometry
try:
    from scripts.benchmark import audit_tier_a_relaxed_geometry as reader
except ModuleNotFoundError:
    reader = None  # type: ignore[assignment]
from rhombus.benchmark import tier_a_geometry_source as prior

PROFILE_SHA = 'a1a849ceb045c8cdbc380475a6d63b0e881b8e2208aeb54e54a19460142eab35'
MODELS = ('mp0a-small', 'mpa0-medium')


def load(path):
    path = reader.safe(Path(path))
    if not path.is_file() or path.stat().st_size > 10_000_000:
        raise ValueError('INVALID_INPUT_FILE')
    data = path.read_bytes()
    return json.loads(data, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON'))), hashlib.sha256(data).hexdigest()


def keyed(rows):
    if type(rows) is not list or len(rows) != 4:
        raise ValueError('FOUR_ROWS_REQUIRED')
    result = {}
    for row in rows:
        edge = row['edge_id']
        if edge not in prior.TRAIN or edge in result:
            raise ValueError('EDGE_MISSING_DUPLICATE_OR_UNEXPECTED')
        result[edge] = row
    if set(result) != set(prior.TRAIN):
        raise ValueError('EDGE_SET_MISMATCH')
    return result


def validate_geometry(geometry, metrics, geometry_sha, source):
    if (geometry.get('schema_version') != 'rhombus-0205-train-relaxed-geometry-v1'
        or geometry.get('archive_sha256') != prior.ARCHIVE_SHA
        or geometry.get('source_report_sha256') != reader.SOURCE_REPORT_SHA
        or geometry.get('index_accessed') is not False or geometry.get('heldout_accessed') is not False
        or geometry.get('qualification') != 'ABSTAIN'
        or metrics.get('schema_version') != 'rhombus-0205-geometry-metrics-v1'
        or metrics.get('geometry_sha256') != geometry_sha or metrics.get('qualification') != 'ABSTAIN'):
        raise ValueError('PROVENANCE_MISMATCH')
    g, m = keyed(geometry.get('rows')), keyed(metrics.get('rows'))
    checked = []
    for edge in sorted(prior.TRAIN):
        gr, mr = g[edge], m[edge]
        if gr.get('raw_relaxed_sha256') != prior.TRAIN[edge][1] or gr.get('pbc') != [True, True, True]:
            raise ValueError('MEMBER_HASH_OR_PBC_MISMATCH')
        frames = gr.get('geometry')
        if type(frames) is not list or len(frames) != 5 or any(len(f.get('species', [])) != prior.TRAIN[edge][0] for f in frames):
            raise ValueError('FRAME_COUNT_OR_ATOM_COUNT_MISMATCH')
        measured = analyze_geometry(frames, source[edge]['species_counts'])
        if measured != mr.get('diagnostics'):
            raise ValueError('GEOMETRY_METRICS_MISMATCH')
        images = measured['images']
        if [x.get('image_index') for x in images] != list(range(5)):
            raise ValueError('IMAGE_ORDER_MISMATCH')
        if measured['migration_identity'] != 'ABSTAIN' or any(x['migrating_li_environment'] is not None for x in images):
            raise ValueError('MIGRATION_IDENTITY_UNSUPPORTED')
        checked.append({'edge_id': edge, 'raw_relaxed_sha256': gr['raw_relaxed_sha256'], 'diagnostics': measured})
    return checked


def freeze(geometry_path, metrics_path, source_path, out):
    geometry, gh = load(geometry_path)
    metrics, mh = load(metrics_path)
    source = reader.load_report(Path(source_path))
    rows = validate_geometry(geometry, metrics, gh, source)
    receipt = {'schema_version':'rhombus-0205-geometry-freeze-v1', 'geometry_sha256':gh,
               'metrics_sha256':mh, 'source_report_sha256':reader.SOURCE_REPORT_SHA,
               'archive_sha256':prior.ARCHIVE_SHA, 'image_count':20, 'rows':rows,
               'qualification':'ABSTAIN', 'residual_report_accessed':False,
               'cutoffs':'SENSITIVITY_ONLY_NOT_VALIDATED_BOND_RULE'}
    return reader.write_new(Path(out), receipt)


def join(freeze_path, freeze_sha, profile_path, out):
    frozen, fh = load(freeze_path)
    if fh != freeze_sha or frozen.get('schema_version') != 'rhombus-0205-geometry-freeze-v1' or frozen.get('residual_report_accessed') is not False or frozen.get('image_count') != 20 or frozen.get('archive_sha256') != prior.ARCHIVE_SHA or frozen.get('source_report_sha256') != reader.SOURCE_REPORT_SHA or frozen.get('qualification') != 'ABSTAIN':
        raise ValueError('FREEZE_IDENTITY_INVALID')
    frozen_rows = keyed(frozen.get('rows'))
    for edge, row in frozen_rows.items():
        if row.get('raw_relaxed_sha256') != prior.TRAIN[edge][1] or row['diagnostics'].get('migration_identity') != 'ABSTAIN' or [x.get('image_index') for x in row['diagnostics'].get('images', [])] != list(range(5)):
            raise ValueError('FREEZE_ROWS_INVALID')
    # No residual file is opened until the frozen receipt has passed its checks.
    profile, ph = load(profile_path)
    if ph != PROFILE_SHA:
        raise ValueError('PROFILE_SHA_MISMATCH')
    seen = {}
    for row in profile.get('rows', []):
        key = (row.get('edge_id'), row.get('model_id'))
        vals = row.get('relative_profile_error_eV')
        if key in seen or key[0] not in prior.TRAIN or key[1] not in MODELS or type(vals) is not list or len(vals) != 5 or any(type(v) not in (int, float) or not math.isfinite(v) for v in vals):
            raise ValueError('PROFILE_ROW_INVALID')
        seen[key] = vals
    if set(seen) != {(e, model) for e in prior.TRAIN for model in MODELS}:
        raise ValueError('PROFILE_DENOMINATOR_INVALID')
    rows=[]
    for edge in sorted(prior.TRAIN):
        images=frozen_rows[edge]['diagnostics']['images']
        base=images[0]['minimum_pair_A']
        for image in images:
            i=image['image_index']; small=seen[(edge, MODELS[0])][i]; medium=seen[(edge, MODELS[1])][i]
            rows.append({'edge_id':edge,'image_index':i,'geometry':image,
                         'minimum_pair_change_from_image0_A':image['minimum_pair_A']-base,
                         'small_residual_eV':small,'medium_residual_eV':medium,
                         'common_mode_residual_eV':(small+medium)/2})
    high=['mp-758202_0_1_1_1_0','mp-777350_8_5_1_-1_0']
    controls=['mp-1186148_1_2_0_0_1','mp-765219_4_7_0_0_0']
    comparison={}
    for label, group in (('high_error',high),('controls',controls)):
        subset=[row for row in rows if row['edge_id'] in group]
        distances=[row['geometry']['minimum_pair_A'] for row in subset]
        comparison[label]={'edges':group,'image_count':len(subset),
          'minimum_pair_range_A':[min(distances),max(distances)],
          'mean_absolute_small_residual_eV':sum(abs(row['small_residual_eV']) for row in subset)/len(subset),
          'mean_absolute_medium_residual_eV':sum(abs(row['medium_residual_eV']) for row in subset)/len(subset)}
    result={'schema_version':'rhombus-0205-geometry-residual-join-v1', 'freeze_sha256':fh,
            'profile_sha256':ph,'rows':rows,'image_count':20,'qualification':'ABSTAIN',
            'interpretation':'DESCRIPTIVE_ONLY_NOT_CAUSAL_OR_INDEPENDENT_SAMPLES',
            'anomaly_candidates':'ABSTAIN_NO_VALIDATED_GEOMETRY_THRESHOLD',
            'group_comparison_descriptive_only':comparison,
            'missing_evidence':['unambiguous migrating Li identity','validated anomaly thresholds','independent evaluation'],
            'benchmark_status':'BENCHMARK_NOT_FROZEN','scientific_status':'SCIENTIFIC_NO_GO_ABSTAIN','production_status':'OFF'}
    return reader.write_new(Path(out),result)
