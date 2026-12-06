"""TRAIN-only fixed-image comparison; no checkpoint access or inference."""
import math


def compare_profiles(reference, prediction):
    """Compare exactly five already supplied finite energies in eV."""
    if any(type(x) is not list or len(x) != 5 for x in (reference, prediction)):
        raise ValueError('FIVE_IMAGES_REQUIRED')
    if any(type(v) not in (int, float) or not math.isfinite(v) for x in (reference, prediction) for v in x):
        raise ValueError('NONFINITE_ENERGY')
    rr=[v-reference[0] for v in reference]
    pp=[v-prediction[0] for v in prediction]
    ref_span=max(reference)-min(reference)
    pred_span=max(prediction)-min(prediction)
    err=pred_span-ref_span
    return {'reference_span_eV':ref_span,'prediction_span_eV':pred_span,
            'signed_span_error_eV':err,'absolute_span_error_eV':abs(err),
            'relative_profile_residual_eV':[x-y for x,y in zip(pp,rr)],
            'reference_extrema_indices':{'min':[i for i,v in enumerate(reference) if v==min(reference)],'max':[i for i,v in enumerate(reference) if v==max(reference)]},
            'prediction_extrema_indices':{'min':[i for i,v in enumerate(prediction) if v==min(prediction)],'max':[i for i,v in enumerate(prediction) if v==max(prediction)]}}
