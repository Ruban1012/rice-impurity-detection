"""Reproduce the training-only foreground threshold check; never uses test data."""
import json
import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits
import benchmark as b


def main():
    records=[r for r in json.loads((b.DATA/'manifest.json').read_text()) if r['split']=='train']
    scores={factor:[] for factor in (.4,.55,.7,.85,1.,1.15)}
    original=b.filters.threshold_otsu
    try:
        for record in records:
            image,truth=b.load_record(record)
            for condition in b.CONDITIONS:
                filtered=ndi.median_filter(b.corrupt(image,condition,record['id']),size=(3,3,1))
                otsu=float(original(np.max(filtered,axis=2)))
                for factor in scores:
                    # object_support's fixed 0.55 multiplier is varied without changing inference code.
                    b.filters.threshold_otsu=lambda value,selected=otsu*factor/.55:selected
                    support,_=b.object_support(filtered)
                    union=np.logical_or(support,truth).sum()
                    scores[factor].append(float(np.logical_and(support,truth).sum()/union))
    finally:
        b.filters.threshold_otsu=original
    result={str(k):float(np.mean(values)) for k,values in scores.items()}
    output=dict(training_sources=len(records),conditions=list(b.CONDITIONS),median_filter_foreground_iou=result,
                note='Training masks only; test images/masks not used')
    (b.OUT/'training_boundary_calibration.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2): main()
