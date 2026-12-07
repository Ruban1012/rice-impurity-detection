"""Audit source integrity, split isolation, result completeness, and inference consistency."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import benchmark as b
import make_results as results
import project


def main():
    records=json.loads((b.DATA/'manifest.json').read_text())
    assert len(records)==260
    assert len({r['group'] for r in records})==260
    assert len({r['image_sha256'] for r in records})==260
    for record in records:
        for kind in ('image','mask'):
            assert hashlib.sha256((b.DATA/record[kind]).read_bytes()).hexdigest()==record[kind+'_sha256']
        assert ('/test/' in record['archive_image']) == (record['split']=='test')
    frozen=json.loads((b.OUT/'frozen_selection.json').read_text())
    assert frozen['config']==b.CONFIG
    assert frozen['manifest_sha256']==hashlib.sha256((b.DATA/'manifest.json').read_bytes()).hexdigest()
    assert frozen['model_sha256']==hashlib.sha256((b.OUT/'models.joblib').read_bytes()).hexdigest()
    chosen=frozen['selection']
    validation=results.read_csv(b.OUT/'validation_results.csv')
    test=results.read_csv(b.OUT/'test_results.csv')
    assert len(validation)==23040, len(validation)
    assert len(test)==5760,len(test)
    unique={(r['id'],r['condition'],r['filter'],r['method'],r['stage']) for r in test}
    assert len(unique)==5760
    assert {r['id'] for r in validation}.isdisjoint({r['id'] for r in test})
    for row in test:
        for metric in ('iou','dice','pixel_accuracy','boundary_f1'):
            assert 0<=row[metric]<=1
    selected=[r for r in test if results.matches(r,chosen)]
    assert len(selected)==240
    metrics=json.loads((b.OUT/'final_metrics.json').read_text())
    aggregate=results.aggregate(selected)
    for key in ('image_accuracy','image_f1','positive_iou','positive_dice','positive_boundary_f1'):
        assert np.isclose(aggregate[key],metrics['overall'][key])
    model=joblib.load(b.OUT/'models.joblib')[chosen['model']]
    model.set_params(n_jobs=1)
    assert model.n_features_in_==78
    record=next(r for r in records if r['split']=='test' and r['label']=='IM')
    for condition in ('clean','gaussian'):
        _,_,truth,prediction=results.prediction(record,condition,chosen,model)
        expected=next(r for r in selected if r['id']==record['id'] and r['condition']==condition)
        for key,value in project.metrics(prediction,truth).items():
            assert np.isclose(value,expected[key]),(condition,key,value,expected[key])
    noisy=json.loads((b.ROOT/'data/noisy_grainset/manifest.json').read_text())['samples']
    assert len(noisy)==1040
    for record in noisy:
        assert (b.ROOT/'data/noisy_grainset'/record['image']).exists()
        assert (b.ROOT/'data/noisy_grainset'/record['mask']).exists()
    print('PASS: source hashes and split isolation; 23040 validation rows; 5760 test rows; 240 selected cases; 1040 dataset pairs; metrics and direct inference match.')


if __name__=='__main__':
    with threadpool_limits(limits=2): main()
