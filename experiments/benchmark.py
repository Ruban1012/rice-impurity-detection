"""Reproducible real-image benchmark. Test labels are used only after configuration freeze."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import platform
import importlib.metadata
import warnings
from concurrent.futures import ProcessPoolExecutor,as_completed

import joblib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from skimage import color, filters, measure, morphology, segmentation, transform, feature
from threadpoolctl import threadpool_limits

import project

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data/grainset'
OUT = ROOT/'outputs/benchmark'
CONDITIONS = ('clean','gaussian','salt_pepper','low_light')
FILTERS = ('none','gaussian','median','adaptive')
METHODS = ('kmeans','meanshift','graph')
CONFIG = dict(seed=20261207, max_side=256, gaussian_noise_sigma=.045,
              salt_pepper_density=.04, low_light_factor=.55, low_light_noise_sigma=.012,
              minimum_area=30, processing_resolution='maximum dimension 256 pixels')


def load_record(record):
    image = project.read_rgb(DATA/record['image'])
    with Image.open(DATA/record['mask']) as im:
        truth = np.asarray(im.convert('L')) > 127
    if image.shape[:2] != truth.shape:
        raise ValueError(f'Image/mask mismatch: {record["id"]}')
    scale = min(1., CONFIG['max_side']/max(image.shape[:2]))
    shape = tuple(max(1,round(v*scale)) for v in image.shape[:2])
    image = transform.resize(image, (*shape,3), anti_aliasing=True)
    truth = transform.resize(truth,shape,order=0,anti_aliasing=False,preserve_range=True)>.5
    return image, truth


def corrupt(image, condition, identity):
    seed = int.from_bytes(hashlib.sha256((identity+condition).encode()).digest()[:8],'little')
    rng = np.random.default_rng(seed)
    if condition == 'clean':
        return image.copy()
    if condition == 'gaussian':
        return np.clip(image+rng.normal(0,CONFIG['gaussian_noise_sigma'],image.shape),0,1)
    if condition == 'salt_pepper':
        result=image.copy(); noise=rng.random(image.shape[:2]); d=CONFIG['salt_pepper_density']/2
        result[noise<d]=0; result[noise>1-d]=1
        return result
    return np.clip(image*CONFIG['low_light_factor']+rng.normal(0,CONFIG['low_light_noise_sigma'],image.shape),0,1)


def clean_components(mask, drop_border=False):
    labels=measure.label(mask,connectivity=2)
    result=np.zeros(mask.shape,bool)
    for region in measure.regionprops(labels):
        if region.area<CONFIG['minimum_area']:
            continue
        y0,x0,y1,x1=region.bbox
        if drop_border and (y0==0 or x0==0 or y1==mask.shape[0] or x1==mask.shape[1]):
            continue
        result |= labels==region.label
    return result


def object_support(image):
    value=np.max(image,axis=2)
    # Intensity threshold follows exposure; it is independent of the true mask/class.
    cutoff=max(.035, float(filters.threshold_otsu(value))*.55)
    support=ndi.binary_fill_holes(value>cutoff)
    support=clean_components(support)
    # GrainSet crops contain a paired central object and occasional fragments of
    # neighbours at crop edges. Retain the dominant central object in each view.
    # This acquisition-specific prior does not apply to arbitrary tray images.
    labels=measure.label(support,connectivity=2)
    regions=measure.regionprops(labels)
    selected=np.zeros(support.shape,bool)
    h,w=support.shape
    for center_x in (w*.25,w*.75):
        candidates=[r for r in regions if (r.centroid[1]<w/2)==(center_x<w/2)]
        if candidates:
            def score(region):
                cy,cx=region.centroid
                return region.area*np.exp(-((cx-center_x)/(w*.3))**2-((cy-h*.5)/(h*.5))**2)
            best=max(candidates,key=score)
            selected |= labels==best.label
    return selected, cutoff


def feature_maps(image):
    gray=color.rgb2gray(image)
    local_mean=ndi.uniform_filter(gray,size=5)
    local_var=np.maximum(0,ndi.uniform_filter(gray**2,size=5)-local_mean**2)
    return color.rgb2lab(image),color.rgb2hsv(image),gray,local_var,filters.sobel(gray)


def region_features(image, mask, maps=None):
    rgb=image[mask]
    if not len(rgb):
        raise ValueError('No object pixels')
    lab_map,hsv_map,gray,local_var,edges=maps if maps is not None else feature_maps(image)
    lab=lab_map[mask]
    hsv=hsv_map[mask]
    normalized=rgb/(rgb.sum(axis=1,keepdims=True)+1e-5)
    arrays=(rgb,lab/100,hsv,normalized)
    values=[]
    for arr in arrays:
        values.extend(np.mean(arr,axis=0)); values.extend(np.std(arr,axis=0))
        values.extend(np.percentile(arr,[10,50,90],axis=0).ravel())
    interior=morphology.erosion(mask,morphology.disk(2))
    if not interior.any(): interior=mask
    values.extend([np.mean(local_var[interior]),np.std(local_var[interior]),np.mean(edges[interior])])
    quantized=np.uint8(np.clip(gray/(np.percentile(gray[mask],95)+1e-5),0,1)*255)
    lbp=feature.local_binary_pattern(quantized,8,1,'uniform')
    values.extend(np.histogram(lbp[interior],bins=np.arange(11),density=True)[0])
    region=measure.regionprops(mask.astype('uint8'))[0]
    values.extend([region.eccentricity,region.solidity,region.extent,
                   region.axis_minor_length/max(region.axis_major_length,1),
                   region.perimeter/np.sqrt(region.area)])
    return np.nan_to_num(values)


def component_features(image,support):
    labels=measure.label(support,connectivity=2)
    maps=feature_maps(image)
    return [(labels==r.label,region_features(image,labels==r.label,maps))
            for r in measure.regionprops(labels) if r.area>=CONFIG['minimum_area']]


def train_models(records):
    """Use only training labels; include noisy variants but no validation/test samples."""
    x,y=[],[]
    for record in records:
        if record['split']!='train': continue
        image,_=load_record(record)
        for condition in CONDITIONS:
            noisy=corrupt(image,condition,record['id'])
            filtered=ndi.median_filter(noisy,size=(3,3,1))
            support,_=object_support(filtered)
            for _,features in component_features(filtered,support):
                x.append(features); y.append(int(record['label']=='IM'))
    if len(set(y))!=2: raise ValueError('Training requires both classes')
    models={
        'extra_trees':ExtraTreesClassifier(n_estimators=400,min_samples_leaf=2,max_features=.8,class_weight='balanced',random_state=CONFIG['seed'],n_jobs=2),
        'random_forest':RandomForestClassifier(n_estimators=300,min_samples_leaf=2,max_features=.7,class_weight='balanced',random_state=CONFIG['seed'],n_jobs=2)}
    for name,model in models.items():
        model.fit(np.asarray(x),y)
        print(f'Trained {name}: {len(y)} component examples',flush=True)
    return models


def classify_mask(image,support,model,threshold):
    output=np.zeros(support.shape,bool)
    probabilities=[]
    for mask,features in component_features(image,support):
        probability=float(model.predict_proba([features])[0,1])
        probabilities.append(probability)
        if probability>=threshold: output|=mask
    return output, (float(np.mean(probabilities)) if probabilities else 0.)


def candidate_masks(image,method):
    support,cutoff=object_support(image)
    labels=project.segment(image,method)
    values=np.max(image,axis=2)
    ids,inverse=np.unique(labels.ravel(),return_inverse=True)
    count=np.bincount(inverse)
    means=np.bincount(inverse,weights=values.ravel())/count
    initial=(means>cutoff)[inverse].reshape(labels.shape)
    initial=clean_components(ndi.binary_fill_holes(initial))
    # Connected-component seed selection and geodesic region growing. Growth can
    # cross label boundaries, but stays inside exposure-adaptive pixel support.
    seeds=morphology.erosion(initial,morphology.disk(1)) & support
    grown=ndi.binary_propagation(seeds,structure=np.ones((3,3)),mask=support)
    grown=clean_components(ndi.binary_fill_holes(grown))
    return initial,grown


def evaluate_split(records,models,split,selected_threshold=.5,quiet=False):
    rows=[]
    for model in models.values():
        model.set_params(n_jobs=1)
    selected=[r for r in records if r['split']==split]
    for number,record in enumerate(selected,1):
        image,object_truth=load_record(record)
        truth=object_truth if record['label']=='IM' else np.zeros(object_truth.shape,bool)
        for condition in CONDITIONS:
            noisy=corrupt(image,condition,record['id'])
            variants,choice,_=project.filter_variants(noisy)
            segment_cache,feature_cache,probability_cache,metric_cache={},{},{},{}
            for filter_name,filtered in variants.items():
                base_filter=choice if filter_name=='adaptive' else filter_name
                for method in METHODS:
                    segment_key=(base_filter,method)
                    if segment_key not in segment_cache:
                        start=time.perf_counter()
                        initial,refined=candidate_masks(filtered,method)
                        segment_cache[segment_key]=(initial,refined,time.perf_counter()-start)
                    initial,refined,segmentation_seconds=segment_cache[segment_key]
                    for stage,support in [('initial',initial),('refined',refined)]:
                        support_key=(base_filter,support.tobytes())
                        if support_key not in feature_cache:
                            feature_cache[support_key]=component_features(filtered,support)
                        data=feature_cache[support_key]
                        union=np.logical_or(support,object_truth).sum()
                        foreground_iou=float(np.logical_and(support,object_truth).sum()/union) if union else 1.
                        for model_name,model in models.items():
                            probability_key=(support_key,model_name)
                            if probability_key not in probability_cache:
                                probability_cache[probability_key]=model.predict_proba(np.asarray([f for _,f in data]))[:,1] if data else []
                            probabilities=probability_cache[probability_key]
                            component_data=[(mask,float(p)) for (mask,_),p in zip(data,probabilities)]
                            thresholds=(.35,.5,.65) if split=='validation' else (float(selected_threshold),)
                            for threshold in thresholds:
                                prediction=np.zeros(support.shape,bool)
                                for mask,probability in component_data:
                                    if probability>=threshold: prediction|=mask
                                metric_key=prediction.tobytes()
                                if metric_key not in metric_cache:
                                    metric_cache[metric_key]=project.metrics(prediction,truth)
                                row=dict(id=record['id'],group=record['group'],split=split,label=record['label'],condition=condition,
                                         filter=filter_name,method=method,model=model_name,stage=stage,threshold=threshold,
                                         image_prediction=int(prediction.any()),image_truth=int(record['label']=='IM'),
                                         segmentation_seconds=segmentation_seconds,adaptive_choice=choice,
                                         foreground_iou=foreground_iou,
                                         **metric_cache[metric_key])
                                rows.append(row)
        if not quiet: print(f'{split}: {number}/{len(selected)} source images',flush=True)
    return rows


def worker_init(models,split,threshold):
    global WORKER_MODELS,WORKER_SPLIT,WORKER_THRESHOLD,WORKER_LIMITER
    WORKER_MODELS=models; WORKER_SPLIT=split; WORKER_THRESHOLD=threshold
    WORKER_LIMITER=threadpool_limits(limits=1)


def worker_record(record):
    return evaluate_split([record],WORKER_MODELS,WORKER_SPLIT,WORKER_THRESHOLD,quiet=True)


def evaluate_parallel(records,models,split,threshold=.5,workers=4):
    selected=[r for r in records if r['split']==split]
    # Cache each completed source so an interrupted run can resume exactly.
    key=hashlib.sha256(Path(__file__).read_bytes()+json.dumps(CONFIG,sort_keys=True).encode()
                       +(OUT/'models.joblib').read_bytes()+str(threshold).encode()).hexdigest()[:16]
    cache=OUT/'case_cache'/split/key
    cache.mkdir(parents=True,exist_ok=True)
    completed={}; pending=[]
    for record in selected:
        target=cache/(record['id']+'.json')
        if target.exists(): completed[record['id']]=json.loads(target.read_text())
        else: pending.append(record)
    print(f'{split}: {len(completed)}/{len(selected)} cached sources; {workers} worker processes',flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=worker_init,initargs=(models,split,threshold)) as executor:
        futures={executor.submit(worker_record,record):record for record in pending}
        for future in as_completed(futures):
            record=futures[future]; result=future.result()
            completed[record['id']]=result
            (cache/(record['id']+'.json')).write_text(json.dumps(result),encoding='utf-8')
            print(f'{split}: {len(completed)}/{len(selected)} source images',flush=True)
    return [row for record in selected for row in completed[record['id']]]


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(rows):
    grouped={}
    keys=('filter','method','model','stage','threshold')
    for row in rows:
        key=tuple(row[k] for k in keys)
        grouped.setdefault(key,[]).append(row)
    result=[]
    for key,group in grouped.items():
        positive=[r for r in group if r['image_truth']]
        negative=[r for r in group if not r['image_truth']]
        summary=dict(zip(keys,key))
        summary.update(n=len(group),positive_iou=float(np.mean([r['iou'] for r in positive])),
                       positive_dice=float(np.mean([r['dice'] for r in positive])),
                       positive_boundary_f1=float(np.mean([r['boundary_f1'] for r in positive])),
                       pixel_accuracy=float(np.mean([r['pixel_accuracy'] for r in group])),
                       image_accuracy=float(accuracy_score([r['image_truth'] for r in group],[r['image_prediction'] for r in group])),
                       image_f1=float(f1_score([r['image_truth'] for r in group],[r['image_prediction'] for r in group],zero_division=0)),
                       false_positive_rate=float(np.mean([r['image_prediction'] for r in negative])))
        # Joint objective prevents choosing empty masks merely for high background accuracy.
        summary['selection_score']=.5*summary['positive_iou']+.5*summary['image_f1']
        result.append(summary)
    return sorted(result,key=lambda r:r['selection_score'],reverse=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','validate','test'))
    parser.add_argument('--workers',type=int,default=4,help='Independent evaluation processes')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    records=json.loads((DATA/'manifest.json').read_text())
    if args.phase=='train':
        models=train_models(records)
        joblib.dump(models,OUT/'models.joblib')
        (OUT/'experiment_config.json').write_text(json.dumps(CONFIG,indent=2))
    elif args.phase=='validate':
        models=joblib.load(OUT/'models.joblib')
        rows=evaluate_parallel(records,models,'validation',workers=args.workers)
        write_csv(OUT/'validation_results.csv',rows)
        summary=summarize(rows)
        write_csv(OUT/'validation_summary.csv',summary)
        frozen=dict(selection=summary[0],config=CONFIG,segmentation_parameters=project.PARAMS,
                    manifest_sha256=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),
                    selection_rule='maximize equal-weight mean of positive-image IoU and image-level F1 over all four validation conditions',
                    model_sha256=hashlib.sha256((OUT/'models.joblib').read_bytes()).hexdigest())
        (OUT/'frozen_selection.json').write_text(json.dumps(frozen,indent=2))
        print('FROZEN VALIDATION CHOICE',json.dumps(summary[0]),flush=True)
    else:
        frozen=json.loads((OUT/'frozen_selection.json').read_text())
        assert frozen['config']==CONFIG and frozen['segmentation_parameters']==project.PARAMS
        assert frozen['manifest_sha256']==hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest()
        assert frozen['model_sha256']==hashlib.sha256((OUT/'models.joblib').read_bytes()).hexdigest()
        all_models=joblib.load(OUT/'models.joblib')
        chosen=frozen['selection']
        # Evaluate all required segmentation/filter baselines with frozen classifier and threshold.
        model={chosen['model']:all_models[chosen['model']]}
        rows=evaluate_parallel(records,model,'test',chosen['threshold'],workers=args.workers)
        write_csv(OUT/'test_results.csv',rows)
        write_csv(OUT/'test_summary.csv',summarize(rows))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
