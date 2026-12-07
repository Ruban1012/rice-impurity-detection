"""Summarize frozen held-out results and save reproducible figures; never select on test."""
from pathlib import Path
import csv
import hashlib
import importlib.metadata
import json
import platform
import joblib
import numpy as np
from scipy.stats import beta
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score
from skimage import segmentation
from skimage.metrics import structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import benchmark as b
import project


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    numeric=('threshold','iou','dice','pixel_accuracy','boundary_f1','foreground_iou','segmentation_seconds','image_prediction','image_truth')
    for row in rows:
        for key in numeric:
            if key in row: row[key]=float(row[key])
    return rows


def matches(row,chosen):
    return all(str(row[k])==str(chosen[k]) for k in ('filter','method','model','stage')) and abs(float(row['threshold'])-float(chosen['threshold']))<1e-9


def aggregate(rows):
    positive=[r for r in rows if r['image_truth']]
    negative=[r for r in rows if not r['image_truth']]
    return dict(cases=len(rows),source_images=len({r['id'] for r in rows}),
                image_accuracy=float(accuracy_score([r['image_truth'] for r in rows],[r['image_prediction'] for r in rows])),
                image_f1=float(f1_score([r['image_truth'] for r in rows],[r['image_prediction'] for r in rows],zero_division=0)),
                positive_iou=float(np.mean([r['iou'] for r in positive])),
                positive_dice=float(np.mean([r['dice'] for r in positive])),
                positive_boundary_f1=float(np.mean([r['boundary_f1'] for r in positive])),
                pixel_accuracy=float(np.mean([r['pixel_accuracy'] for r in rows])),
                false_positive_rate=float(np.mean([r['image_prediction'] for r in negative])),
                confusion_matrix=confusion_matrix([r['image_truth'] for r in rows],[r['image_prediction'] for r in rows],labels=[0,1]).tolist())


def confidence_intervals(rows):
    by_source={identity:[r for r in rows if r['id']==identity] for identity in sorted({r['id'] for r in rows})}
    positives=[v for v in by_source.values() if v[0]['image_truth']]
    negatives=[v for v in by_source.values() if not v[0]['image_truth']]
    rng=np.random.default_rng(b.CONFIG['seed'])
    samples={key:[] for key in ('image_accuracy','positive_iou','positive_dice')}
    for _ in range(1000):
        pos=[positives[i] for i in rng.integers(0,len(positives),len(positives))]
        neg=[negatives[i] for i in rng.integers(0,len(negatives),len(negatives))]
        flat=[r for group in pos+neg for r in group]
        samples['image_accuracy'].append(np.mean([r['image_prediction']==r['image_truth'] for r in flat]))
        samples['positive_iou'].append(np.mean([r['iou'] for group in pos for r in group]))
        samples['positive_dice'].append(np.mean([r['dice'] for group in pos for r in group]))
    return {key:np.percentile(values,[2.5,97.5]).tolist() for key,values in samples.items()}


def prediction(record,condition,chosen,model):
    image,foreground=b.load_record(record)
    noisy=b.corrupt(image,condition,record['id'])
    variants,_,_=project.filter_variants(noisy)
    filtered=variants[chosen['filter']]
    initial,refined=b.candidate_masks(filtered,chosen['method'])
    support=refined if chosen['stage']=='refined' else initial
    mask,_=b.classify_mask(filtered,support,model,float(chosen['threshold']))
    truth=foreground if record['label']=='IM' else np.zeros(foreground.shape,bool)
    return noisy,filtered,truth,mask


def main():
    chosen=json.loads((b.OUT/'frozen_selection.json').read_text())['selection']
    rows=read_csv(b.OUT/'test_results.csv')
    selected=[r for r in rows if matches(r,chosen)]
    assert len(selected)==240, len(selected)
    summary=dict(selection=chosen,overall=aggregate(selected),
                 conditions={condition:aggregate([r for r in selected if r['condition']==condition]) for condition in b.CONDITIONS},
                 confidence_intervals_95=confidence_intervals(selected),
                 confidence_method='1000 stratified source-level bootstrap replicates; both views and all four variants stay together; not external generalization bounds',
                 python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-image','scikit-learn','matplotlib','pillow')},
                 code_sha256={p:hashlib.sha256((b.ROOT/p).read_bytes()).hexdigest() for p in ('project.py','benchmark.py','fetch_grainset.py')})
    source_ids=sorted({r['id'] for r in selected})
    successes=sum(all(r['image_prediction']==r['image_truth'] for r in selected if r['id']==identity) for identity in source_ids)
    n=len(source_ids)
    summary['all_conditions_source_detection']=dict(correct=successes,total=n,accuracy=successes/n,
        exact_binomial_interval_95=[float(beta.ppf(.025,successes,n-successes+1)) if successes else 0.,
                                    float(beta.ppf(.975,successes+1,n-successes)) if successes<n else 1.],
        note='A success requires all four conditions correct for one source. Binomial interval assumes independent capture groups; it does not cover shared material batches or deployment shift.')
    (b.OUT/'final_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    condition_rows=[]
    for condition,score in summary['conditions'].items():
        condition_rows.append(dict(condition=condition,**{k:v for k,v in score.items() if k!='confusion_matrix'}))
    b.write_csv(b.OUT/'condition_results.csv',condition_rows)
    baselines=[r for r in b.summarize(rows) if r['filter']==chosen['filter']]
    b.write_csv(b.OUT/'method_comparison.csv',baselines)
    fig,ax=plt.subplots(figsize=(9,4.5))
    ordered=sorted(baselines,key=lambda r:(b.METHODS.index(r['method']),r['stage']))
    x=np.arange(len(ordered)); width=.36
    ax.bar(x-width/2,[r['positive_iou'] for r in ordered],width,label='Impurity IoU')
    ax.bar(x+width/2,[r['image_f1'] for r in ordered],width,label='Detection F1')
    ax.set_xticks(x,[r['method']+'\n'+r['stage'] for r in ordered]); ax.set_ylim(0,1.08)
    ax.set_ylabel('Score'); ax.set_title(f'Held-out method comparison | fixed filter: {chosen["filter"]}')
    ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(b.OUT/'method_comparison.png',dpi=160); plt.close(fig)
    records=json.loads((b.DATA/'manifest.json').read_text())
    test_records=[r for r in records if r['split']=='test']
    quality={}
    for record in test_records:
        clean,_=b.load_record(record)
        for condition in b.CONDITIONS[1:]:
            noisy=b.corrupt(clean,condition,record['id'])
            target=clean*b.CONFIG['low_light_factor'] if condition=='low_light' else clean
            variants,_,_=project.filter_variants(noisy)
            for name,filtered in variants.items():
                mse=float(np.mean((filtered-target)**2))
                quality.setdefault((condition,name),[]).append((10*np.log10(1/mse),structural_similarity(target,filtered,channel_axis=-1,data_range=1)))
    quality_rows=[dict(condition=condition,filter=name,psnr_db=float(np.mean([v[0] for v in values])),
                       ssim=float(np.mean([v[1] for v in values]))) for (condition,name),values in quality.items()]
    b.write_csv(b.OUT/'filter_quality.csv',quality_rows)
    model=joblib.load(b.OUT/'models.joblib')[chosen['model']]; model.set_params(n_jobs=1)
    joblib.dump(model,b.OUT/'selected_model.joblib',compress=3)
    # Fixed first test impurity image: an illustrative example, not the best scoring one.
    record=next(r for r in test_records if r['label']=='IM')
    clean,_=b.load_record(record)
    fig,axes=plt.subplots(4,4,figsize=(10,8))
    for i,condition in enumerate(b.CONDITIONS):
        variants,choice,_=project.filter_variants(b.corrupt(clean,condition,record['id']))
        for j,(name,filtered) in enumerate(variants.items()):
            axes[i,j].imshow(filtered); axes[i,j].axis('off')
            axes[i,j].set_title(condition.replace('_',' ')+'\n'+name+(f' ({choice})' if name=='adaptive' else ''))
    fig.suptitle('Real source: visual comparison of linear and non-linear filters')
    fig.tight_layout(); fig.savefig(b.OUT/'filter_comparison.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(10,9))
    for i,condition in enumerate(b.CONDITIONS):
        noisy,filtered,truth,mask=prediction(record,condition,chosen,model)
        images=(noisy,filtered,truth,segmentation.mark_boundaries(noisy,mask,color=(1,0,0)))
        for j,image in enumerate(images): axes[i,j].imshow(image,cmap='gray',vmin=0,vmax=1); axes[i,j].axis('off')
        axes[i,0].set_title(condition.replace('_',' ')); axes[i,1].set_title(chosen['filter']+' filter')
        axes[i,2].set_title('Reference impurity mask'); axes[i,3].set_title(f'Prediction IoU {project.metrics(mask,truth)["iou"]:.3f}')
    fig.suptitle('Fixed first impurity test source | four simulated conditions',fontsize=13)
    fig.tight_layout(); fig.savefig(b.OUT/'selected_comparison.png',dpi=160); plt.close(fig)
    # Show failures openly after freezing selection; they are not used to retune.
    worst=sorted([r for r in selected if r['image_truth']],key=lambda r:r['iou'])[:3]
    by_id={r['id']:r for r in test_records}
    fig,axes=plt.subplots(3,3,figsize=(9,7))
    for i,row in enumerate(worst):
        noisy,filtered,truth,mask=prediction(by_id[row['id']],row['condition'],chosen,model)
        for j,img in enumerate((noisy,truth,segmentation.mark_boundaries(noisy,mask,color=(1,0,0)))):
            axes[i,j].imshow(img,cmap='gray',vmin=0,vmax=1); axes[i,j].axis('off')
        axes[i,0].set_title(row['condition']); axes[i,1].set_title('Reference'); axes[i,2].set_title(f'IoU {row["iou"]:.3f}, Dice {row["dice"]:.3f}')
    fig.suptitle('Three lowest-IoU impurity test cases (no retuning)'); fig.tight_layout()
    fig.savefig(b.OUT/'failure_cases.png',dpi=160); plt.close(fig)
    (b.OUT/'failure_cases.json').write_text(json.dumps(worst,indent=2))
    print(json.dumps(summary['overall'],indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2): main()
