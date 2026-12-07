"""Classical rice impurity segmentation; synthetic demonstrations are not field evidence."""
from pathlib import Path
import argparse
import csv
import json
import time
import platform
import importlib.metadata

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from sklearn.cluster import KMeans, MeanShift
from skimage import color, filters, measure, morphology, segmentation, transform


PARAMS = dict(max_side=384, gaussian_sigma=1.0, median_size=3,
              kmeans_clusters=4, meanshift_bandwidth=0.12,
              graph_scale=140, graph_sigma=0.7, graph_min_size=25,
              min_component_area=18, background_lab_distance=18,
              rice_lightness_margin=22, region_grow_lab_tolerance=14,
              seed=42)


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=float) / 255


def save_rgb(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(np.clip(array, 0, 1) * 255)).save(path)


def save_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(mask) * 255).save(path)


def make_demo(root):
    """Known masks are created geometrically, independently of the detector."""
    rng = np.random.default_rng(PARAMS['seed'])
    size = (384, 288)
    canvas = Image.new('RGB', size, (25, 42, 52))
    truth = Image.new('L', size)
    draw, md = ImageDraw.Draw(canvas), ImageDraw.Draw(truth)
    for row in range(5):
        for col in range(8):
            x = 25 + col * 46 + int(rng.integers(-5, 6))
            y = 25 + row * 52 + int(rng.integers(-5, 6))
            draw.ellipse((x-6, y-15, x+6, y+15), fill=(225, 218, 190))
    for x, y in [(52, 52), (145, 103), (238, 154), (330, 207)]:
        points = [(x-9, y-5), (x-4, y-11), (x+9, y-7), (x+10, y+5), (x, y+10), (x-10, y+5)]
        draw.polygon(points, fill=(119, 83, 61))
        md.polygon(points, fill=255)
    clean = np.asarray(canvas, dtype=float) / 255
    impulse = rng.random(clean.shape[:2])
    salt = clean.copy()
    salt[impulse < 0.025] = 0
    salt[impulse > 0.975] = 1
    variants = dict(gaussian=np.clip(clean+rng.normal(0, .055, clean.shape), 0, 1),
                    salt_pepper=salt,
                    low_light=np.clip(clean*.68+rng.normal(0, .025, clean.shape), 0, 1))
    for name, arr in variants.items():
        save_rgb(root/'images'/f'{name}.png', arr)
        save_rgb(root/'clean'/f'{name}.png', clean if name != 'low_light' else clean*.68)
        save_mask(root/'masks'/f'{name}.png', np.asarray(truth) > 0)
    (root/'DATASET_NOTICE.txt').write_text(
        'SYNTHETIC DEMONSTRATION ONLY. Three corruptions of ONE geometrically generated scene.\n'
        'Not photographs, not three independent samples, and not evidence of real-world accuracy.\n'
        'White mask pixels = visible impurities; black = rice/background.\n', encoding='utf-8')


def filter_variants(image):
    gaussian = filters.gaussian(image, sigma=PARAMS['gaussian_sigma'], channel_axis=-1)
    median = ndi.median_filter(image, size=(PARAMS['median_size'], PARAMS['median_size'], 1))
    # Explicit experimental heuristic: large channel-wise median residuals indicate impulses.
    residual = np.max(np.abs(image-median), axis=2)
    fraction = float(np.mean(residual > .28))
    choice = 'median' if fraction > .015 else 'gaussian'
    return dict(none=image, gaussian=gaussian, median=median,
                adaptive=median if choice == 'median' else gaussian), choice, fraction


def segment(image, method):
    lab = color.rgb2lab(image)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    features = np.column_stack([lab.reshape(-1, 3)/100,
                                yy.ravel()/h*.15, xx.ravel()/w*.15])
    rng = np.random.default_rng(PARAMS['seed'])
    sample = features[rng.choice(len(features), min(4000, len(features)), replace=False)]
    if method == 'kmeans':
        model = KMeans(n_clusters=PARAMS['kmeans_clusters'], n_init=10, random_state=PARAMS['seed']).fit(sample)
        return model.predict(features).reshape(h, w)
    if method == 'meanshift':
        model = MeanShift(bandwidth=PARAMS['meanshift_bandwidth'], bin_seeding=True, min_bin_freq=3).fit(sample)
        return model.predict(features).reshape(h, w)
    return segmentation.felzenszwalb(image, scale=PARAMS['graph_scale'], sigma=PARAMS['graph_sigma'], min_size=PARAMS['graph_min_size'], channel_axis=-1)


def impurity_regions(image, labels):
    """Controlled capture assumption: dark tray, pale rice, darker contrasting impurities."""
    lab = color.rgb2lab(image)
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    background = np.median(border, axis=0)
    foreground = np.linalg.norm(lab-background, axis=2) > PARAMS['background_lab_distance']
    if not foreground.any():
        return np.zeros(labels.shape, bool), lab, foreground
    cutoff = float(np.percentile(lab[..., 0][foreground], 85)-PARAMS['rice_lightness_margin'])
    ids, inverse = np.unique(labels.ravel(), return_inverse=True)
    count = np.bincount(inverse)
    means = np.column_stack([np.bincount(inverse, weights=lab[..., c].ravel())/count for c in range(3)])
    selected = (np.linalg.norm(means-background, axis=1) > PARAMS['background_lab_distance']) & (means[:, 0] < cutoff)
    mask = selected[inverse].reshape(labels.shape)
    allowed = foreground & (lab[..., 0] < cutoff+5)
    return mask, lab, allowed


def remove_small_components(mask):
    labels = measure.label(mask, connectivity=2)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= PARAMS['min_component_area']
    keep[0] = False
    return keep[labels]


def refine(mask, lab, allowed):
    cleaned = remove_small_components(mask)
    components = measure.label(cleaned, connectivity=2)
    grown = np.zeros(mask.shape, bool)
    for obj in measure.regionprops(components):
        region = components == obj.label
        interior = morphology.erosion(region, morphology.disk(1))
        if not interior.any():
            interior = region
        # One seed per component, chosen deepest inside its candidate mask.
        depth = ndi.distance_transform_edt(interior)
        seed = np.unravel_index(np.argmax(depth), depth.shape)
        seed_mask = np.zeros(mask.shape, bool)
        seed_mask[seed] = True
        reference = np.median(lab[interior], axis=0)
        permitted = (np.linalg.norm(lab-reference, axis=2) < PARAMS['region_grow_lab_tolerance'])
        permitted &= allowed & morphology.dilation(region, morphology.disk(3))
        seed_mask &= permitted
        # Iterative 8-neighbour region growing until no eligible neighbour remains.
        grown |= ndi.binary_propagation(seed_mask, structure=np.ones((3, 3)), mask=permitted)
    return remove_small_components(grown)


def metrics(pred, truth):
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    total = pred.sum()+truth.sum()
    pb, tb = segmentation.find_boundaries(pred, mode='inner'), segmentation.find_boundaries(truth, mode='inner')
    if not pb.any() or not tb.any():
        bf1 = float(not pb.any() and not tb.any())
    else:
        precision = np.mean(ndi.distance_transform_edt(~tb)[pb] <= 2)
        recall = np.mean(ndi.distance_transform_edt(~pb)[tb] <= 2)
        bf1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(iou=float(intersection/union) if union else 1.,
                dice=float(2*intersection/total) if total else 1.,
                pixel_accuracy=float(np.mean(pred == truth)), boundary_f1=float(bf1))


def run_dataset(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    images = sorted(p for p in (root/'images').glob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not images:
        raise ValueError(f'No photos in {root / "images"}')
    if len({p.stem for p in images}) != len(images):
        raise ValueError('Image filename stems must be unique.')
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in images:
        image = read_rgb(path)
        original_shape = image.shape[:2]
        scale = min(1., PARAMS['max_side']/max(original_shape))
        shape = tuple(max(1, round(x*scale)) for x in original_shape)
        image = transform.resize(image, (*shape, 3), anti_aliasing=True)
        truth_path = root/'masks'/f'{path.stem}.png'
        truth = None
        if truth_path.exists():
            with Image.open(truth_path) as im:
                original_mask = np.asarray(im.convert('L'))
            if original_mask.shape != original_shape:
                raise ValueError(f'Mask dimensions differ from image: {truth_path}')
            if not set(np.unique(original_mask)).issubset({0, 255}):
                raise ValueError(f'Mask must use only 0 and 255: {truth_path}')
            truth = transform.resize(original_mask > 0, shape, order=0, anti_aliasing=False, preserve_range=True) > .5
        variants, choice, impulse_fraction = filter_variants(image)
        clean_path = root/'clean'/f'{path.stem}.png'
        clean = None
        if clean_path.exists():
            clean = read_rgb(clean_path)
            if clean.shape[:2] != original_shape:
                raise ValueError(f'Clean reference dimensions differ: {clean_path}')
            clean = transform.resize(clean, (*shape, 3), anti_aliasing=True)
        fig, axes = plt.subplots(4, 4, figsize=(13, 10))
        for fi, (filter_name, filtered) in enumerate(variants.items()):
            save_rgb(output/path.stem/f'{filter_name}.png', filtered)
            axes[fi, 0].imshow(filtered)
            axes[fi, 0].set_title(filter_name + (f' ({choice})' if filter_name == 'adaptive' else ''))
            for mi, method in enumerate(('kmeans', 'meanshift', 'graph')):
                start = time.perf_counter()
                labels = segment(filtered, method)
                initial, lab, allowed = impurity_regions(filtered, labels)
                final = refine(initial, lab, allowed)
                elapsed = time.perf_counter()-start
                save_rgb(output/path.stem/f'{filter_name}_{method}_regions.png', color.label2rgb(labels, bg_label=-1))
                for stage, pred in [('initial', initial), ('refined', final)]:
                    save_mask(output/path.stem/f'{filter_name}_{method}_{stage}.png', pred)
                    row = dict(image=path.name, filter=filter_name, method=method, stage=stage,
                               impurity_components=int(measure.label(pred, connectivity=2).max()),
                               has_ground_truth=truth is not None, pipeline_seconds=round(elapsed, 5),
                               adaptive_choice=choice, impulse_fraction=impulse_fraction)
                    if truth is not None:
                        row.update(metrics(pred, truth))
                    if clean is not None:
                        mse = float(np.mean((filtered-clean)**2))
                        row['filter_psnr_db'] = float(10*np.log10(1/mse)) if mse else 100.
                    rows.append(row)
                ax = axes[fi, mi+1]
                ax.imshow(segmentation.mark_boundaries(filtered, final, color=(1, 0, 0)))
                if truth is not None:
                    # Green = annotation boundary; red = prediction boundary.
                    overlay = np.zeros((*shape, 4))
                    overlay[segmentation.find_boundaries(truth)] = (0, 1, 0, 1)
                    ax.imshow(overlay)
                ax.set_title(f'{method}: {measure.label(final).max()} regions')
        for ax in axes.flat:
            ax.axis('off')
        fig.suptitle(f'{path.name} | red: prediction, green: reference | resized to {shape[1]} x {shape[0]}')
        fig.tight_layout()
        fig.savefig(output/f'{path.stem}_comparison.png', dpi=130)
        plt.close(fig)
        print(f'Processed {path.name}', flush=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output/'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for filt in ('none', 'gaussian', 'median', 'adaptive'):
        for method in ('kmeans', 'meanshift', 'graph'):
            for stage in ('initial', 'refined'):
                group = [r for r in rows if r['filter'] == filt and r['method'] == method and r['stage'] == stage and r['has_ground_truth']]
                if group:
                    summary.append(dict(filter=filt, method=method, stage=stage, images=len(group),
                                        **{k:float(np.mean([r[k] for r in group])) for k in ('iou', 'dice', 'pixel_accuracy', 'boundary_f1')}))
    (output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    manifest = dict(dataset=str(root.resolve()), synthetic=(root/'DATASET_NOTICE.txt').exists(),
                    parameters=PARAMS, python=platform.python_version(),
                    packages={p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-image','scikit-learn','matplotlib','pillow')},
                    note='Scores at processing resolution. Choose parameters using development photos; report held-out test photos separately. Runtime includes segmentation and refinement, excludes filtering and disk I/O.')
    (output/'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Results: {output.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='Generate and evaluate a clearly labelled synthetic dataset')
    parser.add_argument('--data', type=Path, default=Path('data/real'))
    parser.add_argument('--output', type=Path, default=Path('outputs/real'))
    args = parser.parse_args()
    if args.demo:
        args.data, args.output = Path('data/synthetic'), Path('outputs/synthetic')
        make_demo(args.data)
    run_dataset(args.data, args.output)


if __name__ == '__main__':
    main()
