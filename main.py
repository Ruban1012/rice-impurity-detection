"""Rice impurity segmentation for GrainSet-style paired-object crops.

Run: python main.py --demo
Run: python main.py --image samples/impurity.png --mask samples/impurity_mask.png
Run: python main.py --image samples/impurity.png --compare

The bundled model was evaluated on a separate benchmark: 91.25% image detection
accuracy across 60 sources in four conditions. A demo is not an accuracy estimate.
The paired-object prior has not been validated on arbitrary mixed-tray photographs.
"""
from pathlib import Path
import argparse
import json
import hashlib

import joblib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.cluster import KMeans, MeanShift
from skimage import color, filters, measure, morphology, segmentation, transform, feature
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PARAMS = dict(max_side=384, gaussian_sigma=1.0, median_size=3, kmeans_clusters=4, meanshift_bandwidth=0.12, graph_scale=140, graph_sigma=0.7, graph_min_size=25, min_component_area=18, background_lab_distance=18, rice_lightness_margin=22, region_grow_lab_tolerance=14, seed=42)

def filter_variants(image):
    gaussian = filters.gaussian(image, sigma=PARAMS['gaussian_sigma'], channel_axis=-1)
    median = ndi.median_filter(image, size=(PARAMS['median_size'], PARAMS['median_size'], 1))
    residual = np.max(np.abs(image - median), axis=2)
    fraction = float(np.mean(residual > 0.28))
    choice = 'median' if fraction > 0.015 else 'gaussian'
    return (dict(none=image, gaussian=gaussian, median=median, adaptive=median if choice == 'median' else gaussian), choice, fraction)

def segment(image, method):
    lab = color.rgb2lab(image)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    features = np.column_stack([lab.reshape(-1, 3) / 100, yy.ravel() / h * 0.15, xx.ravel() / w * 0.15])
    rng = np.random.default_rng(PARAMS['seed'])
    sample = features[rng.choice(len(features), min(4000, len(features)), replace=False)]
    if method == 'kmeans':
        model = KMeans(n_clusters=PARAMS['kmeans_clusters'], n_init=10, random_state=PARAMS['seed']).fit(sample)
        return model.predict(features).reshape(h, w)
    if method == 'meanshift':
        model = MeanShift(bandwidth=PARAMS['meanshift_bandwidth'], bin_seeding=True, min_bin_freq=3).fit(sample)
        return model.predict(features).reshape(h, w)
    return segmentation.felzenszwalb(image, scale=PARAMS['graph_scale'], sigma=PARAMS['graph_sigma'], min_size=PARAMS['graph_min_size'], channel_axis=-1)

CONFIG = dict(seed=20261207, max_side=256, gaussian_noise_sigma=0.045, salt_pepper_density=0.04, low_light_factor=0.55, low_light_noise_sigma=0.012, minimum_area=30, processing_resolution='maximum dimension 256 pixels')

def clean_components(mask, drop_border=False):
    labels = measure.label(mask, connectivity=2)
    result = np.zeros(mask.shape, bool)
    for region in measure.regionprops(labels):
        if region.area < CONFIG['minimum_area']:
            continue
        y0, x0, y1, x1 = region.bbox
        if drop_border and (y0 == 0 or x0 == 0 or y1 == mask.shape[0] or (x1 == mask.shape[1])):
            continue
        result |= labels == region.label
    return result

def object_support(image):
    value = np.max(image, axis=2)
    cutoff = max(0.035, float(filters.threshold_otsu(value)) * 0.55)
    support = ndi.binary_fill_holes(value > cutoff)
    support = clean_components(support)
    labels = measure.label(support, connectivity=2)
    regions = measure.regionprops(labels)
    selected = np.zeros(support.shape, bool)
    h, w = support.shape
    for center_x in (w * 0.25, w * 0.75):
        candidates = [r for r in regions if (r.centroid[1] < w / 2) == (center_x < w / 2)]
        if candidates:

            def score(region):
                cy, cx = region.centroid
                return region.area * np.exp(-((cx - center_x) / (w * 0.3)) ** 2 - ((cy - h * 0.5) / (h * 0.5)) ** 2)
            best = max(candidates, key=score)
            selected |= labels == best.label
    return (selected, cutoff)

def feature_maps(image):
    gray = color.rgb2gray(image)
    local_mean = ndi.uniform_filter(gray, size=5)
    local_var = np.maximum(0, ndi.uniform_filter(gray ** 2, size=5) - local_mean ** 2)
    return (color.rgb2lab(image), color.rgb2hsv(image), gray, local_var, filters.sobel(gray))

def region_features(image, mask, maps=None):
    rgb = image[mask]
    if not len(rgb):
        raise ValueError('No object pixels')
    lab_map, hsv_map, gray, local_var, edges = maps if maps is not None else feature_maps(image)
    lab = lab_map[mask]
    hsv = hsv_map[mask]
    normalized = rgb / (rgb.sum(axis=1, keepdims=True) + 1e-05)
    arrays = (rgb, lab / 100, hsv, normalized)
    values = []
    for arr in arrays:
        values.extend(np.mean(arr, axis=0))
        values.extend(np.std(arr, axis=0))
        values.extend(np.percentile(arr, [10, 50, 90], axis=0).ravel())
    interior = morphology.erosion(mask, morphology.disk(2))
    if not interior.any():
        interior = mask
    values.extend([np.mean(local_var[interior]), np.std(local_var[interior]), np.mean(edges[interior])])
    quantized = np.uint8(np.clip(gray / (np.percentile(gray[mask], 95) + 1e-05), 0, 1) * 255)
    lbp = feature.local_binary_pattern(quantized, 8, 1, 'uniform')
    values.extend(np.histogram(lbp[interior], bins=np.arange(11), density=True)[0])
    region = measure.regionprops(mask.astype('uint8'))[0]
    values.extend([region.eccentricity, region.solidity, region.extent, region.axis_minor_length / max(region.axis_major_length, 1), region.perimeter / np.sqrt(region.area)])
    return np.nan_to_num(values)

def component_features(image, support):
    labels = measure.label(support, connectivity=2)
    maps = feature_maps(image)
    return [(labels == r.label, region_features(image, labels == r.label, maps)) for r in measure.regionprops(labels) if r.area >= CONFIG['minimum_area']]

def classify_mask(image, support, model, threshold):
    output = np.zeros(support.shape, bool)
    probabilities = []
    for mask, features in component_features(image, support):
        probability = float(model.predict_proba([features])[0, 1])
        probabilities.append(probability)
        if probability >= threshold:
            output |= mask
    return (output, float(np.mean(probabilities)) if probabilities else 0.0)

def candidate_masks(image, method):
    support, cutoff = object_support(image)
    labels = segment(image, method)
    values = np.max(image, axis=2)
    ids, inverse = np.unique(labels.ravel(), return_inverse=True)
    count = np.bincount(inverse)
    means = np.bincount(inverse, weights=values.ravel()) / count
    initial = (means > cutoff)[inverse].reshape(labels.shape)
    initial = clean_components(ndi.binary_fill_holes(initial))
    seeds = morphology.erosion(initial, morphology.disk(1)) & support
    grown = ndi.binary_propagation(seeds, structure=np.ones((3, 3)), mask=support)
    grown = clean_components(ndi.binary_fill_holes(grown))
    return (initial, grown)

def load_image(path):
    """Read RGB and apply the same resizing used in the measured experiment."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=float) / 255
    original_shape = rgb.shape[:2]
    scale = min(1., CONFIG["max_side"] / max(original_shape))
    shape = tuple(max(1, round(value * scale)) for value in original_shape)
    return transform.resize(rgb, (*shape, 3), anti_aliasing=True), original_shape


def save_image(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(np.clip(array, 0, 1) * 255)).save(path)


def reference_mask(path, original_shape, processed_shape):
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))
    if mask.shape != original_shape:
        raise ValueError("Reference mask must match the ORIGINAL image dimensions")
    if not set(np.unique(mask)).issubset({0, 255}):
        raise ValueError("Reference mask must contain only 0 and 255")
    return transform.resize(mask > 0, processed_shape, order=0,
                            anti_aliasing=False, preserve_range=True) > .5


def overlap_scores(prediction, truth):
    shared = np.logical_and(prediction, truth).sum()
    union = np.logical_or(prediction, truth).sum()
    size = prediction.sum() + truth.sum()
    return {
        "iou": float(shared / union) if union else 1.,
        "dice": float(2 * shared / size) if size else 1.,
        "pixel_accuracy": float(np.mean(prediction == truth)),
    }


def predict_image(path, model, settings, output, filter_name=None,
                  method=None, compare=False, mask_path=None):
    """Predict from pixels only. A reference mask is used AFTER prediction to score it."""
    image, original_shape = load_image(path)
    variants, adaptive_choice, _ = filter_variants(image)
    filters_to_run = tuple(variants) if compare else (filter_name or settings["filter"],)
    methods_to_run = ("kmeans", "meanshift", "graph") if compare else (method or settings["method"],)
    truth = reference_mask(mask_path, original_shape, image.shape[:2]) if mask_path else None
    results = []
    for selected_filter in filters_to_run:
        filtered = variants[selected_filter]
        save_image(output / f"{selected_filter}_filtered.png", filtered)
        for selected_method in methods_to_run:
            initial, refined = candidate_masks(filtered, selected_method)
            support = refined if settings["stage"] == "refined" else initial
            prediction, mean_score = classify_mask(filtered, support, model, settings["threshold"])
            prefix = f"{selected_filter}_{selected_method}"
            save_image(output / f"{prefix}_initial_objects.png", initial)
            save_image(output / f"{prefix}_refined_objects.png", refined)
            save_image(output / f"{prefix}_impurity_mask.png", prediction)
            save_image(output / f"{prefix}_overlay.png",
                       segmentation.mark_boundaries(image, prediction, color=(1, 0, 0)))
            result = {
                "image": str(path.resolve()),
                "filter": selected_filter,
                "segmentation": selected_method,
                "stage": settings["stage"],
                "threshold": settings["threshold"],
                "impurity_detected": bool(prediction.any()),
                "candidate_impurity_regions": int(measure.label(prediction, connectivity=2).max()),
                "mean_component_impurity_score": mean_score,
                "processing_shape": list(image.shape[:2]),
                "adaptive_choice": adaptive_choice,
            }
            if truth is not None:
                result["mask_metrics"] = overlap_scores(prediction, truth)
            results.append(result)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps({
        "predictions": results,
        "notice": "Paired-object crops only. Two regions can be two views of one object. "
                  "Region counts are not physical stone counts. Scores are not calibrated probabilities. "
                  "Alternative filters/methods are comparisons, not a newly validated model."
    }, indent=2), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Path to a compatible paired-object image")
    parser.add_argument("--mask", type=Path, help="Optional binary impurity reference mask")
    parser.add_argument("--demo", action="store_true", help="Run two fixed real source examples")
    parser.add_argument("--compare", action="store_true", help="Run all 4 filters and 3 segmenters")
    parser.add_argument("--filter", choices=("none", "gaussian", "median", "adaptive"))
    parser.add_argument("--method", choices=("kmeans", "meanshift", "graph"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if args.demo == bool(args.image):
        parser.error("Choose exactly one of --demo or --image")
    if args.mask and not args.image:
        parser.error("--mask must accompany --image")
    settings = json.loads((ROOT / "models/config.json").read_text())
    model_path = ROOT / "models/extra_trees.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != settings["model_sha256"]:
        raise ValueError("Bundled model checksum does not match models/config.json")
    model = joblib.load(model_path)
    model.set_params(n_jobs=1)
    if model.n_features_in_ != 78:
        raise ValueError("The classifier must expect the original 78-feature definition")
    images = [(ROOT / "samples/normal_rice.png", None),
              (ROOT / "samples/impurity.png", None)] if args.demo else [(args.image, args.mask)]
    for path, mask_path in images:
        results = predict_image(path, model, settings, args.output / path.stem,
                                args.filter, args.method, args.compare, mask_path)
        for result in results:
            print(f"{path.name}: {result['filter']} / {result['segmentation']} | "
                  f"impurity_detected={result['impurity_detected']} | "
                  f"regions={result['candidate_impurity_regions']}")
        print(f"Saved: {(args.output / path.stem).resolve()}")
    if args.demo:
        print("Two fixed examples are illustrative; they do not estimate overall accuracy.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
