# Rice Impurity Detection and Segmentation

A classical computer-vision project for noisy, GrainSet-style paired-object crops.
The main program compares filters and segmentation methods, grows candidate regions,
removes small components, and classifies them with a trained Extra Trees model.

## Quick start

Tested with Python 3.12. Create a virtual environment and install the pinned dependencies:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Then run:

```bash
python -m pip install -r requirements.txt
python main.py --demo
```

The demo uses two fixed real test sources, one normal rice and one impurity. It is
an illustration, not an estimate of accuracy. The bundled model and configuration
are required; upload `models/` with `main.py`.

## Predict and compare

```bash
python main.py --image samples/impurity.png
python main.py --image samples/impurity.png --mask samples/impurity_mask.png
python main.py --image samples/impurity.png --compare
python main.py --image samples/impurity.png --filter gaussian --method graph
```

Outputs are saved under `outputs/<image-name>/`: filtered images, initial/refined
object masks, final impurity masks, red-boundary overlays, and `results.json`.
`--mask` optionally scores the prediction against a binary reference; the mask must
match the original photo dimensions, with white impurities and black elsewhere.
Reference masks are not inputs to prediction.

The frozen default is **median filtering + K-Means + region refinement + Extra Trees**,
using a classifier threshold of **0.35**. `--compare` runs all four filter settings
and three segmentation methods with the same trained model and threshold. The
alternative settings are comparisons, not newly validated replacements.

## Algorithms

- Gaussian and median filtering; an adaptive filter-selection heuristic.
- K-Means, Mean Shift, and Felzenszwalb graph segmentation.
- Exposure-adaptive foreground selection, seeded eight-neighbour region growing,
  hole filling, and connected component cleanup.
- Extra Trees classification with 78 colour, texture, and shape features.

## Measured benchmark results

The original experiment used 260 real source images: 160 training, 40 validation,
and 60 test sources. Test sources were evaluated in clean, Gaussian-noise,
salt-and-pepper-noise, and low-light conditions. All variants of a source stayed
together. The configuration was chosen on validation before test scoring.

| Metric | Held-out result |
| --- | ---: |
| Image-level detection accuracy | 91.25% |
| Detection F1 | 91.95% |
| Mean impurity IoU | 86.83% |
| Mean impurity Dice | 92.84% |
| Mean pixel accuracy | 93.06% |
| Normal-case false-positive rate | 17.50% |

Overall accuracy = (120 true positives + 99 true negatives) / 240 cases = 91.25%.
The 240 cases come from 60 sources, not 240 independent objects. IoU and Dice are
macro averages over impurity cases. See `results/final_metrics.json` for the full
confusion matrix and source-bootstrap intervals.

![Fixed real-source predictions](results/example_predictions.png)

## Scope

The model is evaluated on paired central-object crops, not arbitrary mixed trays.
The foreground selector uses the paired-view acquisition geometry. Two components
can represent two views of one physical object, so region counts are not verified
stone counts. Other damaged-rice classes are excluded. Noise is simulated, and
performance on different cameras or unseen impurities is untested. Component scores
are not calibrated probabilities. The source paper's supplied masks are retained.

## Reproduce the original experiment

The experiment sources are included in `experiments/`. They download a reproducible
260-source subset with original masks; the full dataset is not committed to this repo.
Run the following from the repository root with the environment active:

```bash
python experiments/fetch_grainset.py
python experiments/prepare_noisy.py
python experiments/benchmark.py train
python experiments/benchmark.py validate
python experiments/benchmark.py test
python experiments/make_results.py
python experiments/check_project.py
```

These scripts keep generated data in `experiments/data/` and their training/results
in `experiments/outputs/`. They do not overwrite the bundled inference model.
For a lower-memory evaluation use `--workers 1` on the validation and test commands.

## Dataset attribution

Fan, L. et al. (2023), *An annotated grain kernel image database for visual quality
inspection*, Scientific Data 10, 778.
[Paper](https://doi.org/10.1038/s41597-023-02660-8).
[Rice source record](https://doi.org/10.6084/m9.figshare.22987292.v3).

Read `DATASET_CARD.md` for attribution, source licence statements, and derivative
conditions. `samples/provenance.json` records the two sample IDs and original hashes.
The example masks are impurity targets; the normal-rice mask is empty by design.
