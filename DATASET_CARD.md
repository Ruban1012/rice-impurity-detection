# Real dataset and derived noisy benchmark

## Source and attribution

Fan, L., Ding, Y., Fan, D., Wu, Y., Chu, H., Pagnucco, M., and Song, Y. (2023).
An annotated grain kernel image database for visual quality inspection.
Scientific Data 10, 778. https://doi.org/10.1038/s41597-023-02660-8

Rice source record: https://doi.org/10.6084/m9.figshare.22987292.v3
Original archive file ID: 40734476. XML annotation file ID: 40761461.
Project page: https://grainnet.github.io/GrainSet.html
Repository: https://github.com/hellodfan/GrainSet

The paper states CC BY 4.0 for the deposited dataset; the authors' project page states
CC BY-NC-SA 4.0. This educational derivative retains attribution and follows the more
restrictive noncommercial, share-alike terms. Original images remain the authors' work.
Creative Commons terms: https://creativecommons.org/licenses/by-nc-sa/4.0/

## What is included

260 original paired-view images and their original foreground masks:

| Split | Normal rice (NOR) | Impurities (IM) | Total |
| --- | ---: | ---: | ---: |
| Training | 80 | 80 | 160 |
| Validation | 20 | 20 | 40 |
| Test | 30 | 30 | 60 |

The test subset is drawn from the authors' official test pool. Training and validation
come from the official training pool. A fixed seed of 20261207 selects samples before
performance is measured. Only one sample per filename capture group is selected across
all splits. Both views remain in the same source image and split. The manifest records
archive paths, IDs, labels, capture groups, and SHA-256 hashes; downloaded members are
also checked against the ZIP CRC. This is a balanced subset, not the full dataset.

Only NOR and IM are used. Other defective-rice categories are outside this binary task.
IM is the authors' impurity category; it is not a new stone-type annotation.
The images are controlled paired-object crops, occasionally containing edge fragments
of neighbouring objects. They are not photographs of mixed rice on a tray.

## Masks and noise

Original masks identify the paired central object. For impurity evaluation, IM uses
the supplied foreground mask and NOR uses an all-black impurity mask. The algorithm
does not receive source class labels or masks at inference.

`data/grainset` stores the original files. `data/noisy_grainset` stores 1,040 derived
image/mask pairs (four variants of each source, not 1,040 independent objects).
Each source is resized to at most 256 pixels on its longest dimension; masks use nearest
neighbour interpolation. Variants are:

- Clean: the resized source without an added corruption.
- Gaussian: independent RGB Gaussian noise, sigma 0.045 on the 0–1 scale.
- Salt-and-pepper: 4% total corrupted pixels, split equally between black and white.
- Low light: RGB multiplied by 0.55, then Gaussian noise with sigma 0.012.

Corruptions use stable seeds from source ID and condition. Masks remain unchanged.
These are real images with simulated corruptions, not naturally noisy field captures.
The benchmark uses floating-point corruptions before PNG quantization; rebuilding with
`benchmark.py` gives the exact evaluated values. The saved PNGs can differ by <1/255.

## Limits

Scores apply to this controlled binary subset. They do not establish accuracy on arbitrary
phone images, mixed trays, unseen impurity types, or defective rice categories. Source
acquisition groups may share camera settings or material batches even when capture IDs
differ. Four variants of the same source are statistically dependent, so confidence
intervals should resample sources rather than treating variants as independent.
