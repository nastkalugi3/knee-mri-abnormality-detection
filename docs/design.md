# Design

How a folder of DICOM files becomes twelve probabilities, and why each step looks the way it does.
Results are in [experiments.md](experiments.md).

`knee_pre.py` and `knee2_pre.py` mention `04_baseline_design.md`. Those are working notes that are not
published; sections 2.2 and 2.3 there are sections 2.2 and 2.3 here. The two files are kept byte for byte
because the image cache and the trained weights are tied to their sha256.

## 1. Task

One study is one knee: up to a few dozen series, each a stack of slices in one plane. The model gives the
probability of 12 findings: injuries of two ligaments (ACL, MCL) and of both menisci, osteoarthritis (OA) in
three compartments, effusion, synovitis, Baker's cyst, contusion and fracture. The metric is ROC-AUC averaged
over the findings, so only the order of the studies matters, not the calibration.

What makes it hard:

| Fact | Consequence |
|---|---|
| 4,407 training studies, but experts labelled only 58 of them | the network learns from [public labels](../NOTICE.md#training-labels) that language models read from the reports; the 58 are kept for checking |
| Reports come in several languages and do not mention everything | labels are soft (0 to 1) and noisy; the test set was labelled from the images by experts |
| 24,371 series from many hospitals: other planes, sizes, orders and compressions | reading and orientation are separate, tested code |
| Hidden test of about 1,300 studies, 9 hours, no internet | everything needed at inference is packed in advance, and every step has a fallback |

## 2. Preprocessing

One function prepares a study for the training cache and for the hidden test: `preprocess_study` in
[`knee_pre.py`](../src/knee_pre.py) for the first model, `preprocess_study_v2` in
[`knee2_pre.py`](../src/knee2_pre.py) for the second.

### 2.1 Choice of series

A study is reduced to fixed slots. If the wanted series is missing, the other contrast of the same plane takes
its place.

| | v1 | v2 |
|---|---|---|
| Slots | 3: sagittal, coronal, axial, all with fat suppression (a fourth, sagittal without it, is cached but not used) | 5: the same three plus sagittal and coronal without it |
| Several candidates | 12 to 80 files, then the longest | same rule |
| Missing series | replaced by the other contrast | replaced; the cache stores the pixels once |

In the 4,407 studies 1,243 of 22,035 v2 slots (5.6%) hold a substitute.

### 2.2 Decoding

The files use four encodings: uncompressed explicit and implicit, JPEG Lossless and JPEG 2000. `pydicom` picks
its default decoder; if it fails, GDCM, pylibjpeg, Pillow and SimpleITK are tried in turn. The decoders are
installed from an offline dataset. A slice that cannot be read is skipped and recorded, a series fails only when
nothing in it is readable. In the real data the tags of all 24,371 series and the pixels of all cached slices were
read without an error, and the tests check on synthetic files that all four encodings give back the same pixels.

### 2.3 Canonical orientation

File order and image axes mean nothing: they differ between scanners. The code uses only the geometry tags.

1. Slices are sorted by their position along the normal of the slice plane. Slices closer than 0.01 mm are
   duplicates; the one with the lower instance number stays.
2. The side of the knee comes from the laterality tag (present in about 80% of the series) and otherwise from the
   position in the scanner: the patient's right knee has negative x. Where both exist they agree in 98.8% of
   8,424 series.
3. Axes are transposed and flipped so that every knee looks the same:

| Plane | Columns run | Rows run | Slices run |
|---|---|---|---|
| Sagittal | to the back | down | from the outer (lateral) to the inner (medial) side |
| Coronal | to the inner side | down | front to back |
| Axial | to the inner side | to the back | top to bottom |

![Orientation](../reports/figures/orientation.png)

A left knee becomes a mirrored right knee. That matters because four of the findings differ only in the side:
medial and lateral meniscus, medial and lateral OA. It also means that a horizontal flip must not be used as
augmentation without swapping these labels.

### 2.4 Pixels

| | v1 | v2 |
|---|---|---|
| Field of view | the whole image, padded to a square | the central 153.6 × 153.6 mm |
| Size | 320 px, millimetres per pixel vary | 384 px, always 0.4 mm per pixel |
| Contrast | percentiles 0.5 and 99.5 of the series mapped to 0–255 | same, padding excluded |
| Slices | at most 32 per series | at most 32 per series |
| Storage | JPEG, quality 92 | JPEG, quality 90 |

JPEG makes the cache small enough for Kaggle: 500,836 slices in 10.7 GB for v1, 588,683 slices in 15.2 GB for v2.
Because the loss of JPEG changes pixels a little, the test images go through the same JPEG round trip.

### 2.5 One code path, checked

Different preprocessing in training and inference is a classic silent error: the score just drops. Three checks
prevent it here:

- the cache, the weights and the code dataset store the sha256 of the preprocessing files, and training or
  inference stops when they differ;
- the **parity test** sends the same studies through the cache and through raw DICOM and compares inputs and
  predictions. On Kaggle the result was bit-identical for both models (20 studies for v1, 10 for v2);
- the same parity test runs in CI on synthetic DICOM files.

## 3. Models

Both are 2.5D: a 2D network looks at a window of three neighbouring slices as if they were the colours of a
picture. This keeps the pretrained ImageNet weights useful and still shows a little of the third dimension.

| | v1, `KneeNet` | v2, `KneeMIL` |
|---|---|---|
| Backbone | ConvNeXt-Nano, 15.0 M parameters | ConvNeXt-Tiny, 29.6 M parameters |
| Input | 256 px | 320 px |
| Windows per series: training / inference | 8 / 16 | 6 / 16 |
| From windows to a study | mean and maximum, one linear layer | slot and position embeddings, one transformer layer, attention pooling |
| Attention | none | one map per finding |

**Attention pooling** (multiple-instance learning, [Ilse et al., 2018](https://arxiv.org/abs/1802.04712)): a study
has one label per finding but up to 80 windows, and only a few of them show it. The network learns a weight for
every window and averages with these weights. There are twelve separate sets of weights, so every finding can use
its own series and slices.

## 4. Training

| | v1 | v2 |
|---|---|---|
| Loss | binary cross-entropy on soft labels, missing labels masked | same |
| Optimiser | AdamW, 2e-4 backbone, 1e-3 head | AdamW, 1e-4 backbone, 5e-4 head |
| Schedule | one epoch of linear warm-up, then cosine decay | same |
| Epochs | 10 and 16 | 10 |
| Batch | 4 studies, gradients of 2 batches summed | 2 studies, gradients of 4 batches summed |
| Augmentation | rotation, scale, shift, brightness, contrast, gamma: one draw per series; in 10% of cases a series is left out | the same kinds, computed on the GPU |
| Weights used | last epoch | moving average (EMA) with a half-life of half an epoch |
| Time on one T4 | 8 minutes per epoch, about 2 hours per fold (16 epochs) | 19 minutes per epoch, about 3.2 hours per fold |

The last epoch is always used. No epoch, threshold or weight was chosen on the validation fold, so its score is
not inflated by selection.

A run stops itself in three cases, so that a bad setting does not burn hours of GPU time: the training loss is
above that of constant predictions after two epochs; the validation loss of v2 after two epochs is worse than that
of v1; the first epoch is too slow for the time limit of the session.

## 5. Validation

- Five folds over the 4,349 studies without expert labels. The scores are measured against report labels.
- The 58 expert-labelled studies never enter training. Every model scores them, which shows how the model does
  against the kind of labels the test set has. With 9 to 35 positives per finding this number is coarse: one
  finding has a 95% interval of about ±0.08 to ±0.14 (Hanley–McNeil, at an AUC of 0.90).
- Related studies stay in one fold (column `group` of `folds.csv`). Otherwise the network could recognise the source
  of a study and repeat its habits instead of looking at the knee.
- The labels combine public tables of other participants, see [NOTICE.md](../NOTICE.md#training-labels). The combined
  table and the folds were prepared outside this repository. They contain study identifiers and are not published.

## 6. Submission

A scored notebook runs once on hidden data, and an exception means no score. So the order is:

1. Write a valid `submission.csv` with the label frequencies before anything else.
2. Predict study by study. Finished predictions are never lost: if the data loader dies, the remaining studies are
   processed one at a time in a child process with a time limit, so that one broken file cannot hang the run.
3. Nothing new starts after the deadline. Studies without a prediction get the label frequencies.
4. Check columns, row order, identifiers and value ranges, then replace the file in one operation.

On the public stub of three studies the notebook is strict and any of these cases is an error; on the hidden test
it is tolerant. Loading and preprocessing one study took 3 to 8 seconds in the test runs.
