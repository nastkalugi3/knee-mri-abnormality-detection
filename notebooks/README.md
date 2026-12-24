# Kaggle notebooks

These notebooks ran on Kaggle in October 2026 and produced the weights and the submissions of the own models. The
text inside is in Russian. Every notebook states its goal and a success criterion at the top and prints the checks at
the end.

They are kept as they ran, with two changes: outputs are empty, because images, study identifiers and labels of the
competition may not be shared, and references to unpublished notes point to [`docs/`](../docs).

| Notebook | What it does | Needs | Hardware and time |
|---|---|---|---|
| `v1_k00_env_check` | reads all four DICOM encodings, checks packages and tags before anything expensive | competition data | CPU |
| `v1_k01_preprocess` | audit of 24,371 series, image cache for v1 | competition data | CPU, 70 min for the cache |
| `v1_k02_train` | trains v1, up to two folds per run | cache, ImageNet weights | 2 × T4, 7.7 min per epoch |
| `v1_k03_submit` | predicts the hidden test with v1 | weights of the folds | 2 × T4, no internet |
| `v1_k04_shift_tta_eval` | do shifted slice positions help? | cache, weights | 2 × T4, 14 min |
| `v2_k00_imagenet_weights` | saves pretrained weights for offline use | internet | CPU |
| `v2_k01_preprocess` | image cache for v2: five series, 0.4 mm per pixel | competition data | CPU, 85 min |
| `v2_k02_train` | trains v2 | cache, ImageNet weights | 2 × T4, 18 min per epoch |
| `v2_k02_train_nfnet` | the same with another backbone, two folds | cache, ImageNet weights | 2 × T4, 16 min per epoch |
| `v2_k03_submit` | predicts the hidden test with v2 | weights of the folds | 2 × T4, no internet |
| `v2_k04_mirror_tta_and_speed` | mirrored view and speed of other backbones | cache, weights | 2 × T4, 30 min |

The notebooks take the code from a private Kaggle dataset, which
[`scripts/build_kaggle_dataset.py`](../scripts/build_kaggle_dataset.py) assembles from `src/` together with a table of
labels and a table of folds. The last two are not in the repository: they contain study identifiers.

The notebooks of the blends are not here because most of their code belongs to other participants. The blending itself
is in [`src/knee_blend.py`](../src/knee_blend.py), the sources are named in [NOTICE.md](../NOTICE.md).
