# Twelve findings on knee MRI, learned from radiology reports

![12 knee findings from MRI scans](docs/cover.png)

[![CI](https://github.com/nastkalugi3/knee-mri-abnormality-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/nastkalugi3/knee-mri-abnormality-detection/actions/workflows/ci.yml)

[Русская версия](README.ru.md) · Author: Anastasia Kalugina · Code: MIT · [Post on Kaggle](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/773533)

A knee MRI is a few hundred images, and a radiologist looks for a dozen different problems in them. This project
trains neural networks that give the probability of 12 findings: injured ligaments, torn menisci, osteoarthritis,
fluid, cysts, bruises and fractures. It is my work in the Kaggle competition
[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) (2026).

The catch: experts labelled only 58 of the 4,407 training studies. For the rest there is just the text of the report.

## Short answer

- **My own model reaches a ROC-AUC of 0.918** on the hidden test (about 900 studies). Take two knees, one with a
  finding and one without: the model ranks them correctly in about 92 of 100 cases.
- **The second version beats the first**, 0.918 against 0.902, and it was better in all five validation folds.
- **My best place is not my model.** 0.942, place 1,839 of about 6,300, came from a copy of a public notebook. The
  winner has 0.960.
- **What separates 0.918 from the top is mainly the labels.** The team in fourth place trained one network twice:
  0.925 with labels from reports, 0.952 with labels that a language model read from the images.
- **You can run the whole path without medical data.** A demo draws knees as DICOM files and goes from raw files to a
  checked submission in a few minutes on a CPU.

![Submissions](reports/figures/submissions.png)

## How it works

```mermaid
flowchart LR
    A["DICOM files,<br>3–5 series"] --> B["Same view<br>of every knee"]
    B -- test --> C["2D network on<br>3 neighbouring<br>slices"]
    B --> F[("Image cache")]
    F -- training --> C
    C --> D["Attention<br>for each<br>finding"]
    D --> E["12 probabilities"]
```

**One view for every knee.** Scanners store slices in any order and orientation, and a left knee is a mirror image of
a right one. Four of the 12 findings differ only in the side, so a wrong orientation would mix up their labels. The
code uses the geometry stored in the files. The tags of all 24,371 series and the 588,683 images of the cache were read
without an error.

![Orientation](reports/figures/orientation.png)

**Two versions of the network:**

| | v1 | v2 |
|---|---|---|
| Network | ConvNeXt-Nano, 15 M parameters | ConvNeXt-Tiny, 30 M parameters |
| Input | 3 series, 256 px, size of a pixel varies | 5 series, 320 px, always 0.4 mm per pixel |
| From slices to a study | mean and maximum | attention, one map per finding |
| Training on one free T4 | 2 hours per fold (16 epochs) | 3.2 hours per fold (10 epochs) |

Details and reasons are in [docs/design.md](docs/design.md).

## Results

<!-- table:cv -->
| Model | ROC-AUC on 5 held-out folds, mean ± SD | Change from the row above [95% CI] | Folds improved | 58 expert-labelled studies | Private leaderboard |
| --- | --- | --- | --- | --- | --- |
| v1, 10 epochs | 0.852 ± 0.021 | – | – | 0.889 | 0.902 |
| v1, 16 epochs | 0.860 ± 0.016 | +0.008 [−0.002, 0.018] | 5 / 5 | 0.893 | not submitted alone |
| v2, 10 epochs | 0.872 ± 0.011 | +0.011 [0.000, 0.022] | 5 / 5 | 0.909 | 0.918 |
<!-- /table:cv -->

Folds are scored against labels from reports, the 58 studies and the leaderboard against labels of experts. Related
studies stay in one fold, the 58 studies never enter training, and no epoch was picked by its score.

- Both steps improved every fold, but the intervals touch zero: five folds are few. The hidden test points the same
  way, 0.902 against 0.918.
- v2 changes many things at once, and they were not tested one by one. The gain belongs to the whole package.
- Added to a weaker public model, my models raised the blend from 0.921 to 0.926 as they improved. Added to a strong
  public blend they changed nothing (0.931–0.932): probably they repeat its mistakes, because all of them learned from
  the same reports.

## Where the model is right and where it is wrong

![Findings](reports/figures/findings.png)

- **Close to the experts on six findings:** Baker's cyst, effusion, bone contusion, ACL injury, medial meniscus tear,
  medial osteoarthritis. The AUC is 0.95 or more, although against reports the same findings score 0.86–0.92. On
  average the network (0.91) is no worse than the label tables it learned from (0.83–0.89).
- **Synovitis is the weakest point, and the labels are the likely reason.** In 84% of the studies the report does not
  mention it, so most of its labels are a guess. The network repeats them well (0.87) but disagrees with the experts
  (0.77).
- **Osteoarthritis behind the kneecap and on the lateral side** stays at 0.82–0.84 on both scales. Reports seldom
  mention mild changes there.
- **These three findings make up half of the shortfall.** If they worked like the other nine, the average against
  experts would be 0.94 instead of 0.91. That is where the next work should go.

There are only 58 such studies, so the intervals are wide and the order of neighbouring findings means little.

## What I learned

**Check that the network can learn 16 studies by heart before training on 4,000.** My first network could not. Four
more runs of one or two minutes showed that the learning rate was at fault and not the data, mixed precision or the
number of slices. The loss fell from 0.66 to 0.02. The check costs minutes and can save a night of useless training.

**Send the same study through both paths.** Training reads a cache of JPEG images, the test reads raw DICOM. If they
differ by a detail, the score drops without any error message. A test compares inputs and predictions of both paths:
they are identical to the last bit, and the training stops if the preprocessing code has changed since the cache was
built.

**Look at the labels first.** I improved the network, and that gave +0.016. Better labels gave another team +0.027
with the network unchanged. On the 58 studies experts mark 240 findings and the reports mention 154: a radiologist
writes down what matters for the patient, not every mild change.

The full list, including what did not work, is in [docs/experiments.md](docs/experiments.md).

## What it could be used for

Ranking is the strength of such a model: put studies with a likely finding at the top of the queue, or show a doctor
the reports that disagree with the images. I would leave the three weak findings out of such a list. It is not a
diagnosis. The probabilities are not calibrated, no working thresholds were chosen, and nothing was tested in a clinic.

## Limitations

- **The training labels are not mine.** They combine public tables by stevenleehans, pilkwang and others, in which
  language models read the reports ([NOTICE.md](NOTICE.md)). The combined table and the split into folds contain study
  identifiers and are not published, so the exact numbers cannot be reproduced from this repository alone.
- **Only 58 studies show how the model agrees with experts during development.** A finding has 9 to 35 positive cases
  there, so its AUC is uncertain by 0.05 to 0.16 in the figure above.
- **The submitted v2 had four of the five folds.** The five-fold version was sent only as a part of blends.
- The competition data come from hospitals that took part; how the model does on other scanners is unknown.

## Run

Python 3.13; versions are those of the Kaggle image on which the models were trained.

```bash
pip install -r requirements-dev.txt
python scripts/demo_synthetic.py --model v2   # from DICOM to predictions, no data needed
pytest -q                                     # about a minute
```

On the synthetic knees both models should reach a macro AUC of about 0.9; 0.5 means guessing. To train on the real
data, get them on the competition page and use the [notebooks](notebooks/README.md).

```
src/         knee_*.py: v1 and shared code; knee2_*.py: v2; knee_blend.py, knee_stats.py
notebooks/   11 Kaggle notebooks: environment check, cache, training, submission, extra checks
scripts/     demo on synthetic knees, folder for Kaggle, tables and figures of the documents
tests/       orientation, decoding, broken files, cache against DICOM, damaged submissions
reports/     metrics of all runs (csv) and figures
docs/        design.md: how it works and why; experiments.md: what was tried
```

The modules lie flat in `src/` because Kaggle attaches them to a notebook as one folder. The images, labels and weights
are not included, and neither is the code of other participants; see [NOTICE.md](NOTICE.md).
