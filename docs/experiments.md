# Experiments

What was tried, what it gave and what was decided. The tables are built from [`reports/metrics`](../reports/metrics)
by [`scripts/make_tables.py`](../scripts/make_tables.py). How the models work is in [design.md](design.md).

"Validation" means the held-out fold with labels from reports; "58 studies" means the only studies labelled by
experts. The metric is ROC-AUC averaged over 12 findings.

## 1. Models on the same five folds

<!-- table:folds -->
| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| v1, 10 epochs | 0.8566 | 0.8169 | 0.8679 | 0.8546 | 0.8652 | 0.8522 |
| v1, 16 epochs | 0.8655 | 0.8337 | 0.8709 | 0.8596 | 0.8727 | 0.8605 |
| v2, 10 epochs | 0.8760 | 0.8552 | 0.8811 | 0.8667 | 0.8792 | 0.8716 |
<!-- /table:folds -->

![Folds](../reports/figures/folds.png)

- **10 → 16 epochs (v1):** +0.008, better in all five folds. The last three epochs add only 0.0002, but that is the
  learning rate going down to zero. It does not tell whether an even longer schedule would help.
- **v1 → v2:** another +0.011, better in all five folds. After 5 epochs v2 is where v1 was after 10.
- The 95% intervals of both steps touch zero ([−0.002, 0.018] and [0.000, 0.022]): five folds are few, and the
  interval is widened because the folds share training studies (Nadeau–Bengio correction). The hidden test points
  the same way: +0.010 on the public and +0.016 on the private part.
- **v2 changes many things at once** (larger backbone and images, two more series, fixed scale, attention, averaged
  weights), and they were not switched off one by one. The gain belongs to the package; which part earned it is
  unknown.
- Fold 1 is the hardest for every model, 0.01 to 0.05 below the others. The training notebook of v2 sets a target of
  0.86; fold 1 missed it by 0.005.

## 2. The first model did not learn

Before training on everything, a network should be able to learn a handful of studies by heart. If it cannot, the
pipeline has an error, and a full training run would only hide it behind a mediocre score. The pass mark is a loss
below 0.1.

<!-- table:overfit -->
| Model (notebook version) | Studies | Steps | Learning rate of the head | Windows per series | Precision | Final loss | Below 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 (1) | 16 | 60 | not logged | 8 | fp16 | 0.638 | **no** |
| v1 (2) | 16 | 100 | not logged | 8 | fp16 | 0.662 | **no** |
| v1 (3) | 16 | 60 | 0.001 | 8 | fp32 | 0.672 | **no** |
| v1 (3) | 16 | 60 | 0.001 | 2 | fp16 | 0.660 | **no** |
| v1 (3) | 16 | 60 | 0.001 | 2 | fp32 | 0.656 | **no** |
| v1 (3) | 16 | 60 | 0.0003 | 8 | fp16 | 0.018 | yes |
| v1 (4) | 16 | 100 | 0.0003 | 8 | fp16 | 0.005 | yes |
| v2 (1) | 32 | 200 | 0.0003 | 6 | fp16 | 0.202 | **no** |
| v2 (2) | 32 | 400 | 0.0003 | 6 | fp16 | 0.010 | yes |
<!-- /table:overfit -->

The first two attempts got stuck near 0.64–0.66, hardly better than a coin toss (0.69). Version 3 compared four
settings, each for one or two minutes. Full precision instead of mixed did not help, fewer windows did not, nor did
both together. A learning rate of 3e-4 instead of 1e-3 for the head did (the backbone always gets a fifth of it): the
loss fell to 0.018 in the same 60 steps. So the data path was right, and the step was too large for a short run
without warm-up. The full training starts with an epoch of warm-up and learned well with 1e-3.

The same test for v2 failed at 200 steps while the loss was still falling (0.20). With 400 steps it passed. That was
a limit of the test, not an error in the model.

## 3. A safeguard that was too strict

Training stops after two epochs if the network does no better than constant predictions. In the first full run this
stopped fold 1 at a loss of 0.5607 against 0.5704, although its validation AUC was already 0.72 and rising: the first
version of the rule demanded more progress than a healthy run makes in two epochs. Now it fires only when the loss is
above the constant one. The repeated fold trained to the end.

## 4. Another backbone

v2 with `eca_nfnet_l0` instead of ConvNeXt-Tiny on folds 0 and 1: 0.8749 and 0.8559 against 0.8760 and 0.8552. On the
58 studies 0.915 and 0.920 against 0.912 and 0.913, which is within noise. The other three folds were not trained.

Speed and memory on one T4, windows of three slices, 6 per series in training and 16 in inference:

<!-- table:speed -->
| Backbone | Resolution | Studies per batch | Training, images/s | Training memory, GB | Inference, images/s |
| --- | --- | --- | --- | --- | --- |
| convnext_tiny.fb_in22k_ft_in1k | 320 | 2 | 111.3 | 7.80 | 271.8 |
| convnext_tiny.fb_in22k_ft_in1k | 384 | 2 | 69.4 | – | – |
| convnext_small.fb_in22k_ft_in1k | 320 | 2 | 61.8 | – | – |
| eca_nfnet_l0.ra2_in1k | 320 | 2 | 119.6 | 12.92 | 351.4 |
| tf_efficientnetv2_s.in21k_ft_in1k | 320 | 2 | 118.7 | 9.90 | 370.8 |
| caformer_s18.sail_in22k_ft_in1k | 320 | 1 | 57.6 | 7.81 | 173.6 |
| caformer_s18.sail_in22k_ft_in1k | 320 | 2 | out of memory | – | – |
<!-- /table:speed -->

At 384 px training is 1.6 times slower than at 320 px, and ConvNeXt-Small is 1.8 times slower than Tiny. The models
were trained with Tiny at 320 px: about 3.2 hours per fold on one free T4.

## 5. Averaging several views at inference

| Views | Change on validation | Change on the 58 studies | Decision |
|---|---|---|---|
| Slice positions shifted by ±0.5 slice step, v1 10 epochs, folds 1 and 2 | +0.0006 | −0.0001 (27 studies) | not used |
| Six shifts from −0.5 to +0.5, v1 16 epochs, folds 0 and 1 | +0.0014 | +0.012 (24 studies) | used in two blends of 10 October |

The notebook sets the rule: use it if validation gains at least 0.001. These are the best of several sets of shifts,
so even the small gains are flattering, and +0.012 rests on 24 studies and is noise. Every extra view costs another
pass of the network, so v2 went without them.

A mirrored view (left and right exchanged, medial and lateral labels swapped back) was also run for v2 on all folds.
It is switched off in the submission: the preprocessing already turns every knee into the same side, so the network
never saw a mirror image. The scores of that run were saved only to files on Kaggle and are not listed here.

## 6. All 13 submissions

<!-- table:submissions -->
| Submission | Own share | Public (~30%) | Private (~70%) |
| --- | --- | --- | --- |
| v1, 10 epochs, 5 folds | 100% | 0.919 | 0.902 |
| v1 10 epochs 0.4 + goodpjw2008 reader 0.6 | 40% | 0.936 | 0.921 |
| v1 10 epochs 0.15 + public blend (nartaa Raptor and reader) 0.85 | 15% | 0.949 | 0.931 |
| v1 16 epochs with shift TTA 0.4 + reader 0.6 | 40% | 0.938 | 0.924 |
| v1 16 epochs with shift TTA 0.15 + public blend 0.85 | 15% | 0.949 | 0.932 |
| v2, folds 0-3 | 100% | 0.929 | 0.918 |
| v2 (4 models) 0.4 + v1 0.2 + reader 0.4 | 60% | 0.938 | 0.925 |
| v2 (4 models) 0.2 + v1 0.1 + public blend 0.7 | 30% | 0.948 | 0.932 |
| v2 (6 models) 0.4 + v1 0.2 + reader 0.4 | 60% | 0.939 | 0.926 |
| v2 (6 models) 0.2 + v1 0.1 + public blend 0.7 | 30% | 0.948 | 0.932 |
| v2 0.2 + nartaa S6 0.6 + reader 0.2 | 20% | 0.950 | 0.937 |
| v2 0.15 + nartaa Raptor 0.45 + nartaa S6 0.40 | 15% | 0.953 | 0.938 |
| fork of heliosli's public notebook, no own model inside | 0% | 0.958 | 0.942 |
<!-- /table:submissions -->

- **Own models:** v2 is better than v1 by 0.010 on the public and 0.016 on the private part.
- **Weak partner:** together with one public model (reader) the own models raise the private score from 0.921 to
  0.926 as they improve.
- **Strong partner:** in the public blend of Raptor and reader better own models changed nothing: 0.931, 0.932, 0.932,
  0.932. A model helps a blend only if it is good *and* wrong in other places. Probably these are not different enough:
  all of them learned from the same reports.
- **The public score is higher everywhere,** by 0.011 to 0.018. Most likely the public part of the test is simply
  easier: the difference is just as large for the very first submission, when there was nothing to overfit to.
- **The best score, 0.942, is not my result.** It is a copy of a public notebook by heliosli and shows what was
  freely available in the last week.

"v2 (6 models)" is the five folds and one model trained on all 4,349 studies. The public models are described in
[NOTICE.md](../NOTICE.md).

## 7. Compared with the winners

The first place has 0.960 on the private part. All five best teams built their labels from the images and not only
from the reports, and the fourth one measured what this gives with the network unchanged.

| Block | Here | Best published solutions | What it gave them, private score |
|---|---|---|---|
| Labels | soft labels from the text of the reports | a language model looks at the images, with the report as a hint | the same network went from 0.925 to 0.952 ([4th place](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/4th-place-llm-image-labels-attention-mil)) |
| Calibration of report labels | none | corrected with the 58 expert studies | 0.916 → 0.926 ([5th place](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/5th-place-solution)) |
| Network | ConvNeXt-Tiny, 4 models: 0.918 | CoAtNet-2 on report labels: 0.925–0.927 | below 0.01 (4th place) |
| Where the network looks | the central box of the knee | boxes and crops around the anatomy | three steps of 0.001–0.003 each, on validation ([1st place](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/1st-place-solution)) |
| Blend | copies of one model | six variants, 10 models | 0.952 → 0.957 (4th place) |

Why reports are weak labels: on the 58 studies the experts mark 240 findings, the reports only 154. For PF OA it is
21 against 2 ([2nd place](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/2nd-place-gold-solution-vision-llm-soft-labels-an)).
A radiologist writes down what matters for the patient, not every mild change.

## 8. What to do next, in this order

1. **Labels.** Calibrate the report labels on the 58 studies (inside the folds), then have a vision model read the
   images of the training studies. For other teams these steps were worth about +0.01 and +0.03.
2. **Switch the parts of v2 off one at a time** on two folds, to know what is worth keeping.
3. **Crops around the joint,** worth 0.001 to 0.003 per step for the winners.
4. **Different models in the blend,** not more copies of the same one.
