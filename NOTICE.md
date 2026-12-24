# Sources and licences

The code in this repository is published under the [MIT licence](LICENSE). Everything below belongs to
other people. None of it is included here; the table says what was used and on what terms.

## Data

[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection), Radiological
Society of North America, 2026. The [rules](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/rules)
do not allow passing the data on. So the repository has no images, report texts, study identifiers, labels, folds or
predictions for single studies, and a test checks this. It has only code and results averaged over many studies.

## Training labels

The labels of the 4,349 studies without an expert reading were not made in this project. They combine public tables in
which language models read the reports. All of them were published on Kaggle as CC0 (public domain):

- stevenleehans, [RSNA Knee LLM Report Labels](https://www.kaggle.com/datasets/stevenleehans/rsna-knee-llm-report-labels)
- pilkwang, [RSNA Knee LLM-read report labels](https://www.kaggle.com/datasets/pilkwang/rsna-knee-llm-labels)
- one more table, by lixin73 ([GPT-5.6-Sol labels](https://www.kaggle.com/datasets/lixin73/rsna-knee-llm-report-labels-sol56))
  or by laymond ([Qwen2.5-32B weak labels](https://www.kaggle.com/datasets/laymond/rsna-knee-abnormality-qwen3-8b-weak-labels));
  which of the two is not recorded

## Pretrained weights

ImageNet weights from [timm](https://github.com/huggingface/pytorch-image-models), Apache-2.0 according to their
model cards:

| Weights | Used in |
|---|---|
| [`convnext_nano.in12k_ft_in1k`](https://huggingface.co/timm/convnext_nano.in12k_ft_in1k) | v1 |
| [`convnext_tiny.fb_in22k_ft_in1k`](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k) | v2 |
| [`eca_nfnet_l0.ra2_in1k`](https://huggingface.co/timm/eca_nfnet_l0.ra2_in1k) | v2, second backbone |

## Public models used in the blended submissions

They are part of the scores in [docs/experiments.md](docs/experiments.md#7-all-13-submissions), but not of this
repository. Licences are taken from the pages of the datasets.

| Name in the tables | Author and source | Trained with | Licence |
|---|---|---|---|
| reader | goodpjw2008, [2.5D ConvNeXt reader](https://www.kaggle.com/datasets/goodpjw2008/rsna-knee-2-5d-convnext-reader) | competition data, soft labels derived from the reports | Apache-2.0 |
| Raptor | nartaa, [weights with a public score of 0.949](https://www.kaggle.com/datasets/nartaa/rsna-knee-publication-swa-weights-20261007) | competition data and 2,399 knees of the [Osteoarthritis Initiative](https://nda.nih.gov/oai) | non-commercial use with credit, conditions on the page |
| S6 | nartaa, [S6 weights](https://www.kaggle.com/datasets/nartaa/rsna-knee-s6fall-weights); architecture by heliosli | competition data; uses an anatomy network trained on SKM-TEA | CC BY-NC 4.0 |
| public blend | Raptor and reader, mixed with the weights per finding that were published on Kaggle | see above | see above |
| fork | heliosli, [Public Ensemble](https://www.kaggle.com/code/heliosli/public-ensemble-v6-updated-dataset), copied on 17 October 2026 when its public score was 0.9586 | two Raptor models by nartaa and heliosli's own model R6 (OAI and SKM-TEA among the external data) | conditions of the parts |

## Methods

- M. Ilse, J. Tomczak, M. Welling. [Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712).
  ICML, 2018. The attention pooling of v2.
- J. A. Hanley, B. J. McNeil. [The meaning and use of the area under a receiver operating characteristic (ROC)
  curve](https://doi.org/10.1148/radiology.143.1.7063747). Radiology, 1982. Interval of a single AUC.
- C. Nadeau, Y. Bengio. [Inference for the Generalization Error](https://doi.org/10.1023/A:1024068626366). Machine
  Learning, 2003. Interval of the difference between two models on shared folds.
