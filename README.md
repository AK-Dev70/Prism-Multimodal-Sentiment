# Prism · Multimodal Sentiment and Emotion Analysis

What happens when an upbeat photo accompanies a complaint? Prism compares the literal tone of an English caption with the visual signal, predicts the sentiment of the pair and shows where those signals disagree.

[Open the interactive demo](https://ak-dev70.github.io/Prism-Multimodal-Sentiment/) · [Download the project](https://github.com/AK-Dev70/Prism-Multimodal-Sentiment/archive/refs/heads/main.zip) · [View automated checks](https://github.com/AK-Dev70/Prism-Multimodal-Sentiment/actions/workflows/checks.yml)

**Project owner** · [Aniket Kumar Shaw](https://www.linkedin.com/in/aniket-kumar-shaw07/)

![Prism showing a coffee photo, a caption and an attention-based prediction](docs/studio.png)

## Try the disagreement case

1. Download and extract the project. Open [docs/index.html](docs/index.html) locally for six recorded cases. No setup or network connection is needed for this tour.
2. Pick **04 · Cold coffee**. Compare **Both**, **Text** and **Image**. The caption complains about the coffee, but the combined prediction leans positive. The **Opposite** label makes this failure visible.
3. Inspect the masked image patches and word removal scores. Open **Evaluation**, switch between macro F1 and accuracy and select any row to view its confusion matrix.
4. For your own inputs on Windows, install 64-bit Python 3.12 and double-click **Start Prism.cmd**. On macOS or Linux with Python 3.12, run `python3.12 launch.py`. The first start installs packages and downloads about 284 MB of verified encoder files. The [local studio](http://127.0.0.1:8751) and [API documentation](http://127.0.0.1:8751/docs) run on loopback. No paid API key is needed.

[Windows instructions](START_HERE.txt) · [Runbook](docs/RUNBOOK.md) · [Model card](docs/MODEL_CARD.md) · [Source notes](docs/SOURCES.md) · [Colab notebook](notebooks/Prism.ipynb)

## How it works

```mermaid
flowchart TD
  A[English caption] --> B[RoBERTa tone]
  A --> C[CLIP text encoder]
  D[Image] --> E[OpenCV center crop]
  E --> F[CLIP vision transformer]
  B --> G[Text projection]
  C --> G
  F --> H[Image projection]
  F --> K[Seven emotion prompts]
  G --> I[Masked attention]
  H --> I
  I --> J[Sentiment and sarcasm]
  K --> L[React studio]
  J --> L
  B --> L
```

- **Text** uses the frozen RoBERTa sentiment classifier for a standalone caption. The text branch of the multimodal model also receives the CLIP caption embedding.
- **Images** use a CLIP ViT-B/32 embedding. The image branch predicts sentiment and separate prompts score seven possible visual associations.
- **Fusion** learns two attention weights in PyTorch. Dropping an input during training enables masked comparisons. The exported NumPy head is checked against PyTorch. ONNX Runtime executes frozen encoders on CPU.
- **Review** highlights opposing signals, predicts a separate sarcasm score and tests sensitivity by removing words and occluding regions. No single disagreement establishes sarcasm.
- **Serving** supports interactive React predictions, FastAPI multipart requests, JSON export and local JSON Lines batches. The static demo contains real recorded outputs for three input modes per example.

## What the experiment found

The Memotion experiment retained 5,539 training, 685 validation and 680 held-out image-caption pairs after filtering. All rows below use the same test set. The masked ablations use the same trained head. Standalone caption mode uses RoBERTa directly.

| Sentiment method | Macro F1 | Accuracy |
| --- | ---: | ---: |
| Majority class | 0.253 | 61.0% |
| Text branch alone | 0.307 | 36.8% |
| Image branch alone | 0.320 | 39.0% |
| Early fusion probe | 0.295 | 35.0% |
| **Attention fusion** | **0.337** | **41.3%** |

The combined model improved macro F1 by 0.016 over its image branch. Always predicting positive produced higher accuracy, since 415 of 680 held-out examples were positive. The combined model identified just 11 of 53 negative examples. Results support studying failure cases. They do not justify automated moderation or decisions about people.

![Held-out model comparison and confusion matrix](docs/evaluation.png)

## Reproduce or extend

The [runbook](docs/RUNBOOK.md) covers downloads, extraction, duplicate filtering, training, evaluation, testing, frontend builds, Docker and optional publication. The [metrics report](artifacts/metrics.json) includes class-level F1, confusion matrices, per-epoch validation scores and fitted temperatures.

| Folder | Contents |
| --- | --- |
| prism | Model download, extraction, training, inference, explanations, API and batch scoring |
| artifacts | Trained fusion parameters, benchmark and demo predictions |
| web | Editable React interface, styles, package lock and prebuilt local UI |
| examples | Three sample images and a batch manifest |
| tests | Model, validation, API, regression and browser checks |
| docs | Static preview, screenshots, methodology, limitations and instructions |

The project excludes raw meme data, user posts, environment folders and external encoder weights. Retraining is optional. The service is intended for local experiments. The manual Pages workflow publishes only the offline HTML after a repository owner initiates it.
