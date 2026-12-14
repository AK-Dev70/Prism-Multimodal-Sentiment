# Prism model card

## Intended use

Prism is an English-language research demonstration of how captions and visual context influence an automated reading of a post. It is suitable for inspecting examples and testing hypotheses. It cannot establish an author's beliefs, a person's mental state or a reliable basis for moderation. Do not use it for clinical, employment, surveillance or eligibility decisions.

## Data and split integrity

The [corrected Memotion snapshot](https://huggingface.co/datasets/mteb/MMSoc_Memotion_corrected) supplies meme images, corrected English captions and task labels. The local [manifest](../prism/sources.json) fixes all nine external files by byte length and SHA-256. Raw training examples are excluded from distribution.

| Stage | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Source rows | 5,592 | 699 | 700 |
| Nonempty pairs | 5,591 | 699 | 697 |
| Retained | 5,539 | 685 | 680 |
| Negative | 513 | 55 | 53 |
| Neutral | 1,747 | 217 | 212 |
| Positive | 3,279 | 413 | 415 |

The extractor uses corrected text, falling back to OCR text, and limits it to 600 characters. Records missing a usable text or image are excluded. Training takes priority, followed by validation and then test. A later pair is skipped when either its image bytes or its normalized caption matches an already retained pair. Normalization uses case folding and removes non-word characters. Punctuation-only captions use the original string. This removes exact collisions. Similar templates, crops, paraphrases and overlap with the frozen models' original training material can remain.

Positive and very positive are merged, as are negative and very negative. Neutral remains separate. Sarcasm is binary. Only the source category “not_sarcastic” is negative. Humor and offensiveness are not inputs. The dataset may include offensive content. Use the supplied safe examples for demonstrations.

## Training and serving

- Quantized CLIP ViT-B/32 encodes the caption and RGB image to unit-length 512-dimensional vectors. Preprocessing applies EXIF orientation and OpenCV cubic resize, center crops 224 × 224 and normalizes channels. Details outside the crop are unavailable to the model. CLIP limits text to 77 tokens.
- The separate Twitter RoBERTa classifier takes up to 128 tokens with handles and URLs normalized. Its three scores join the caption embedding. Standalone **Text** mode reports RoBERTa tone. **Text only** in the benchmark is the trained meme head with the image masked. These are distinct tasks.
- Both projections produce 48 tanh activations. A shared learned linear attention scorer produces two logits, masked before softmax. Their weighted sum feeds a five-output layer with separate sentiment and sarcasm softmaxes. Training masks text or image on roughly 15% of examples each and applies 30% dropout to the fused representation.
- Training uses seed 42, PyTorch AdamW, learning rate 0.002, weight decay 0.04, batch size 96, label smoothing 0.015 and class weights proportional to count raised to −0.94. The objective adds 0.55 times sarcasm cross-entropy to sentiment cross-entropy. The encoders stay frozen.
- Epoch 8 of 22 maximized validation sentiment macro F1 plus 0.35 times validation sarcasm macro F1. Temperature scaling minimizes validation log loss for each head on a 61-point grid from 0.5 to 5. Scores can still be poorly calibrated, especially outside this dataset or with missing inputs. Test labels were used for reporting. The same absolute tolerance of 0.000002 checks NumPy against PyTorch on each ablation and both tasks.
- The three probes use separate class-balanced logistic regressions. The prior baseline returns the training class distribution. The top label is always positive for that baseline.

## Held-out results

| True sentiment | Predicted negative | Predicted neutral | Predicted positive | Class F1 |
| --- | ---: | ---: | ---: | ---: |
| Negative | 11 | 24 | 18 | 0.129 |
| Neutral | 28 | 89 | 95 | 0.371 |
| Positive | 79 | 155 | 181 | 0.511 |

Attention fusion gave 281 correct decisions out of 680. Its macro F1 was 0.337, compared with 0.320 for masked image-only and 0.307 for masked text-only. The 0.016 improvement over the stronger branch is a point estimate from one split. No statistical significance is claimed. Majority accuracy exceeded fusion accuracy by 19.7 percentage points. The negative-class recall was just 20.8%.

Sarcasm macro F1 was 0.478 against a majority baseline of 0.436. Accuracy was 54.1% against 77.4% for the majority baseline. The model missed 224 of 526 sarcastic examples. This signal should prompt review rather than be read as proof of irony.

## Explanation boundaries

- **Opposite** means the literal caption classifier and the image-only head favor opposing polarities. **Mixed** means exactly one favors neutral. **Aligned** means their top labels match. A learned sarcasm score is shown independently.
- **Visual emotion** ranks seven prompt groups with three templates each. The system averages normalized CLIP prompt embeddings, normalizes again, takes image similarity and applies a scale of 100 before softmax. These are relative associations among chosen prompts. Memotion does not supply matching seven-way emotion ground truth. No emotion accuracy is claimed.
- **Word removal** tests the first 12 whitespace-separated tokens when at least two exist. **Image masking** replaces one of 16 patches with an approximation of CLIP's mean color. Each delta is the original winning label's score minus its score after that edit. The model recomputes its attention. A change may reflect an unnatural edit. Attention alone is not a causal explanation.
- The six sample captions are original demonstrations paired with public-domain images. These ordinary photos differ from the meme benchmark. The Cold coffee case illustrates a mistaken positive prediction despite a clearly negative caption.
