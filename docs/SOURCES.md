# Sources and distribution

## Data

- [Memotion task paper, Sharma et al., SemEval 2020](https://aclanthology.org/2020.semeval-1.99/) and [original dataset page](https://www.kaggle.com/datasets/williamscott701/memotion-dataset-7k).
- [MTEB corrected Memotion snapshot](https://huggingface.co/datasets/mteb/MMSoc_Memotion_corrected) supplies the four Parquet shards used here. The project uses this snapshot's splits. Results should not be compared directly with other split protocols.
- Review the source terms before retraining or redistribution. Meme copyright can vary by image. Raw memes, OCR text and intermediate embeddings are excluded from both ZIPs.

## Encoders

- [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) via [quantized ONNX exports](https://huggingface.co/Xenova/clip-vit-base-patch32). [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html).
- [Cardiff NLP Twitter RoBERTa sentiment](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) via [quantized ONNX export](https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest). The label order is negative, neutral, positive.
- Weights and tokenizer files are fetched separately from Hugging Face and checked against [sources.json](../prism/sources.json). The publisher terms apply to each source. The trained fusion head and metrics here are project outputs.

## Demo and interface

[scikit-image sample collection](https://scikit-image.org/docs/stable/api/skimage.data.html), [v0.24.0 image directory](https://github.com/scikit-image/scikit-image/tree/v0.24.0/skimage/data)

- Coffee photograph by Rachel Michetti, CC0.
- Chelsea the cat by Stefan van der Walt, CC0.
- Falcon 9 carrying DSCOVR by SpaceX, public domain.

React, React DOM and Scheduler use the [MIT notice](../web/THIRD_PARTY.txt). Other dependencies retain their respective terms. No affiliation or endorsement by the dataset contributors, photographers or model publishers is implied.
