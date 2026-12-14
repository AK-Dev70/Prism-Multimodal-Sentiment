"""Frozen encoders. Images are resized and cropped in RGB, without remote calls."""

import io
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError
from tokenizers import Tokenizer

ort.disable_telemetry_events()
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
EMOTIONS = ["Joy", "Sadness", "Anger", "Fear", "Disgust", "Surprise", "Neutral"]
CLASSES = ["Negative", "Neutral", "Positive"]
cv2.setNumThreads(1)


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def unit(x):
    return x / max(np.linalg.norm(x), 1e-8)


def decode(raw, training=False):
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > (40000000 if training else 12000000):
                raise ValueError("Image dimensions exceed the pixel limit.")
            if not training and im.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError("Choose a JPEG, PNG or WebP image.")
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            shape = (
                max(224, round(w * 224 / min(w, h))),
                max(224, round(h * 224 / min(w, h))),
            )
            if max(shape) > 4480:
                raise ValueError("Please crop this very wide or tall image first.")
            a = cv2.resize(np.asarray(rgb), shape, interpolation=cv2.INTER_CUBIC)
            x, y = ((k - 224) // 2 for k in shape)
            return a[y : y + 224, x : x + 224].copy()
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        cv2.error,
    ) as e:
        raise ValueError("Unable to decode the image.") from e


class Encoders:
    def __init__(self, threads=2):
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = threads
        settings.inter_op_num_threads = 1
        settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
        root = CACHE / "weights"
        self.models = {
            name: ort.InferenceSession(
                str(root / (name + ".onnx")),
                settings,
                providers=["CPUExecutionProvider"],
            )
            for name in ("clip", "tone", "vision")
        }
        self.tokens = {}
        for name, n in [("clip", 77), ("tone", 128)]:
            t = Tokenizer.from_file(str(root / (name + ".json")))
            t.enable_truncation(max_length=n)
            self.tokens[name] = t

    def text(self, text, name):
        if name == "tone":
            text = re.sub(r"https?://\S+", "http", re.sub(r"@\w+", "@user", text))
        ids = np.array([self.tokens[name].encode(text).ids], dtype=np.int64)
        data = {"input_ids": ids}
        if name == "tone":
            data["attention_mask"] = np.ones_like(ids)
        x = self.models[name].run(None, data)[0][0]
        return softmax(x) if name == "tone" else unit(x)

    def visual(self, img):
        array = (img / 255.0 - [0.48145466, 0.4578275, 0.40821073]) / [
            0.26862954,
            0.26130258,
            0.27577711,
        ]
        pixels = array.transpose(2, 0, 1)[None].astype("float32")
        return unit(self.models["vision"].run(None, {"pixel_values": pixels})[0][0])

    def features(self, text, img):
        return np.concatenate(
            [
                self.text(text, "clip") if text else np.zeros(512),
                self.visual(img) if img is not None else np.zeros(512),
                self.text(text, "tone") if text else np.zeros(3),
            ]
        ).astype("float32")

    def prompts(self):
        groups = [
            "happiness and joy",
            "sadness and sorrow",
            "anger and rage",
            "fear and anxiety",
            "disgust and revulsion",
            "surprise and amazement",
            "a neutral matter-of-fact mood",
        ]
        return np.stack(
            [
                unit(
                    np.mean(
                        [
                            self.text(pattern.format(g), "clip")
                            for pattern in [
                                "a photograph conveying {}",
                                "a scene that evokes {}",
                                "an illustration showing {}",
                            ]
                        ],
                        axis=0,
                    )
                )
                for g in groups
            ]
        )
