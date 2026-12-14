import re
from threading import Lock
import numpy as np
from .encode import Encoders, EMOTIONS, CLASSES, softmax
from .model import load_model, predict


class Analyzer:
    def __init__(self):
        self.enc = Encoders()
        self.model = load_model()
        self.prompts = self.enc.prompts()
        self.lock = Lock()

    def analyze(self, text="", image=None, explain=False):
        text = text.strip()
        if not text and image is None:
            raise ValueError("Add a caption or an image.")
        if len(text) > 600:
            raise ValueError("Use 600 characters or fewer.")
        with self.lock:
            return self._run(text, image, explain)

    def _run(self, text, image, explain):
        mask = (bool(text), image is not None)
        x = self.enc.features(text, image)
        p, q, w = predict(x, self.model, mask)
        literal = mask == (True, False)
        if literal:
            p = x[None, -3:]
        target = int(p[0].argmax())
        branches = []
        for i, available in enumerate(mask):
            branches.append(
                predict(x, self.model, (i == 0, i == 1))[0][0].tolist()
                if available
                else None
            )
        result = dict(
            label=CLASSES[target],
            scores=p[0].tolist(),
            sarcasm=float(q[0, 1]),
            weights=w[0].tolist(),
            branches=branches,
            tone=x[-3:].tolist() if text else None,
            emotions=None,
            conflict=None,
            patches=[],
            words=[],
            truncated=False,
        )
        if text:
            result["truncated"] = any(
                bool(t.encode(text).overflowing) for t in self.enc.tokens.values()
            )
        if image is not None:
            result["emotions"] = dict(
                zip(EMOTIONS, softmax(100 * self.prompts @ x[512:1024]).tolist())
            )
        if all(mask):
            a, b = int(np.argmax(x[-3:])), int(np.argmax(branches[1]))
            result["conflict"] = (
                "Opposite" if abs(a - b) == 2 else ("Aligned" if a == b else "Mixed")
            )
        if explain:

            def delta(v):
                return float(
                    p[0, target]
                    - (
                        v[-3:][target]
                        if literal
                        else predict(v, self.model, mask)[0][0, target]
                    )
                )

            if image is not None:
                for i in range(16):
                    r, c = divmod(i, 4)
                    hidden = image.copy()
                    hidden[56 * r : 56 * (r + 1), 56 * c : 56 * (c + 1)] = [
                        123,
                        117,
                        104,
                    ]
                    v = x.copy()
                    v[512:1024] = self.enc.visual(hidden)
                    result["patches"].append(delta(v))
            for token in list(re.finditer(r"\S+", text))[:12]:
                shorter = (text[: token.start()] + text[token.end() :]).strip()
                if not shorter:
                    break
                v = self.enc.features(shorter, None)
                v[512:1024] = x[512:1024]
                result["words"].append([token.group(), delta(v)])
        return result
