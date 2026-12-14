"""Freeze genuine predictions so the demo works without Python, network access or a server."""

from .encode import ROOT, decode
from .service import Analyzer
import base64, json

CASES = [
    (
        "Coffee break",
        "coffee.png",
        "A quiet morning and the best coffee in town. I needed this.",
    ),
    (
        "Monday mood",
        "chelsea.png",
        "Absolutely thrilled to be awake at 5 AM. Just thrilled.",
    ),
    (
        "Launch day",
        "rocket.jpg",
        "We finally made it! Years of hard work and a beautiful launch.",
    ),
    (
        "Cold coffee",
        "coffee.png",
        "What a disaster. My coffee is cold and I missed my train.",
    ),
    ("New friend", "chelsea.png", "I love this little face. Best part of my day!"),
    ("Update", "rocket.jpg", "The team confirmed the launch window for Tuesday."),
]


def main():
    a = Analyzer()
    data = []
    photos = {}
    for name, file, text in CASES:
        raw = (ROOT / "examples" / file).read_bytes()
        img = decode(raw)
        photos[file] = (
            "data:image/"
            + ("png" if file.endswith("png") else "jpeg")
            + ";base64,"
            + base64.b64encode(raw).decode()
        )
        record = dict(name=name, file=file, caption=text)
        for mode, t, i in [
            ("both", text, img),
            ("text", text, None),
            ("image", "", img),
        ]:
            record[mode] = a.analyze(t, i, True)
        data.append(record)
        print(name, record["both"]["label"], record["both"]["conflict"], flush=True)
    payload = dict(
        cases=data,
        photos=photos,
        metrics=json.loads((ROOT / "artifacts/metrics.json").read_text()),
    )
    (ROOT / "artifacts/demo.json").write_text(
        json.dumps(payload, separators=(",", ":"))
    )


if __name__ == "__main__":
    main()
