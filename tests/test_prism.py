import json
import hashlib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from prism.encode import ROOT, decode
from prism.api import app
from prism.download import verify
from prism.model import predict, load_model


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["ready"]
    assert "window.LIVE=true" in client.get("/").text


def test_input_errors(client):
    assert client.post("/api/analyze").status_code == 422
    assert client.post("/api/analyze", data={"text": "   "}).status_code == 422
    assert client.post("/api/analyze", data={"text": "z" * 601}).status_code == 422


@pytest.mark.parametrize("raw,code", [(b"wrong", 422), (b"x" * (6 * 1024**2 + 1), 413)])
def test_file_errors(client, raw, code):
    assert (
        client.post("/api/analyze", files={"image": ("x.jpg", raw)}).status_code == code
    )


@pytest.mark.parametrize("name", ["chelsea.png", "coffee.png", "rocket.jpg"])
def test_crop(name):
    assert decode((ROOT / "examples" / name).read_bytes()).shape == (224, 224, 3)


def test_caption(client):
    r = client.post("/api/analyze", data={"text": "I absolutely love this!"}).json()
    assert r["label"] == "Positive" and r["emotions"] is None
    assert r["weights"] == [1, 0] and r["scores"] == r["tone"]


def test_image(client):
    r = client.post(
        "/api/analyze",
        files={"image": ("x.png", (ROOT / "examples/chelsea.png").read_bytes())},
    ).json()
    assert r["tone"] is None and r["weights"] == [0, 1]
    assert len(r["emotions"]) == 7
    assert sum(r["emotions"].values()) == pytest.approx(1, abs=1e-5)


def test_fusion(client):
    reply = client.post(
        "/api/analyze",
        data={"text": "A perfect morning", "explain": "true"},
        files={"image": ("x.jpg", (ROOT / "examples/coffee.png").read_bytes())},
    )
    assert reply.status_code == 200
    r = reply.json()
    for vector in [r["scores"], r["weights"], *r["branches"]]:
        assert sum(vector) == pytest.approx(1, abs=1e-5)
    assert len(r["patches"]) == 16 and len(r["words"]) == 3
    assert 0 <= r["sarcasm"] <= 1 and r["conflict"]


@pytest.mark.parametrize("mask", [(True, False), (False, True), (True, True)])
def test_head(mask):
    p, s, w = predict(np.zeros(1027, dtype="float32"), load_model(), mask)
    for v in (p, s, w):
        assert v.sum() == pytest.approx(1)
    assert np.all((w[0] > 0) == mask)


def test_mask_empty():
    with pytest.raises(ValueError):
        predict(np.zeros(1027), load_model(), (False, False))


def test_metrics(client):
    r = client.get("/api/metrics").json()
    for k, v in r["models"].items():
        a = np.array(v["matrix"])
        assert a.sum() == r["counts"][2] and a.trace() / a.sum() == pytest.approx(
            v["accuracy"]
        )
        assert np.mean(v["f1"]) == pytest.approx(v["macro"])


def test_examples():
    data = json.loads((ROOT / "artifacts/demo.json").read_text())
    assert data["metrics"] == json.loads((ROOT / "artifacts/metrics.json").read_text())
    assert len(data["cases"]) == 6
    for row in data["cases"]:
        assert isinstance(row["caption"], str)
        assert len(row["both"]["patches"]) == 16
    assert "window.LIVE=false" in (ROOT / "docs/index.html").read_text(encoding="utf8")


def test_checksum(tmp_path):
    f = tmp_path / "test"
    f.write_bytes(b"ABC")
    spec = dict(bytes=3, sha256=hashlib.sha256(b"ABC").hexdigest())
    assert verify(f, spec)
    f.write_bytes(b"ABD")
    assert not verify(f, spec)
