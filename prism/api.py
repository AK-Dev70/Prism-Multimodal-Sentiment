"""Local FastAPI application. Inputs and predictions are held in memory only."""

from contextlib import asynccontextmanager
import json
from fastapi import FastAPI, HTTPException, UploadFile, Form
from fastapi.responses import FileResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from .encode import ROOT, decode
from .service import Analyzer


@asynccontextmanager
async def lifespan(app):
    app.state.analyzer = Analyzer()
    yield


app = FastAPI(title="Prism", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "web/live.html")


@app.get("/health")
def health():
    return {"ready": hasattr(app.state, "analyzer"), "engine": "ONNX CPU + NumPy"}


@app.get("/api/metrics")
def metrics():
    return json.loads((ROOT / "artifacts/metrics.json").read_text())


@app.post("/api/analyze")
def analyze(
    text: str = Form("", max_length=600),
    image: UploadFile | None = None,
    explain: bool = Form(False),
):
    try:
        img = None
        if image is not None:
            data = image.file.read(6 * 1024 * 1024 + 1)
            if len(data) > 6 * 1024 * 1024:
                raise HTTPException(413, "Keep images under 6 MiB.")
            img = decode(data)
        return app.state.analyzer.analyze(text, img, explain)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
