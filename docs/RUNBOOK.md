# Prism runbook

## Local studio

Extract the ZIP into a writable directory and open a terminal in the folder containing launch.py. The Windows starter uses 64-bit Python 3.12. Linux and macOS can run `python3.12 launch.py`. The launcher makes a local .venv and verifies each downloaded file at startup. Use `python launch.py --install-only` to prepare it without serving. Python examples below assume an activated environment. On Windows you can substitute `.venv\Scripts\python.exe` for python. On Linux use `.venv/bin/python`.

After installation, run `python -m uvicorn prism.api:app --host 127.0.0.1 --port 8751`. The homepage uses recorded examples initially. Press **Analyze input** to compute a fresh prediction. The React UI never needs a JavaScript build for ordinary use.

| Endpoint | Method | Use |
| --- | --- | --- |
| /health | GET | Verify that the encoders and trained head have loaded |
| /api/metrics | GET | Get benchmark JSON |
| /api/analyze | POST | Send text, image or both as multipart form data |
| /docs | GET | Open interactive API documentation |

Try this in a second PowerShell window at the project root.

```powershell
curl.exe -F "text=My coffee is cold and I missed the train." -F "image=@examples/coffee.png" -F "explain=true" http://127.0.0.1:8751/api/analyze
.venv\Scripts\python.exe -m prism.batch examples/posts.jsonl results.jsonl
```

Use a new output path for every batch. Each line may have a caption string, an image filename relative to the manifest's folder, or both. Keep images within that folder. Output includes a line number and scores or an error type. Images should be JPEG, PNG or WebP, up to 6 MiB and 12 megapixels. Crop extreme aspect ratios. Enter up to 600 characters in English. No OCR service is included.

The score order is negative, neutral, positive. Branch order is text, image. The optional explain flag adds up to 12 word deletions and 16 image patches, so responses take longer. The studio does not save an analysis history. Multipart uploads can use temporary disk files. Exported JSON contains your caption. Keep personal data out of examples and public commits. The server is single-user with no authentication. Do not expose it on a public network.

## Training

Use a fresh copy to avoid replacing the bundled head. The training extras are separate from normal inference. Allow several GB for development dependencies, frozen encoders, approximately 738 MB of dataset downloads and feature caches. Review [source terms](SOURCES.md) first. These PowerShell commands run from the project root.

```powershell
py -3.12 -m venv .ml
.ml\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.ml\Scripts\python.exe -m pip install -r requirements-train.txt
.ml\Scripts\python.exe -m prism.download --data
.ml\Scripts\python.exe -m prism.check_tokens
.ml\Scripts\python.exe -m prism.extract
.ml\Scripts\python.exe -m prism.train
.ml\Scripts\python.exe -m prism.demo
.ml\Scripts\python.exe -m prism.build
.ml\Scripts\python.exe -m pytest -q
```

On Linux CPU use python3.12 and .ml/bin/python. The optional tokenizer check compares the lightweight serving tokenizers against Hugging Face Transformers. Set `$env:PRISM_WORKERS="2"` for lower memory usage before extracting. The CPU encoder may take several minutes or longer. Four feature shards are cached as NPZ files. Move the cached NPZ files out of cache before rerunning extraction with changed preprocessing or encoders. Training saves a head and metrics, demo regeneration runs 18 scenarios and build embeds them in both interfaces. The notebook follows this flow in a separate Colab environment. It requires you to upload the project ZIP only if you choose to use Colab.

Model downloads use SHA-256 checks. A mismatch can mean a changed upstream export or network problem. Check the manifest against the source and restore a known matching revision. Never silently accept new weights against an old head. To roll back, stop the application and re-extract the original archive into a new directory.

## Frontend, tests and Docker

To edit the interface, change web/app.jsx or web/style.css. With Node.js and npm installed, run `npm ci` and `npm run build` inside web. Return to the project root and run `python -m prism.build`. The prebuilt bundle is included.

To run the API and model tests independently, install requirements-dev.txt, run `python -m prism.download` and run `python -m pytest -q`. The optional runtime-linux.lock file captures the clean Linux test environment. With the server running on port 8751, use a separate terminal to run the optional browser checks.

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```

For a local Docker alternative, stop anything using port 8751. Run `docker compose up --build` and wait for the health check. Model files persist in a named volume. Stop with Ctrl+C and run `docker compose down`. Docker is optional.

## Publication after review

The ZIP contains no Git credentials or remote configuration. The GitHub Actions checks workflow tests Windows and Linux, then builds the container. For a static demo, choose GitHub Actions as the repository's Pages source and manually dispatch **Publish Prism preview** from main. It copies only docs/index.html. The static page does not accept new uploads. Updating the model requires rebuilding the demo and manually republishing it. No external service is needed for local use.
