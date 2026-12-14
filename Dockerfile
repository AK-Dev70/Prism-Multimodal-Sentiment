FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m -u 10001 prism && mkdir cache && chown prism cache
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY prism/ prism/
COPY artifacts/ artifacts/
COPY web/live.html web/live.html
USER prism
EXPOSE 8751
HEALTHCHECK --interval=10s --start-period=8m --timeout=5s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8751/health')"]
CMD ["sh","-c","python -m prism.download && exec python -m uvicorn prism.api:app --host 0.0.0.0 --port 8751 --no-access-log"]
