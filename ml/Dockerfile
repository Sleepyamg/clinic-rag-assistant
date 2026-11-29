FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 HF_HOME=/models
WORKDIR /srv

# CPU-only PyTorch: much smaller image than the default CUDA build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8001
# Models load at startup; on the very first run they are downloaded (~4.5 GB) into the hf-cache volume.
HEALTHCHECK --interval=15s --timeout=5s --start-period=1800s --retries=10 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health', timeout=4)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
