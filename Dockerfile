# CPU-only reproduction container for Baseline 2026 (`make repro`).
# Pinned Python dependencies are installed at build time; the pinned sources and
# Hugging Face inputs are fetched and hash-verified at run time by repro/run.py.
FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/song-nguyet/song-nguyet.github.io" \
      org.opencontainers.image.title="Neuralese Baseline 2026 reproduction" \
      org.opencontainers.image.description="CPU-only container that runs make repro and reproduces the three headline JKO v5.0.0 results from pinned sources."

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        fonts-dejavu-core \
        git \
        make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work

COPY repro/requirements.txt repro/requirements.txt
RUN python3 -m pip install --no-cache-dir -r repro/requirements.txt

COPY . /work

CMD ["make", "repro"]
