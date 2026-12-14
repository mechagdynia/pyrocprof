FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/mechagdynia/pyrocprof"
LABEL org.opencontainers.image.description="Lightweight, zero-dependency Python wrapper & parser for AMD ROCm rocprofv3 (rocprofiler-sdk) with roctx markers and CLI"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir .

ENTRYPOINT ["pyrocprof"]
CMD ["--help"]