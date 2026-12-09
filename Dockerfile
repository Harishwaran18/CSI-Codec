FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install CPU-only PyTorch to keep the image small.
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY docs ./docs
COPY BENCHMARK.md ./

RUN pip install --no-cache-dir ".[viz]"

ENTRYPOINT ["csicodec"]
CMD ["info"]
