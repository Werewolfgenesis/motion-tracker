FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir .

ENV MOTION_CONFIG=/app/config/analysis.yaml \
    MOTION_IN_DOCKER=1 \
    PYTHONUNBUFFERED=1
EXPOSE 8099
CMD ["python", "-m", "motion_analysis"]
