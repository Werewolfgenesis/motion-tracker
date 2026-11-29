# Motion analysis

Python service that reads one finished rhythmic-gymnastics recording, tracks the gymnast, estimates a whole-body 2D pose, and sends one result to a callback. Spring stays outside this repository. The product contract is in [docs.md](docs.md).

## What you need

- Docker, for the usual local run.
- Python 3.11 or newer, to download the weights and to run the tests or a native macOS process. `python3 --version` must report 3.11 or higher. On a Mac where `python3` is older, use Homebrew's `python3.12`.

The ONNX weights are about 350 MB and are not stored in git. Download them once, on the host, before the first start.

## Start with Docker

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/download_models.py
docker compose up --build
```

`download_models.py` writes `models/yolox_l.onnx` and `models/dw-ll_ucoco_384.onnx`. Compose mounts that directory into the container. The weights are not copied into the image.

When the containers are up:

| Port | Process |
| --- | --- |
| 8099 | The analysis service |
| 8090 | A development callback receiver that stands in for Spring |

Check the service:

```bash
curl -s http://localhost:8099/health
```

A healthy process returns `{"status":"ok"}`.

Submit a recording. The video URL must be `http` or `https`. The request returns immediately. The result arrives later on the callback. `local-dev` is the development key for the `local` client. Leave out `callback_url` and that client uses the configured default:

```bash
curl -s -X POST http://localhost:8099/v1/analyses \
  -H 'authorization: Bearer local-dev' \
  -H 'content-type: application/json' \
  -d '{"assessment_id":"assessment-123","analysis_id":"analysis-123","video_url":"https://example.com/routine.mp4","analysis_type":"rhythmic_gymnastics"}'
```

Another client sends its own callback. `helti-dev` may call only a host named `helti-be`. This Compose file does not start helti-be. Put both stacks on one Docker network so the analysis container can resolve that name:

```bash
curl -s -X POST http://localhost:8099/v1/analyses \
  -H 'authorization: Bearer helti-dev' \
  -H 'content-type: application/json' \
  -d '{"assessment_id":"record-123","analysis_id":"analysis-456","video_url":"https://example.com/clip.mp4","analysis_type":"rhythmic_gymnastics","callback_url":"http://helti-be/callback"}'
```

Read the status and the last callback:

```bash
curl -s http://localhost:8099/v1/analyses/analysis-123 \
  -H 'authorization: Bearer local-dev'
curl -s http://localhost:8090/last
```

Status moves from `queued` to `downloading` and `ready`, then to `running`, and then to `succeeded` or `failed`. A full routine can take several minutes. Stop the stack with Ctrl-C, or `docker compose down` from another terminal. The keys in the config file are for local development.

## Start on macOS, without Docker

Use this when you want Core ML. Core ML does not run inside the Linux container. Spring, or the development callback sink, can stay in Docker.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/download_models.py
```

Terminal 1, the callback sink:

```bash
docker compose up callback-sink
```

Terminal 2, the analysis service. The callback address in the config file is the Docker network name, so point it at the host:

```bash
MOTION__CALLBACK__URL=http://127.0.0.1:8090/callback \
MOTION__RUNTIME__PROVIDER=cpu \
python -m motion_analysis
```

For the Core ML measurement, change the provider:

```bash
MOTION__CALLBACK__URL=http://127.0.0.1:8090/callback \
MOTION__RUNTIME__PROVIDER=coreml \
python -m motion_analysis
```

The service listens on port 8099. The same `curl` commands as in the Docker section work against `localhost`.

## Time a clip

Put a short excerpt at `clips/excerpt.mp4`. The benchmark loads the models, warms up once, then prints the analysis time. The warmup keeps the Core ML compile out of the measurement.

Docker, on the CPU:

```bash
docker compose run --rm -v "$PWD/clips:/clips:ro" motion-analysis \
  python -m motion_analysis.benchmark /clips/excerpt.mp4
```

macOS, with Core ML, from the activated virtualenv:

```bash
MOTION__RUNTIME__PROVIDER=coreml python -m motion_analysis.benchmark clips/excerpt.mp4
```

For a 20-second excerpt, multiply the printed time by 6 to estimate a two-minute routine. Confirm that estimate with one full routine before choosing hardware. Leave `frame_stride` at 1 for these runs.

If Docker is much slower, repeat the native command with `MOTION__RUNTIME__PROVIDER=cpu`. That separates container overhead from Core ML.

## Change a model

Edit [config/analysis.yaml](config/analysis.yaml), then restart the process. The fields that select a model are `adapter`, `version`, `path`, and `input_size`. `version` is the string sent to Spring.

An environment variable overrides one field without a second copy of the file. The name is the YAML path in capitals, joined with `__` and prefixed with `MOTION__`:

```bash
MOTION__RUNTIME__PROVIDER=cpu
MOTION__MODELS__POSE__PATH=models/other-pose.onnx
MOTION__MODELS__POSE__VERSION=other-pose
```

`runtime.provider` accepts `cpu`, `coreml`, and `cuda`.

- `cpu` is the Docker image.
- `coreml` runs only in a Python process started directly on macOS. The container refuses it.
- `cuda` is reserved for a later Linux image. This version does not build that image.

To use another published file of the same architecture, set its `url` and `sha256` in the config and run `python scripts/download_models.py` again. A different output layout needs a new adapter name in code, not only a path change.

## Tests

With the virtualenv active:

```bash
python -m pip install -e ".[dev]"
pytest
```

The weight-file test runs only after `download_models.py` has succeeded. Until then it is skipped.

## Add labeled example clips

Use this workflow when you want to tune element thresholds from examples.

1. Put clips under `dataset/clips/`. Add both positives and negatives.
2. Add labels in `dataset/labels.yaml`.
3. Run `motion-evaluate` to measure current precision and recall.
4. Run `motion-tune` to search better `split_leap` thresholds.
5. Copy the suggested `elements.split_leap` values into `config/analysis.yaml`.

Label format:

```yaml
clips:
  - path: clips/split_leap_01.mp4
    split: tune
    elements:
      - type: split_leap
        start_ms: 400
        end_ms: 950
        reference_split_angle_deg: 175
  - path: clips/turn_03.mp4
    split: holdout
    elements: []
```

Recommendations:

- keep at least 20 positive and 20 negative clips for each element.
- reserve around 25% of clips as `holdout`.
- trim clips to one element plus about one second before and after.
- vary distance, camera angle, and gymnast.
- keep usage permission metadata for each clip.

Local commands:

```bash
python -m pip install -e ".[dev]"
motion-evaluate --manifest dataset/labels.yaml
motion-tune --manifest dataset/labels.yaml --trials 300
```

Docker command example:

```bash
docker compose run --rm \
  -v "$PWD/dataset:/dataset:ro" \
  -v "$PWD/.cache:/app/.cache" \
  motion-analysis \
  motion-evaluate --manifest /dataset/labels.yaml --cache-dir .cache/poses
```
