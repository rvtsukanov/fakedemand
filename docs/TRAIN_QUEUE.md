# Async ML training queue (Celery + Redis)

Training can run **in-process** (current behaviour: dataset from memory, thread) or **async** (dataset and model via URIs, Celery worker).

## Quick start

1. Install deps: `pip install -r requirements-train.txt`
2. Start Redis: `redis-server` (or use existing `redis://host:6379/0`)
3. Start worker: `celery -A fakedemand.tasks.train worker -Q train -l info`
4. Start API: `python factor_constructor_server.py`

## Async training flow

1. **Dataset by URI**  
   - Generate dataset with `mode: "uri"` in `/api/dataset/generate` (config: `dataset_output_uri` or env `DATASET_OUTPUT_URI_PREFIX`).  
   - Response includes `dataset_uri` (e.g. `file:///tmp/fakedemand_datasets/dataset_20240315_120000.parquet`).

2. **Submit job**  
   - `POST /api/models/train` with `dataset_uri` (and optional `model_output_uri`).  
   - Response: `202 Accepted`, `{"task_id": "<celery-id>", "status": "queued"}`.

3. **Poll status**  
   - `GET /api/models/status/<task_id>`  
   - When finished: `status: "completed"`, `model_uri`, `metrics`, etc. On failure: `status: "failed"`, `error`, `error_code`.

## Config (env)

| Variable | Default | Description |
|----------|---------|-------------|
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Redis broker |
| `CELERY_RESULT_BACKEND` | same as broker | Where to store task results |
| `DATASET_URI_ALLOWLIST` | (empty = allow all) | Comma-separated URI prefixes allowed for `dataset_uri` and `model_output_uri` |
| `MODEL_OUTPUT_URI_PREFIX` | `file:///tmp/fakedemand_models` | Default prefix for saving models |
| `DATASET_OUTPUT_URI_PREFIX` | `file:///tmp/fakedemand_datasets` | Default prefix for `mode: "uri"` dataset export |
| `TRAIN_TASK_SOFT_TIME_LIMIT` | `3600` | Soft time limit (seconds) |
| `TRAIN_TASK_TIME_LIMIT` | `3900` | Hard time limit (seconds) |

## S3

- Install `s3fs`. Use URIs like `s3://bucket/path/file.parquet`.  
- Set `DATASET_URI_ALLOWLIST=s3://your-bucket/` and `MODEL_OUTPUT_URI_PREFIX=s3://your-bucket/models`.  
- Credentials: AWS env vars or IAM role (e.g. IRSA in k8s).

## Worker (k8s / GPU)

- CPU: `celery -A fakedemand.tasks.train worker -Q train -l info`
- Separate GPU queue: add a `train_gpu` queue and route heavy jobs there; run a worker with `-Q train_gpu` on GPU nodes (with `nvidia.com/gpu` and nodeSelector).
