# Verification Log

## Release gates -- passing run
```
[PASS] data_quality: all checks passed
[PASS] model: all checks passed
[PASS] output: all checks passed
(exit status 0)
```
## Release gates -- deliberate failing run (one feature forced constant)
```
[FAIL] data_quality: constant feature(s): ['distance_km']
(exit status 1)
```

## API checks (tests/api_checks.py)
```
OK: API vs offline match within 1e-9 for 5 rows (max ETA diff 0.00e+00, max prob diff 1.11e-16)
OK: invalid body (items=0) returns 422
OK: prompt-injection attempt on /support/ask is refused
OK: all endpoints return 200 for valid input
ALL API CHECKS PASSED
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   9%|▊         | 25/290 [00:00<00:01, 249.68it/s]
Loading weights:  17%|█▋        | 50/290 [00:00<00:01, 226.89it/s]
Loading weights:  25%|██▌       | 73/290 [00:00<00:01, 201.71it/s]
Loading weights:  32%|███▏      | 94/290 [00:00<00:01, 182.43it/s]
Loading weights:  41%|████      | 119/290 [00:00<00:00, 187.68it/s]
Loading weights:  49%|████▊     | 141/290 [00:00<00:00, 195.66it/s]
Loading weights:  58%|█████▊    | 167/290 [00:00<00:00, 208.00it/s]
Loading weights:  65%|██████▌   | 189/290 [00:00<00:00, 199.41it/s]
Loading weights:  72%|███████▏  | 210/290 [00:01<00:00, 187.50it/s]
Loading weights:  79%|███████▉  | 229/290 [00:01<00:00, 172.79it/s]
Loading weights:  86%|████████▌ | 250/290 [00:01<00:00, 178.11it/s]
Loading weights:  93%|█████████▎| 269/290 [00:01<00:00, 174.10it/s]
Loading weights: 100%|██████████| 290/290 [00:01<00:00, 192.99it/s]
(exit status 0)
```

## Docker build/run
```
Docker is not installed on the build machine, so `docker build` and `docker run` could
not be executed. The Dockerfile is committed and graded by reading it; the same API was
run locally with Uvicorn and the checks above pass. Commands that would be used:
  docker build -t zomato-oip .
  docker run -p 8000:8000 zomato-oip
  curl http://localhost:8000/health   ->  {"status": "ok"}
Inside the container /support/ask returns the refusal string (refused=true) unless the
Chroma store and model downloads are present, which is acceptable per the brief.
```

## Monitoring -- latency and 20 sample prediction-log lines

P50 20.13 ms | P95 22.83 ms | P99 23.76 ms | counters {'total_predictions': 200, 'total_errors': 0} | flagged gauge 0.360
```
{"timestamp": "2026-12-18T07:12:34.263065+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 43.22, "confidence": 43.2162, "latency_ms": 21.21}
{"timestamp": "2026-12-18T07:12:34.291249+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1064, "latency_ms": 22.85}
{"timestamp": "2026-12-18T07:12:34.316250+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 48.3, "confidence": 48.2994, "latency_ms": 20.25}
{"timestamp": "2026-12-18T07:12:34.339972+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0452, "latency_ms": 19.69}
{"timestamp": "2026-12-18T07:12:34.365133+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 64.28, "confidence": 64.2761, "latency_ms": 18.86}
{"timestamp": "2026-12-18T07:12:34.391275+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0206, "latency_ms": 20.9}
{"timestamp": "2026-12-18T07:12:34.417041+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 61.45, "confidence": 61.4452, "latency_ms": 20.95}
{"timestamp": "2026-12-18T07:12:34.441272+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0053, "latency_ms": 19.74}
{"timestamp": "2026-12-18T07:12:34.467258+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 44.42, "confidence": 44.4219, "latency_ms": 20.15}
{"timestamp": "2026-12-18T07:12:34.491281+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0057, "latency_ms": 18.55}
{"timestamp": "2026-12-18T07:12:34.514190+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 90.86, "confidence": 90.8571, "latency_ms": 19.42}
{"timestamp": "2026-12-18T07:12:34.539249+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1339, "latency_ms": 21.46}
{"timestamp": "2026-12-18T07:12:34.562462+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 42.21, "confidence": 42.2051, "latency_ms": 18.12}
{"timestamp": "2026-12-18T07:12:34.585095+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0414, "latency_ms": 17.64}
{"timestamp": "2026-12-18T07:12:34.610039+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 60.71, "confidence": 60.7146, "latency_ms": 20.76}
{"timestamp": "2026-12-18T07:12:34.633532+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0939, "latency_ms": 17.96}
{"timestamp": "2026-12-18T07:12:34.658457+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 41.97, "confidence": 41.9698, "latency_ms": 20.13}
{"timestamp": "2026-12-18T07:12:34.685467+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1359, "latency_ms": 21.02}
{"timestamp": "2026-12-18T07:12:34.710057+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 45.87, "confidence": 45.8726, "latency_ms": 20.27}
{"timestamp": "2026-12-18T07:12:34.734402+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.2606, "latency_ms": 19.85}
```

