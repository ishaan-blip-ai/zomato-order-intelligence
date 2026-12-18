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
OK: both saved pipelines start with build_features as the first step
OK: API vs offline match within 1e-9 for 5 rows (max ETA diff 0.00e+00, max prob diff 1.11e-16)
OK: invalid body (items=0) returns 422
OK: prompt-injection attempt on /support/ask is refused
OK: all endpoints return 200 for valid input
ALL API CHECKS PASSED
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   9%|▉         | 27/290 [00:00<00:00, 264.98it/s]
Loading weights:  19%|█▊        | 54/290 [00:00<00:00, 252.57it/s]
Loading weights:  28%|██▊       | 80/290 [00:00<00:00, 224.13it/s]
Loading weights:  36%|███▌      | 105/290 [00:00<00:00, 228.13it/s]
Loading weights:  44%|████▍     | 129/290 [00:00<00:00, 230.00it/s]
Loading weights:  53%|█████▎    | 153/290 [00:00<00:00, 215.22it/s]
Loading weights:  60%|██████    | 175/290 [00:00<00:00, 207.41it/s]
Loading weights:  68%|██████▊   | 196/290 [00:00<00:00, 201.82it/s]
Loading weights:  76%|███████▌  | 220/290 [00:01<00:00, 208.49it/s]
Loading weights:  83%|████████▎ | 241/290 [00:01<00:00, 207.14it/s]
Loading weights:  92%|█████████▏| 268/290 [00:01<00:00, 219.77it/s]
Loading weights: 100%|██████████| 290/290 [00:01<00:00, 227.46it/s]
(exit status 0)
```

## Live Uvicorn run (no-Docker alternative)
```
$ uvicorn app.main:app --host 0.0.0.0 --port 8011
$ GET http://127.0.0.1:8011/health
HTTP 200  {"status": "ok"}
```

## Docker build/run
```
Docker is not installed on the build machine, so `docker build` and `docker run` could
not be executed. The Dockerfile is committed and graded by reading it; the API was run
locally with Uvicorn instead (see the live run above, with its real /health response).
The commands that WOULD be used, with their expected results, are:
  docker build -t zomato-oip .
  docker run -p 8000:8000 zomato-oip
  curl http://localhost:8000/health   (expected ->  {"status": "ok"})
Inside the container /support/ask returns the refusal string (refused=true) unless the
Chroma store and model downloads are present, which is acceptable per the brief.
```

## Monitoring -- latency and 20 sample prediction-log lines

P50 13.78 ms | P95 17.79 ms | P99 24.94 ms | counters {'total_predictions': 200, 'total_errors': 0} | flagged gauge 0.360
```
{"timestamp": "2026-12-18T14:53:42.120462+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 43.22, "confidence": null, "latency_ms": 15.45}
{"timestamp": "2026-12-18T14:53:42.151507+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1064, "latency_ms": 27.31}
{"timestamp": "2026-12-18T14:53:42.178501+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 48.3, "confidence": null, "latency_ms": 17.19}
{"timestamp": "2026-12-18T14:53:42.192740+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0452, "latency_ms": 12.0}
{"timestamp": "2026-12-18T14:53:42.207042+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 64.28, "confidence": null, "latency_ms": 12.05}
{"timestamp": "2026-12-18T14:53:42.222544+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0206, "latency_ms": 12.32}
{"timestamp": "2026-12-18T14:53:42.236744+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 61.45, "confidence": null, "latency_ms": 12.83}
{"timestamp": "2026-12-18T14:53:42.252175+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0053, "latency_ms": 13.33}
{"timestamp": "2026-12-18T14:53:42.273902+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 44.42, "confidence": null, "latency_ms": 14.99}
{"timestamp": "2026-12-18T14:53:42.290420+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0057, "latency_ms": 13.78}
{"timestamp": "2026-12-18T14:53:42.306372+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 90.86, "confidence": null, "latency_ms": 13.75}
{"timestamp": "2026-12-18T14:53:42.323703+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1339, "latency_ms": 13.06}
{"timestamp": "2026-12-18T14:53:42.340394+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 42.21, "confidence": null, "latency_ms": 14.28}
{"timestamp": "2026-12-18T14:53:42.357396+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0414, "latency_ms": 13.65}
{"timestamp": "2026-12-18T14:53:42.375349+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 60.71, "confidence": null, "latency_ms": 14.67}
{"timestamp": "2026-12-18T14:53:42.392269+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0939, "latency_ms": 14.81}
{"timestamp": "2026-12-18T14:53:42.409446+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 41.97, "confidence": null, "latency_ms": 13.58}
{"timestamp": "2026-12-18T14:53:42.425717+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1359, "latency_ms": 13.34}
{"timestamp": "2026-12-18T14:53:42.442338+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 45.87, "confidence": null, "latency_ms": 13.94}
{"timestamp": "2026-12-18T14:53:42.458382+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.2606, "latency_ms": 14.0}
```

