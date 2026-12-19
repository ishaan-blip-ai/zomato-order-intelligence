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
Loading weights:   0%|          | 1/290 [00:00<00:46,  6.23it/s]
Loading weights:  12%|#2        | 35/290 [00:00<00:01, 160.96it/s]
Loading weights:  22%|##2       | 65/290 [00:00<00:01, 196.81it/s]
Loading weights:  33%|###3      | 97/290 [00:00<00:00, 235.46it/s]
Loading weights:  42%|####2     | 123/290 [00:00<00:00, 240.00it/s]
Loading weights:  53%|#####3    | 155/290 [00:00<00:00, 251.92it/s]
Loading weights:  65%|######5   | 189/290 [00:00<00:00, 260.23it/s]
Loading weights:  76%|#######6  | 221/290 [00:00<00:00, 258.88it/s]
Loading weights:  87%|########6 | 251/290 [00:01<00:00, 262.33it/s]
Loading weights:  97%|#########6| 280/290 [00:01<00:00, 269.84it/s]
Loading weights: 100%|##########| 290/290 [00:01<00:00, 247.20it/s]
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

P50 6.59 ms | P95 7.31 ms | P99 7.54 ms | counters {'total_predictions': 200, 'total_errors': 0} | flagged gauge 0.360
```
{"timestamp": "2026-12-19T13:36:13.160993+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 43.22, "confidence": null, "latency_ms": 6.26}
{"timestamp": "2026-12-19T13:36:13.173373+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1064, "latency_ms": 6.68}
{"timestamp": "2026-12-19T13:36:13.181588+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 48.3, "confidence": null, "latency_ms": 6.07}
{"timestamp": "2026-12-19T13:36:13.188744+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0452, "latency_ms": 6.54}
{"timestamp": "2026-12-19T13:36:13.188744+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 64.28, "confidence": null, "latency_ms": 6.42}
{"timestamp": "2026-12-19T13:36:13.205722+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0206, "latency_ms": 6.47}
{"timestamp": "2026-12-19T13:36:13.214816+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 61.45, "confidence": null, "latency_ms": 6.88}
{"timestamp": "2026-12-19T13:36:13.222680+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0053, "latency_ms": 6.08}
{"timestamp": "2026-12-19T13:36:13.230698+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 44.42, "confidence": null, "latency_ms": 5.93}
{"timestamp": "2026-12-19T13:36:13.230698+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0057, "latency_ms": 6.23}
{"timestamp": "2026-12-19T13:36:13.246507+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 90.86, "confidence": null, "latency_ms": 6.33}
{"timestamp": "2026-12-19T13:36:13.254543+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1339, "latency_ms": 6.32}
{"timestamp": "2026-12-19T13:36:13.258200+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 42.21, "confidence": null, "latency_ms": 6.26}
{"timestamp": "2026-12-19T13:36:13.258200+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0414, "latency_ms": 6.26}
{"timestamp": "2026-12-19T13:36:13.279123+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 60.71, "confidence": null, "latency_ms": 6.7}
{"timestamp": "2026-12-19T13:36:13.287251+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0939, "latency_ms": 6.71}
{"timestamp": "2026-12-19T13:36:13.292932+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 41.97, "confidence": null, "latency_ms": 6.49}
{"timestamp": "2026-12-19T13:36:13.292932+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1359, "latency_ms": 5.92}
{"timestamp": "2026-12-19T13:36:13.311641+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 45.87, "confidence": null, "latency_ms": 7.3}
{"timestamp": "2026-12-19T13:36:13.320594+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.2606, "latency_ms": 6.71}
```

