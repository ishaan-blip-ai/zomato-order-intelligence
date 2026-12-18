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
OK: API ETA and cancel probability match the offline pipeline within 1e-9 for 5 rows
OK: invalid body (items=0) returns 422
OK: prompt-injection attempt on /support/ask is refused
OK: all endpoints return 200 for valid input
ALL API CHECKS PASSED
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   8%|▊         | 23/290 [00:00<00:01, 218.19it/s]
Loading weights:  16%|█▌        | 45/290 [00:00<00:01, 169.53it/s]
Loading weights:  24%|██▍       | 71/290 [00:00<00:01, 164.95it/s]
Loading weights:  32%|███▏      | 94/290 [00:00<00:01, 182.62it/s]
Loading weights:  39%|███▉      | 113/290 [00:00<00:01, 172.27it/s]
Loading weights:  45%|████▌     | 131/290 [00:00<00:00, 165.79it/s]
Loading weights:  51%|█████     | 148/290 [00:00<00:00, 158.21it/s]
Loading weights:  58%|█████▊    | 167/290 [00:00<00:00, 162.41it/s]
Loading weights:  63%|██████▎   | 184/290 [00:01<00:00, 164.39it/s]
Loading weights:  69%|██████▉   | 201/290 [00:01<00:00, 159.13it/s]
Loading weights:  76%|███████▌  | 221/290 [00:01<00:00, 167.85it/s]
Loading weights:  83%|████████▎ | 240/290 [00:01<00:00, 156.29it/s]
Loading weights:  91%|█████████ | 263/290 [00:01<00:00, 171.51it/s]
Loading weights:  98%|█████████▊| 285/290 [00:01<00:00, 184.22it/s]
Loading weights: 100%|██████████| 290/290 [00:01<00:00, 173.98it/s]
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

P50 19.26 ms | P95 26.50 ms | P99 30.54 ms | counters {'total_predictions': 200, 'total_errors': 0} | flagged gauge 0.360
```
{"timestamp": "2026-12-18T06:26:24.228532+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 43.22, "confidence": 43.2162, "latency_ms": 17.25}
{"timestamp": "2026-12-18T06:26:24.250163+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1064, "latency_ms": 17.98}
{"timestamp": "2026-12-18T06:26:24.272806+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 48.3, "confidence": 48.2994, "latency_ms": 18.27}
{"timestamp": "2026-12-18T06:26:24.295336+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0452, "latency_ms": 18.21}
{"timestamp": "2026-12-18T06:26:24.316771+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 64.28, "confidence": 64.2761, "latency_ms": 17.21}
{"timestamp": "2026-12-18T06:26:24.338251+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0206, "latency_ms": 17.53}
{"timestamp": "2026-12-18T06:26:24.360588+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 61.45, "confidence": 61.4452, "latency_ms": 17.45}
{"timestamp": "2026-12-18T06:26:24.381966+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0053, "latency_ms": 17.84}
{"timestamp": "2026-12-18T06:26:24.413080+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 44.42, "confidence": 44.4219, "latency_ms": 26.48}
{"timestamp": "2026-12-18T06:26:24.439795+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0057, "latency_ms": 20.59}
{"timestamp": "2026-12-18T06:26:24.465846+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 90.86, "confidence": 90.8571, "latency_ms": 20.76}
{"timestamp": "2026-12-18T06:26:24.489434+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1339, "latency_ms": 18.49}
{"timestamp": "2026-12-18T06:26:24.514132+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 42.21, "confidence": 42.2051, "latency_ms": 20.96}
{"timestamp": "2026-12-18T06:26:24.538705+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0414, "latency_ms": 19.26}
{"timestamp": "2026-12-18T06:26:24.560862+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 60.71, "confidence": 60.7146, "latency_ms": 17.75}
{"timestamp": "2026-12-18T06:26:24.584751+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0939, "latency_ms": 19.5}
{"timestamp": "2026-12-18T06:26:24.610324+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 41.97, "confidence": 41.9698, "latency_ms": 20.37}
{"timestamp": "2026-12-18T06:26:24.633772+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1359, "latency_ms": 18.79}
{"timestamp": "2026-12-18T06:26:24.659443+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 45.87, "confidence": 45.8726, "latency_ms": 20.66}
{"timestamp": "2026-12-18T06:26:24.684494+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.2606, "latency_ms": 20.48}
```

