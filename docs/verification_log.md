# Verification log

## Part E Task 1 — FastAPI application

The student ran these commands from the repository root in the activated Windows PowerShell environment.

~~~powershell
python -m pip install -c requirements.txt fastapi==0.136.1 starlette==1.3.1
~~~

Relevant installation completion output:

~~~text
Successfully installed fastapi-0.136.1 starlette-1.3.1
~~~

~~~powershell
$env:PYTHONPATH = "."
python -m pip check
~~~

~~~text
No broken requirements found.
~~~

~~~powershell
python tests/api_checks.py
~~~

~~~text
GET /: HTTP 200
GET /health: HTTP 200
GET /info: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
 test_index   offline_eta       api_eta  eta_difference  offline_probability  api_probability  probability_difference  flag_equal
          0 49.8088201224 49.8088201224               0       0.019326141801   0.019326141801                       0        True
          1 58.9805466517 58.9805466517               0       0.198574255867   0.198574255867                       0        True
          2 57.4867603151 57.4867603151               0      0.0112912890058  0.0112912890058       8.67361737988e-18        True
          3 37.6446155898 37.6446155898               0     0.00726487682351 0.00726487682351                       0        True
          4  58.292238002  58.292238002               0       0.526086707481   0.526086707481       2.22044604925e-16        True
Maximum absolute ETA difference: 0.0
Maximum absolute probability difference: 2.220446049250313e-16
Supplemental inclusive-threshold boundary check (controlled probability):
POST /predict/cancel-risk: HTTP 200
/predict/eta, items=0: HTTP 422
/predict/eta, unsupported weather: HTTP 422
/predict/eta, null weather: HTTP 422
/predict/eta, missing weather: HTTP 422
/predict/eta, target field: HTTP 422
/predict/cancel-risk, items=0: HTTP 422
/predict/cancel-risk, unsupported weather: HTTP 422
/predict/cancel-risk, null weather: HTTP 422
/predict/cancel-risk, missing weather: HTTP 422
/predict/cancel-risk, target field: HTTP 422
Loading weights: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████| 290/290 [00:01<00:00, 200.15it/s]
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 3678.62it/s]
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████| 105/105 [00:00<00:00, 2100.04it/s]
POST /support/ask: HTTP 200
Support outcome: generated
POST /support/ask: HTTP 200
Support outcome: input_block
Supplemental simulated missing security-classifier cache:
POST /support/ask: HTTP 200
Support outcome: resource_unavailable
Part E Task 1 API checks passed.
~~~

The command returned to the PowerShell prompt after its final success message with no traceback. A separate numerical exit code was not captured. The five-row comparison and injection test exercised the real application. The supplemental threshold-boundary and missing-cache checks used mocks.

### Working-copy model hashes

~~~powershell
Get-FileHash -Algorithm SHA256 -LiteralPath models/eta_pipeline.joblib,models/cancel_pipeline.joblib
~~~

| Artifact | Student-verified SHA-256 |
|---|---|
| models/eta_pipeline.joblib | `82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189` |
| models/cancel_pipeline.joblib | `0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0` |

## Part E Task 2 — Packaging and Docker

**Verified on Linux AMD64.** The student executed the following commands in Windows PowerShell. Opening Docker Desktop resolved the initial engine connection failure. The submission used Docker.

### Engine availability and recovery

~~~text
docker --version
Docker version 29.7.2, build a7dcaa6

docker version
Client:
 Version:           29.7.2
 API version:       1.55
 Go version:        go1.26.5
 Git commit:        a7dcaa6
 Built:             Wed Aug  5 18:31:33 2026
 OS/Arch:           windows/amd64
 Context:           desktop-linux
failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine; check if the path is correct and if the daemon is running: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
~~~

After Docker Desktop started, the server responded and confirmed the Linux architecture.

~~~text
docker version
Client:
 Version:           29.7.2
 API version:       1.55
 Go version:        go1.26.5
 Git commit:        a7dcaa6
 Built:             Wed Aug  5 18:31:33 2026
 OS/Arch:           windows/amd64
 Context:           desktop-linux

Server: Docker Desktop 4.89.0 (238018)
 Engine:
  Version:          29.7.2
  API version:      1.55 (minimum version 1.40)
  Go version:       go1.26.5
  Git commit:       6a43e3d
  Built:            Wed Aug  5 18:28:36 2026
  OS/Arch:          linux/amd64
  Experimental:     false
 containerd:
  Version:          v2.3.3
  GitCommit:        aad11006b869517fcd3009450b6f82da282e1a9b
 runc:
  Version:          1.4.3
  GitCommit:        v1.4.3-0-gbb14dabe
 docker-init:
  Version:          0.19.0
  GitCommit:        de40ad0

docker info --format '{{.OSType}}/{{.Architecture}}'
linux/x86_64
~~~

### Measured build

~~~text
docker build -t zomato-order-intelligence:local .
[+] Building 469.5s (16/16) FINISHED                                                                                                  docker:desktop-linux
 => [internal] load build definition from Dockerfile                                                                                                  0.1s
 => => transferring dockerfile: 460B                                                                                                                  0.0s
 => [internal] load metadata for docker.io/library/python:3.12-slim                                                                                   3.3s
 => [auth] library/python:pull token for registry-1.docker.io                                                                                         0.0s
 => [internal] load .dockerignore                                                                                                                     0.1s
 => => transferring context: 520B                                                                                                                     0.0s
 => [ 1/10] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                          15.9s
 => => resolve docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                             0.1s
 => => sha256:286d8c291daa64125703b22c3d009462bcae0b630eaa16ad5b934502c4917233 248B / 248B                                                            0.3s
 => => sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712 12.12MB / 12.12MB                                                      4.0s
 => => sha256:30cf67d7101c07c55eef20970bc403fbde5f8600c2c4c38b4881a2da4fffb0b6 1.29MB / 1.29MB                                                        5.0s
 => => sha256:40748add9f4f6f944f334cbfc286590d6e93f60fb06f6ee7ffa1b894080ad861 29.84MB / 29.84MB                                                     14.7s
 => => extracting sha256:40748add9f4f6f944f334cbfc286590d6e93f60fb06f6ee7ffa1b894080ad861                                                             0.5s
 => => extracting sha256:30cf67d7101c07c55eef20970bc403fbde5f8600c2c4c38b4881a2da4fffb0b6                                                             0.1s
 => => extracting sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712                                                             0.3s
 => => extracting sha256:286d8c291daa64125703b22c3d009462bcae0b630eaa16ad5b934502c4917233                                                             0.0s
 => [internal] load build context                                                                                                                     0.2s
 => => transferring context: 212.44kB                                                                                                                 0.1s
 => [ 2/10] WORKDIR /app                                                                                                                              0.3s
 => [ 3/10] COPY requirements.txt .                                                                                                                   0.1s
 => [ 4/10] RUN python -m pip install --no-cache-dir -r requirements.txt                                                                            398.8s
 => [ 5/10] COPY app/ app/                                                                                                                            0.3s
 => [ 6/10] COPY src/ src/                                                                                                                            0.1s
 => [ 7/10] COPY guardrails/ guardrails/                                                                                                               0.1s
 => [ 8/10] COPY models/ models/                                                                                                                      0.1s
 => [ 9/10] COPY data/ data/                                                                                                                          0.1s
 => [10/10] COPY prompts/ prompts/                                                                                                                    0.1s
 => exporting to image                                                                                                                               49.9s
 => => exporting layers                                                                                                                              39.5s
 => => exporting manifest sha256:13ee47ab6f00dcd866edaf29a7ceff943e12c507900c9a7ecbf7e199dece1c66                                                     0.0s
 => => exporting config sha256:2a377cb70a58f3fbb1b4a281d703ad74ca0981101b037e8aa4294846690f955c                                                       0.0s
 => => exporting attestation manifest sha256:e3b7979cdc615a9b3e84a1aee1c43ee9b0f35e5d773d1f6f28c9854f4c696b64                                         0.0s
 => => exporting manifest list sha256:3ed3a2878adcfa233a3e02b9886fc42c72ef03289c7c6837b1b8c84ee6c7752e                                                0.0s
 => => naming to docker.io/library/zomato-order-intelligence:local                                                                                    0.0s
 => => unpacking to docker.io/library/zomato-order-intelligence:local                                                                                10.2s
~~~

### Container startup, health, Linux dependencies and cleanup

The measured run omitted --rm to retain diagnostic logs. The student explicitly stopped and removed the container and retained the image. The container checks covered startup, health and the listed dependencies. Prediction parity and support requests were outside this run.

~~~text
docker images zomato-order-intelligence
                                                                                                                                       i Info →   U  In Use
IMAGE                             ID             DISK USAGE   CONTENT SIZE   EXTRA
zomato-order-intelligence:local   3ed3a2878adc       3.25GB          833MB

docker run -d --name zomato-api -p 127.0.0.1:8000:8000 zomato-order-intelligence:local
df7fde8ef87a3b9d55d649ee813c94d36758732241aa4838106c8941fe730c16

docker logs zomato-api
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)

docker ps -a --filter "name=zomato-api"
CONTAINER ID   IMAGE                             COMMAND                  CREATED          STATUS          PORTS                      NAMES
df7fde8ef87a   zomato-order-intelligence:local   "python -m uvicorn a…"   44 seconds ago   Up 43 seconds   127.0.0.1:8000->8000/tcp   zomato-api

Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
{"status":"ok"}

docker exec zomato-api python -m pip check
No broken requirements found.

docker exec zomato-api python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda)"
PyTorch: 2.15.0+cpu
CUDA build: None

docker exec zomato-api python -c "import xgboost; print('XGBoost:', xgboost.__version__)"
XGBoost: 3.4.1

docker stop zomato-api
zomato-api

docker rm zomato-api
zomato-api
~~~

The image uses Python 3.12 slim and the pinned requirements, including the PyTorch CPU index and CPU build. Building needs registry access for the base image and packages. The build context excludes the Chroma store and downloaded model weights. When these resources are missing, `/support/ask` may return `I don't have information about that. Please contact support.` with `refused=true`. Only the container health request is required for this verification.

### Reproduction procedure — check availability first

From the repository root in Windows PowerShell, run:

```powershell
docker --version
docker version
```

The first command checks the CLI. An unrecognized command means the CLI is unavailable on PATH. The second command should report both Client and Server. If only Client appears with a connection error, the engine is unreachable. Stop before building if either check fails and retain the exact error for review.

### Build and run with an accessible Linux engine

For convenient reproduction, the command below uses --rm for automatic container cleanup. Run each command after the previous one succeeds. Save the exact package and error if installation fails.

```powershell
docker build -t zomato-order-intelligence:local .
docker run --rm -d --name zomato-api -p 127.0.0.1:8000:8000 zomato-order-intelligence:local
docker logs zomato-api
```

Wait for application startup in the logs before checking the running container and calling the endpoint. The expected health response is `{"status":"ok"}`.

```powershell
docker ps --filter "name=zomato-api"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
docker stop zomato-api
```

If the container exits early, capture any available logs and the terminal error. The normal run removes stopped containers. If necessary, repeat the run command without `--rm` for diagnosis, then inspect `docker logs zomato-api` before retrying. Remove that diagnostic container with `docker rm zomato-api` once stopped and its logs saved.

### Conditional local fallback — not used for this submission

Use this path only if Docker cannot be installed or used and the reason has been established. Keep the Dockerfile and ignore rules. Record the specific blocker, whether a build was attempted, and the local health response. Linux container compatibility then remains unverified.

In the first terminal with the local environment activated:

```powershell
$env:PYTHONPATH = "."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In the second terminal after startup:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
```

Stop the local server with Ctrl+C in the first terminal.

## Part E Task 3 — Release gates

The student ran the following commands from the repository root in the activated PowerShell environment. The transcripts include each observed process status.

### Supplemental checks

All 36 fixtures passed. They exercise individual checks without evaluating the held-out models or deciding release.

~~~text
$env:PYTHONPATH = "."
python -m mlops.pipeline_gates --check-only

Model-free checks only (no release decision): PASS
  PASS | binary target
  PASS | reject third class
  PASS | reject missing label
  PASS | reject absent positive class
  PASS | missing target column
  PASS | below 5%
  PASS | exactly 5%
  PASS | constant raw
  PASS | entirely missing
  PASS | valid sparse
  PASS | wrong width
  PASS | transformed nan
  PASS | transformed inf
  PASS | constant sparse column
  PASS | exactly 30% improvement
  PASS | insufficient improvement
  PASS | zero baseline
  PASS | exactly twice prevalence
  PASS | insufficient AP
  PASS | invalid score nan
  PASS | invalid score inf
  PASS | invalid score -inf
  PASS | invalid score -0.01
  PASS | invalid score 1.01
  PASS | wrong score shape
  PASS | inclusive threshold
  PASS | reject incorrect flags [0, 2]
  PASS | reject incorrect flags [0, 0]
  PASS | reject incorrect flags [0, nan]
  PASS | reject incorrect flags [0.0, 1.0]
  PASS | reject incorrect flags [0]
  PASS | reject ETA 0
  PASS | reject ETA -1
  PASS | reject ETA nan
  PASS | reject ETA inf
  PASS | reject ETA -inf

$LASTEXITCODE
0
~~~

### Normal release verification

Both frozen pipelines met the data, performance and output requirements using the default 5% minority minimum. The pandas deprecation warning did not prevent reconciliation with the FINAL experiment record. Only the absolute path prefix has been omitted from the warning.

~~~text
python -m mlops.pipeline_gates
Trusted Lasso and LogisticRegression loaded, matching embedded counts for 240 restaurants and 9568 orders

Data quality: PASS
  PASS | train rows=9568, missing required columns=[]
  PASS | train cancelled requires both 0 and 1, missing=0, outside domain=0
  PASS | train class 0=8942, class 1=626, expected=(8942, 626)
  PASS | train missing, non-finite or non-positive ETA targets=0
  PASS | minority count=626, share=6.54264214%, required >= 5.00000000% (minimum must be in (0, 0.5])
  PASS | raw inputs=10, expected=10 in checkout order, source=['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'rider_load', 'weather', 'payment_mode', 'promo_used']
  PASS | raw constant or entirely missing features=[]
  PASS | ETA engineered columns=19, expected=19, fitted name order matches=True
  PASS | ETA engineered constant or entirely missing features=[]
  PASS | ETA transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | ETA transformed names in Part B order
  PASS | ETA after preprocessing missing=0, non-finite=0
  PASS | ETA transformed constant or entirely missing features=[]
  PASS | Cancellation engineered columns=19, expected=19, fitted name order matches=True
  PASS | Cancellation engineered constant or entirely missing features=[]
  PASS | Cancellation transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | Cancellation transformed names in Part B order
  PASS | Cancellation after preprocessing missing=0, non-finite=0
  PASS | Cancellation transformed constant or entirely missing features=[]
mlops/pipeline_gates.py:218: Pandas4Warning: The 'float_precision' argument is deprecated. Use the default float precision instead.
  log = pd.read_csv("experiments/experiment_log.csv", float_precision="round_trip")

Model performance: PASS
  PASS | test rows=2392, missing required columns=[]
  PASS | test cancelled requires both 0 and 1, missing=0, outside domain=0
  PASS | test class 0=2235, class 1=157, expected=(2235, 157)
  PASS | test missing, non-finite or non-positive ETA targets=0
  PASS | P(cancelled=1) shape=(2392,), expected=(2392,), NaN=0, infinite=0, outside [0, 1]=0
  PASS | ETA test RMSE (minutes): baseline=14.7496240852, model=5.5767681390, maximum=10.3247368596, improvement=62.19043884%, required >= 30%
  PASS | Part B ETA report expects baseline 14.749624 and Lasso 5.576768139
  PASS | FINAL Lasso RMSE=5.57676813895309, observed=5.57676813895309, tolerance=1e-10
  PASS | PR-AUC (average_precision_score)=0.3344601125, minimum=2 x 0.0656354515 = 0.1312709030
  PASS | test positives=157/2392, rate=0.0656354515, Part B cancellation report expects held-out AP 0.33446011

Prediction outputs: PASS
  PASS | ETA count=2392, shape=(2392,), expected=(2392,), min=22.23146110, max=137.31464830, non-positive=0, non-finite=0
  PASS | flags shape=(2392,), expected=(2392,), integer=True, class 0=2079, class 1=313, unexpected=0
  PASS | flags must equal valid P(cancelled=1) >= saved threshold 0.13
Release: PASS

$LASTEXITCODE
0
~~~

### Deliberate failure

The same variation checks detected constant `items` in the training copy. Blocking this candidate was the intended outcome. The dependent gates were skipped before test inference.

~~~text
python -m mlops.pipeline_gates --simulate-failure
Trusted Lasso and LogisticRegression loaded, matching embedded counts for 240 restaurants and 9568 orders
DELIBERATE FAILURE: set items=1 throughout an in-memory training copy

Data quality: FAIL
  PASS | train rows=9568, missing required columns=[]
  PASS | train cancelled requires both 0 and 1, missing=0, outside domain=0
  PASS | train class 0=8942, class 1=626, expected=(8942, 626)
  PASS | train missing, non-finite or non-positive ETA targets=0
  PASS | minority count=626, share=6.54264214%, required >= 5.00000000% (minimum must be in (0, 0.5])
  PASS | raw inputs=10, expected=10 in checkout order, source=['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'rider_load', 'weather', 'payment_mode', 'promo_used']
  FAIL | raw constant or entirely missing features=['items']
  PASS | ETA engineered columns=19, expected=19, fitted name order matches=True
  FAIL | ETA engineered constant or entirely missing features=['items']
  PASS | ETA transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | ETA transformed names in Part B order
  PASS | ETA after preprocessing missing=0, non-finite=0
  FAIL | ETA transformed constant or entirely missing features=['numeric__items']
  PASS | Cancellation engineered columns=19, expected=19, fitted name order matches=True
  FAIL | Cancellation engineered constant or entirely missing features=['items']
  PASS | Cancellation transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | Cancellation transformed names in Part B order
  PASS | Cancellation after preprocessing missing=0, non-finite=0
  FAIL | Cancellation transformed constant or entirely missing features=['numeric__items']
Model performance and Prediction outputs: SKIPPED because data quality failed
Release: BLOCKED

$LASTEXITCODE
1
~~~

### Verification summary

| Procedure | Actual outcome | Observed exit code |
|---|---|---:|
| Supplemental model-free fixtures | 36/36 checks passed | 0 |
| Normal release verification | All three gates passed; release PASS | 0 |
| Deliberate failure | Constant items detected; dependent gates skipped; release BLOCKED | 1 |

The runner reserves exit code 2 for unexpected execution failures and invalid CLI arguments. These runs did not exercise that status.

## Part E Task 4 — Structured logging and metrics

Provenance: student-provided terminal outputs, 13 December 2026.
Local repository prompt paths, user-specific Docker installation paths and the local build-dashboard link are redacted for portability. The API weight-loading progress bars are summarized. Numerical output, sample log lines and exit statuses are preserved. No inferred result is presented as a measured execution.

The student ran the commands from the repository root. The runner validated all 200 events using separate temporary storage and counters. Error fixtures were excluded from the latency population. The reviewing assistant checked exported source syntax and the 20 exported benchmark records and two container records only. All model, API, statistical and Docker runs were performed by the student.

### Environment, fixtures and benchmark

| Metric | Actual result |
|---|---|
| ETA requests | 100 |
| Cancellation-risk requests | 100 |
| Total benchmark requests | 200 |
| Successful predictions | 200 |
| Errors | 0 |
| JSON records | 200 |
| Sample JSON lines | 20 |
| Flagged cancellation requests | 16 |
| Gauge | 16.00% |
| P50 latency | 6.376600 ms |
| P95 latency | 6.847550 ms |
| P99 latency | 7.501291 ms |
| Model-free checks exit status | 0 |
| Benchmark exit status | 0 |

```text
PS> $env:PYTHONPATH = "."
PS> python --version
Python 3.12.10
PS> python -m pip check
No broken requirements found.
PS> python -m scripts.partE_monitoring --check-only
Model-free monitoring fixtures passed.
PS> $LASTEXITCODE
0
PS> python -m scripts.partE_monitoring
Separate HTTP validation, exception, exclusion and privacy checks passed.
Production default: logs/predictions.jsonl. Benchmark used separate temporary storage.
100 ETA + 100 cancellation requests, 200 successes, 0 errors, 200 records
Flagged 16/100, gauge=16.00%
Latency (ms) P50=6.376600 P95=6.847550 P99=7.501291
First 20 measured records:
{"timestamp":"2026-12-13T18:04:59.359731+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":49.80882012235955,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":22.492899995995685,"error":null}
{"timestamp":"2026-12-13T18:04:59.369730+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.019326141801023853,"confidence_kind":"positive_class_probability","latency_ms":7.496699996409006,"error":null}
{"timestamp":"2026-12-13T18:04:59.379144+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":58.98054665171463,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":7.955799999763258,"error":null}
{"timestamp":"2026-12-13T18:04:59.387132+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":1,"confidence":0.19857425586703528,"confidence_kind":"positive_class_probability","latency_ms":6.9361000059871,"error":null}
{"timestamp":"2026-12-13T18:04:59.394133+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":57.48676031513543,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":6.241299997782335,"error":null}
{"timestamp":"2026-12-13T18:04:59.401133+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.011291289005811687,"confidence_kind":"positive_class_probability","latency_ms":6.114999996498227,"error":null}
{"timestamp":"2026-12-13T18:04:59.409132+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":37.644615589781836,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":6.215899993549101,"error":null}
{"timestamp":"2026-12-13T18:04:59.416133+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.007264876823507922,"confidence_kind":"positive_class_probability","latency_ms":6.373700001859106,"error":null}
{"timestamp":"2026-12-13T18:04:59.424132+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":58.29223800201177,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":6.612099998164922,"error":null}
{"timestamp":"2026-12-13T18:04:59.431132+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":1,"confidence":0.5260867074807927,"confidence_kind":"positive_class_probability","latency_ms":5.967000004602596,"error":null}
{"timestamp":"2026-12-13T18:04:59.438133+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":50.72529940761406,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":5.935799999861047,"error":null}
{"timestamp":"2026-12-13T18:04:59.445139+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.0107325808351469,"confidence_kind":"positive_class_probability","latency_ms":6.161400000564754,"error":null}
{"timestamp":"2026-12-13T18:04:59.452133+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":77.94744602385983,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":6.074999997508712,"error":null}
{"timestamp":"2026-12-13T18:04:59.459133+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.11567827026692619,"confidence_kind":"positive_class_probability","latency_ms":6.074000004446134,"error":null}
{"timestamp":"2026-12-13T18:04:59.466132+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":37.44654220160412,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":6.4830000046640635,"error":null}
{"timestamp":"2026-12-13T18:04:59.474133+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.05063662656101009,"confidence_kind":"positive_class_probability","latency_ms":6.547900004079565,"error":null}
{"timestamp":"2026-12-13T18:04:59.481132+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":58.982393437366824,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":6.3424000109080225,"error":null}
{"timestamp":"2026-12-13T18:04:59.489132+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.0900920268644544,"confidence_kind":"positive_class_probability","latency_ms":6.500300005427562,"error":null}
{"timestamp":"2026-12-13T18:04:59.496132+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":54.457763714051524,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":6.228500002180226,"error":null}
{"timestamp":"2026-12-13T18:04:59.503148+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.04818390291704047,"confidence_kind":"positive_class_probability","latency_ms":6.746500002918765,"error":null}
PS> $LASTEXITCODE
0
```

### API regression after monitoring integration

All five parity checks and the controlled threshold boundary passed. Ten invalid checkouts returned 422. The three HTTP 200 support outcomes exercise routing and do not establish answer correctness.

```text
PS> $env:PYTHONPATH = "."
PS> python tests/api_checks.py
GET /: HTTP 200
GET /health: HTTP 200
GET /info: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
 test_index   offline_eta       api_eta  eta_difference  offline_probability  api_probability  probability_difference  flag_equal
          0 49.8088201224 49.8088201224               0       0.019326141801   0.019326141801                       0        True
          1 58.9805466517 58.9805466517               0       0.198574255867   0.198574255867                       0        True
          2 57.4867603151 57.4867603151               0      0.0112912890058  0.0112912890058       8.67361737988e-18        True
          3 37.6446155898 37.6446155898               0     0.00726487682351 0.00726487682351                       0        True
          4  58.292238002  58.292238002               0       0.526086707481   0.526086707481       2.22044604925e-16        True
Maximum absolute ETA difference: 0.0
Maximum absolute probability difference: 2.220446049250313e-16
Supplemental inclusive-threshold boundary check (controlled probability):
POST /predict/cancel-risk: HTTP 200
/predict/eta, items=0: HTTP 422
/predict/eta, unsupported weather: HTTP 422
/predict/eta, null weather: HTTP 422
/predict/eta, missing weather: HTTP 422
/predict/eta, target field: HTTP 422
/predict/cancel-risk, items=0: HTTP 422
/predict/cancel-risk, unsupported weather: HTTP 422
/predict/cancel-risk, null weather: HTTP 422
/predict/cancel-risk, missing weather: HTTP 422
/predict/cancel-risk, target field: HTTP 422
[Three local weight-loading progress bars omitted; observed completion 290/290, 103/103, 105/105.]
POST /support/ask: HTTP 200
Support outcome: generated
POST /support/ask: HTTP 200
Support outcome: input_block
Supplemental simulated missing security-classifier cache:
POST /support/ask: HTTP 200
Support outcome: resource_unavailable
Part E Task 1 API checks passed.
PS> $LASTEXITCODE
0
```

### Updated Docker image

The CLI was installed but the WSL 2 engine was stopped. The first build exited 1. Starting the per-user Docker Desktop installation restored the server without reinstalling, changing dependencies or using the fallback.

```text
=== C. INITIAL DOCKER CONNECTION FAILURE (student terminal excerpt) ===
Docker CLI was present, context desktop-linux, but docker version had no Server section.
docker build -t zomato-order-intelligence:local .
ERROR: failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine; check if the path is correct and if the daemon is running: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
$LASTEXITCODE
1
The initial run/logs/ps commands also failed because the engine was unavailable; the attempted health call could not connect. The default Program Files executable path did not exist. No Dockerfile or dependency error was established. No reinstall was needed.
```

```text
=== D. ENGINE RECOVERY AND UPDATED DOCKER BUILD/SMOKE TEST ===
PS> (Get-Command docker).Source
%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin\docker.exe
PS> Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*", "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*" -ErrorAction SilentlyContinue |
>>     Where-Object { $_.DisplayName -like "*Docker*" } |
>>     Select-Object DisplayName, DisplayVersion, InstallLocation

DisplayName    DisplayVersion InstallLocation
-----------    -------------- ---------------
Docker Desktop 4.89.0         %LOCALAPPDATA%\Programs\DockerDesktop


PS> Get-Process *docker* -ErrorAction SilentlyContinue
PS> wsl --list --verbose
  NAME              STATE           VERSION
* docker-desktop    Stopped         2
PS> Start-Process "$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe"
PS> docker version
Client:
 Version:           29.7.2
 API version:       1.55
 Go version:        go1.26.5
 Git commit:        a7dcaa6
 Built:             Wed Aug  5 18:31:33 2026
 OS/Arch:           windows/amd64
 Context:           desktop-linux

Server: Docker Desktop 4.89.0 (238018)
 Engine:
  Version:          29.7.2
  API version:      1.55 (minimum version 1.40)
  Go version:       go1.26.5
  Git commit:       6a43e3d
  Built:            Wed Aug  5 18:28:36 2026
  OS/Arch:          linux/amd64
  Experimental:     false
 containerd:
  Version:          v2.3.3
  GitCommit:        aad11006b869517fcd3009450b6f82da282e1a9b
 runc:
  Version:          1.4.3
  GitCommit:        v1.4.3-0-gbb14dabe
 docker-init:
  Version:          0.19.0
  GitCommit:        de40ad0
PS> wsl --list --verbose
  NAME              STATE           VERSION
* docker-desktop    Running         2
PS> docker build -t zomato-order-intelligence:local .
[+] Building 4.3s (17/17) FINISHED                                                                                                            docker:desktop-linux
 => [internal] load build definition from Dockerfile                                                                                                          0.0s
 => => transferring dockerfile: 505B                                                                                                                          0.0s
 => [internal] load metadata for docker.io/library/python:3.12-slim                                                                                           2.2s
 => [auth] library/python:pull token for registry-1.docker.io                                                                                                 0.0s
 => [internal] load .dockerignore                                                                                                                             0.0s
 => => transferring context: 541B                                                                                                                             0.0s
 => [ 1/11] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                                   0.1s
 => => resolve docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                                     0.0s
 => [internal] load build context                                                                                                                             0.0s
 => => transferring context: 15.87kB                                                                                                                          0.0s
 => CACHED [ 2/11] WORKDIR /app                                                                                                                               0.0s
 => CACHED [ 3/11] COPY requirements.txt .                                                                                                                    0.0s
 => CACHED [ 4/11] RUN python -m pip install --no-cache-dir -r requirements.txt                                                                               0.0s
 => [ 5/11] COPY app/ app/                                                                                                                                    0.1s
 => [ 6/11] COPY mlops/monitoring.py mlops/monitoring.py                                                                                                      0.1s
 => [ 7/11] COPY src/ src/                                                                                                                                    0.1s
 => [ 8/11] COPY guardrails/ guardrails/                                                                                                                      0.1s
 => [ 9/11] COPY models/ models/                                                                                                                              0.1s
 => [10/11] COPY data/ data/                                                                                                                                  0.1s
 => [11/11] COPY prompts/ prompts/                                                                                                                            0.1s
 => exporting to image                                                                                                                                        1.2s
 => => exporting layers                                                                                                                                       0.8s
 => => exporting manifest sha256:2ec0d854960a919b6d178a575d558998ea999e888595521e734d9db9e320744f                                                             0.0s
 => => exporting config sha256:f33d47a6b25dae7f74089d319d4d28536256b0579d0f0e2748bc3212e0723dfa                                                               0.0s
 => => exporting attestation manifest sha256:320bc8e4710375b9f9d24485b200556965cc91c27c43c762844f25344b76eec8                                                 0.0s
 => => exporting manifest list sha256:c7c67df7f8f02adb2a77304cb46e41fa537a956b08b41974eac99fad1e9f5c62                                                        0.0s
 => => naming to docker.io/library/zomato-order-intelligence:local                                                                                            0.0s
 => => unpacking to docker.io/library/zomato-order-intelligence:local                                                                                         0.2s

[Local Docker Desktop build-dashboard link omitted]
PS> $LASTEXITCODE
0
PS> docker run --rm -d --name zomato-api -p 127.0.0.1:8000:8000 zomato-order-intelligence:local
67082d87b3a8d129ff5ec9e4a828bc84145abd9e93f6905fc96aee8a56e33259
PS> docker logs zomato-api
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
PS> docker ps --filter "name=zomato-api"
CONTAINER ID   IMAGE                             COMMAND                  CREATED         STATUS         PORTS                      NAMES
67082d87b3a8   zomato-order-intelligence:local   "python -m uvicorn a…"   9 seconds ago   Up 7 seconds   127.0.0.1:8000->8000/tcp   zomato-api
PS> Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
{"status":"ok"}
PS> $body = @{
>>     restaurant_id = 1
>>     order_ts = "2026-03-01 12:00"
>>     city = "Pune"
>>     items = 2
>>     order_value_inr = 400.0
>>     distance_km = 3.5
>>     rider_load = 1
>>     weather = "clear"
>>     payment_mode = "upi"
>>     promo_used = 0
>> } | ConvertTo-Json
PS> Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/eta" -ContentType "application/json" -Body $body | ConvertTo-Json -Compress
{"eta_minutes":48.479846627694684,"model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189"}
PS> Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/cancel-risk" -ContentType "application/json" -Body $body | ConvertTo-Json -Compress
{"cancel_probability":0.01686109964128137,"flag":0,"threshold":0.13,"model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0"}
PS> docker exec zomato-api cat /app/logs/predictions.jsonl
{"timestamp":"2026-12-13T18:20:18.835067+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":48.479846627694684,"confidence":null,"confidence_kind":"unavailable_regression","latency_ms":21.00183999999672,"error":null}
{"timestamp":"2026-12-13T18:20:24.754411+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.01686109964128137,"confidence_kind":"positive_class_probability","latency_ms":10.243828000000121,"error":null}
PS> docker exec zomato-api python -m pip check
No broken requirements found.
PS> docker stop zomato-api
zomato-api
PS> docker ps -a --filter "name=zomato-api"
CONTAINER ID   IMAGE     COMMAND   CREATED   STATUS    PORTS     NAMES
PS> docker image ls zomato-order-intelligence:local
                                                                                                                                               i Info →   U  In Use
IMAGE                             ID             DISK USAGE   CONTENT SIZE   EXTRA
zomato-order-intelligence:local   c7c67df7f8f0       3.25GB          833MB
```

The updated build completed 17/17 steps in 4.3 seconds with cached dependencies. Health, both predictions, two error-free log records and pip check passed. Stopping the disposable container removed it and left the image available. The listing reports 3.25 GB disk usage and 833 MB content size. Support inference was not exercised in this image.

## Part E Task 5 — Drift detection

```text
PS> python -m mlops.drift
Fixtures and shift checks passed. Seed 42, +4 km, 414 relabelled, 598/2392 heavy rain.
| Category   |   Train |   Train share |   Test |   Test share |   Shifted |   Shifted share |
|:-----------|--------:|--------------:|-------:|-------------:|----------:|----------------:|
| clear      |    6566 |    0.68624582 |   1670 |   0.69816054 |      1353 |      0.56563545 |
| rain       |    2053 |    0.21456940 |    492 |   0.20568562 |       400 |      0.16722408 |
| heavy_rain |     756 |    0.07901338 |    184 |   0.07692308 |       598 |      0.25000000 |
| missing    |     193 |    0.02017140 |     46 |   0.01923077 |        41 |      0.01714047 |

Training versus original
| Feature         | Model input         |   Reference observed |   Actual observed |   Bins | KS                   | p                  |             PSI | Decision   |
|:----------------|:--------------------|---------------------:|------------------:|-------:|:---------------------|:-------------------|----------------:|:-----------|
| items           | Yes                 |                 9568 |              2392 |      6 | 0.008047658862876254 | 0.9996196957539176 | 0.0008927497324 | No drift   |
| order_value_inr | Yes                 |                 9568 |              2392 |     10 | 0.013273411371237458 | 0.8861135851211139 | 0.001770640674  | No drift   |
| distance_km     | Yes                 |                 9180 |              2301 |     10 | 0.014176842691299322 | 0.847073375807622  | 0.00254306951   | No drift   |
| prep_time_min   | Not a model feature |                 9282 |              2318 |     10 | 0.014360506265292339 | 0.832381302490443  | 0.002466266592  | No drift   |
| rider_load      | Yes                 |                 9287 |              2314 |      5 | 0.004768656924080175 | 0.999999999992189  | 0.0006638563412 | No drift   |
| promo_used      | Yes                 |                 9568 |              2392 |      1 | 0.008047658862876254 | 0.9996196957539176 | 0               | No drift   |
| weather         | Yes                 |                 9375 |              2346 |      4 | N/A                  | N/A                | 0.000681697856  | No drift   |

Training versus shifted
| Feature         | Model input         |   Reference observed |   Actual observed |   Bins | KS                   | p                  |             PSI | Decision          |
|:----------------|:--------------------|---------------------:|------------------:|-------:|:---------------------|:-------------------|----------------:|:------------------|
| items           | Yes                 |                 9568 |              2392 |      6 | 0.008047658862876254 | 0.9996196957539176 | 0.0008927497324 | No drift          |
| order_value_inr | Yes                 |                 9568 |              2392 |     10 | 0.013273411371237458 | 0.8861135851211139 | 0.001770640674  | No drift          |
| distance_km     | Yes                 |                 9180 |              2301 |     10 | 0.6178446143052324   | 3.41e-321          | 4.903582706     | Significant drift |
| prep_time_min   | Not a model feature |                 9282 |              2318 |     10 | 0.014360506265292339 | 0.832381302490443  | 0.002466266592  | No drift          |
| rider_load      | Yes                 |                 9287 |              2314 |      5 | 0.004768656924080175 | 0.999999999992189  | 0.0006638563412 | No drift          |
| promo_used      | Yes                 |                 9568 |              2392 |      1 | 0.008047658862876254 | 0.9996196957539176 | 0               | No drift          |
| weather         | Yes                 |                 9375 |              2351 |      4 | N/A                  | N/A                | 0.2325588043    | Significant drift |
Both drift acceptance checks passed.
PS> $LASTEXITCODE
0
```

## Part E Task 6 — Responsible AI

```text
PS> python -m mlops.responsible_ai
Privacy inventory matched 38 fields across 8 generated files.
Fairness and oversight fixtures passed.
| City      |   Orders |   Positives |   TP |   FP |   TN |   FN |   Selection |        TPR |        FPR |   Precision |
|:----------|---------:|------------:|-----:|-----:|-----:|-----:|------------:|-----------:|-----------:|------------:|
| Bengaluru |      518 |          33 |   14 |   52 |  433 |   19 |  0.12741313 | 0.42424242 | 0.10721649 |  0.21212121 |
| Delhi     |      450 |          25 |   11 |   38 |  387 |   14 |  0.10888889 | 0.44000000 | 0.08941176 |  0.22448980 |
| Hyderabad |      426 |          29 |   18 |   36 |  361 |   11 |  0.12676056 | 0.62068966 | 0.09068010 |  0.33333333 |
| Mumbai    |      525 |          29 |   18 |   69 |  427 |   11 |  0.16571429 | 0.62068966 | 0.13911290 |  0.20689655 |
| Pune      |      473 |          41 |   20 |   37 |  395 |   21 |  0.12050740 | 0.48780488 | 0.08564815 |  0.35087719 |
|   Demographic parity difference |   Equal opportunity difference |   Selection ratio | Ratio below 0.80   |
|--------------------------------:|-------------------------------:|------------------:|:-------------------|
|                      0.05682540 |                     0.19644723 |        0.65708812 | True               |
| Interval     | Action       |   Orders |     Per 1000 |   Positives |       Rate |   Error INR |   Error INR/1000 |
|:-------------|:-------------|---------:|-------------:|------------:|-----------:|------------:|-----------------:|
| [0, 0.13)    | No action    |     2079 | 869.14715719 |          76 | 0.03655604 |        9120 |    3812.70903010 |
| [0.13, 0.20) | Confirmation |      152 |  63.54515050 |          22 | 0.14473684 |        1950 |     815.21739130 |
| [0.20, 1]    | Human call   |      161 |  67.30769231 |          59 | 0.36645963 |        1530 |     639.63210702 |
Reconciled 2392 orders, 157 positives, 313 flags and INR 12600 binary error cost.
PS> $LASTEXITCODE
0
```

The numerical checks passed. The selection ratio triggered the disparity screen and requires investigation.

## Part E Task 7 — Version control and reproduction

At main checkpoint `8df6157`, review of `git log main --format="%as|%s"` found 42 meaningful commits across 11 qualifying author dates (3–13 December 2026). The shortest subject had six words. This meets the 12-commit, eight-day and five-word minima. Final commits, remote publication and the [fresh-clone audit](../README.md) remain pending.
