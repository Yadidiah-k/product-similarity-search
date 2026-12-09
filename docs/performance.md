# Performance: optimisation, container, load tests and Kubernetes

What was measured, how, what changed because of it, and what the numbers do and do not show.

All numbers come from one Windows laptop (8 logical CPUs, 16 GB given to Docker Desktop). Docker Desktop and the kind cluster run in the same virtual machine as the load generator, and for part of the work an unrelated experiment was using the CPU. Treat every figure as an order of magnitude, not a benchmark. Where two numbers are compared, both were measured back to back in the same session.

## Summary

| Question | Answer |
|---|---|
| How long does one search take? | 17.9 ms before optimising, 2.1 ms after (median, in-process). 1.6 ms inside the container. |
| What does one 1-CPU pod serve over HTTP? | About 330 to 420 requests per second, p99 under 120 ms at 16 concurrent users. 206 to 232 before the event-loop change. |
| How much memory does a pod use? | 400 MiB idle, 425 MiB after 12,000 requests. |
| Does it scale on Kubernetes? | On a 2-worker kind cluster the autoscaler went from 3 to 15 pods and served about 1,360 requests per second with 0 failures in 204,103 requests, including a rolling restart. |
| What did the cluster find that Docker did not? | A `runAsNonRoot` failure and probe timeouts under load. Both fixed. |

## 1. Scoring optimisation (commit `aeca596`)

### Baseline and profile

Single-thread, one search at a time, 200 queries, `num_similar=10`:

| | p50 | p95 | p99 | Requests/s (one thread) |
|---|---|---|---|---|
| Original (pandas scoring) | 17.9 ms | 27.9 ms | 33.8 ms | 53 |

A profile of 140 searches put about 77% of the time in `score_candidates` and 8% in the index retrieval. The cost was not arithmetic: it was pandas overhead, about 13,000 small `Series` objects built per 200 searches, and a copy of all 30 columns of the candidate rows on every query.

### Change

`src/similarity/fast_scoring.py` turns the product table into numpy arrays once at load (integer codes for the categorical attributes, float arrays for price and weight). Rarity points, closeness, tied ranks, rank fusion, the duplicate-group filter and the gender/age filter all run on those arrays. `find_similar_products` also skips the final pandas join that only `explain_similar_products` needs. The pandas functions in `scoring.py` were kept as the reference for the equivalence check below, then removed once the experiments switched to the serving scorer (commit `4b65923`), so evaluation and serving run the same code.

| Step | p50 | p95 | p99 | Requests/s (one thread) |
|---|---|---|---|---|
| Original | 17.9 ms | 27.9 ms | 33.8 ms | 53 |
| Numpy scoring | 4.7 ms | 10.3 ms | 12.3 ms | 179 |
| And no final join | 2.1 ms | 2.7 ms | 3.2 ms | 471 |

Inside the container the same search takes 1.64 ms (0.51 ms retrieval, 1.1 ms scoring), about 590 requests per second on one thread.

### Are the results the same?

Compared on 1,000 lists (500 random products at top-10 and top-50):

- Against the pandas reference, with the same rounding applied to both: **0 mismatches**.
- Against the saved outputs of the original code: 72 of 1,000 lists differ. Top-10: 23 of 500 queries differ, average overlap 96.5%, 17 of those only in order. Top-50: 49 of 500 differ, average overlap 99.5%, 40 only in order.

The differences come from exact ties. The pandas reference sums through a nullable column, so its totals carry floating-point noise of about 1e-15, and candidates that are mathematically equal were split by that noise. The fast path rounds the attribute similarity to 10 decimals so equal candidates tie. This is a deliberate behaviour change.

## 2. The container (commits `fddb83f`, `4c7ae79`)

The image is a two-stage build on `python:3.11-slim` that runs as a non-root user and holds only the files the service loads. Run with the limits the Kubernetes manifest uses: `--cpus 1 --memory 1g --read-only --tmpfs /tmp`.

| Check | Result |
|---|---|
| Startup | healthy, 29,529 products loaded in 0.5 s |
| `GET /find_similar_products` | 200 with the right list |
| Unknown `product_id` | 404 |
| `num_similar=0`, or a missing `product_id` | 422 |
| Memory | 400 MiB idle, 425 MiB after 12,000 requests (limit 1 GiB) |
| `docker stop` | exit code 0, orderly shutdown in about 1 s |

The first start failed: `models/attribute_importance.json` was not copied into the image. It worked outside Docker because the file sits in the repository. The Dockerfile now copies it, and the memory request is set from the measured 400 to 425 MiB.

## 3. Load tests on one pod

Method: the service in a container limited to 1 CPU, `num_similar=10`, product ids drawn from a fixed random sample, so most requests are cache misses. The first runs used a Python client on the same machine. Later runs used k6 from its own container (`loadtest/run.sh`), and the service's own latency from its `/metrics`.

### First design: searches in worker threads, an in-app concurrency cap of 32

Python client:

| Concurrent users | Requests/s | p50 | p99 | Errors |
|---|---|---|---|---|
| 4 | 179 | 19 ms | 76 ms | none |
| 16 | 162 | 95 ms | 205 ms | none |
| 32 | 144 | 171 ms | 874 ms | none |
| 64 | 118 | 371 ms | 2.5 s | 30 of 3,000 returned 429 |

Throughput did not rise with concurrency; latency did. The pod sat at 101% CPU, its limit. A Python client was not the limit: k6 from its own container gave 188 to 206 requests per second on the same build.

### Finding the cause

| Experiment | Requests/s | Verdict |
|---|---|---|
| Baseline, 16 users, worker threads | 206 | |
| uvloop and httptools | 206 | no change |
| numpy and FAISS limited to 1 thread | 214 | noise, saved memory |
| Request logging off | 232 | about 8% |
| `GET /health` (framework baseline) | 1,413 | the web layer is not the limit |
| 1 user | 262 at 65% CPU | highest throughput |
| 4 users | 207 at 103% CPU | |
| 8 users | 201 at 100% CPU | |

One caller got the highest throughput and adding concurrency lowered it while the CPU stayed full. A search takes about 2 ms, and the worker threads wasted the CPU on contention for Python's interpreter lock and the container's CPU quota.

### Change: searches on the event loop (commit `1b3a35e`)

Running the search directly on the event loop, with no thread hop, measured back to back with the thread version:

| Users | Worker threads | On the event loop |
|---|---|---|
| 1 | 262 | 245 |
| 16 | 206 to 232 | 349 to 358 (p99 98 to 114 ms) |
| 64 | 118 to 201 | 348 (p99 461 ms) |

Later runs on a quieter machine measured 421 requests per second (client p99 80 ms, server-side p99 at most 5 ms), and 326 through the compose stack with Prometheus and Grafana running. The spread is machine noise.

The in-app concurrency guard and the 504 timeout were removed, because they only made sense with worker threads. Overload is handled by uvicorn's `--limit-concurrency` (answers 503) and by the autoscaler. Successful requests now log at debug level and failures at warning.

### Overload behaviour: not tuned

`UVICORN_LIMIT_CONCURRENCY=64` counts open connections. With 64 users on 64 connections, 2.8% of requests failed, and with 400 users 10.6% failed with long tail latencies. Runs with a limit of 128 gave about half the throughput, while a background experiment was using the machine, so they say little. This limit is a starting point, not a tuned value.

## 4. Prometheus and Grafana (commits `1b3a35e`, `48dd6fa`)

`/metrics` exposes request latency by route and status, requests in flight, search time, result cache hits and misses, products loaded, index load time, and process CPU and memory. `docker compose up --build` runs the service with Prometheus (four alert rules) and Grafana (nine-panel dashboard).

Checked on the compose stack with a 30 s load run: Prometheus scraped the service and loaded all four rules, reported about 298 requests per second, a server-side p99 of 8 ms, 0.86 CPU cores and 511 MB, and Grafana served the provisioned dashboard and answered a query through its datasource. The alert rules never fired, because the test load was healthy.

## 5. Kubernetes on a local kind cluster (commit `f7458ce`)

Setup: kind with one control plane and two workers, metrics-server so the autoscaler can read CPU, and k6 running as a Job inside the cluster against the Service. The manifests run 3 replicas (500m CPU request, 1 CPU limit, 512Mi request, 1Gi limit), with an autoscaler on 60% CPU from 3 to 30 pods.

### Bugs found

1. **All pods failed with `CreateContainerConfigError`.** The image ran as the user `app` by name, and Kubernetes can only check `runAsNonRoot` against a numeric user. The image now runs as user ID 10001.
2. **Probes timed out under load.** The default 1 s timeout failed (`context deadline exceeded`) for readiness and liveness. Liveness failures make Kubernetes kill busy pods, which makes overload worse. Readiness now allows 3 s and liveness 5 s.

The first load run (64 virtual users) showed both the probe failures and an unfair test: 154 requests per second in total, 0.37% failed, and no scale-up, because the cluster shared the VM's CPUs with the load generator and the pods flapped between ready and not ready.

### Result after the fixes

32 virtual users for 150 s, with `kubectl rollout restart` at about 70 s:

| Time | Autoscaler CPU (of request) | Replicas (current / desired) |
|---|---|---|
| 12 to 24 s | 0% | 3 / 3 |
| 48 s | 165% | 3 / 6 |
| 60 s | 195% | 6 / 6 |
| 72 s | 119% | 6 / 10 |
| 96 s | 79% | 10 / 10 |
| 120 s | 89% | 15 / 15 |
| 156 s | 72% | 15 / 15 |

| Result | Value |
|---|---|
| Requests | 204,103 in 150 s, about 1,360 per second |
| Failed | 0 |
| Latency | average 23 ms, median 18 ms, p95 59 ms, p99 93 ms |
| Pod restarts | 0 |

The restart under load causing no failed requests also shows that the `preStop` delay and graceful shutdown work.

## What was not tested

- Node loss, and the PodDisruptionBudget (draining a node).
- The ServiceMonitor, which needs the Prometheus operator in the cluster.
- The alert rules firing.
- A real cloud cluster. On cloud CPUs, which are usually slower than this laptop, expect lower per-pod throughput.
- Overload tuning: the connection limit and how readiness behaves when it is reached.

## Reproduce

```bash
docker build -t product-similarity:1.0.0 .
docker run -p 8000:8000 --cpus 1 --memory 1g --read-only --tmpfs /tmp product-similarity:1.0.0
bash loadtest/run.sh 16 30s
```

The kind cluster steps are in the README under Kubernetes.
