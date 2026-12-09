# Load test of the live service

Date: 2026-12-09. Client: one Mac on a home network, `python -m deploy.loadtest` (httpx, asyncio).
Server: Modal, GPU app `face-restore-gpu` (one container at most, one restore at a time behind a lock,
MAX_WAITING 8, scaledown after 60 s idle). Requests carried the load-test token, so the per-visitor and daily
limits were skipped; the queue and size limits were active. Inputs: the 10 example faces
(`deploy/server/static/examples/ffhq_*_l*.jpg`, 45 to 78 KB, 512 x 512, align=false) and one full CelebA photo
(16 KB, align=true). Warm and sweep requests use `/api/restore.png` (about 415 KB PNG back); the align phase uses
`/api/restore` (JSON with base64 images, what the demo page calls). 564 measured requests in total.

**GPU.** Modal never gave an L4 in this test: 4 cold starts gave an NVIDIA A10G three times (TensorRT exact
profile: faithful bf16, realistic fp32) and an NVIDIA A10 once (PyTorch). The L4 fp16 numbers below come from the
in-process benchmark, not from this network test.

Latency columns: "client" is end-to-end on the Mac (upload, network, queue, model, PNG encode, download);
"server" is the server's own `total_ms` (align + model + paste-back, measured inside the lock).
Round-trip time of a bare `/health` request from this client: p50 116 ms.

## Cold start

| Run | GPU | first HTTP answer | /health ok | first restore done | first restore (client / server) |
|---|---|---|---|---|---|
| 1 | A10G (TRT) | 8.0 s | 46.1 s | 46.9 s | 725 / 408 ms |
| 2 | A10G (TRT) | 22.6 s | 76.1 s | 77.4 s | 1220 / 408 ms |
| 3 | A10 (PyTorch) | 6.7 s | 31.7 s | 34.5 s | 2766 / 1659 ms |
| 4 | A10G (TRT) | 5.4 s | 41.4 s | 42.2 s | 797 / 415 ms |

Times are from the first `/health` request after all containers were stopped. "/health ok" includes loading the
weights from the Volume (`load_seconds` 15 to 28 s) and the warm-up restores. Page app (CPU): first byte 3.3 to
5.2 s when cold (4 runs), 0.13 to 0.20 s when warm.

## Warm sequential latency (align=false, n per row, ms)

| GPU / backend | mode | n | client p50 | p95 | p99 | server p50 | server p95 | overhead p50 |
|---|---|---|---|---|---|---|---|---|
| A10G / TRT exact | faithful | 50 | 532 | 614 | 622 | 203 | 204 | 330 |
| A10G / TRT exact | realistic | 50 | 585 | 636 | 675 | 243 | 244 | 342 |
| A10 / PyTorch | faithful | 30 | 613 | 656 | 779 | 252 | 254 | |
| A10 / PyTorch | realistic | 30 | 686 | 764 | 774 | 323 | 325 | |

## Concurrency sweep (faithful, align=false)

| GPU | concurrency | n | throughput (img/s) | client p50 | p95 | p99 | server p95 | 429 / 503 / errors |
|---|---|---|---|---|---|---|---|---|
| A10G | 1 | 60 | 1.80 | 547 | 615 | 656 | 204 | 0 / 0 / 0 |
| A10G | 2 | 60 | 3.21 | 602 | 733 | 887 | 207 | 0 / 0 / 0 |
| A10G | 4 | 60 | 4.57 | 825 | 1046 | 1401 | 211 | 0 / 0 / 0 |
| A10G | 8 | 60 | 4.36 | 1651 | 2740 | 3059 | 417 | 0 / 0 / 0 |
| A10 | 1 | 40 | 1.61 | 616 | 663 | 701 | 254 | 0 / 0 / 0 |
| A10 | 4 | 40 | 2.66 | 1048 | 4161 | 5512 | 1646 | 0 / 0 / 0 |
| A10 | 8 | 40 | 2.25 | 2087 | 9043 | 9345 | 1653 | 0 / 0 / 0 |

## Full photo with face detection (align=true, A10G, n=20, JSON endpoint)

| mode | client p50 | p95 | server total p50 | model p50 | align p50 |
|---|---|---|---|---|---|
| faithful | 788 | 875 | 258 | 197 | 44 |
| realistic | 816 | 884 | 297 | 235 | 44 |

## What the numbers say

With one client, about 60% of the end-to-end time is not the GPU: the server needs about 203 ms (A10G faithful),
while the client sees about 530 ms, because each request pays several network round trips (116 ms each here),
the upload, PNG encoding and a 415 KB download. Because that overhead happens outside the GPU lock, extra
concurrent clients overlap it with the next request's model time, so throughput rises from 1.8 to 4.6 images/s
and then flattens near 1 / service time (1 / 0.203 s = 4.9 images/s): there is one container and one restore at a
time, so more clients only add queueing delay (client p50 1.65 s at 8). No request was refused or failed at
concurrency up to 8 (MAX_WAITING is 8, so a 10th simultaneous request would get 503). The occasional slow server
times (about 415 ms on A10G, 1.65 s on A10 PyTorch) are always the first few requests of a new concurrency level,
one per new worker thread, and the first request after a cold start shows the same cost: the warm-up runs on a
different thread from the one that serves requests, so each new thread pays a one-time setup cost.

**Fixed after this test:** the server now runs the model load, the warm-up and every restore on one dedicated
GPU thread (`GPU_EXECUTOR` in `deploy/server/app.py`). On a fresh A10 container the first request then took
251 ms instead of 1.65 s, and six requests per mode stayed within 249 to 251 ms (faithful) and 317 to 319 ms
(realistic).

## Cost per 1,000 images

Prices from https://modal.com/pricing, read 2026-12-09: L4 $0.000206/s, A10 (A10G) $0.000275/s, CPU
$0.0000131 per physical core per second, memory $0.00000222 per GiB per second (CPU and memory are billed on top
of the GPU, at the larger of request and use). The container's CPU and memory use was not measured; the "with
CPU+mem" column assumes 1 core and 8 GiB ($0.0000309/s). The NVIDIA A10 that Modal sometimes gives is priced as
A10 here.

(a) Marginal cost at full utilisation = 1000 x seconds per image x price per second.

| case | s per image | GPU only | with CPU+mem (assumed) |
|---|---|---|---|
| A10G faithful, measured saturated throughput 4.57 img/s | 0.219 | 1000 x 0.219 x 0.000275 = $0.060 | $0.067 |
| A10G faithful, server time only | 0.203 | $0.056 | $0.062 |
| A10G realistic, server time only | 0.243 | $0.067 | $0.074 |
| A10G faithful, one sequential client (1.86 img/s) | 0.539 | $0.148 | $0.165 |
| A10 PyTorch faithful, saturated 2.66 img/s | 0.376 | $0.103 | $0.115 |
| L4 fp16 faithful, in-process p50 (not measured here) | 0.166 | 1000 x 0.166 x 0.000206 = $0.034 | $0.039 |
| L4 fp16 realistic, in-process p50 (not measured here) | 0.180 | $0.037 | $0.043 |

(b) Bursty use. Each burst of B images pays one cold start (46.1 s to /health ok, the median A10G run; this is an
upper bound for billed time, since part of it may be waiting for a machine), B x 0.219 s of work, and the 60 s
idle tail before scaledown. Billed seconds = 46.1 + B / 4.57 + 60.

| B images per burst | billed s | per burst (A10G GPU) | per 1,000 images | with CPU+mem (assumed) |
|---|---|---|---|---|
| 1 | 106.3 | $0.029 | $29.24 | $32.52 |
| 10 | 108.3 | $0.030 | $2.98 | $3.31 |
| 100 | 128.0 | $0.035 | $0.35 | $0.39 |
| 1000 | 324.8 | $0.089 | $0.09 | $0.10 |

So for a demo with occasional visitors, cost is set by cold starts and the idle tail, not by the model: one image
per burst costs about 500 times more per image than steady use.

## Not measured

- L4 over the network (Modal assigned A10G or A10 on every cold start in this test).
- Realistic mode under concurrency (the sweep used faithful only).
- Container CPU and memory use (needed for an exact CPU+memory charge).

Raw rows and summaries: `requests.csv` and `summary.json` in the scratchpad folders `cold*/`, `a10g/` and
`a10/` used for this run (not in the repo).
