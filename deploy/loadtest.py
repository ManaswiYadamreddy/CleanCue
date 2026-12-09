"""Load test of the live web service (client side, over the network).

  python -m deploy.loadtest --base https://...-face-restore-gpu.us-east.modal.run --token-file token.txt \
      --page https://...-face-restore.us-east.modal.run --out_dir OUT --phases cold,warm,sweep,align

Phases (each appends raw rows to OUT/requests.csv and its results to OUT/summary.json):
  cold   stop the app's containers (modal CLI), then time: first /health request -> first HTTP answer (container up)
         -> status ok (model loaded + warmed) -> first /api/restore.png answer. Also the page app's first byte.
  warm   n sequential requests per mode (align=false), client end-to-end vs the server's own X-Total-Ms.
  sweep  faithful at several concurrency levels: throughput, latency percentiles, 429/503/error counts.
  align  full photo, align=true, both modes, via /api/restore (the JSON path the demo page uses).

The token (X-Loadtest-Token) makes the server skip its per-visitor and daily limits; it is read from a file and
never printed. Every batch records the GPU name and backends from /health, because results differ by GPU.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import glob
import json
import math
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p for p in glob.glob(str(ROOT / "deploy/server/static/examples/ffhq_*_l*.jpg"))
                  if not p.endswith("_thumb.jpg"))
FIELDS = ["phase", "label", "idx", "mode", "align", "concurrency", "file", "t_send_s", "latency_ms", "status",
          "server_total_ms", "server_model_ms", "server_align_ms", "timestep", "bytes_up", "bytes_down", "gpu",
          "error"]


# ----------------------------------------------------------------------------------------------- summary math
def percentile(xs, q: float) -> float | None:
    """Linear-interpolation percentile (numpy's default method); q in [0, 100]. None for an empty list."""
    xs = sorted(float(x) for x in xs)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(rows: list[dict]) -> dict:
    """Latency percentiles over successful (200) rows, status counts, and throughput = successes / wall time
    (first send to last completion)."""
    ok = [r for r in rows if int(r["status"]) == 200]
    lat = [float(r["latency_ms"]) for r in ok]
    srv = [float(r["server_total_ms"]) for r in ok if r.get("server_total_ms") not in (None, "")]
    counts: dict[str, int] = {}
    for r in rows:
        counts[str(r["status"])] = counts.get(str(r["status"]), 0) + 1
    out = {"n": len(rows), "n_ok": len(ok), "status_counts": counts,
           "n_429": counts.get("429", 0), "n_503": counts.get("503", 0),
           "n_error": sum(v for k, v in counts.items() if k != "200")}
    for name, xs in (("latency_ms", lat), ("server_total_ms", srv)):
        out[name] = {"p50": _r(percentile(xs, 50)), "p95": _r(percentile(xs, 95)), "p99": _r(percentile(xs, 99)),
                     "mean": _r(sum(xs) / len(xs)) if xs else None, "min": _r(min(xs) if xs else None),
                     "max": _r(max(xs) if xs else None)}
    if lat and srv and len(lat) == len(srv):
        over = [a - b for a, b in zip(lat, srv)]
        out["overhead_ms"] = {"p50": _r(percentile(over, 50)), "p95": _r(percentile(over, 95))}
    if ok:
        t0 = min(float(r["t_send_s"]) for r in rows)
        t1 = max(float(r["t_send_s"]) + float(r["latency_ms"]) / 1000 for r in rows)
        out["wall_s"] = _r(t1 - t0, 3)
        out["throughput_img_s"] = _r(len(ok) / (t1 - t0), 3) if t1 > t0 else None
    return out


def _r(x, nd: int = 1):
    return None if x is None else round(float(x), nd)


# ----------------------------------------------------------------------------------------------- client
class Client:
    def __init__(self, base: str, token: str | None, timeout: float = 300.0):
        import httpx
        self.base = base.rstrip("/")
        self.headers = {"X-Loadtest-Token": token} if token else {}
        self.http = httpx.AsyncClient(timeout=timeout, headers=self.headers,
                                      limits=httpx.Limits(max_connections=64, max_keepalive_connections=64))
        self.clock0 = time.perf_counter()
        self._files: dict[str, bytes] = {}

    def now(self) -> float:
        return time.perf_counter() - self.clock0

    def data(self, path: str) -> bytes:
        if path not in self._files:
            self._files[path] = Path(path).read_bytes()
        return self._files[path]

    async def health(self) -> tuple[int, dict]:
        r = await self.http.get(self.base + "/health")
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {}

    async def restore(self, path: str, mode: str, align: bool, endpoint: str = "png") -> dict:
        """One request; returns a row (latency is client end-to-end: upload + queue + model + download)."""
        body = self.data(path)
        url = self.base + ("/api/restore.png" if endpoint == "png" else "/api/restore")
        row = {"mode": mode, "align": align, "file": os.path.basename(path), "bytes_up": len(body)}
        t = self.now()
        row["t_send_s"] = round(t, 4)
        try:
            r = await self.http.post(url, files={"file": (os.path.basename(path), body, "image/jpeg")},
                                     data={"mode": mode, "align": str(align).lower()})
            row["latency_ms"] = round((self.now() - t) * 1000, 1)
            row["status"] = r.status_code
            row["bytes_down"] = len(r.content)
            if r.status_code == 200:
                if endpoint == "png":
                    row["server_total_ms"] = r.headers.get("x-total-ms")
                    row["timestep"] = r.headers.get("x-timestep")
                else:
                    info = r.json()["info"]
                    row.update(server_total_ms=info.get("total_ms"), server_model_ms=info.get("model_ms"),
                               server_align_ms=info.get("align_ms"), timestep=info.get("timestep"))
            else:
                row["error"] = r.text[:120].replace("\n", " ")
        except Exception as e:      # timeouts and connection errors are counted, not hidden
            row["latency_ms"] = round((self.now() - t) * 1000, 1)
            row["status"] = 0
            row["error"] = f"{type(e).__name__}: {e}"[:120]
        return row

    async def close(self):
        await self.http.aclose()


# ----------------------------------------------------------------------------------------------- phases
def stop_containers(modal_bin: str, app_name: str, wait_s: float = 15.0) -> list[str]:
    """Stop every running container of the app (GPU `web` and CPU `page`), then wait until none is listed."""
    out = subprocess.run([modal_bin, "container", "list", "--json"], capture_output=True, text=True, check=True)
    ids = [c["container_id"] for c in json.loads(out.stdout or "[]") if c.get("app_name") == app_name]
    for cid in ids:
        subprocess.run([modal_bin, "container", "stop", "-y", cid], capture_output=True, text=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        out = subprocess.run([modal_bin, "container", "list", "--json"], capture_output=True, text=True)
        if not [c for c in json.loads(out.stdout or "[]") if c.get("app_name") == app_name]:
            break
        time.sleep(3)
    time.sleep(wait_s)
    return ids


async def page_first_byte(url: str) -> dict:
    import httpx
    async with httpx.AsyncClient(timeout=120) as h:
        t = time.perf_counter()
        ttfb = None
        async with h.stream("GET", url) as r:
            async for _ in r.aiter_bytes():
                if ttfb is None:
                    ttfb = time.perf_counter() - t
            if ttfb is None:
                ttfb = time.perf_counter() - t
        return {"status": r.status_code, "ttfb_ms": round(ttfb * 1000, 1),
                "total_ms": round((time.perf_counter() - t) * 1000, 1)}


async def phase_cold(c: Client, args, rows: list) -> dict:
    res = {"runs": []}
    for k in range(args.cold_runs):
        stopped = stop_containers(args.modal_bin, args.app_name) if args.modal_bin else []
        run = {"stopped_containers": len(stopped)}
        if args.page:
            run["page_cold"] = await page_first_byte(args.page)
            run["page_warm"] = await page_first_byte(args.page)
        t0 = c.now()
        first_answer, status = None, None
        polls = 0
        while c.now() - t0 < args.cold_timeout:
            polls += 1
            try:
                status, h = await c.health()
            except Exception:
                status, h = 0, {}
            if first_answer is None and status != 0:
                first_answer = c.now() - t0
            if status == 200 and h.get("status") == "ok":
                break
            await asyncio.sleep(1.0)
        run.update(health_first_answer_s=_r(first_answer, 2), health_ok_s=_r(c.now() - t0, 2), polls=polls,
                   health=h)
        row = await c.restore(EXAMPLES[0], "faithful", False)
        row.update(phase="cold", label=f"run{k}", idx=0, concurrency=1, gpu=h.get("gpu"))
        rows.append(row)
        run["first_restore_ms"] = row["latency_ms"]
        run["first_restore_status"] = row["status"]
        run["first_restore_server_ms"] = row.get("server_total_ms")
        run["first_restore_since_first_health_s"] = _r(c.now() - t0, 2)
        run["gpu"] = h.get("gpu")
        print(f"[cold {k}] {json.dumps(run, default=str)}", flush=True)
        res["runs"].append(run)
    return res


async def _gpu(c: Client) -> dict:
    s, h = await c.health()
    return {"gpu": h.get("gpu"), "backends": h.get("backends"), "trt_profile": h.get("trt_profile"),
            "health_status": s}


async def phase_warm(c: Client, args, rows: list) -> dict:
    res = {}
    for mode in ("faithful", "realistic"):
        g = await _gpu(c)
        for i in range(2):          # discarded warm-up requests (connection setup, this mode's first call)
            await c.restore(EXAMPLES[i % len(EXAMPLES)], mode, False)
        batch = []
        for i in range(args.n_warm):
            row = await c.restore(EXAMPLES[i % len(EXAMPLES)], mode, False)
            row.update(phase="warm", label=mode, idx=i, concurrency=1, gpu=g["gpu"])
            batch.append(row)
        rows += batch
        res[mode] = {**g, "gpu_after": (await _gpu(c))["gpu"], **summarize(batch)}
        print(f"[warm {mode}] {json.dumps(res[mode], default=str)}", flush=True)
    return res


async def run_concurrent(c: Client, n: int, conc: int, mode: str, align: bool, files: list[str],
                         endpoint: str = "png") -> list[dict]:
    queue: asyncio.Queue = asyncio.Queue()
    for i in range(n):
        queue.put_nowait(i)
    out: list[dict] = []

    async def worker():
        while True:
            try:
                i = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            row = await c.restore(files[i % len(files)], mode, align, endpoint)
            row.update(idx=i, concurrency=conc)
            out.append(row)
    await asyncio.gather(*(worker() for _ in range(conc)))
    return sorted(out, key=lambda r: r["idx"])


async def phase_sweep(c: Client, args, rows: list) -> dict:
    res = {}
    await c.restore(EXAMPLES[0], "faithful", False)       # make sure the container is warm (not counted)
    for conc in args.concurrency:
        g = await _gpu(c)
        batch = await run_concurrent(c, args.n_sweep, conc, "faithful", False, EXAMPLES)
        for r in batch:
            r.update(phase="sweep", label=f"c{conc}", gpu=g["gpu"])
        rows += batch
        res[f"c{conc}"] = {"concurrency": conc, **g, "gpu_after": (await _gpu(c))["gpu"], **summarize(batch)}
        print(f"[sweep c={conc}] {json.dumps(res[f'c{conc}'], default=str)}", flush=True)
    return res


async def phase_align(c: Client, args, rows: list) -> dict:
    res = {}
    for mode in ("faithful", "realistic"):
        g = await _gpu(c)
        await c.restore(args.photo, mode, True, endpoint="json")     # warm-up, not counted
        batch = []
        for i in range(args.n_align):
            row = await c.restore(args.photo, mode, True, endpoint="json")
            row.update(phase="align", label=mode, idx=i, concurrency=1, gpu=g["gpu"])
            batch.append(row)
        rows += batch
        s = summarize(batch)
        ok = [r for r in batch if r["status"] == 200]
        for k in ("server_model_ms", "server_align_ms"):
            xs = [float(r[k]) for r in ok if r.get(k) is not None]
            s[k] = {"p50": _r(percentile(xs, 50)), "p95": _r(percentile(xs, 95))}
        s["bytes_up"] = batch[0]["bytes_up"] if batch else None
        s["bytes_down_p50"] = _r(percentile([r["bytes_down"] for r in ok], 50), 0) if ok else None
        res[mode] = {**g, **s}
        print(f"[align {mode}] {json.dumps(res[mode], default=str)}", flush=True)
    return res


PHASES = {"cold": phase_cold, "warm": phase_warm, "sweep": phase_sweep, "align": phase_align}


def append_rows(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


async def amain(args) -> dict:
    token = Path(args.token_file).read_text().strip() if args.token_file else None
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    c = Client(args.base, token)
    try:
        for name in args.phases.split(","):
            rows: list[dict] = []
            started = time.strftime("%Y-%m-%d %H:%M:%S %Z")
            res = await PHASES[name](c, args, rows)
            res["started"] = started
            res["settings"] = {k: v for k, v in vars(args).items() if k not in ("token_file",)}
            summary[name] = res
            append_rows(out / "requests.csv", rows)
            summary_path.write_text(json.dumps(summary, indent=2, default=str))
    finally:
        await c.close()
    return summary


def main(argv=None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="GPU API base URL")
    p.add_argument("--page", default="", help="page app URL (cold phase: time to first byte)")
    p.add_argument("--token-file", dest="token_file", default="")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--phases", default="warm,sweep,align")
    p.add_argument("--n_warm", type=int, default=50)
    p.add_argument("--n_sweep", type=int, default=60)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--n_align", type=int, default=20)
    p.add_argument("--photo", default=str(Path.home() / "Downloads/face_restore_test/celeba_photo_with_face.jpg"))
    p.add_argument("--cold_runs", type=int, default=1)
    p.add_argument("--cold_timeout", type=float, default=600)
    p.add_argument("--modal_bin", default="", help="modal CLI; if given, the cold phase stops the app first")
    p.add_argument("--app_name", default="face-restore")
    args = p.parse_args(argv)
    return asyncio.run(amain(args))


if __name__ == "__main__":
    main()
