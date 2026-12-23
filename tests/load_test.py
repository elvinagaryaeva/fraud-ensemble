#!/usr/bin/env python3
"""Нагрузочный тест OIP-сервиса fraud-ensemble с мониторингом контейнера.

Пример:
    python tests/load_test.py --monitor-container fraud-inference \
        --report docs/load_c30.json -c 30 -z 30
"""

import argparse
import asyncio
import json
import statistics
import subprocess
import time
from pathlib import Path

import aiohttp

SIZE_UNITS = [
    ("TiB", 1024.0 * 1024.0),
    ("GiB", 1024.0),
    ("MiB", 1.0),
    ("KiB", 1.0 / 1024.0),
    ("B", 1.0 / (1024.0 * 1024.0)),
]

def parse_size(s: str) -> float:
    s = s.strip()
    for unit, mult in SIZE_UNITS:   # TiB -> GiB -> MiB -> KiB -> B
        if s.endswith(unit):
            return float(s[:-len(unit)]) * mult
    raise ValueError(f"cannot parse size: {s!r}")


def percentile(sorted_values, p):
    if not sorted_values:
        return 0.0
    idx = min(int(len(sorted_values) * p / 100.0), len(sorted_values) - 1)
    return sorted_values[idx]


async def sample_docker_stats(container: str):
    fmt = "{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}|{{.PIDs}}"
    try:
        proc = await asyncio.to_thread(
            subprocess.run,
            ["docker", "stats", container, "--no-stream", "--format", fmt],
            capture_output=True, text=True, timeout=10,
        )
    except Exception as e:
        return {"error": str(e)}
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or f"rc={proc.returncode}"}
    line = proc.stdout.strip()
    if not line:
        return {"error": "empty output"}
    try:
        cpu_s, mem_usage_s, mem_perc_s, pids_s = line.split("|")
        cpu = float(cpu_s.rstrip("%"))
        mem_used_s, mem_limit_s = [x.strip() for x in mem_usage_s.split("/")]
        return {
            "ts": time.time(),
            "cpu_percent": cpu,
            "mem_used_mib": parse_size(mem_used_s),
            "mem_limit_mib": parse_size(mem_limit_s),
            "mem_percent": float(mem_perc_s.rstrip("%")),
            "pids": int(pids_s),
        }
    except Exception as e:
        return {"error": f"parse: {e}; line={line!r}"}


async def monitor_loop(container, interval, samples, stop_event):
    while not stop_event.is_set():
        samples.append(await sample_docker_stats(container))
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


async def container_restart_count(container: str):
    try:
        proc = await asyncio.to_thread(
            subprocess.run,
            ["docker", "inspect", "--format", "{{.RestartCount}}", container],
            capture_output=True, text=True, timeout=5,
        )
        if proc.returncode == 0:
            return int(proc.stdout.strip() or 0)
    except Exception:
        pass
    return None


async def worker(session, url, body, headers, deadline, latencies, status_counts):
    while time.perf_counter() < deadline:
        t0 = time.perf_counter()
        try:
            async with session.post(url, data=body, headers=headers) as resp:
                await resp.read()
                status_counts[resp.status] = status_counts.get(resp.status, 0) + 1
        except Exception:
            status_counts["error"] = status_counts.get("error", 0) + 1
        latencies.append((time.perf_counter() - t0) * 1000.0)


def summarize_container(samples, idle_threshold=10.0):
    """idle_threshold: сэмплы с CPU ниже этого % считаются граничными (idle)."""
    ok = [s for s in samples if "error" not in s]
    active = [s for s in ok if s["cpu_percent"] >= idle_threshold]
    idle = [s for s in ok if s["cpu_percent"] < idle_threshold]

    # если активных нет (очень лёгкий тест) — fallback на все ok
    if not active:
        active = ok
        idle = []

    if not active:
        return {
            "samples_total": len(ok),
            "samples_active": 0,
            "samples_idle_boundary": len(ok),
            "errors": len(samples) - len(ok),
            "error_details": [s for s in samples if "error" in s][:3],
        }

    cpus = sorted(s["cpu_percent"] for s in active)
    mems = sorted(s["mem_used_mib"] for s in active)
    memp = sorted(s["mem_percent"] for s in active)
    pids = sorted(s["pids"] for s in active)

    return {
        "samples_total": len(ok),
        "samples_active": len(active),
        "samples_idle_boundary": len(idle),
        "errors": len(samples) - len(ok),
        "cpu_percent": {
            "min": round(cpus[0], 2),
            "max": round(cpus[-1], 2),
            "avg": round(sum(cpus) / len(cpus), 2),
            "p95": round(percentile(cpus, 95), 2),
        },
        "mem_used_mib": {
            "min": round(mems[0], 2),
            "max": round(mems[-1], 2),
            "avg": round(sum(mems) / len(mems), 2),
        },
        "mem_percent": {"max": round(memp[-1], 2)},
        "pids": {"min": pids[0], "max": pids[-1]},
    }


async def run(args):
    body = Path(args.request).read_bytes()
    headers = {"Content-Type": "application/json"}

    connector = aiohttp.TCPConnector(limit=args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout)

    latencies = []
    status_counts = {}
    samples = []
    stop_event = asyncio.Event()
    monitor_task = None

    restarts_before = None
    if args.monitor_container:
        restarts_before = await container_restart_count(args.monitor_container)
        monitor_task = asyncio.create_task(
            monitor_loop(args.monitor_container, args.interval, samples, stop_event)
        )

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        deadline = time.perf_counter() + args.duration
        tasks = [
            asyncio.create_task(
                worker(session, args.url, body, headers, deadline, latencies, status_counts)
            )
            for _ in range(args.concurrency)
        ]
        started = time.perf_counter()
        await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - started

    if monitor_task is not None:
        stop_event.set()
        await monitor_task

    n = len(latencies)
    rps = n / elapsed if elapsed > 0 else 0
    lat_sorted = sorted(latencies)

    container_info = None
    if args.monitor_container:
        restarts_after = await container_restart_count(args.monitor_container)
        container_info = {
            "name": args.monitor_container,
            "restarts_before": restarts_before,
            "restarts_after": restarts_after,
            **summarize_container(samples),
        }

    result = {
        "load_test": {
            "url": args.url,
            "concurrency": args.concurrency,
            "duration_s": round(elapsed, 2),
            "requests": n,
            "rps": round(rps, 2),
            "latency_ms": {
                "mean": round(statistics.mean(latencies), 2) if latencies else 0,
                "p50": round(percentile(lat_sorted, 50), 2),
                "p95": round(percentile(lat_sorted, 95), 2),
                "p99": round(percentile(lat_sorted, 99), 2),
            },
            "status_codes": status_counts,
        },
        "container": container_info,
    }

    print("=" * 60)
    print(f"URL:          {args.url}")
    print(f"Concurrency:  {args.concurrency}")
    print(f"Duration:     {elapsed:.2f}s")
    print(f"Requests:     {n}")
    print(f"RPS:          {rps:.2f}")
    print(f"Latency (ms): mean={statistics.mean(latencies):.2f}, "
          f"p50={percentile(lat_sorted, 50):.2f}, "
          f"p95={percentile(lat_sorted, 95):.2f}, "
          f"p99={percentile(lat_sorted, 99):.2f}")
    print(f"Status codes: {status_counts}")
    if container_info:
        total = container_info.get("samples_total", 0)
        active = container_info.get("samples_active", 0)
        idle = container_info.get("samples_idle_boundary", 0)
        print(f"Container:    total={total}, active={active}, idle_boundary={idle}, "
              f"errors={container_info.get('errors', 0)}, "
              f"restarts {container_info.get('restarts_before')}->{container_info.get('restarts_after')}")
        if "cpu_percent" in container_info:
            print(f"CPU %:        {container_info['cpu_percent']}")
            print(f"RAM MiB:      {container_info['mem_used_mib']}")
            print(f"RAM %:        {container_info['mem_percent']}")
            print(f"PIDs:         {container_info['pids']}")
    print("=" * 60)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(result, indent=2))
        print(f"Report written to {args.report}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080/v2/models/fraud-ensemble/infer")
    p.add_argument("--request", default="examples/infer_request.json")
    p.add_argument("-c", "--concurrency", type=int, default=30)
    p.add_argument("-z", "--duration", type=float, default=30.0)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--monitor-container", default=None,
                   help="имя docker-контейнера для автосбора docker stats")
    p.add_argument("--interval", type=float, default=0.5,
                   help="интервал снятия docker stats, сек (по умолчанию 0.5)")
    p.add_argument("--report", default=None,
                   help="путь к JSON-файлу с полным отчётом")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()