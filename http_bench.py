"""Exercise the real loopback transport on a private, kernel-assigned port."""

import json
import platform
import socket
import time
from statistics import median
from threading import Thread

import httpx
import uvicorn

from rle.api import app


def measure():
    config = uvicorn.Config(app, log_level="error", limit_concurrency=4, backlog=8)
    server = uvicorn.Server(config)
    results = {}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 60
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("startup failed")
                time.sleep(0.05)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10
            ) as client:
                assert client.get("/health").raise_for_status().json()["ready"]
                assert (
                    client.post("/v1/check", json={"clauses": [["p"], ["!p"]]})
                    .raise_for_status()
                    .json()["status"]
                    == "unsat"
                )
                for lang, text, premise in [
                    (
                        "ru",
                        "Библиотека закрыта для посетителей.",
                        "Библиотека открыта для посетителей.",
                    ),
                    (
                        "en",
                        "The library is closed to visitors.",
                        "The library is open to visitors.",
                    ),
                ]:
                    for count in (0, 1, 2):
                        times = []
                        for _ in range(31):
                            start = time.perf_counter()
                            out = (
                                client.post(
                                    "/v1/analyze",
                                    json={
                                        "text": text,
                                        "language": lang,
                                        "context": [premise] * count,
                                    },
                                )
                                .raise_for_status()
                                .json()
                            )
                            times.append((time.perf_counter() - start) * 1000)
                            assert (
                                out["mode"] == "shadow" and len(out["pairs"]) == count
                            )
                        results[f"{lang}-{count}"] = {
                            "p50_ms": round(median(times[1:]), 2),
                            "p95_ms": round(sorted(times[1:])[28], 2),
                        }
        finally:
            server.should_exit = True
            thread.join(15)
            if thread.is_alive():
                raise RuntimeError("shutdown failed")
    if platform.system() == "Linux":
        import resource

        results["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return results


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
