import platform
import statistics
import time

from fastapi.testclient import TestClient

from rle.api import app

with TestClient(app) as client:
    print(platform.system(), platform.machine())
    for lang, text, context in [
        ("ru", "Кот спит.", []),
        ("en", "It is cold.", []),
        ("ru", "Кот спит.", ["Кот не спит."]),
        ("en", "It is cold.", ["It is hot."]),
    ]:
        durations = []
        for _ in range(31):
            start = time.perf_counter()
            client.post(
                "/v1/analyze", json={"language": lang, "text": text, "context": context}
            ).raise_for_status()
            durations.append((time.perf_counter() - start) * 1000)
        print(
            lang,
            len(context),
            "p50/p95 ms",
            statistics.median(durations[1:]),
            sorted(durations[1:])[28],
        )
    if platform.system() == "Linux":
        import resource

        print("peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
