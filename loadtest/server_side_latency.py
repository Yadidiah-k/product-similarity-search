import re
import sys
import urllib.request

METRICS_URL = "http://localhost:8000/metrics"
HISTOGRAMS = (("http_request_duration_seconds", "/find_similar_products"), ("search_duration_seconds", None))
COUNTERS = ("result_cache_lookups_total",)


def scrape() -> str:
    return urllib.request.urlopen(METRICS_URL).read().decode()


def read_buckets(text: str, name: str, route: str | None) -> dict[str, float]:
    buckets: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith(f"{name}_bucket"):
            continue
        if route and f'route="{route}"' not in line:
            continue
        upper_bound = re.search(r'le="([^"]+)"', line).group(1)
        buckets[upper_bound] = buckets.get(upper_bound, 0.0) + float(line.rsplit(" ", 1)[1])
    return buckets


def quantile_upper_bound(buckets: dict[str, float], quantile: float) -> float:
    ordered = sorted((float("inf") if bound == "+Inf" else float(bound), count) for bound, count in buckets.items())
    total = ordered[-1][1]
    return next(bound for bound, count in ordered if count >= quantile * total)


def report_since(before: str, after: str) -> None:
    for name, route in HISTOGRAMS:
        earlier, later = read_buckets(before, name, route), read_buckets(after, name, route)
        added = {bound: later[bound] - earlier.get(bound, 0.0) for bound in later}
        quantiles = {q: 1000 * quantile_upper_bound(added, q) for q in (0.5, 0.95, 0.99)}
        print(f"server-side {name}: {added['+Inf']:.0f} observations; "
              f"p50 <= {quantiles[0.5]:.0f} ms, p95 <= {quantiles[0.95]:.0f} ms, p99 <= {quantiles[0.99]:.0f} ms")
    for line in after.splitlines():
        if line.startswith(COUNTERS):
            print(line)


if __name__ == "__main__":
    command, snapshot_path = sys.argv[1], sys.argv[2]
    if command == "snapshot":
        open(snapshot_path, "w").write(scrape())
    else:
        report_since(open(snapshot_path).read(), scrape())
