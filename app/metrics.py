import threading
from collections import defaultdict

from app.schemas.common import Usage

_LATENCY_BUCKETS: tuple[float, ...] = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: dict[str, str]) -> str:
    return ",".join(f'{key}="{_escape_label(value)}"' for key, value in sorted(labels.items()))


class MetricsRegistry:
    """In-process Prometheus-style counters and histograms for HTTP and AI usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._http_latency_buckets: dict[tuple[str, str], list[int]] = {}
        self._http_latency_sums: dict[tuple[str, str], float] = defaultdict(float)
        self._http_latency_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._ai_requests: dict[str, int] = defaultdict(int)
        self._ai_tokens: dict[str, int] = defaultdict(int)

    def observe_http_request(
        self,
        *,
        method: str,
        route: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        """Record one completed HTTP request and its latency."""
        normalized_method = method.upper()
        with self._lock:
            self._http_requests[(normalized_method, route, str(status_code))] += 1
            key = (normalized_method, route)
            buckets = self._http_latency_buckets.get(key)
            if buckets is None:
                buckets = [0] * len(_LATENCY_BUCKETS)
                self._http_latency_buckets[key] = buckets
            for index, upper_bound in enumerate(_LATENCY_BUCKETS):
                if duration_seconds <= upper_bound:
                    buckets[index] += 1
            self._http_latency_sums[key] += duration_seconds
            self._http_latency_counts[key] += 1

    def record_ai_usage(self, utility: str, usage: Usage) -> None:
        """Record one completed AI utility call and the tokens it consumed."""
        with self._lock:
            self._ai_requests[utility] += 1
            self._ai_tokens[utility] += usage.total_tokens

    def render(self) -> str:
        """Render all metrics in Prometheus text exposition format."""
        with self._lock:
            lines: list[str] = [
                "# HELP ai_utilities_http_requests_total Total HTTP requests processed.",
                "# TYPE ai_utilities_http_requests_total counter",
            ]
            for (method, route, status_code), count in sorted(self._http_requests.items()):
                labels = _format_labels({"method": method, "route": route, "status": status_code})
                lines.append(f"ai_utilities_http_requests_total{{{labels}}} {count}")

            lines.extend(
                [
                    "# HELP ai_utilities_http_request_duration_seconds HTTP request latency.",
                    "# TYPE ai_utilities_http_request_duration_seconds histogram",
                ]
            )
            for (method, route), buckets in sorted(self._http_latency_buckets.items()):
                for upper_bound, bucket_count in zip(_LATENCY_BUCKETS, buckets, strict=True):
                    labels = _format_labels(
                        {"method": method, "route": route, "le": f"{upper_bound:g}"}
                    )
                    lines.append(
                        f"ai_utilities_http_request_duration_seconds_bucket{{{labels}}} "
                        f"{bucket_count}"
                    )
                inf_labels = _format_labels({"method": method, "route": route, "le": "+Inf"})
                count = self._http_latency_counts[(method, route)]
                lines.append(
                    f"ai_utilities_http_request_duration_seconds_bucket{{{inf_labels}}} {count}"
                )
                sum_labels = _format_labels({"method": method, "route": route})
                lines.append(
                    f"ai_utilities_http_request_duration_seconds_sum{{{sum_labels}}} "
                    f"{self._http_latency_sums[(method, route)]:.6f}"
                )
                lines.append(
                    f"ai_utilities_http_request_duration_seconds_count{{{sum_labels}}} {count}"
                )

            lines.extend(
                [
                    "# HELP ai_utilities_ai_requests_total Completed AI utility requests.",
                    "# TYPE ai_utilities_ai_requests_total counter",
                ]
            )
            for utility, count in sorted(self._ai_requests.items()):
                labels = _format_labels({"utility": utility})
                lines.append(f"ai_utilities_ai_requests_total{{{labels}}} {count}")

            lines.extend(
                [
                    "# HELP ai_utilities_ai_tokens_total Total tokens reported by AI providers.",
                    "# TYPE ai_utilities_ai_tokens_total counter",
                ]
            )
            for utility, tokens in sorted(self._ai_tokens.items()):
                labels = _format_labels({"utility": utility})
                lines.append(f"ai_utilities_ai_tokens_total{{{labels}}} {tokens}")

        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
