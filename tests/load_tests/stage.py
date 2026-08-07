from dataclasses import dataclass, field

from tests.load_tests.result import Result
import statistics

_SECONDS_PER_HOUR = 3600


@dataclass
class Stage:
    """A load test stage"""

    concurrency: int
    stage_duration: float
    results: list[Result] = field(default_factory=list)

    @property
    def succeeded_requests(self) -> list[Result]:
        """Returns the succeeded requests in the stage."""
        return [result for result in self.results if result.success]

    @property
    def error_rate(self) -> float:
        """Error rate across the entire stage."""
        if not self.results:
            return 0.0
        return 1 - (len(self.succeeded_requests) / len(self.results))

    @property
    def throughput(self) -> float:
        """Successful requests per second for this stage"""
        return (
            len(self.succeeded_requests) / self.stage_duration
            if self.stage_duration
            else 0.0
        )

    @property
    def total_input_tokens(self) -> int:
        return sum(request.input_tokens for request in self.succeeded_requests)

    @property
    def total_output_tokens(self) -> int:
        return sum(request.output_tokens for request in self.succeeded_requests)

    @property
    def total_thinking_tokens(self) -> int:
        return sum(request.thinking_tokens for request in self.succeeded_requests)

    @property
    def total_tool_tokens(self) -> int:
        return sum(request.tool_tokens for request in self.succeeded_requests)

    def throughput_at_n_hours(self, hours: int) -> float:
        """At the current throughput rate, how many prompts could this stage process at n hours."""

        if not self.throughput:
            return 0
        return self.throughput * _SECONDS_PER_HOUR * hours

    def latency_percentiles(self) -> tuple[float, float, float]:
        """p50, p95, p99 in s"""
        latencies = [response.response_time_s for response in self.succeeded_requests]
        if len(latencies) < 2:
            latency = latencies[0] if latencies else 0.0
            return latency, latency, latency
        cuts = statistics.quantiles(latencies, n=100, method="inclusive")
        return tuple(cuts[p - 1] for p in (50, 95, 99))

    def sample(self, limit: int = 20) -> list[Result]:
        """Samples n results from this stage"""
        if limit <= 0:
            raise ValueError("limit has to be a positive number")
        step = max(1, len(self.results) // limit)
        return self.results[::step][:limit]
