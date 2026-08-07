from tests.load_tests.stage import Stage
from tests.load_tests.stage import Result

import csv
import json

from dataclasses import asdict


def report_stages(csv_path: str, stages: list[Stage]):
    header = [
        "concurrency",
        "stage_duration",
        "succeeded_requests",
        "error_rate",
        "throughput",
        "6_hour_throughput",
        "p50_latency",
        "p95_latency",
        "p99_latency",
        "total_input_tokens",
        "total_output_tokens",
        "total_thinking_tokens",
        "total_tool_tokens",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for stage in stages:
            p50, p95, p99 = stage.latency_percentiles()
            writer.writerow(
                [
                    stage.concurrency,
                    f"{stage.stage_duration:.2f}",
                    len(stage.succeeded_requests),
                    f"{stage.error_rate}",
                    f"{stage.throughput:.2f}",
                    f"{stage.throughput_at_n_hours(6):.2f}",
                    f"{p50:.2f}",
                    f"{p95:.2f}",
                    f"{p99:.2f}",
                    f"{stage.total_input_tokens}",
                    f"{stage.total_output_tokens}",
                    f"{stage.total_thinking_tokens}",
                    f"{stage.total_tool_tokens}",
                ]
            )


def write_responses(path: str, stages: list[Stage], n_samples_per_stage: int):
    """Writes n samples per stage to the provided path as JSONL"""

    with open(path, "w", encoding="utf-8") as f:
        for stage in stages:
            samples: list[Result] = stage.sample(n_samples_per_stage)
            for sample in samples:
                record = asdict(sample) | {"concurrency": stage.concurrency}
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
