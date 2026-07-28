# gemini-2.5-flash Vertex AI pricing, verified via web search 2026-07 
_INPUT_USD_PER_MILLION_TOKENS = 0.30
_OUTPUT_USD_PER_MILLION_TOKENS = 2.50


class CostTracker:
    """Tracks request count and estimated cost for the benchmark manifest."""

    def __init__(self):
        self.total_requests = 0
        self.total_cost_usd = 0.0

    @staticmethod
    def estimate_cost(input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1_000_000) * _INPUT_USD_PER_MILLION_TOKENS
            + (output_tokens / 1_000_000) * _OUTPUT_USD_PER_MILLION_TOKENS
        )

    def record(self, cost_usd: float) -> None:
        self.total_requests += 1
        self.total_cost_usd += cost_usd
