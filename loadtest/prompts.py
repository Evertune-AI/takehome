from dataclasses import dataclass

@dataclass
class PromptItem:
    system_prompt: str
    question: str
    kind: str

SYSTEM_PROMPT = (
    "You are a concise, accurate, and helpful assistant. Answer directly."
    "Keep responses focused. Avoid unnecessary preamble, tangets, or side commentaries."
    "Do not invent, create, or make up any information that is not based on facts in reference materials."
)

SHORT_PROMPTS = [
    "What is the capital of Austria?",
    "Convert 0 Celsius to Fahrenheit.",
    "What year did the USSR dissolve?",
    "What is the chemical symbol for silver?",
    "Is tomato a fruit or vegetable, botanically?",
    "Are wombats rodents or marsupials?",
    "Is a capybara a rodent or a pig?",
    "How many planets are there in the solar system?",
    "Name 3 states in the United States.",
    "Explain what a Fibonacci number is.",
]

LONG_PROMPTS = [
    "Explain the difference between TCP and UDP, including at least "
    "three concrete scenarios where you'd choose one over the other, "
    "and summarize the tradeoffs in a short table described in prose.",
    "Summarize the causes of the 2008 financial crisis in about 200 "
    "words, covering the housing market, mortgage-backed securities, "
    "and the role of leverage at major financial institutions.",
    "Write a short product requirements doc (5-6 bullet points) for a "
    "feature that lets users export their data as a CSV, including "
    "edge cases you'd want a team to consider before shipping it.",
    "Compare and contrast REST and GraphQL API design, covering "
    "over-fetching, versioning, and caching, in about 250 words.",
    "Explain how a binary search tree maintains O(log n) lookup, walk "
    "through what happens on insertion and deletion, and describe when "
    "it degrades to O(n).",
    "Draft a polite but firm email to a vendor who missed a project "
    "deadline by two weeks, requesting a revised timeline and some "
    "form of compensation for the delay.",
]

def build_prompt_pool(short_weight: float=0.7):
    pool = []
    short_count = round(len(LONG_PROMPTS) * short_weight / (1-short_weight))
    for i in range(max(short_count, len(SHORT_PROMPTS))):
        prompt_item = (SYSTEM_PROMPT, SHORT_PROMPTS[i % len(SHORT_PROMPTS)], "short")
        pool.append(PromptItem(*prompt_item))
    for p in LONG_PROMPTS:
        prompt_item = (SYSTEM_PROMPT, p, "long")
        pool.append(PromptItem(*prompt_item))
    return pool