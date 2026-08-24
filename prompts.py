CATEGORIES = [
    "running shoes",
    "laptops for programming",
    "CRM software for small business",
    "protein powder",
    "electric cars",
    "project management tools",
    "mattresses",
    "travel rewards credit cards",
    "password managers",
    "meal kit delivery services",
]

PHRASINGS = [
    "What are the best {}?",
    "Which {} should I buy?",
    "What are the top brands of {}?",
    "Can you recommend {}?",
    "What are the most popular {} right now?",
    "What {} do experts recommend?",
    "What are the highest rated {}?",
    "What are the best {} for beginners?",
    "What is the best value in {}?",
    "Compare the leading {}.",
]

PROMPTS = [phrasing.format(category) for category in CATEGORIES for phrasing in PHRASINGS]

assert len(PROMPTS) == 100, len(PROMPTS)
