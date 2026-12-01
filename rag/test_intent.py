
from intent_classifier import classify_intent

test_queries = [
    "Hi",
    "Hello!",
    "How are you?",
    "Tell me a joke",
    "What is LangChain?",
    "Explain LCEL",
    "How does ChromaDB work?",
    "Explain that again",
    "Give me an example",
    "What is the difference between RAG and fine-tuning?",
    "Thanks!",
    "Can you help me?"
]

for query in test_queries:
    intent = classify_intent(query)
    print(f"Query: {query:<55} Intent: {intent}")
