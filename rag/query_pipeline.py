
from rag.intent_classifier import classify_intent
import time


def process_query(
    query,
    history,
    retrieve_fn,
    rag_generate_fn,
    direct_generate_fn
):

    start = time.perf_counter()

    intent = classify_intent(query)

    print(f"\nDetected intent: {intent}")

    # Greeting / casual: skip ChromaDB
    if intent in ["GREETING", "CASUAL"]:

        generation_start = time.perf_counter()

        answer = direct_generate_fn(query, history)

        generation_time = time.perf_counter() - generation_start

        print("Retrieval: SKIPPED")
        print(f"Generation time: {generation_time:.2f}s")

        return answer, []

    # Knowledge / follow-up / unknown
    retrieval_start = time.perf_counter()

    chunks = retrieve_fn(query)

    retrieval_time = time.perf_counter() - retrieval_start

    generation_start = time.perf_counter()

    answer = rag_generate_fn(query, chunks, history)

    generation_time = time.perf_counter() - generation_start

    total_time = time.perf_counter() - start

    print(f"Retrieval time: {retrieval_time:.2f}s")
    print(f"Generation time: {generation_time:.2f}s")
    print(f"Total time: {total_time:.2f}s")

    return answer, chunks
