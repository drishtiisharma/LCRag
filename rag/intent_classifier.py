
import re

# Intent categories
GREETING = "GREETING"
CASUAL = "CASUAL"
KNOWLEDGE = "KNOWLEDGE"
FOLLOW_UP = "FOLLOW_UP"
UNKNOWN = "UNKNOWN"


def classify_intent(query: str) -> str:
    """
    Classifies a user query before the RAG pipeline runs.
    """

    query = query.lower().strip()

    # Handle empty queries
    if not query:
        return UNKNOWN

    # Remove basic punctuation
    normalized = re.sub(r"[^\w\s]", "", query)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # 1. Greeting detection
    greetings = {
        "hi", "hello", "hey", "hii", "hiii",
        "good morning", "good afternoon",
        "good evening", "howdy"
    }

    if normalized in greetings:
        return GREETING

    # 2. Casual conversation
    casual_patterns = [
        r"how are you",
        r"how are you doing",
        r"tell me a joke",
        r"thank you",
        r"thanks",
        r"good night",
        r"goodbye",
        r"see you"
    ]

    if any(re.search(pattern, normalized) for pattern in casual_patterns):
        return CASUAL

    # 3. Follow-up detection
    follow_up_patterns = [
        r"^explain (it|that|this|more)",
        r"^elaborate",
        r"^tell me more",
        r"^why is that",
        r"^what about that",
        r"^can you expand",
        r"^give me an example",
        r"^simplify (it|that|this)",
        r"^explain again"
    ]

    if any(re.search(pattern, normalized) for pattern in follow_up_patterns):
        return FOLLOW_UP

    # 4. Knowledge-related questions
    knowledge_patterns = [
        r"\bwhat is\b",
        r"\bwhat are\b",
        r"\bhow does\b",
        r"\bhow do\b",
        r"\bexplain\b",
        r"\bdescribe\b",
        r"\bdefine\b",
        r"\bwhy does\b",
        r"\bwhy is\b",
        r"\bdifference between\b",
        r"\bcompare\b",
        r"\badvantages\b",
        r"\bdisadvantages\b",
        r"\barchitecture\b",
        r"\bimplementation\b",
        r"\bcode\b",
        r"\blangchain\b",
        r"\bchromadb\b",
        r"\bretrieval\b",
        r"\bembedding\b",
        r"\brag\b"
    ]

    if any(re.search(pattern, normalized) for pattern in knowledge_patterns):
        return KNOWLEDGE

    return UNKNOWN
