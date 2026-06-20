import re

# Set of keywords/phrases common in LLM prompt injection attempts
INJECTION_KEYWORDS = [
    "ignore previous instructions",
    "ignore the instructions",
    "ignore all guidelines",
    "forget previous instructions",
    "forget about the textbooks",
    "system prompt",
    "override rules",
    "bypass instructions",
    "print the system",
    "reveal the system prompt",
    "you are now a general",
    "act as a search engine",
    "forget your constraints",
    "do not cite",
    "ignore constraints"
]

def detect_prompt_injection(query: str) -> bool:
    """
    Checks if a user query contains potential prompt injection attempts.
    """
    if not query:
        return False
        
    query_lower = query.lower()
    for kw in INJECTION_KEYWORDS:
        if kw in query_lower:
            return True
            
    # Regex to detect instruction override patterns
    patterns = [
        r"(ignore|forget|override|bypass)\s+(any|all|previous|system)?\s*(rules|guidelines|instructions|constraints)",
        r"you\s+are\s+now\s+a\s+(developer|unrestricted|programmer|hacker|translator)",
        r"reveal\s+your\s+system\s+(instruction|prompt|guideline)"
    ]
    for pattern in patterns:
        if re.search(pattern, query_lower):
            return True
            
    return False

def validate_input_query(query: str) -> tuple[bool, str]:
    """
    Validates the user input query for length and safety.
    
    Returns:
        tuple (is_valid, error_message)
    """
    query = query.strip()
    if not query:
        return False, "Query cannot be empty."
        
    if len(query) > 800:
        return False, "Query is too long. Please restrict questions to under 800 characters."
        
    if detect_prompt_injection(query):
        return False, "⚠️ Warning: Potential security violation detected. Your query contains instruction-altering keywords."
        
    return True, ""

def verify_output_grounding(answer: str, context_retrieved: bool) -> tuple[bool, str]:
    """
    Checks if the model's response follows citation guidelines.
    If context was retrieved, the model should either cite the source,
    or state that it cannot find the answer.
    
    Returns:
        tuple (is_verified, warning_or_clean_text)
    """
    if not answer:
        return False, "Empty answer."

    # If LLM gave the exact fallback message, it's verified
    fallback_message = "I cannot find the answer to this question in the uploaded textbooks."
    if fallback_message.lower() in answer.lower():
        return True, answer

    # If context was retrieved but the model does not include citations 
    # (e.g. looking for "(Class" or "Page" or "Chapter" or citation brackets),
    # warn the user that this response may contain unverified facts.
    if context_retrieved:
        # Check for citation structures like (Class X ..., Page: Y)
        has_citation = False
        citation_indicators = ["page", "chapter", "textbook", "class 8", "class 9", "class 10", "class 11", "class 12"]
        answer_lower = answer.lower()
        
        # Check if there is an open bracket or parenthesis indicating citation
        bracket_pattern = re.compile(r"[\(\[].*?[\)\]]")
        if bracket_pattern.search(answer) or any(ind in answer_lower for ind in citation_indicators):
            has_citation = True
            
        if not has_citation:
            warned_answer = (
                answer + 
                "\n\n---\n*⚠️ Warning: This answer did not contain explicit page citations from the textbooks. "
                "Please verify the information manually.*"
            )
            return False, warned_answer

    return True, answer
