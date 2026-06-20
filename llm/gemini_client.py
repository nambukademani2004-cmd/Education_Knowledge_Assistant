import google.generativeai as genai

def generate_answer(query: str, context_chunks: list, api_key: str) -> str:
    """
    Assembles a prompt from textbook chunks, queries the Google Gemini 1.5 Flash model,
    and returns a citation-grounded response.
    
    Args:
        query (str): User query
        context_chunks (list of dict): FlashRank-reranked chunks
        api_key (str): Gemini API Key
        
    Returns:
        str: Grounded response text
    """
    if not api_key:
        return (
            "⚠️ Error: Gemini API Key is missing. "
            "Please provide a valid API key in the sidebar or set the GEMINI_API_KEY environment variable."
        )

    try:
        # Configure Gemini Client
        genai.configure(api_key=api_key)
    except Exception as e:
        return f"⚠️ Configuration Error: Failed to configure Google Gemini API: {e}"
        
    # Format the context block for the LLM
    context_str = ""
    for idx, chunk in enumerate(context_chunks):
        context_str += f"--- CONTEXT BLOCK {idx+1} ---\n"
        context_str += f"Book: {chunk.get('book_name')} ({chunk.get('class_level')})\n"
        context_str += f"Subject: {chunk.get('subject')}\n"
        context_str += f"Chapter: {chunk.get('chapter')} | Page: {chunk.get('page_label')} | Chunk: {chunk.get('chunk_id')}\n"
        # We pass the raw textbook text to let the model build the answer,
        # but the context headers are passed above it
        context_str += f"Content: {chunk.get('raw_text')}\n"
        context_str += "---------------------------\n\n"

    system_instruction = (
        "You are a strict AI Educational Knowledge Assistant.\n"
        "Your sole task is to answer the User Question using ONLY the facts present in the Textbook Context below.\n"
        "Strict Guidelines:\n"
        "1. Answer ONLY from the provided Textbook Context. Do NOT use external, internet, or pre-trained general knowledge.\n"
        "2. If the Textbook Context does not contain the answer, you MUST respond exactly: "
        "'I cannot find the answer to this question in the uploaded textbooks.' Do not try to generalize or extrapolate.\n"
        "3. Ground every claim. Include inline citations of the textbook name, chapter, and page number "
        "(e.g., (Class 10 Science, Chapter: Photosynthesis, Page: 15)). Do not write a sentence without a citation if it comes from the text.\n"
        "4. Be precise, educational, and direct. Keep your answer professional and structural (use bullet points where appropriate)."
    )

    # Wrap the full instruction, context, and user request
    prompt = f"""{system_instruction}

=========================================
TEXTBOOK CONTEXT:
=========================================
{context_str}
=========================================
USER QUESTION: {query}
=========================================

Grounded Response (Follow all strict guidelines):
"""

    try:
        # Load the Gemini 1.5 Flash model
        model = genai.GenerativeModel('gemini-2.0-flash')
        
        # Call model with temperature 0.1 for high determinism and zero creativity
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=1500
            )
        )
        
        if not response or not response.text:
            return "⚠️ Error: The Gemini API returned an empty response."
            
        return response.text
    except Exception as e:
        return f"⚠️ API Error: An error occurred while communicating with Gemini API: {str(e)}"
