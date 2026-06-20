import os
import uuid

def chunk_text(pages_content, book_name: str, subject: str, class_level: str, chunk_size: int = 800, chunk_overlap: int = 150):
    """
    Chunks page content into structured overlapping segments.
    Each chunk prepends metadata context to ensure the vector representation 
    is aware of the textbook context.
    
    Args:
        pages_content (list): Output of extract_pdf_content
        book_name (str): Display name of the textbook
        subject (str): School subject (e.g., Biology, Physics)
        class_level (str): Class level (e.g., Class 10, Class 11)
        chunk_size (int): Max characters in a chunk body
        chunk_overlap (int): Overlap size in characters
        
    Returns:
        list of dict: [
            {
                "chunk_id": str,
                "text": str,             # Chunk with context prepended
                "raw_text": str,         # Original textbook text without context
                "page_label": str,
                "page_idx": int,
                "chapter": str,
                "book_name": str,
                "subject": str,
                "class_level": str
            }
        ]
    """
    chunks = []
    chunk_index = 0

    for page in pages_content:
        text = page["text"]
        page_idx = page["page_idx"]
        page_label = page["page_label"]
        chapter = page["chapter"]
        
        # If page is empty, skip
        if not text.strip():
            continue

        # Split by characters with overlap
        start = 0
        while start < len(text):
            end = start + chunk_size
            
            # Adjust end to fall on space if possible to avoid cutting words
            if end < len(text):
                # Look for space in the last 20 characters of the window
                space_idx = text.rfind(" ", end - 20, end)
                if space_idx != -1:
                    end = space_idx

            chunk_body = text[start:end].strip()
            
            if chunk_body:
                # Prepend educational metadata context directly to the text
                # to improve vector search match
                context_prefix = (
                    f"[Textbook: {book_name} | Subject: {subject} | Level: {class_level} | "
                    f"Chapter: {chapter} | Page: {page_label}]\n"
                )
                full_text = context_prefix + chunk_body

                chunk_id = f"{book_name.replace(' ', '_')}_chunk_{chunk_index:04d}"
                
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": full_text,
                    "raw_text": chunk_body,
                    "page_label": page_label,
                    "page_idx": page_idx,
                    "chapter": chapter,
                    "book_name": book_name,
                    "subject": subject,
                    "class_level": class_level
                })
                chunk_index += 1

            start += (chunk_size - chunk_overlap)
            # Prevent infinite loop if something goes wrong
            if chunk_size <= chunk_overlap:
                break

    return chunks
