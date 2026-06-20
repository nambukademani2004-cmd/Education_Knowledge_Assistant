import os
import re
import fitz  # PyMuPDF

def extract_pdf_content(pdf_path: str):
    """
    Extracts text page-by-page from a PDF textbook and gathers metadata.
    
    Returns:
        list of dict: [
            {
                "text": str,
                "page_idx": int,         # 0-indexed physical page
                "page_label": str,       # Standard display page number
                "chapter": str,          # Detected chapter name
                "filename": str          # PDF file name
            }
        ]
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    filename = os.path.basename(pdf_path)
    results = []

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening PDF {filename}: {e}")
        return []

    # Try to get table of contents (TOC) to map pages to chapters
    toc = doc.get_toc()
    # Format of TOC: [[level, title, page_idx_1_based], ...]
    toc_mapping = []
    for entry in toc:
        level, title, page_1_based = entry
        # Clean title
        title_clean = title.strip()
        toc_mapping.append((page_1_based - 1, title_clean))
    
    # Sort TOC mapping by page index
    toc_mapping.sort(key=lambda x: x[0])

    running_chapter = "General Context"

    # Regex to catch "Chapter X" or "Unit X" in text as fallback
    chapter_regex = re.compile(
        r'^\s*(?:chapter|unit|sec(?:tion)?)\s*(\d+|[ivxldcm]+)\b', 
        re.IGNORECASE
    )

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        
        # Determine chapter from TOC mapping if available
        # Find the latest TOC entry that is <= current page_idx
        matching_chapter = None
        for toc_page, toc_title in toc_mapping:
            if toc_page <= page_idx:
                matching_chapter = toc_title
            else:
                break
        
        if matching_chapter:
            running_chapter = matching_chapter

        # Extract text from page
        text = page.get_text("text") or ""
        
        # Clean up text lines
        cleaned_lines = []
        for line in text.split("\n"):
            line_strip = line.strip()
            if not line_strip:
                continue
            cleaned_lines.append(line_strip)
        
        cleaned_text = " ".join(cleaned_lines)

        # Fallback chapter detection: if TOC mapping didn't find anything specific,
        # scan first 3 lines of page for "Chapter X" pattern
        if not matching_chapter and len(cleaned_lines) > 0:
            for line in cleaned_lines[:3]:
                # Remove some leading numbers/symbols
                if chapter_regex.match(line):
                    running_chapter = line
                    break

        # Get display page label (e.g. roman numerals or actual page numbers printed)
        page_label = page.get_label()
        if not page_label:
            page_label = str(page_idx + 1)

        results.append({
            "text": cleaned_text,
            "page_idx": page_idx,
            "page_label": page_label,
            "chapter": running_chapter,
            "filename": filename
        })

    doc.close()
    return results
