import os
import datetime
import fitz # To get page count quickly
from utils.helpers import DATA_DIR, initialize_directories
from ingestion.pdf_processor import extract_pdf_content
from ingestion.chunker import chunk_text
from ingestion.embedder import generate_embeddings
from vectorstore.store import (
    load_global_metadata, 
    save_global_metadata, 
    save_book_cache, 
    delete_book_cache, 
    rebuild_faiss_index
)

def guess_subject_and_class(filename: str):
    """
    Tries to infer the subject and class level from a textbook filename.
    Useful for automatic sync of textbooks dropped directly in the data folder.
    """
    filename_lower = filename.lower()
    
    # Subject guessing
    subject = "Science"  # Fallback default
    subject_map = {
        "math": "Mathematics",
        "physic": "Physics",
        "chemist": "Chemistry",
        "biolog": "Biology",
        "science": "Science",
        "social": "Social Science",
        "history": "History",
        "geograph": "Geography",
        "politic": "Political Science",
        "econom": "Economics",
        "english": "English",
        "computer": "Computer Science"
    }
    for key, val in subject_map.items():
        if key in filename_lower:
            subject = val
            break
            
    # Class level guessing
    class_level = "Class 10"  # Fallback default
    class_patterns = {
        "class 8": "Class 8", "class-8": "Class 8", "class_8": "Class 8", "classviii": "Class 8", "class-viii": "Class 8", "8th-class": "Class 8",
        "class 9": "Class 9", "class-9": "Class 9", "class_9": "Class 9", "classix": "Class 9", "class-ix": "Class 9", "9th-class": "Class 9",
        "class 10": "Class 10", "class-10": "Class 10", "class_10": "Class 10", "classx": "Class 10", "class-x": "Class 10", "10th-class": "Class 10",
        "class 11": "Class 11", "class-11": "Class 11", "class_11": "Class 11", "classxi": "Class 11", "class-xi": "Class 11", "11th-class": "Class 11",
        "class 12": "Class 12", "class-12": "Class 12", "class_12": "Class 12", "classxii": "Class 12", "class-xii": "Class 12", "12th-class": "Class 12",
    }
    for pat, label in class_patterns.items():
        if pat in filename_lower:
            class_level = label
            break
            
    return subject, class_level

def get_page_count(pdf_path: str) -> int:
    """Gets page count of a PDF using PyMuPDF without reading the whole text."""
    try:
        doc = fitz.open(pdf_path)
        pages = len(doc)
        doc.close()
        return pages
    except Exception:
        return 0

def add_textbook(pdf_bytes: bytes, filename: str, subject: str, class_level: str):
    """
    Saves a textbook PDF file, processes text, chunks, embeds, and updates FAISS index.
    """
    initialize_directories()
    pdf_path = os.path.join(DATA_DIR, filename)
    
    # Save the file
    with open(pdf_path, "wb") as f:
        f.write(pdf_bytes)
        
    # Process and Index
    return process_and_index_file(pdf_path, subject, class_level)

def process_and_index_file(pdf_path: str, subject: str, class_level: str):
    """Parses a local PDF file, generates chunks and embeddings, and rebuilds FAISS index."""
    filename = os.path.basename(pdf_path)
    
    # Get page count
    page_count = get_page_count(pdf_path)
    
    # 1. Extract PDF contents
    pages_data = extract_pdf_content(pdf_path)
    if not pages_data:
        return False, "Failed to extract text from the PDF file."
        
    # 2. Chunk text
    display_name = os.path.splitext(filename)[0].replace("-", " ").replace("_", " ").title()
    chunks = chunk_text(pages_data, display_name, subject, class_level)
    if not chunks:
        return False, "PDF was processed, but no valid text chunks could be extracted."
        
    # 3. Generate embeddings
    chunk_texts = [c["text"] for c in chunks]
    embeddings = generate_embeddings(chunk_texts)
    
    if embeddings is None or len(embeddings) != len(chunks):
        return False, "Failed to generate text embeddings."
        
    # Convert embeddings (numpy array) to list of floats for JSON cache
    embeddings_list = embeddings.tolist()
    
    # Save cache file
    book_data = {
        "book_name": display_name,
        "filename": filename,
        "subject": subject,
        "class_level": class_level,
        "page_count": page_count,
        "chunk_count": len(chunks),
        "chunks": chunks,
        "embeddings": embeddings_list
    }
    save_book_cache(filename, book_data)
    
    # Update global metadata list
    global_meta = load_global_metadata()
    global_meta["books"][filename] = {
        "book_name": display_name,
        "subject": subject,
        "class_level": class_level,
        "page_count": page_count,
        "chunk_count": len(chunks),
        "added_at": datetime.datetime.now().isoformat()
    }
    save_global_metadata(global_meta)
    
    # Rebuild the FAISS index
    rebuild_faiss_index()
    
    return True, f"Successfully indexed '{display_name}' with {len(chunks)} chunks across {page_count} pages."

def delete_textbook(filename: str):
    """
    Deletes a textbook file, removes its cache and metadata, and rebuilds FAISS index.
    """
    # 1. Delete PDF file
    pdf_path = os.path.join(DATA_DIR, filename)
    if os.path.exists(pdf_path):
        try:
            os.remove(pdf_path)
        except Exception as e:
            print(f"Error removing PDF file {filename}: {e}")
            
    # 2. Delete cache
    delete_book_cache(filename)
    
    # 3. Update metadata
    global_meta = load_global_metadata()
    if filename in global_meta["books"]:
        del global_meta["books"][filename]
    save_global_metadata(global_meta)
    
    # 4. Rebuild FAISS index
    rebuild_faiss_index()
    return True

def sync_folder_automatically():
    """
    Auto-syncs folder by:
      - Processing and indexing PDF files in data/textbooks/ not listed in metadata.json
      - Deleting metadata / cached index entries for books listed in metadata.json but missing physically
    """
    initialize_directories()
    global_meta = load_global_metadata()
    
    # List physical PDFs
    physical_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    indexed_files = list(global_meta.get("books", {}).keys())
    
    added_count = 0
    deleted_count = 0
    
    # 1. Sync additions: Physical file exists but not in metadata
    for filename in physical_files:
        if filename not in indexed_files:
            pdf_path = os.path.join(DATA_DIR, filename)
            subject, class_level = guess_subject_and_class(filename)
            try:
                success, msg = process_and_index_file(pdf_path, subject, class_level)
                if success:
                    added_count += 1
            except Exception as e:
                print(f"Auto-sync failed to index {filename}: {e}")
                
    # 2. Sync deletions: Indexed file in metadata but physically gone
    for filename in indexed_files:
        pdf_path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(pdf_path):
            # Clean cache and metadata
            delete_book_cache(filename)
            if filename in global_meta["books"]:
                del global_meta["books"][filename]
            deleted_count += 1
            
    if added_count > 0 or deleted_count > 0:
        save_global_metadata(global_meta)
        rebuild_faiss_index()
        
    return added_count, deleted_count

def force_reindex_all():
    """Erases all cache files and global metadata, and rebuilds everything from physical files."""
    initialize_directories()
    
    # 1. Clear individual caches
    if os.path.exists(CACHE_DIR):
        for cache_file in os.listdir(CACHE_DIR):
            if cache_file.endswith(".json"):
                try:
                    os.remove(os.path.join(CACHE_DIR, cache_file))
                except Exception as e:
                    print(f"Error deleting cache {cache_file}: {e}")
                    
    # 2. Reset global metadata list
    global_meta = {
        "books": {},
        "stats": {
            "total_queries": 0,
            "accuracy_sum": 0.0,
            "accuracy_count": 0
        },
        "active_chunks": []
    }
    save_global_metadata(global_meta)
    
    # 3. Read and process all files
    physical_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    indexed_count = 0
    for filename in physical_files:
        pdf_path = os.path.join(DATA_DIR, filename)
        subject, class_level = guess_subject_and_class(filename)
        try:
            success, msg = process_and_index_file(pdf_path, subject, class_level)
            if success:
                indexed_count += 1
        except Exception as e:
            print(f"Failed to force-reindex {filename}: {e}")
            
    # Rebuild index
    rebuild_faiss_index()
    return indexed_count
