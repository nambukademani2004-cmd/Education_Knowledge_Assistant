import os
import json
import numpy as np
import faiss
from utils.helpers import VECTORSTORE_DIR, CACHE_DIR, initialize_directories

INDEX_PATH = os.path.join(VECTORSTORE_DIR, "index.faiss")
METADATA_PATH = os.path.join(VECTORSTORE_DIR, "metadata.json")

def load_global_metadata():
    """Load the global metadata.json file containing stats and book listings."""
    initialize_directories()
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading global metadata: {e}")
    
    # Return default metadata structure if not found or corrupted
    return {
        "books": {},
        "stats": {
            "total_queries": 0,
            "accuracy_sum": 0.0,
            "accuracy_count": 0
        },
        "active_chunks": []
    }

def save_global_metadata(metadata):
    """Save global metadata to vectorstore/metadata.json."""
    initialize_directories()
    try:
        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving global metadata: {e}")

def get_book_cache_path(filename: str):
    """Get the path to the individual book cache JSON file."""
    # Replace invalid chars from filename
    safe_name = filename.replace(" ", "_")
    return os.path.join(CACHE_DIR, f"{safe_name}.json")

def load_book_cache(filename: str):
    """Load cached chunks and embeddings for a single book."""
    cache_path = get_book_cache_path(filename)
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading book cache for {filename}: {e}")
    return None

def save_book_cache(filename: str, book_data):
    """Save book chunks and embeddings to an individual JSON cache."""
    initialize_directories()
    cache_path = get_book_cache_path(filename)
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(book_data, f, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving book cache for {filename}: {e}")

def delete_book_cache(filename: str):
    """Delete a book's cache file."""
    cache_path = get_book_cache_path(filename)
    if os.path.exists(cache_path):
        try:
            os.remove(cache_path)
        except Exception as e:
            print(f"Error deleting book cache for {filename}: {e}")

def rebuild_faiss_index():
    """
    Rebuild the FAISS index and the active chunks list in metadata.json.
    This reads all individual book caches under vectorstore/cache/,
    concatenates all chunks and embeddings, builds a new FAISS index,
    and updates the active_chunks list in metadata.json.
    """
    initialize_directories()
    global_meta = load_global_metadata()
    
    all_chunks = []
    all_embeddings_list = []
    
    # Iterate through all files in the cache directory
    if os.path.exists(CACHE_DIR):
        for cache_file in os.listdir(CACHE_DIR):
            if cache_file.endswith(".json"):
                cache_path = os.path.join(CACHE_DIR, cache_file)
                try:
                    with open(cache_path, "r", encoding="utf-8") as f:
                        book_cache = json.load(f)
                    
                    chunks = book_cache.get("chunks", [])
                    embeddings = book_cache.get("embeddings", [])
                    
                    if len(chunks) == len(embeddings) and len(chunks) > 0:
                        all_chunks.extend(chunks)
                        all_embeddings_list.extend(embeddings)
                except Exception as e:
                    print(f"Error reading cache file {cache_file} during rebuild: {e}")

    # Update metadata active chunks
    global_meta["active_chunks"] = all_chunks
    save_global_metadata(global_meta)

    # Rebuild FAISS index file
    if not all_embeddings_list:
        # If no embeddings, delete existing faiss index if any
        if os.path.exists(INDEX_PATH):
            try:
                os.remove(INDEX_PATH)
            except Exception as e:
                print(f"Error removing empty FAISS index: {e}")
        return 0
        
    try:
        # Convert embeddings to float32 numpy array
        embeddings_np = np.array(all_embeddings_list, dtype=np.float32)
        
        # BGE-small-en-v1.5 has 384 dimensions
        dimension = embeddings_np.shape[1]
        
        # Use IndexFlatIP (Inner Product) since embeddings are normalized, 
        # which yields cosine similarity scores directly.
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings_np)
        
        # Save FAISS index
        faiss.write_index(index, INDEX_PATH)
        return len(all_chunks)
    except Exception as e:
        print(f"Error rebuilding FAISS index: {e}")
        raise e

def load_faiss_index():
    """Load the FAISS index from disk. Returns None if it doesn't exist."""
    if os.path.exists(INDEX_PATH):
        try:
            return faiss.read_index(INDEX_PATH)
        except Exception as e:
            print(f"Error loading FAISS index: {e}")
    return None
