import numpy as np
from ingestion.embedder import generate_embeddings
from vectorstore.store import load_faiss_index, load_global_metadata

def similarity_search(query: str, top_k: int = 20):
    """
    Performs a vector search in FAISS for the given text query.
    
    Args:
        query (str): The search query text
        top_k (int): Number of top documents to retrieve before reranking
        
    Returns:
        list of dict: List of matching chunks with similarity score added
    """
    # 1. Load active index
    index = load_faiss_index()
    if index is None:
        print("FAISS index does not exist or could not be loaded.")
        return []
        
    # 2. Load active chunks metadata
    metadata = load_global_metadata()
    active_chunks = metadata.get("active_chunks", [])
    if not active_chunks:
        print("No active chunks found in metadata.")
        return []
        
    # 3. Generate query embedding
    query_emb = generate_embeddings([query])
    if query_emb is None:
        print("Failed to embed query.")
        return []
        
    # FAISS expects float32
    query_emb = query_emb.astype(np.float32)
    
    # 4. Perform search
    # Adjust search limit to prevent out of bounds if there are fewer chunks than top_k
    search_limit = min(top_k, len(active_chunks))
    if search_limit == 0:
        return []
        
    scores, indices = index.search(query_emb, search_limit)
    
    # 5. Build results list
    results = []
    for rank_idx, idx in enumerate(indices[0]):
        # FAISS index indices are returned in an array of arrays
        if idx == -1 or idx >= len(active_chunks):
            continue
            
        score = scores[0][rank_idx]
        chunk = active_chunks[idx].copy()
        
        # Store the search score (cosine similarity since embeddings are normalized)
        chunk["score"] = float(score)
        # Keep track of original FAISS position
        chunk["original_rank"] = rank_idx + 1
        
        results.append(chunk)
        
    return results
