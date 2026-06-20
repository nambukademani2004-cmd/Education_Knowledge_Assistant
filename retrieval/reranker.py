import streamlit as st
from flashrank import Ranker, RerankRequest

@st.cache_resource
def get_reranker():
    """
    Loads and caches the FlashRank Ranker model.
    Utilizes @st.cache_resource to load the model only once.
    """
    try:
        # Defaults to "ms-marco-MiniLM-L-6-v2" which is small (~110MB) and extremely fast
        ranker = Ranker()
        return ranker
    except Exception as e:
        st.error(f"Failed to initialize FlashRank: {e}")
        raise e

def rerank_passages(query: str, passages, top_n: int = 5):
    """
    Reranks passages based on relevance to the query using FlashRank.
    
    Args:
        query (str): The search query
        passages (list of dict): Chunks retrieved by the similarity search
        top_n (int): Number of top reranked chunks to return
        
    Returns:
        list of dict: Reranked list of chunks, sorted by relevance score desc
    """
    if not passages:
        return []
        
    # Format passages for FlashRank: must have 'id' and 'text' fields
    flash_passages = []
    for i, passage in enumerate(passages):
        flash_passages.append({
            "id": i,
            "text": passage["text"],  # Evaluate the context-injected chunk text
            "meta": passage
        })
        
    try:
        ranker = get_reranker()
        rerank_request = RerankRequest(query=query, passages=flash_passages)
        
        # Run reranking
        results = ranker.rerank(rerank_request)
        
        reranked_results = []
        for rank_idx, res in enumerate(results[:top_n]):
            # Retrieve the original passage dictionary stored in metadata
            passage_data = res["meta"].copy()
            # Attach FlashRank score
            passage_data["rerank_score"] = float(res["score"])
            passage_data["rerank_rank"] = rank_idx + 1
            reranked_results.append(passage_data)
            
        return reranked_results
    except Exception as e:
        print(f"Error during FlashRank reranking: {e}. Falling back to FAISS scores.")
        # Fallback to original similarity order if reranker fails
        fallback_results = []
        for rank_idx, passage in enumerate(passages[:top_n]):
            passage_data = passage.copy()
            passage_data["rerank_score"] = passage_data.get("score", 0.0)
            passage_data["rerank_rank"] = rank_idx + 1
            fallback_results.append(passage_data)
        return fallback_results
