import streamlit as st
from sentence_transformers import SentenceTransformer

@st.cache_resource
def get_embedding_model():
    """
    Loads and caches the BAAI/bge-small-en-v1.5 SentenceTransformer model.
    Using @st.cache_resource ensures the model is loaded into memory only once
    across multiple sessions and runs.
    """
    try:
        # BAAI/bge-small-en-v1.5 outputs 384-dimensional dense vectors
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        return model
    except Exception as e:
        st.error(f"Failed to load sentence-transformer model: {e}")
        # Fallback to load on the fly or raise
        raise e

def generate_embeddings(texts, model=None):
    """
    Generates normalized embeddings for a list of text inputs.
    
    Args:
        texts (list of str): Chunks of text
        model (SentenceTransformer, optional): Cached model instance
        
    Returns:
        numpy.ndarray: Embedding matrix of shape (len(texts), 384)
    """
    if not texts:
        return None
    
    if model is None:
        model = get_embedding_model()

    # normalize_embeddings=True allows us to use Inner Product (IP) in FAISS 
    # as a direct measure of Cosine Similarity.
    embeddings = model.encode(
        texts, 
        show_progress_bar=False, 
        normalize_embeddings=True
    )
    return embeddings
