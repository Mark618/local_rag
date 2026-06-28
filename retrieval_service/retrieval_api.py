import os
import pickle
import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# 1. Path Configuration
EMBED_MODEL_NAME = "../data_pipeline/model/embeddinggemma-300m"
BM25_INDEX_PATH = "../data_pipeline/cache/bm25_index.pkl"
CHROMA_HOST = "localhost"

app = FastAPI(title="Hybrid RAG Retrieval Microservice")

# 2. Lazy Global Initializations
print("Hydrating Embedding Model and Chroma Client...")
embedding_model = SentenceTransformer(EMBED_MODEL_NAME)
chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=8000)
collection = chroma_client.get_collection(name="ai_thesis_papers")

# Data Transfer Objects
class QueryRequest(BaseModel):
    query: str
    top_n: int = 3

class ChunkResponse(BaseModel):
    text: str
    score: float

# Helper function to reload the index to capture new FTP files dynamically
def load_bm25_corpus():
    if not os.path.exists(BM25_INDEX_PATH):
        raise HTTPException(status_code=500, detail="Sparse BM25 index file missing on shared volume.")
    with open(BM25_INDEX_PATH, "rb") as f:
        return pickle.load(f)

# =====================================================================
# API ROUTE: HYBRID RETRIEVAL ENGINE
# =====================================================================
@app.post("/api/v1/retrieve", response_model=list[ChunkResponse])
async def retrieve_context(payload: QueryRequest):
    try:
        query = payload.query
        top_n = payload.top_n
        
        # 1. Asymmetric Dense Search
        query_vector = embedding_model.encode(query, prompt="query: ").tolist()
        dense_results = collection.query(query_embeddings=[query_vector], n_results=15)
        dense_texts = dense_results["documents"][0]

        # 2. Sparse BM25 Search
        existing_corpus = load_bm25_corpus()
        bm25 = BM25Okapi(existing_corpus)
        tokenized_query = query.lower().split()
        scores = bm25.get_scores(tokenized_query)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        # 3. Reciprocal Rank Fusion Execution Matrix
        rrf_scores = {}
        
        # Factor Dense Positions
        for rank_idx, text in enumerate(dense_texts):
            rrf_scores[text] = rrf_scores.get(text, 0.0) + (1.0 / (60 + (rank_idx + 1)))
            
        # Factor Sparse Positions
        for rank_idx, idx in enumerate(ranked_indices[:15]):
            text = " ".join(existing_corpus[idx])
            rrf_scores[text] = rrf_scores.get(text, 0.0) + (1.0 / (60 + (rank_idx + 1)))
            
        # Sort and Format Top Output Payloads
        final_ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        response_data = [
            ChunkResponse(text=chunk[0], score=chunk[1]) 
            for chunk in final_ranked[:top_n]
        ]
        return response_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval system failure: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Expose API Endpoint on Port 8002
    uvicorn.run(app, host="0.0.0.0", port=8002)