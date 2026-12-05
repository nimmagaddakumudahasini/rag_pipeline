# this file will integrate the retriever from its file and combine it with the embedding model to create the query engine
## this also sets the global settings of the llama index
import os
from src.components.retrievers import build_hybrid_retriever
from src.components.ingestion import load_and_chunk_documents
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from src.config import settings
from llama_index.core import Settings
from llama_index.core.query_engine import RetrieverQueryEngine

_intialized = False

def initialize_settings():
    global _intialized

    if _intialized:
        return
    llm = GoogleGenAI(
        model = settings.get("llm", "model_name"),
        api_key=settings.gemini_api_key,
        temperature=settings.get("llm", "temperature"),
    )
    Settings.llm = llm
    embed_model = HuggingFaceEmbedding(model_name=settings.get("embedding", "model_name"))
    Settings.embed_model = embed_model

    _intialized = True

def get_query_engine():
    initialize_settings()
    print(f"Embed model  {Settings.embed_model}\n")
    hybrid_retriever = build_hybrid_retriever()

    query_engine = RetrieverQueryEngine.from_args(retriever=hybrid_retriever, response_mode="compact")
    return query_engine