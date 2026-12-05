import os
from src.config import settings
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers.fusion_retriever import QueryFusionRetriever
from llama_index.core import StorageContext, load_index_from_storage

def build_hybrid_retriever():
    persist_dir = "./storage"

    if not os.path.exists(persist_dir):
        raise FileNotFoundError(f"index storage not found at {persist_dir}. Run 'build_index.py' first.\n")

    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    vector_index = load_index_from_storage(storage_context=storage_context)

    nodes = list(storage_context.docstore.docs.values())

    print(len(nodes))
    print(nodes[0].get_content()[:1000])

    vector_retriever = vector_index.as_retriever(
        similarity_top_k = settings.get("retrieval", "similarity_top_k_vector")
    )

    bm25_retriever = BM25Retriever.from_defaults(
        docstore=storage_context.docstore,
        similarity_top_k=settings.get("retrieval", "similarity_top_k_bm25")
    )

    hybrid_retriver = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=settings.get("retrieval", "similarity_top_k_hybrid"),
        num_queries=1, # sometimes for fusion llm like to create multiple sub queries, this tells it to use the users query as is
        mode=settings.get("retrieval", "mode"), # this is set to reciprocal reranking which is going to take the results and ranks from both retrievers and then computes ranks for all the doucments on both using formula that takes the documents rank on both retrievers into account
        use_async=True ## this is going to let both the retrivers work at the same time
    )

    return hybrid_retriver
