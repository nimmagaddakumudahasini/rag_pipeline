## this will create the indexing and stuff and then store it so that this is not required to run everytime

import os
from src.components.ingestion import load_and_chunk_documents
from src.components.query_engine import initialize_settings
from llama_index.core import VectorStoreIndex

def build_and_save_index():
    print("Initializing settings....\n")
    initialize_settings() ## initializing settings for the first time offline so that when creating the index offline we dont need to worry about it

    print("Chunking the documents into nodes\n")
    _, nodes = load_and_chunk_documents()

    print("Building vector store index out of the nodes...\n")
    vector_index = VectorStoreIndex(nodes=nodes)

    persist_dir = "./storage"
    os.makedirs(persist_dir, exist_ok=True) ## this parameter means if the folder exists, dont raise an error

    vector_index.storage_context.persist(persist_dir=persist_dir)
    print(f"Nodes sucessfully indexed and persisted to the {persist_dir} directory")

if __name__ == "__main__":
    build_and_save_index()
## this makes sure when this module is imported it is not run again
# so this will compute the index and arrange them only if this particular file is ran
