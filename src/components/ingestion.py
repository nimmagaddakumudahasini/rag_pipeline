## this file here will take the document, parse it, split it and return the nodes and the documents
## documents is the parsed version of the pdf
## nodes are the ones which are split and overlapped into sections so the context remains, and the nodes are ordered the metadata also contains the number of the node in the list of nodes
import os
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
# contains the chunk size and overlap
from src.config import settings

# this functions will do the job, pass the directory name containing the data
def load_and_chunk_documents(data_path = "data/source.pdf"):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Source file not found at {data_path}")

    documents = SimpleDirectoryReader(input_files=[data_path]).load_data()
    splitter = SentenceSplitter(chunk_overlap=settings.get("ingestion", "chunk_overlap"), chunk_size=settings.get("ingestion", "chunk_size"))
    nodes = splitter.get_nodes_from_documents(documents=documents)

    print(f"length of documents : {len(documents)}\n")
    print(f"type of documents : {type(documents)}\n")
    print(documents[0].text[0 : 1000])
    return documents, nodes