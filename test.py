import os
from llama_index.core import Document, Settings, VectorStoreIndex, SimpleDirectoryReader
import nest_asyncio
nest_asyncio.apply()
## llama_index usually runs multiple things at one for efficiency, which is asynchronous so this is going to let that happen as python usually runs synchronously

documents = SimpleDirectoryReader(input_files=["data/source.pdf"]).load_data()
## this is a llama_index's file reader, reads it and converts it into llama's document objects
print(documents[0].metadata)

print(type(documents))
print(len(documents))
print(type(documents[0]))
print(documents[0].text[:1000])