Persistence in llama index basically means saving your processed data into a database so you dont have to rebuild it every time you run the program

as RAM clears up as the program stops running

storage context is a container that manages the data components like docstore, index_store, vector stores which is used to load, persist and interface with indexed data
components - 
- docstore = saves the actual nodes created from the files
- index_store = metadata of how the indexes are arranged and organised
- vector_store = stores the embeddings used for searching
- graph_store = holds the relationship data if the app uses knowledge graph