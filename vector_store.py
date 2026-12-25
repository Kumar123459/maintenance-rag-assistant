
from pathlib import Path

from langchain_chroma import Chroma


PERSIST_DIRECTORY = "vector_db"


def create_vector_store(chunks, embeddings):

    vector_store = Chroma(
        collection_name="maintenance_knowledge",
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )
    vector_store.reset_collection()
    vector_store.add_documents(chunks)

    return vector_store


def load_vector_store(embeddings):

    db_path = Path(PERSIST_DIRECTORY)

    if not db_path.exists():
        return None

    try:

        vector_store = Chroma(
            collection_name="maintenance_knowledge",
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embeddings
        )

        if vector_store._collection.count() == 0:
            return None

        return vector_store

    except Exception:
        return None
