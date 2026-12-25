
def retrieve_documents(vector_store, question, top_k=4):

    results = vector_store.similarity_search(
        question,
        k=top_k
    )

    return results
