
import os

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage


def generate_answer(question, retrieved_documents):

    if not retrieved_documents:
        return (
            "Sorry, I don't have information about that "
            "in the available maintenance documents."
        )

    context = ""

    for index, doc in enumerate(
        retrieved_documents, start=1
    ):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        context += f"""
Source {index}: {source}
Page: {page}

Content:
{doc.page_content}

"""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    llm = ChatGroq(
        model=os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile"
        ),
        temperature=0,
        api_key=api_key
    )

    system_prompt = """
You are an industrial maintenance AI assistant.

Answer the user's question using ONLY the
retrieved maintenance document content.

Rules:
1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer is unavailable, respond exactly:

Sorry, I don't have information about that
in the available maintenance documents.

4. If information is incomplete, explain that clearly.
5. Keep answers simple and professional.

Retrieved Context:
""" + context

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ])

    return response.content
