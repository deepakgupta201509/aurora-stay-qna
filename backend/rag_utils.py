
from langchain_openai import ChatOpenAI
import os


def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    if vectorstore is None:
        raise ValueError("A vector store is required for retrieval.")
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    results = vectorstore.similarity_search(query, k=k)
    return [
        f"Content:\n{result.page_content}\n\nMetadata:\n{result.metadata}"
        for result in results
    ]


def generate(query, retrieved_chunks, model):
    prompt = f"""
    You are an internal assistant helping AuroraStay hotel staff answer guest questions.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only facts explicitly supported by the retrieved AuroraStay policy information.
    2. Do not add outside knowledge or assumptions.
    3. Answer directly and include relevant conditions, exceptions, fees, and property-specific limits.
    4. Do not invent policy details or treat a general rule as property-specific.
    5. If the information is insufficient, say: "The retrieved AuroraStay policy information is not sufficient to answer this question. Please verify the policy manually."
    6. If retrieved chunks conflict, describe the conflict and recommend checking the reservation confirmation or current property profile where relevant.
    7. Keep the answer concise. Supporting chunks and source metadata are returned separately for verification.

    Answer:
    """
    return model.invoke(prompt)


def rag(
    query: str,
    k: int = 3,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None,
):
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    if not retrieved_chunks:
        return (
            "The retrieved AuroraStay policy information is not sufficient to answer this question. Please verify the policy manually.",
            retrieved_chunks,
        )

    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
    )
    answer = generate(query, retrieved_chunks, model)
    return answer.content, retrieved_chunks
