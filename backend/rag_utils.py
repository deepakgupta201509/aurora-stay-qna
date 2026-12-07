import pickle
import os
from langchain_openai import ChatOpenAI
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import (
    CrossEncoderReranker,
)
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ChatOpenAI generates answers; os reads API credentials from deployment environment variables.


# Search the vector store and return each matching passage with its source metadata.
def retrieve(query: str, k: int = 2, vectorstore=None,bm25_retriever=None,rerank_model=None) -> list[str]:
    if vectorstore is None:
        raise ValueError("A vector store is required for retrieval.")
    if bm25_retriever is None:
            raise ValueError("A bm25_retriever is required for retrieval.")
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
        )
    candidate_k = k # max(10, k * 3)
    # Fetch from hybrid retriever
    bm25_retriever.k = candidate_k
    vector_retriever.search_kwargs["k"] = k
    candidates = hybrid_retriever.invoke(query)

    # Rerank and return top k
    compressor = CrossEncoderReranker(model=rerank_model, top_n=k)
    results= compressor.compress_documents(candidates, query)

    # Include source metadata so staff can verify each retrieved policy chunk.
    return [
        f"Content:\n{result.page_content}\n\nMetadata:\n{result.metadata}"
        for result in results
    ]


# Ask the LLM to answer from the retrieved policy evidence only.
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


# Run retrieval first, then generate a grounded answer for one request.
def rag(
    query: str,
    k: int = 3,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None,
    bm25_retriever=None,
    rerank_model=None,
):
    # Retrieve evidence before creating an answer.
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore,bm25_retriever=bm25_retriever,rerank_model=rerank_model)
    # If search found no evidence, return a safe manual-check message.
    if not retrieved_chunks:
        return (
            "The retrieved AuroraStay policy information is not sufficient to answer this question. Please verify the policy manually.",
            retrieved_chunks,
        )

    # Configure the model with request settings and Codespaces secrets.
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
    )
    # Return the answer together with its evidence for citations/review.
    answer = generate(query, retrieved_chunks, model)
    return answer.content, retrieved_chunks
