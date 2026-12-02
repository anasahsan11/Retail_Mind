
"""
Day 20 - Advanced RAG: Re-ranking and Evaluation
RetailMind AI

Tasks:
1. Hybrid retrieval: BM25 keyword search + FAISS vector search.
2. Re-rank retrieved documents using a Cross-Encoder.
3. Evaluate using a small curated Q&A dataset.
4. Measure Faithfulness and Answer Relevancy using RAGAS.
5. Compare Day 19 baseline with Day 20 and save the better configuration.
"""

import os
import json
import pandas as pd

from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from sentence_transformers import CrossEncoder

from ragas import EvaluationDataset, evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


# ---------------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

VECTOR_DB_PATH = BASE_DIR / "vector_store" / "day18_faiss"
OUTPUT_DIR = BASE_DIR / "output"

RESULTS_FILE = OUTPUT_DIR / "day20_rag_evaluation.csv"
CONFIG_FILE = OUTPUT_DIR / "day20_best_config.txt"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

GEMINI_MODEL = "gemini-3.8-flash"

TOP_K = 5
CANDIDATE_K = 10
RELEVANCE_THRESHOLD = 0.30


# ---------------------------------------------------------
# 2. CURATED Q&A EVALUATION DATASET
# ---------------------------------------------------------

# Questions and reference answers are based on the
# product information retrieved and verified in Day 19.

EVALUATION_QUESTIONS = [
    {
        "question": "What is the usage and season of Basics Men Blue Checked Shirt?",
        "reference": (
            "The usage is Casual and the season is Summer."
        )
    },
    {
        "question": "What is the category of Basics Men Blue Shirt?",
        "reference": "The product category is Shirts."
    },
    {
        "question": "Which blue casual shirts for men are available?",
        "reference": (
            "Basics Men Blue Checked Shirt and "
            "Basics Men Blue Shirt are available."
        )
    },
    {
        "question": "What is the product ID of Basics Men Blue Checked Shirt?",
        "reference": "The product ID is 41610."
    }
]


# ---------------------------------------------------------
# 3. LOAD MODELS AND VECTOR DATABASE
# ---------------------------------------------------------

def load_components():

    # Load the same embedding model used in Day 18.
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Reuse the existing Day 18 FAISS database.
    vector_store = FAISS.load_local(
        str(VECTOR_DB_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Gemini is used for answer generation and RAGAS judging.
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0.2
    )

    # Cross-Encoder scores question-document pairs.
    reranker = CrossEncoder(RERANKER_MODEL)

    print("FAISS database and models loaded successfully!")

    return embeddings, vector_store, llm, reranker


# ---------------------------------------------------------
# 4. DAY 19 BASELINE: VECTOR SEARCH
# ---------------------------------------------------------

def vector_retrieval(vector_store, question):

    # Retrieve the top 5 documents using vector similarity.
    results = vector_store.similarity_search_with_relevance_scores(
        question,
        k=TOP_K
    )

    # Apply the same relevance threshold used in Day 19.
    documents = [
        doc for doc, score in results
        if score >= RELEVANCE_THRESHOLD
    ]

    return documents


# ---------------------------------------------------------
# 5. DAY 20: HYBRID RETRIEVAL
# ---------------------------------------------------------

def hybrid_retrieval(vector_store, bm25_retriever, question):

    # Retrieve documents using keyword search.
    keyword_docs = bm25_retriever.invoke(question)

    # Retrieve documents using vector search.
    vector_docs = vector_store.similarity_search(
        question,
        k=CANDIDATE_K
    )

    # Merge both result lists and remove duplicate documents.
    combined_docs = []
    seen_content = set()

    for doc in keyword_docs + vector_docs:

        if doc.page_content not in seen_content:
            combined_docs.append(doc)
            seen_content.add(doc.page_content)

    return combined_docs


# ---------------------------------------------------------
# 6. CROSS-ENCODER RE-RANKING
# ---------------------------------------------------------

def rerank_documents(reranker, question, documents):

    if not documents:
        return []

    # Create question-document pairs for the Cross-Encoder.
    pairs = [
        [question, doc.page_content]
        for doc in documents
    ]

    # Calculate relevance scores.
    scores = reranker.predict(pairs)

    # Sort documents from highest to lowest score.
    ranked_docs = sorted(
        zip(documents, scores),
        key=lambda item: item[1],
        reverse=True
    )

    # Return only the top 5 documents.
    return [
        doc for doc, score in ranked_docs[:TOP_K]
    ]


# ---------------------------------------------------------
# 7. GENERATE ANSWER USING RETRIEVED CONTEXT
# ---------------------------------------------------------

def generate_answer(llm, question, documents):

    if not documents:
        return "I don't have enough information to answer this question."

    # Combine retrieved documents into one context.
    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are the RetailMind AI assistant.

            Answer using only the supplied context.
            Do not use outside knowledge or invent information.
            If the answer is not present in the context,
            clearly say that you do not have enough information.
            """
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}"
        )
    ])

    response = llm.invoke(
        prompt.format(
            context=context,
            question=question
        )
    )

    return response.content


# ---------------------------------------------------------
# 8. PREPARE DATA FOR RAGAS EVALUATION
# ---------------------------------------------------------

def prepare_evaluation_data(
    llm,
    retrieval_function,
    questions
):

    evaluation_data = []

    for item in questions:

        question = item["question"]

        print(f"\nEvaluating question: {question}")

        # Retrieve relevant documents.
        documents = retrieval_function(question)

        # Extract document text for RAGAS.
        contexts = [
            doc.page_content for doc in documents
        ]

        # Generate the answer.
        answer = generate_answer(
            llm,
            question,
            documents
        )

        evaluation_data.append({
            "user_input": question,
            "retrieved_contexts": contexts,
            "response": answer,
            "reference": item["reference"]
        })

    return evaluation_data


# ---------------------------------------------------------
# 9. EVALUATE USING RAGAS
# ---------------------------------------------------------

def evaluate_rag(
    evaluation_data,
    llm,
    embeddings,
    config_name
):

    # Convert the evaluation records into a RAGAS dataset.
    dataset = EvaluationDataset.from_list(evaluation_data)

    # Wrap existing LangChain models for RAGAS.
    evaluator_llm = LangchainLLMWrapper(llm)

    evaluator_embeddings = LangchainEmbeddingsWrapper(
        embeddings
    )

    # Evaluate answer faithfulness and answer relevance.
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy()
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    # Convert individual evaluation results into a DataFrame.
    result_df = result.to_pandas()

    faithfulness = result_df["faithfulness"].mean()
    answer_relevancy = result_df["answer_relevancy"].mean()

    # Use the mean of the two metrics to compare configurations.
    average_score = (
        faithfulness + answer_relevancy
    ) / 2

    print(f"\n{config_name} Results")
    print(f"Faithfulness: {faithfulness:.4f}")
    print(f"Answer Relevancy: {answer_relevancy:.4f}")
    print(f"Average Score: {average_score:.4f}")

    return {
        "configuration": config_name,
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "average_score": average_score
    }


# ---------------------------------------------------------
# 10. MAIN EXECUTION
# ---------------------------------------------------------

def main():

    # Check whether the Gemini API key is available.
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY environment variable is not set."
        )

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load all required components.
    embeddings, vector_store, llm, reranker = load_components()

    # Build BM25 keyword search from the documents
    # already stored inside the FAISS database.
    all_documents = list(
        vector_store.docstore._dict.values()
    )

    bm25_retriever = BM25Retriever.from_documents(
        all_documents
    )

    bm25_retriever.k = CANDIDATE_K

    # -----------------------------------------------------
    # A. EVALUATE DAY 19 BASELINE
    # -----------------------------------------------------

    print("\n========== DAY 19 BASELINE ==========")

    baseline_data = prepare_evaluation_data(
        llm,
        lambda question: vector_retrieval(
            vector_store,
            question
        ),
        EVALUATION_QUESTIONS
    )

    baseline_result = evaluate_rag(
        baseline_data,
        llm,
        embeddings,
        "Day 19 - Vector Search"
    )

    # -----------------------------------------------------
    # B. EVALUATE DAY 20 HYBRID + RE-RANKING
    # -----------------------------------------------------

    print("\n========== DAY 20 ADVANCED RAG ==========")

    def day20_retrieval(question):

        candidates = hybrid_retrieval(
            vector_store,
            bm25_retriever,
            question
        )

        return rerank_documents(
            reranker,
            question,
            candidates
        )

    day20_data = prepare_evaluation_data(
        llm,
        day20_retrieval,
        EVALUATION_QUESTIONS
    )

    day20_result = evaluate_rag(
        day20_data,
        llm,
        embeddings,
        "Day 20 - Hybrid + Re-ranking"
    )

    # -----------------------------------------------------
    # C. COMPARE AND SELECT THE BETTER CONFIGURATION
    # -----------------------------------------------------

    results = [
        baseline_result,
        day20_result
    ]

    results_df = pd.DataFrame(results)

    # Save evaluation scores.
    results_df.to_csv(
        RESULTS_FILE,
        index=False
    )

    # Select the configuration with the highest average score.
    best_result = max(
        results,
        key=lambda item: item["average_score"]
    )

    # Save the selected configuration and its scores.
    best_config = {
        "best_configuration": best_result["configuration"],
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "reranker_model": RERANKER_MODEL,
        "faithfulness": float(best_result["faithfulness"]),
        "answer_relevancy": float(best_result["answer_relevancy"]),
        "average_score": float(best_result["average_score"])
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as file:
        file.write(
            json.dumps(best_config, indent=4)
        )

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nBest Configuration:")
    print(best_result["configuration"])

    print("\nEvaluation results saved to:", RESULTS_FILE)
    print("Best configuration saved to:", CONFIG_FILE)


if __name__ == "__main__":
    main()
