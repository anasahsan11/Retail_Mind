
# Day 19: RAG Pipeline - Grounded Q&A

import os
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB_PATH = BASE_DIR / "vector_store" / "day18_faiss"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_FILE = OUTPUT_DIR / "day19_rag_answers.txt"

RELEVANCE_THRESHOLD = 0.30


# Check Gemini API key
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("Please configure your GOOGLE_API_KEY first.")


# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# Check and load Day 18 FAISS database
if not (VECTOR_DB_PATH / "index.faiss").exists():
    raise FileNotFoundError("Day 18 FAISS database not found.")

vector_db = FAISS.load_local(
    str(VECTOR_DB_PATH),
    embedding_model,
    allow_dangerous_deserialization=True
)

print("Day 18 FAISS database loaded successfully!")


# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2
)


# Create RAG prompt
prompt = ChatPromptTemplate.from_template("""
You are a RetailMind AI customer support assistant.

Answer the question using ONLY the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not invent product details or store policies.
3. If the answer is not available in the context, say:
   "I don't have enough information in the available knowledge base."
4. Mention the supporting source numbers in your answer.
5. Keep the answer simple and clear.

Context:
{context}

Question:
{question}

Answer:
""")

rag_chain = prompt | llm | StrOutputParser()


# Save question, answer and supporting sources
def save_output(question, answer, relevant_docs):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "a", encoding="utf-8") as file:

        file.write("\n" + "=" * 60 + "\n")
        file.write("USER QUESTION\n")
        file.write(question + "\n")

        file.write("\nGENERATED ANSWER\n")
        file.write(answer + "\n")

        file.write("\nSUPPORTING SOURCES\n")

        for i, (document, score) in enumerate(relevant_docs, start=1):

            file.write(f"\nSource {i}\n")
            file.write(document.page_content + "\n")
            file.write(f"Relevance Score: {score:.4f}\n")

        file.write("=" * 60 + "\n")

    print(f"\nOutput saved to: {OUTPUT_FILE}")


# Ask a question using the RAG pipeline
def ask_question(question):

    # Retrieve the five most relevant documents
    results = vector_db.similarity_search_with_relevance_scores(
        question,
        k=5
    )

    # Filter documents using the relevance threshold
    relevant_docs = [
        (document, score)
        for document, score in results
        if score >= RELEVANCE_THRESHOLD
    ]

    # Handle questions without relevant context
    if not relevant_docs:

        answer = "I don't have enough information in the available knowledge base."

        print("\nAnswer:")
        print(answer)

        save_output(question, answer, relevant_docs)
        return

    # Prepare context with source information
    context_parts = []

    for i, (document, score) in enumerate(relevant_docs, start=1):

        metadata = document.metadata

        if metadata.get("type") == "product":

            source = (
                f"Product ID: {metadata.get('product_id', '')}, "
                f"Product: {metadata.get('product_name', '')}"
            )

        else:
            source = metadata.get("source", "Policy document")

        context_parts.append(
            f"[Source {i}: {source}]\n{document.page_content}"
        )

    context = "\n\n".join(context_parts)

    # Generate answer using Gemini
    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    # Display generated answer
    print("\n========== ANSWER ==========")
    print(answer)

    # Display supporting sources
    print("\n========== SUPPORTING SOURCES ==========")

    for i, (document, score) in enumerate(relevant_docs, start=1):

        print(f"\nSource {i}")
        print("Content:", document.page_content)
        print("Relevance Score:", round(float(score), 4))

    # Save interaction to output file
    save_output(question, answer, relevant_docs)


# Main program
if __name__ == "__main__":

    print("\n========== RETAILMIND AI - RAG ASSISTANT ==========")
    print("Ask product or store policy questions.")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":

            print("\nRAG assistant stopped.")
            break

        if not question:
            continue

        ask_question(question)
