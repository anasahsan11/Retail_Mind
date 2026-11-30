# Day 18: RAG Foundations - Vector Database

import os
import pandas as pd

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

DATA_PATH = "data/fashion-product-images-small/styles.csv"
POLICY_PATH = "data/product_policy.txt"

# FAISS database will be saved here.
VECTOR_DB_PATH = "vector_store/day18_faiss"

# Search result CSV will be saved here.
OUTPUT_PATH = "output"
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Use GPU if available, otherwise use CPU.
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

print("Using device:", DEVICE)


# --------------------------------------------------
# 2. Load product metadata
# --------------------------------------------------

# Read product information from the existing dataset.
products = pd.read_csv(
    DATA_PATH,
    engine="python",
    on_bad_lines="warn"
)

# Keep only the required product columns.
products = products[
    ["id", "productDisplayName", "articleType", "usage", "season"]
]

# Remove records without product IDs or names.
products = products.dropna(
    subset=["id", "productDisplayName"]
)

# Replace other missing values with empty strings.
products = products.fillna("")

print("Products loaded:", len(products))


# --------------------------------------------------
# 3. Convert products into documents
# --------------------------------------------------

documents = []

# Each product becomes one searchable document.
for _, product in products.iterrows():

    product_text = (
        f"Product Name: {product['productDisplayName']}\n"
        f"Category: {product['articleType']}\n"
        f"Usage: {product['usage']}\n"
        f"Season: {product['season']}"
    )

    # Store product details along with its text.
    documents.append(
        Document(
            page_content=product_text,
            metadata={
                "type": "product",
                "product_id": str(product["id"]),
                "product_name": str(product["productDisplayName"])
            }
        )
    )


# --------------------------------------------------
# 4. Load policy and FAQ documents
# --------------------------------------------------

# Read the existing store policy file.
with open(POLICY_PATH, "r", encoding="utf-8") as file:
    policy_text = file.read()

# Add the policy as a separate document.
documents.append(
    Document(
        page_content=policy_text,
        metadata={"type": "policy", "source": "product_policy.txt"}
    )
)

print("Total source documents:", len(documents))


# --------------------------------------------------
# 5. Split documents into smaller chunks
# --------------------------------------------------

# Split long documents into manageable pieces.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))


# --------------------------------------------------
# 6. Load the sentence embedding model
# --------------------------------------------------

# This model converts text into numerical vectors.
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": True}
)



# --------------------------------------------------
# 7. Create or load the FAISS vector database
# --------------------------------------------------

# Check whether a saved FAISS database already exists.
if os.path.exists(os.path.join(VECTOR_DB_PATH, "index.faiss")):

    # Load the existing database instead of generating embeddings again.
    print("\nLoading existing FAISS database...")

    vector_db = FAISS.load_local(
        VECTOR_DB_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

else:

    # Create embeddings and store them in FAISS for the first time.
    print("\nCreating FAISS vector database...")

    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    # Save the database for future searches.
    vector_db.save_local(VECTOR_DB_PATH)

    print("FAISS database saved:", VECTOR_DB_PATH)

print("FAISS database ready!")

# --------------------------------------------------
# 9. Perform semantic search
# --------------------------------------------------

def search_knowledge_base(query, top_k=5):

    # Find the most relevant chunks for the query.
    results = vector_db.similarity_search_with_relevance_scores(
        query,
        k=top_k
    )

    search_results = []

    for document, score in results:

        search_results.append({
            "Content": document.page_content,
            "Type": document.metadata.get("type", ""),
            "Product ID": document.metadata.get("product_id", ""),
            "Product Name": document.metadata.get("product_name", ""),
            "Similarity": round(float(score), 4)
        })

    return pd.DataFrame(search_results)


# --------------------------------------------------
# 10. Test the knowledge base
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== SEMANTIC SEARCH ==========")

    # Enter a question or product description.
    query = input("Enter your search query: ")

    # Retrieve the top 5 matching chunks.
    results = search_knowledge_base(query)

    # Display the search results.
    print("\nTop matching results:")
    print(results.to_string(index=False))

    # Save the results for inspection.
    results.to_csv(
        os.path.join(OUTPUT_PATH, "day18_search_results.csv"),
        index=False
    )

    print("\nSearch results saved successfully!")
    print("Day 18 completed successfully!")