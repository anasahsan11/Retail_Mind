
"""
Day 21 - AI Agents: Tool Use
RetailMind AI

Tasks:
1. Create order lookup and inventory lookup tools.
2. Give tools clear descriptions.
3. Let Gemini select tools and fill arguments.
4. Handle multiple tools and missing results.
5. Connect the agent to the existing RAG knowledge base.
"""

import os
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "online_retail_II.xlsx"

VECTOR_DB_PATH = BASE_DIR / "vector_store" / "day18_faiss"


# ---------------------------------------------------------
# 2. LOAD DATASET AND EXISTING RAG DATABASE
# ---------------------------------------------------------

def load_components():

    # Load both sheets of the Online Retail II Excel file.
    sheets = pd.read_excel(DATA_PATH, sheet_name=None)

    df = pd.concat(sheets.values(), ignore_index=True)

    # Standardize column names.
    df.columns = df.columns.str.strip().str.lower()

    # Handle common column-name variations.
    df = df.rename(columns={
        "invoiceno": "invoice",
        "invoice no": "invoice",
        "stockcode": "stock_code",
        "customer id": "customer_id",
        "unitprice": "price"
    })

    # Required dataset columns.
    required_columns = [
        "invoice", "stock_code", "description",
        "quantity", "invoicedate", "price",
        "customer_id", "country"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {missing}"
        )

    # Load the same embedding model used in Day 18.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Reuse the existing FAISS knowledge base.
    vector_store = FAISS.load_local(
        str(VECTOR_DB_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("Dataset and RAG database loaded successfully!")

    return df, vector_store


# ---------------------------------------------------------
# 3. CREATE TOOLS
# ---------------------------------------------------------

def create_retail_tools(df, vector_store):

    @tool
    def order_status_lookup(invoice_no: str) -> str:
        """
        Look up an order using its invoice number.
        Returns transaction details and whether the invoice
        is recorded or marked as cancelled.
        """

        invoice_no = str(invoice_no).strip().upper()

        # Find all rows belonging to this invoice.
        order = df[
            df["invoice"].astype(str).str.upper() == invoice_no
        ]

        if order.empty:
            return f"No order found for invoice {invoice_no}."

        # UCI marks cancelled invoices with a C prefix.
        status = (
            "Cancelled"
            if invoice_no.startswith("C")
            else "Recorded transaction"
        )

        total = (
            order["quantity"] * order["price"]
        ).sum()

        return (
            f"Invoice: {invoice_no}\n"
            f"Transaction status: {status}\n"
            f"Customer ID: {order['customer_id'].iloc[0]}\n"
            f"Country: {order['country'].iloc[0]}\n"
            f"Products: {len(order)}\n"
            f"Total transaction value: £{total:.2f}\n"
            f"Note: Shipping or delivery status is not available "
            f"in this dataset."
        )

    @tool
    def inventory_lookup(stock_code: str) -> str:
        """
        Look up a product using its stock code.
        Returns product description, price and historical
        quantity sold in the transaction dataset.
        """

        stock_code = str(stock_code).strip().upper()

        # Find matching product transactions.
        product = df[
            df["stock_code"].astype(str).str.upper()
            == stock_code
        ]

        if product.empty:
            return f"No product found for stock code {stock_code}."

        # Exclude cancelled invoices and negative quantities
        # when calculating historical positive sales.
        sales = product[
            (~product["invoice"].astype(str).str.upper().str.startswith("C"))
            & (product["quantity"] > 0)
        ]

        if sales.empty:
            quantity_sold = 0
        else:
            quantity_sold = int(sales["quantity"].sum())

        description = product["description"].dropna()

        product_name = (
            description.iloc[0]
            if not description.empty
            else "Description unavailable"
        )

        price = product["price"].iloc[-1]

        return (
            f"Stock Code: {stock_code}\n"
            f"Product: {product_name}\n"
            f"Recorded unit price: £{price:.2f}\n"
            f"Historical quantity sold: {quantity_sold}\n"
            f"Note: Actual current warehouse stock is not "
            f"available in this dataset."
        )

    @tool
    def rag_knowledge_search(question: str) -> str:
        """
        Search the existing RetailMind knowledge base for
        product information and store policies.
        """

        documents = vector_store.similarity_search(
            question,
            k=5
        )

        if not documents:
            return "No relevant information found in the knowledge base."

        # Return retrieved context to the agent.
        # The agent will use this context to formulate its answer.
        context = "\n\n".join(
            doc.page_content for doc in documents
        )

        return context

    return [
        order_status_lookup,
        inventory_lookup,
        rag_knowledge_search
    ]


# ---------------------------------------------------------
# 4. CREATE THE AI AGENT
# ---------------------------------------------------------

def create_retail_agent(tools):

    # Reuse the Gemini model from Day 19.
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.2
    )

    # The agent selects and calls tools based on their descriptions.
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="""
        You are the RetailMind AI retail assistant.

        Use the available tools whenever the user asks
        about orders, products, inventory or store policies.

        You may call multiple tools for a question.

        If a tool returns no result, clearly inform the user.

        Never invent order or product information.

        The dataset contains transaction history only.
        Never claim to know actual delivery status or current
        warehouse stock.

        Use the RAG knowledge search for product information
        and store policies.
        """
    )

    return agent


# ---------------------------------------------------------
# 5. RUN THE AGENT
# ---------------------------------------------------------

def main():

    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY environment variable is not set."
        )

    # Load the dataset and existing knowledge base.
    df, vector_store = load_components()

    # Create the callable tools.
    tools = create_retail_tools(df, vector_store)

    # Create the agent with Gemini.
    agent = create_retail_agent(tools)

    print("\n========== RETAILMIND AI AGENT ==========")
    print("Ask about orders, products or store policies.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Agent stopped.")
            break

        if not question:
            continue

        # The agent decides which tools are needed.
        result = agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        # Display the final agent response.
        print("\nRetailMind AI:")

        print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
