
"""
Day 22 - Multi-Agent Orchestration
RetailMind AI

Tasks:
1. Create a workflow using LangGraph.
2. Route requests to support, order and inventory agents.
3. Share information through a common state.
4. Use a supervisor to coordinate agents.
5. Handle multi-agent requests.
"""

import os
import re
import operator

from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

# Reuse Day 21 dataset loading and tools.
from Day21_ai_agents_tool_use import (
    load_components,
    create_retail_tools
)


# ---------------------------------------------------------
# 1. SHARED STATE
# ---------------------------------------------------------

class AgentState(TypedDict):
    question: str

    # Multiple agents can add their results to this list.
    results: Annotated[list[str], operator.add]

    final_answer: str


# ---------------------------------------------------------
# 2. ROUTING DECISION
# ---------------------------------------------------------

class RouteDecision(BaseModel):
    agents: list[
        Literal["support", "order", "inventory"]
    ] = Field(
        description="Agents required to handle the user request."
    )


# ---------------------------------------------------------
# 3. CREATE SPECIALISED AGENTS
# ---------------------------------------------------------

def create_agents(tools):

    # Reuse Gemini from previous days.
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.2
    )

    # Map existing Day 21 tools by name.
    tool_map = {
        tool.name: tool for tool in tools
    }

    order_tool = tool_map["order_status_lookup"]
    inventory_tool = tool_map["inventory_lookup"]
    support_tool = tool_map["rag_knowledge_search"]

    # -----------------------------------------------------
    # ORDER AGENT
    # -----------------------------------------------------

    def order_agent(state: AgentState):

        question = state["question"]

        # Extract invoice number from the question.
        match = re.search(
            r"\bC?\d{6}\b",
            question,
            re.IGNORECASE
        )

        if not match:
            result = "Order agent: Invoice number was not provided."

        else:
            invoice_no = match.group(0)

            result = order_tool.invoke({
                "invoice_no": invoice_no
            })

            result = f"Order Agent:\n{result}"

        return {"results": [result]}

    # -----------------------------------------------------
    # INVENTORY AGENT
    # -----------------------------------------------------

    def inventory_agent(state: AgentState):

        question = state["question"]

        # Extract stock code from the question.
        match = re.search(
            r"(?:stock code|product(?: code)?|item)"
            r"\s*(?:is|:|#)?\s*([A-Za-z0-9-]+)",
            question,
            re.IGNORECASE
        )

        if not match:
            result = (
                "Inventory agent: Product stock code "
                "was not provided."
            )

        else:
            stock_code = match.group(1)

            result = inventory_tool.invoke({
                "stock_code": stock_code
            })

            result = f"Inventory Agent:\n{result}"

        return {"results": [result]}

    # -----------------------------------------------------
    # SUPPORT AGENT
    # -----------------------------------------------------

    def support_agent(state: AgentState):

        result = support_tool.invoke({
            "question": state["question"]
        })

        return {
            "results": [
                f"Support Agent:\n{result}"
            ]
        }

    # -----------------------------------------------------
    # SUPERVISOR
    # -----------------------------------------------------

    # Structured output makes routing decisions predictable.
    router = llm.with_structured_output(RouteDecision)

    def supervisor(state: AgentState):

        decision = router.invoke([
            (
                "system",
                """
                You are the RetailMind AI supervisor.

                Select the agents needed for the request.

                support:
                Product information and store policies.

                order:
                Order and invoice lookups.

                inventory:
                Product and stock code lookups.

                Select multiple agents when the question
                requires multiple types of information.

                Select only the required agents.
                """
            ),
            ("human", state["question"])
        ])

        # Remove duplicate agent names while preserving order.
        agents = list(dict.fromkeys(decision.agents))

        return {"agents": agents}

    # -----------------------------------------------------
    # FINAL SUPERVISOR
    # -----------------------------------------------------

    def final_supervisor(state: AgentState):

        context = "\n\n".join(state["results"])

        response = llm.invoke([
            (
                "system",
                """
                You are the final RetailMind AI supervisor.

                Combine the results returned by the agents
                into one clear answer.

                Do not invent missing information.
                Clearly mention when an agent could not
                find the requested information.
                """
            ),
            (
                "human",
                f"""
                User Question:
                {state['question']}

                Agent Results:
                {context}

                Prepare the final response.
                """
            )
        ])

        return {
            "final_answer": response.content
        }

    return (
        llm,
        supervisor,
        order_agent,
        inventory_agent,
        support_agent,
        final_supervisor
    )


# ---------------------------------------------------------
# 4. BUILD LANGGRAPH WORKFLOW
# ---------------------------------------------------------

def build_workflow(
    supervisor,
    order_agent,
    inventory_agent,
    support_agent,
    final_supervisor
):

    workflow = StateGraph(AgentState)

    # Register graph nodes.
    workflow.add_node("supervisor", supervisor)
    workflow.add_node("order_agent", order_agent)
    workflow.add_node("inventory_agent", inventory_agent)
    workflow.add_node("support_agent", support_agent)
    workflow.add_node("final_supervisor", final_supervisor)

    # Start with the supervisor.
    workflow.add_edge(START, "supervisor")

    # Route the request to the required agents.
    def route_agents(state):

        routes = {
            "order": "order_agent",
            "inventory": "inventory_agent",
            "support": "support_agent"
        }

        selected_agents = state.get("agents", [])

        if not selected_agents:
            return "final_supervisor"

        # Send the same question to each selected agent.
        return [
            Send(
                routes[agent],
                {
                    "question": state["question"],
                    "results": []
                }
            )
            for agent in selected_agents
        ]

    workflow.add_conditional_edges(
        "supervisor",
        route_agents
    )

    # Wait for the selected agents to finish.
    workflow.add_edge(
        ["order_agent", "inventory_agent", "support_agent"],
        "final_supervisor"
    )

    workflow.add_edge("final_supervisor", END)

    return workflow.compile()


# ---------------------------------------------------------
# 5. MAIN EXECUTION
# ---------------------------------------------------------

def main():

    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY environment variable is not set."
        )

    # Load the same dataset and FAISS database from Day 21.
    df, vector_store = load_components()

    # Reuse the Day 21 tools.
    tools = create_retail_tools(df, vector_store)

    # Create specialised agents and supervisors.
    (
        llm,
        supervisor,
        order_agent,
        inventory_agent,
        support_agent,
        final_supervisor
    ) = create_agents(tools)

    # Build the multi-agent workflow.
    graph = build_workflow(
        supervisor,
        order_agent,
        inventory_agent,
        support_agent,
        final_supervisor
    )

    print("\n========== RETAILMIND AI ==========")
    print("Multi-Agent Orchestration")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Assistant stopped.")
            break

        if not question:
            continue

        # Run the complete workflow.
        result = graph.invoke({
            "question": question,
            "results": [],
            "final_answer": ""
        })

        print("\nRetailMind AI:")
        print(result["final_answer"])


if __name__ == "__main__":
    main()
