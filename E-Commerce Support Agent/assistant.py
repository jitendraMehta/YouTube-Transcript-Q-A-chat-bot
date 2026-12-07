from models import llm, embedding
from langchain_community.document_loaders import  TextLoader, JSONLoader, CSVLoader, BSHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.messages  import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool


#loader
base_path = "./RAG/E-Commerce Support Agent/support_docs"
policy_docs = (
    JSONLoader(file_path=f"{base_path}/policies/return_rules.json", jq_schema=".return_policies[]", text_content=False).load()
    + TextLoader(file_path=f"{base_path}/policies/warranty_terms.txt", encoding="utf-8").load()
)

manual_docs = (
    CSVLoader(file_path=f"{base_path}/manuals/error_codes.csv", encoding="utf-8").load()
    + BSHTMLLoader(file_path=f"{base_path}/manuals/voltbook_setup_guide.html").load()
)

#splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)

policy_txt_splitter = text_splitter.split_documents(policy_docs)
manual_txt_splitter = text_splitter.split_documents(manual_docs)

#vector store
policies_db = Chroma.from_documents(documents=policy_txt_splitter, embedding=embedding, collection_name="eCommerce_policies")
manuals_db = Chroma.from_documents(documents=manual_txt_splitter, embedding=embedding, collection_name="eCommerce_manuals")

policy_retriever = policies_db.as_retriever(search_kwargs={"k": 2})
manuals_retriever = manuals_db.as_retriever(search_kwargs={"k": 2})


#tool
@tool
def search_policies(query: str) -> str:
    """ Search VoltGear return windows, refund modes, dead pixel rules, and warranty coverage. """
    results = policy_retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in results])

@tool
def search_manuals(query: str) -> str:
    """ Search VoltGear device troubleshooting manuals, LED blinking codes, charging fixes, and setup steps. """
    results = manuals_retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in results])

@tool
def check_order_status(order_id: str) -> str:
    """Look up live customer order details (item, delivery status, days since delivery, payment method) by order ID."""
    orders = {
        "ORD-101": {"item": "VoltBuds Pro", "status": "Delivered", "days_ago": 5, "payment": "UPI"},
        "ORD-102": {"item": "VoltBook Air 14", "status": "Delivered", "days_ago": 10, "payment": "COD"},
        "ORD-103": {"item": "VoltCharge 65W", "status": "In Transit", "days_ago": 0, "payment": "Credit Card"},
    }
    return str(orders.get(order_id.upper(), "Order ID not found."))

#binding
tools_map = {
    "search_policies": search_policies,
    "search_manuals": search_manuals,
    "check_order_status": check_order_status,
}
llm_with_tools = llm.bind_tools(list(tools_map.values()))

# The Real Message-Appending Agent Loop
messages = [
    SystemMessage(content=(
        "You are a helpful eCommerece India customer support agent. "
        "Always verify order status and company policies before promising refunds or replacements."
    ))
]

while True:
    user_input = input("\nCustomer (or 'quit'): ")
    if user_input.lower() == "quit":
        break
     # Level 1: Append user message
    messages.append(HumanMessage(content=user_input))
    
    # Level 2: Ask LLM
    ai_msg = llm_with_tools.invoke(messages)
    messages.append(ai_msg)  # Always append the AIMessage!
    
    # Level 3: Loop as long as the LLM wants to call tools (handles multi-step chaining!)
    while ai_msg.tool_calls:
        for tool_call in ai_msg.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print(f"🛠️  Calling tool: {tool_name}({tool_args})")

            # Run the chosen tool and append ToolMessage
            tool_output = tools_map[tool_name].invoke(tool_args)
            messages.append(ToolMessage(content=tool_output, tool_call_id=tool_call["id"]))

        # Send updated transcript back to LLM
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

    # Final text response once all tool calls are finished
    print(f"\n🤖 Agent: {ai_msg.content}")
