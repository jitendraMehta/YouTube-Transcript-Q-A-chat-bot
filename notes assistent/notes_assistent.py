from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage 
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser

from models import llm, embedding

message = []

#Load the documents from the directory
loader = DirectoryLoader(
    path="./RAG/notes assistent/",
    glob="*.md",
    loader_cls=TextLoader
)

doc = loader.load()

#Chunking/splitting the documents into smaller pieces
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0
)
split = text_splitter.split_documents(doc)

# vector store
embedding = embedding
vector_store = Chroma.from_documents(documents=split, embedding=embedding)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})


#template
input = input("Enter your question: ")
message.append(HumanMessage(content=input))

#create tool
@tool
def notes_assistant(query: str) -> str:
    """ Search personal notes for recipes, fitness routines, or Project Phoenix details. """
    results = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in results])

#bind the tool to the chain
llm_With_tool = llm.bind_tools([notes_assistant])

prompt = llm_With_tool.invoke(message)
message.append(prompt)

# 3. Execute the tool if the LLM asks for it
if prompt.tool_calls:
    for tool_call in prompt.tool_calls:
        tool_result = notes_assistant.invoke(tool_call["args"])
        message.append(ToolMessage(content=tool_result, tool_call_id=tool_call["id"]))
    
    final_answer = llm_With_tool.invoke(message)
    print(final_answer.content)
else:
    print(prompt.content)
