# Problem : Youtube Chat -> A RAG based chatbot which helps getting important notes and context of lengthy videos.
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models import llm, embedding
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda



#----------------INDIXING------------------------
def doc_formatting(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def get_vector_store(id: str) -> Chroma:
    #load vector store
    vector_store = Chroma(
        persist_directory="db",
        collection_name=f"yt_{video_id}",
        embedding_function= embedding
    )
    if len(vector_store.get()["ids"]) == 0:
        print("Indexing video transcript for the first time...")
        transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
        complete_text = doc_formatting(transcript_list)

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([complete_text])
        vector_store.add_documents(chunks)
    else:
        print("Loaded cached embeddings from 'db'!")

    return vector_store
        

#Loading
video_id ="IMSYKloMFrE"
vector_store = get_vector_store(video_id)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})


# Combine the retrieved chunks into a clean string
parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(doc_formatting),
    'question': RunnablePassthrough()
})


#prompt
prompt = PromptTemplate(
    template= "You are a helpful assistent. Answer  ONLY from the provided context. If the context is insufficent; say no data found. {context}, qeuestion: {question}",
    input_variables= ['context', 'question']
)
output = parallel_chain | prompt | llm | StrOutputParser()
query = "summarize the video the video"
result = output.invoke(query)

print(result)
