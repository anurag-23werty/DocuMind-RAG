from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
load_dotenv()

embedding_model = MistralAIEmbeddings(model="mistral-embed")


vectorstore = Chroma(
    persist_directory="/Users/anurag_77y/anaconda_projects/RAG Projects/vectorstore/chroma_db",
    embedding_function=embedding_model
)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 20,
                   "lambda_mult": 0.5}
)
llm = ChatMistralAI(model="mistral-small-2506")
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that helps answer questions based on the following retrieved documents"),
        ("human", """Context:{context}
         Question: {question}""")
    ]
)
print("RAG SYSTEM CREATED SUCCESSFULLY!")
print("press 0 to exit ")
while True:
    query = input("You:")
    if query == "0":
        print("Exiting...")
        break
    retrieved_docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })
    response = llm.invoke(final_prompt)
    print("Assistant:", response.content)
