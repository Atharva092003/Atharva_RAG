import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import  DirectoryLoader,PyPDFLoader,TextLoader,Docx2txtLoader

# Lading------------------------------------------------------------------------------------------------------
DATA='data'
documents=[]
documents+=DirectoryLoader(DATA,glob="**/*.txt",loader_cls=TextLoader,loader_kwargs={"encoding":"utf-8"}).load()
documents+=DirectoryLoader(DATA,glob="**/*.pdf",loader_cls=PyPDFLoader).load()
documents+=DirectoryLoader(DATA,glob="**/*.docx",loader_cls=Docx2txtLoader).load()

print(len(documents))

# Chunkking----------------------------------------------------------------------------------

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=500)
chunks=text_splitter.split_documents(documents)
print(len(chunks))




# Vectorization-------------------------------------------------------------------------------
from langchain_chroma import Chroma
EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
embedding_model=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
CHROMA_DB="chroma_db"

if Path(CHROMA_DB).exists():
    print('Loading existing Chroma DB...')
    vector_db=Chroma(
        embedding_function=embedding_model,
        persist_directory=CHROMA_DB,
    )
else:
    print('Creating new  Chroma DB...')
    vector_db=Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DB,
    )


# Retrival----------------------------------------------------------------------------------------------------\
from google import genai
load_dotenv()
GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")
TOP_K=3

retriver=vector_db.as_retriever(search_kwargs={"k":TOP_K})
client=genai.Client(api_key=GEMINI_API_KEY)

while True:
    question=input("Enter your question man:")
    if question.lower() in ['exit','quit']:
        break



    retrieved_docs=retriver.invoke(question)
    context="\n\n".join(doc.page_content for doc in retrieved_docs)
    print("con")
    print(context)
    sysprompt=f'''
  

    You are a Retrieval-Augmented Generation (RAG) assistant.

    Your task is to answer the user's question ONLY using the information provided in the retrieved context.

    
    Retrieved Context:
    {context}

    User Question:
    {question}
    answer:
    '''

    answer=client.models.generate_content(
         model="gemini-3.1-flash-lite",
    contents=sysprompt,
    )
    print(answer.text)