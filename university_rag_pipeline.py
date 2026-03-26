# ==============================
# 1. IMPORTS
# ==============================
import os
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage


# ==============================
# 2. LOAD ENV
# ==============================
load_dotenv()


# ==============================
# 3. SYSTEM PROMPT
# ==============================
SYSTEM_PROMPT_TEMPLATE = """
You are a helpful AI assistant.
Answer ONLY from the given context.
If answer is not in context, say "I don't know".

Context:
{context}
"""


# ==============================
# 4. EXTRACT TEXT
# ==============================
def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() + "\n"

    return text


# ==============================
# 5. CREATE CHUNKS
# ==============================
def create_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.create_documents([text])


# ==============================
# 6. EMBEDDINGS
# ==============================
def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ==============================
# 7. VECTOR STORE
# ==============================
def create_vectorstore(chunks, embeddings, db_path="chroma_db"):
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )


def load_vectorstore(db_path, embeddings):
    return Chroma(
        persist_directory=db_path,
        embedding_function=embeddings
    )


# ==============================
# 8. CREATE LLM
# ==============================
def create_llm():
    return ChatOpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.getenv("GEMINI_API_KEY"),
        model="gemini-2.5-flash",
        temperature=0.7
    )


# ==============================
# 9. ANSWER FUNCTION (RAG)
# ==============================
def answer_question(question, retriever, llm):
    
    docs = retriever.invoke(question)
    
    context = "\n\n".join(doc.page_content for doc in docs)
    
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
    
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ])
    
    return response.content


# ==============================
# 10. MAIN PIPELINE
# ==============================
if __name__ == "__main__":
    
    pdf_path = r"D:\project\simple_rag_pipline\Simple_rag_pipeline\Modern Application Design and Development (CS-4103)_B.pdf"
    
    # Step 1: Extract
    text = extract_text(pdf_path)
    
    # Step 2: Chunk
    chunks = create_chunks(text)
    
    # Step 3: Embeddings
    embeddings = create_embeddings()
    
    # Step 4: Store (or load)
    db_path = "chroma_db"
    
    if os.path.exists(db_path):
        vectorstore = load_vectorstore(db_path, embeddings)
        print("✅ Loaded existing DB")
    else:
        vectorstore = create_vectorstore(chunks, embeddings, db_path)
        print("✅ Created new DB")

    # Step 5: Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # Step 6: LLM
    llm = create_llm()
    
    # Step 7: Ask Question
    while True:
        query = input("\nAsk a question (or type 'exit'): ")
        
        if query.lower() == "exit":
            break
        
        answer = answer_question(query, retriever, llm)
        
        print("\n📌 Answer:\n", answer)