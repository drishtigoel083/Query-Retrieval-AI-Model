import streamlit as st
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.llms import Ollama  

st.title("📄 LLM Document Processing Prototype")

# Upload PDF
pdf_file = st.file_uploader("Upload a Policy Document", type=["pdf"])

if pdf_file:
    # Load PDF
    loader = PyPDFLoader(pdf_file)
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # Create embeddings + FAISS index
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)
    retriever = db.as_retriever()

    # Setup LLM (Ollama, local)
    llm = Ollama(model="llama3")  

    # Prompt Template
    template = """
    You are a claims decision assistant.
    Query: {query}
    Context (policy clauses): {context}

    Respond ONLY in JSON:
    {{
      "Decision": "Approved or Rejected",
      "Amount": "0 if not applicable",
      "Justification": "Reason with clause reference"
    }}
    """
    prompt = PromptTemplate(template=template, input_variables=["query", "context"])

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )

    # User Query
    query = st.text_input("Enter Query (e.g., '46M, knee surgery, 3-month policy')")
    if query:
        response = qa.run(query)
        st.json(response)
