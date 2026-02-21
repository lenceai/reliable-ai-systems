"""
Chapter 3: RAG Project with FAISS and HuggingFace
Updated for 2026 with latest models
"""

from langchain.document_loaders import HuggingFaceDatasetLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain_openai import OpenAI
from langchain.chains import RetrievalQA
import pandas as pd

def create_rag_system():
    """Create a RAG system with FAISS vectorstore"""
    
    print("Loading dataset...")
    # Load a dataset from HuggingFace
    dataset_name = "databricks/databricks-dolly-15k"
    page_content_column = "context"
    
    loader = HuggingFaceDatasetLoader(dataset_name, page_content_column)
    data = loader.load()
    
    # Split documents
    print("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    docs = text_splitter.split_documents(data[:100])  # Use first 100 for demo
    
    # Create embeddings
    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create FAISS vectorstore
    print("Creating FAISS index...")
    db = FAISS.from_documents(docs, embeddings)
    
    return db

def create_qa_chain(vectorstore):
    """Create QA chain with updated model"""
    
    # Use gpt-4o-mini instead of gpt-3.5-turbo-instruct
    llm = OpenAI(
        model="gpt-4o-mini",  # Updated model
        temperature=0.7
    )
    
    # Create retrieval QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    
    return qa_chain

def ask_question(qa_chain, question):
    """Ask a question and get answer with sources"""
    print(f"\nQuestion: {question}")
    result = qa_chain({"query": question})
    
    print(f"\nAnswer: {result['result']}")
    print(f"\nSources ({len(result['source_documents'])} documents):")
    for i, doc in enumerate(result['source_documents'], 1):
        print(f"{i}. {doc.page_content[:200]}...")
    
    return result

if __name__ == "__main__":
    print("="*80)
    print("Chapter 3: RAG Project with FAISS")
    print("Updated to use gpt-4o-mini")
    print("="*80)
    print()
    
    # Create RAG system
    vectorstore = create_rag_system()
    
    # Create QA chain
    qa_chain = create_qa_chain(vectorstore)
    
    # Example questions
    questions = [
        "What is machine learning?",
        "How do neural networks work?",
    ]
    
    for question in questions:
        ask_question(qa_chain, question)
        print()
