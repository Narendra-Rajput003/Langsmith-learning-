# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv

import os
import sys
from dotenv import load_dotenv
from langsmith import traceable
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()  

os.environ["LANGCHAIN_PROJECT"] = "RAG chatbot"
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"

PDF_PATH = "islr.pdf"  # <-- change to your PDF filename

# 1) Load PDF

# ------ traced setup steps ----
@traceable(name="load_pdf")
def load_pdf(path: str):
    """Load PDF document and return pages as documents."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF file not found: {path}")
    
    try:
        loader = PyPDFLoader(path)
        docs = loader.load()  # one Document per page
        print(f"Loaded {len(docs)} pages from {path}")
        return docs
    except Exception as e:
        print(f"Error loading PDF: {e}")
        raise


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
    """Split documents into chunks for better retrieval."""
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap
        )
        splits = splitter.split_documents(docs)
        print(f"Split documents into {len(splits)} chunks")
        return splits
    except Exception as e:
        print(f"Error splitting documents: {e}")
        raise


@traceable(name="build_vectorstore")
def build_vectorstore(splits):
    """Build FAISS vector store from document splits."""
    try:
        emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        vs = FAISS.from_documents(splits, emb)
        print(f"Built vector store with {vs.index.ntotal} vectors")
        return vs
    except Exception as e:
        print(f"Error building vector store: {e}")
        raise


@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
    """Setup the complete RAG pipeline."""
    try:
        print("Setting up RAG pipeline...")
        docs = load_pdf(pdf_path)
        splits = split_documents(docs)
        vs = build_vectorstore(splits)
        print("RAG pipeline setup complete!")
        return vs
    except Exception as e:
        print(f"Error setting up pipeline: {e}")
        raise




# 5) Chain setup
def create_rag_chain(vectorstore, k=4):
    """Create the RAG chain with retriever."""
    llm = ChatGoogleGenerativeAI(model='gemini-2.5-pro')
    
    # Create retriever from vector store
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer ONLY from the provided context. If the answer is not found in the context, say 'I don't know based on the provided context.'"),
        ("human", "Question: {question}\n\nContext:\n{context}")
    ])
    
    def format_docs(docs): 
        return "\n\n".join(d.page_content for d in docs)
    
    parallel = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })
    
    chain = parallel | prompt | llm | StrOutputParser()
    return chain


@traceable(name="ask_question")
def ask_question(chain, question: str):
    """Ask a question to the RAG system."""
    try:
        print(f"Processing question: {question}")
        answer = chain.invoke(question.strip())
        return answer
    except Exception as e:
        print(f"Error processing question: {e}")
        return f"Sorry, I encountered an error: {e}"


def main():
    """Main function to run the RAG system."""
    try:
        # Setup the pipeline
        vectorstore = setup_pipeline(PDF_PATH)
        
        # Create the chain
        chain = create_rag_chain(vectorstore)
        
        print("\n" + "="*50)
        print("PDF RAG System Ready!")
        print("="*50)
        print("Ask questions about the document (or type 'quit' to exit).")
        
        while True:
            try:
                question = input("\nQ: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not question:
                    print("Please enter a question.")
                    continue
                
                answer = ask_question(chain, question)
                print(f"\nA: {answer}")
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
                
    except Exception as e:
        print(f"Failed to setup RAG system: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
