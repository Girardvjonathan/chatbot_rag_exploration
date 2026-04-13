import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

PDF_DIR = "pdf"
DB_DIR = "db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def main():
    print(f"Loading PDFs from {PDF_DIR} directory...")
    
    # Ensure pdf directory exists
    if not os.path.exists(PDF_DIR):
        os.makedirs(PDF_DIR)
        print(f"Created {PDF_DIR} directory. Please add some PDFs and run again.")
        return
        
    pdf_files = glob.glob(os.path.join(PDF_DIR, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDFs found in {PDF_DIR}/")
        return

    documents = []
    for pdf_file in pdf_files:
        print(f"Processing {pdf_file}...")
        loader = PDFPlumberLoader(pdf_file)
        docs = loader.load()
        # Ensure metadata has source for citation
        for doc in docs:
            doc.metadata["source"] = os.path.basename(pdf_file)
        documents.extend(docs)
    
    print(f"Loaded {len(documents)} pages. Splitting into chunks...")
    
    # Chunking strategy: 1000 characters with 200 overlap is standard for text/code mix
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks. Generating embeddings and storing locally in ChromaDB...")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=DB_DIR,
        collection_name="technical_docs"
    )
    
    print("Ingestion complete. Database saved to ./db")

if __name__ == "__main__":
    main()
