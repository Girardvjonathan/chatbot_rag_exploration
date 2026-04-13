import os
import gradio as gr
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

DB_DIR = "db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# 1. Initialize Embeddings and Vector Store
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
if not os.path.exists(DB_DIR):
    print("Warning: db directory not found. Please run ingest.py first if you intend to query documents.")

vectorstore = Chroma(
    persist_directory=DB_DIR, 
    embedding_function=embeddings,
    collection_name="technical_docs"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# 2. Initialize LLM
# Note: Claude 3.5 Sonnet is currently the standard latest Anthropic Sonnet model accessible
llm = ChatAnthropic(model="claude-3-latest", temperature=0)

# 3. Setup Prompts and Chains
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

system_prompt = (
    "You are a helpful assistant specialized in technical system design and programming. "
    "Use the following retrieved context to answer the user's question. "
    "If you don't know the answer, just say that you don't know. "
    "Always cite the source documents at the end of your answer. "
    "\n\n"
    "Context:\n{context}"
)
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# 4. Gradio Interface
def chat_response(message, history):
    # Check for empty query
    if not message.strip():
        return "Please ask a question."
        
    # Convert Gradio history format to Langchain message format
    chat_history = []
    
    # Handle both new Gradio 5 format and Gradio 4 format gracefully
    for entry in history:
        if isinstance(entry, dict):
            if entry["role"] == "user":
                chat_history.append(HumanMessage(content=entry["content"]))
            elif entry["role"] == "assistant":
                chat_history.append(AIMessage(content=entry["content"]))
        else:
            # Legacy tuple/list format [human_msg, ai_msg]
            human, ai = entry
            chat_history.append(HumanMessage(content=human))
            if ai:
                chat_history.append(AIMessage(content=ai))

    # Invoke the RAG chain
    try:
        response = rag_chain.invoke({"input": message, "history": chat_history})
        answer = response["answer"]
        
        # Process citations
        sources = []
        for i, doc in enumerate(response.get("context", [])):
            source = doc.metadata.get("source", "Unknown Source")
            page = doc.metadata.get("page", "Unknown Page")
            sources.append(f"[{i+1}] {source} (Page {page})")
        
        unique_sources = list(dict.fromkeys(sources))
        if unique_sources:
            answer += "\n\n**Sources:**\n" + "\n".join(unique_sources)
            
        return answer
    except Exception as e:
        return f"An error occurred: {str(e)}"

# Setup Gradio Interface
demo = gr.ChatInterface(
    fn=chat_response, 
    title="Technical RAG Chatbot",
    description="Ask questions about your technical PDFs. Ensure you have run `ingest.py` to load your PDFs first.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
