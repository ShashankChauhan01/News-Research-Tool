import os
import streamlit as st
import pickle
import time
import openai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import WebBaseLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

# Set OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")

st.title("News Research Tool 📈")
st.sidebar.title("Configuration")

# Embedding Model Selection
st.sidebar.subheader("Select Embedding Model")
embedding_model = st.sidebar.selectbox(
    "Choose an embedding model:",
    [
        "all-MiniLM-L6-v2",
        "google/electra-small-discriminator",
        "sentence-transformers/all-mpnet-base-v2"
    ]
)

# Display model information
model_info = {
    "all-MiniLM-L6-v2": {
        "size": "~80MB",
        "dimensions": "384",
        "description": "Sentence-BERT model, efficient for semantic similarity"
    },
    "google/electra-small-discriminator": {
        "size": "~52MB",
        "dimensions": "256",
        "description": "ELECTRA model, efficient discriminative pre-training"
    },
    "sentence-transformers/all-mpnet-base-v2": {
        "size": "~420MB",
        "dimensions": "768",
        "description": "MPNet model, high-quality sentence embeddings"
    }
}

with st.sidebar.expander("ℹ️ Model Details"):
    info = model_info[embedding_model]
    st.write(f"**Model:** {embedding_model}")
    st.write(f"**Size:** {info['size']}")
    st.write(f"**Dimensions:** {info['dimensions']}")
    st.write(f"**Description:** {info['description']}")

# URL Input
st.sidebar.subheader("News Article URLs")
urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
file_path = f"faiss_store_{embedding_model.replace('/', '_')}.pkl"

main_placeholder = st.empty()

if process_url_clicked:
    urls = [url for url in urls if url.strip()]
    
    if not urls:
        st.error("Please enter at least one URL!")
        st.stop()
    
    try:
        # Load data from URLs
        main_placeholder.text("Data Loading...Started...✅✅✅")
        loader = WebBaseLoader(urls)
        loader.requests_per_second = 1
        data = loader.load()
        
        st.write(f"✅ Successfully loaded {len(data)} documents")
        
        if len(data) == 0:
            st.error("Could not load content from URLs. Please check if URLs are accessible.")
            st.stop()
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            separators=['\n\n', '\n', '.', ','],
            chunk_size=1000
        )
        main_placeholder.text("Text Splitter...Started...✅✅✅")
        docs = text_splitter.split_documents(data)
        
        st.write(f"✅ Split into {len(docs)} text chunks")
        
        if len(docs) == 0:
            st.error("No text chunks created. URLs might not contain readable content.")
            st.stop()
        
        # Create embeddings using HuggingFace
        main_placeholder.text(f"Building Embeddings using {embedding_model}...✅✅✅")
        st.info(f"Using {embedding_model} (HuggingFace - FREE)")
        
        start_time = time.time()
        embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Create FAISS vector store
        vectorstore = FAISS.from_documents(docs, embeddings)
        embedding_time = time.time() - start_time
        
        st.write(f"⏱️ Embedding generation took: {embedding_time:.2f} seconds")
        
        # Save FAISS index
        with open(file_path, "wb") as f:
            pickle.dump(vectorstore, f)
        
        main_placeholder.text("✅ Processing Complete! You can now ask questions.")
        st.success(f"Successfully processed {len(urls)} URLs with {embedding_model}!")
        st.balloons()
        
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        import traceback
        st.code(traceback.format_exc())

# Question Answering
query = main_placeholder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        start_time = time.time()
        try:
            with open(file_path, "rb") as f:
                vectorstore = pickle.load(f)
                
                # Get relevant documents
                retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                docs = retriever.get_relevant_documents(query)
                
                # Create context from documents
                context = "\n\n".join([doc.page_content[:500] for doc in docs])
                sources = list(set([doc.metadata.get('source', 'Unknown') for doc in docs]))
                
                # Create prompt
                prompt = f"""Use the following context to answer the question. Be concise.

Context:
{context}

Question: {query}

Answer:"""
                
                # Call OpenAI API directly
                response = openai.Completion.create(
                    model="gpt-3.5-turbo-instruct",
                    prompt=prompt,
                    max_tokens=500,
                    temperature=0.7
                )
                
                answer = response.choices[0].text.strip()
            
            query_time = time.time() - start_time
            
            st.header("Answer")
            st.write(answer)
            
            st.info(f"⏱️ Query took: {query_time:.2f} seconds | Embedding Model: {embedding_model}")
            
            if sources:
                st.subheader("Sources:")
                for source in sources:
                    st.write(f"- {source}")
                        
        except Exception as e:
            st.error(f"Error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
    else:
        st.warning(f"Please process URLs first with the {embedding_model} model!")