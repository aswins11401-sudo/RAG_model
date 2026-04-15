# RAG_model

### Creating a demo RAG model using hugging face embedding 

RAG is a technique that enhances the capabilities of the LLMs by combining the information retrieval with the text generation,
Instead of replying on pre-trained knowledge, RAG fetch the relevant data from external source and use it to generate more accurate responses

### packges

streamlit
python-doenv
langchain # core framework
streamlit
python-dotenv
google-generativeai
PyPDF2

langchain-community # extra integration
faiss-cpu # Fast vector database to store the embedded data
langchain-huggingchain # connect huggingface models to perform embedding
langchain-text-splitters # to split the data into smaller chunks
sentence-transformers # pre-trained models to convert chunks into vectors
langchain-core # to handle documents, chain of data etc