import streamlit as st
import os 
from dotenv import load_dotenv
from PyPDF2 import PdfReader
load_dotenv()
import google.generativeai as genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS

key = os.getenv('GOOGLE_API_KEY')
genai.configure(api_key=key)
model = genai.GenerativeModel('gemini-2.5-flash-lite')

def load_embedding():
    return HuggingFaceEmbeddings(model_name = 'all-MiniLM-L6-v2')

with st.spinner('Loading Embedding model..⏳'):
    embedding_model = load_embedding()
 
st.set_page_config('RAG DEMO',page_icon='🤖',layout='wide')
st.title('RAG Assisstant :blue[Using Embedding and LLM] 👩🏻‍💻📓✍🏻💡')
st.subheader(':green[Your Intelligent Document Assisstant]💪')
upload_file = st.file_uploader('Upload your file in PDF format : 👇',type=['pdf'])

if upload_file:
    pdf = PdfReader(upload_file)
    raw_text =''
    for page in pdf.pages:
        raw_text += page.extract_text()
    if raw_text.strip():
        # remove spaces and check whether they have text data
        # and ensures tht given raw text is not empty
        doc = Document(page_content=raw_text)
        # to get content in the given pdf and metadata
        splitter = CharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        # max char in each chunk is 100 and over lap to maintain
        # the realtion between context = 200
        chunk_text = splitter.split_documents([doc])
        # splits the data in document into multiple smaller chunks 
        text = [i.page_content for i in chunk_text]
        #to get data as list of smaller text
        vector_db = FAISS.from_texts(text,embedding_model)
        
        retrive = vector_db.as_retriever()
        # create a search tool to find the relevant chunks 
        
        st.success('Document processed and saved successfully!!✅ Ask a question :')
        
        query = st.text_input('Ask me a question : ❓')
        
        if query:
            with st.chat_message('ai'):
                with st.spinner('Analyzing the document 🔎'):
                   relevant_data = retrive.invoke(query)
                   # invoke the embedding model and search the similar chunk in FAISS for the given query
                   content = '\n\n'.join([i.page_content for i in relevant_data])
                   prompt = f''' You are an AI expert. Use the generated content {content} to answer
                   the query {query}. If you are not sure with the answer, say "I have no content 
                   related to this question. Please ask relevant query to answer" 
                   
                   Results in bullet points'''
                   
                   response = model.generate_content(prompt)
                   st.markdown('## :green[Results 📑]')
                   st.write(response.text)
    else:
        st.warning('Drop the file in PDF format') 


