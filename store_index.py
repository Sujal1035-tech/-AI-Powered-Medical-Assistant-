from src.helper import load_pdf_file, text_split, get_embedding_model
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Load and process documents
extracted_data = load_pdf_file(data_dir="Data/")
text_chunks = text_split(extracted_data)

# ✅ Get embedding model from helper.py
embedding_model = get_embedding_model()

# ✅ Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "chatbot"

# ✅ Ensure Pinecone index exists
if index_name not in [i.name for i in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=384,  # Ensure it matches embedding dimension
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

# ✅ Store Data in Pinecone (Use embedding model instance)
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    embedding=embedding_model,  
    index_name=index_name
)
