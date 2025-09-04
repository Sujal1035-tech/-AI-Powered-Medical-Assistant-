from flask import Flask, render_template, jsonify, request
from src.helper import get_embedding_model  # ✅ Updated function name
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq  # ✅ Using Groq instead of OpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import *
import os

app = Flask(__name__)

# ✅ Load environment variables
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # ✅ Using Groq API Key

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# ✅ Get embedding model instance
embedding_model = get_embedding_model()

index_name = "chatbot"

# ✅ Load Pinecone index
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embedding_model
)

# ✅ Create retriever
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# ✅ Use Groq (Gemma 2-9B-IT) instead of OpenAI
llm = ChatGroq(model_name="Gemma2-9b-It", api_key=GROQ_API_KEY, temperature=0.4, max_tokens=500)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# ✅ Build RAG pipeline
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# ✅ Flask routes
@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    input_text = msg
    print(input_text)
    
    response = rag_chain.invoke({"input": input_text})
    print("Response:", response["answer"])
    
    return str(response["answer"])

# ✅ Run Flask app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
