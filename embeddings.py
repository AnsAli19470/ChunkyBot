import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is not set")

def scrape_website(url):
    response = requests.get(url, timeout=15)
    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    return text


def create_embeddings(url):
    print("Scraping website...")
    raw_text = scrape_website(url)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    ) # total of 800 in one chunk in first stewp it actually chuk 800 staring from 0 to  800  
    docs = splitter.create_documents([raw_text])

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    vectorstore = FAISS.from_documents(docs, embeddings)

    os.makedirs("data/vectorstore", exist_ok=True)
    vectorstore.save_local("data/vectorstore")

    print("Embeddings stored successfully")

 