from dotenv import load_dotenv
import os
load_dotenv()

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter


def load_chain(api_key=None):
    # Use provided API key or get from environment
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        openai_api_key=api_key if api_key else None
    )

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=api_key if api_key else None
    )

    vectorstore = FAISS.load_local(
        "data/vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    template = """You are a helpful assistant answering questions about a college/university based on information from their website.

Use the following context from the college website to answer the question. Provide a helpful and informative answer.

Context:
{context}

Question: {question}

Instructions:
- Answer the question using information from the context provided above
- Be specific and provide details when available
- If the context has relevant information (even if partial), use it to answer
- Only say "I don't know" or "I cannot find that information" if the context truly has NO relevant information
- If you can infer or provide a general answer based on the context, do so

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Format context better - clean up whitespace
    def format_docs(docs):
        formatted = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content.strip()
            if content:  # Only add non-empty content
                formatted.append(f"[Document {i}]\n{content}")
        return "\n\n".join(formatted)
    
    qa_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question")
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return qa_chain
