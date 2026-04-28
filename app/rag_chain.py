from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.prompts import PromptTemplate
from vectorstore.pinecone_client import get_retriever
import os

RAG_PROMPT = PromptTemplate(
    input_variables=["summaries", "question"],
    template="""You are a helpful assistant that answers questions based on the provided context.
Only use the information from the context below. If the answer is not in the context, say so clearly.

Context:
{summaries}

Question: {question}

Answer:"""
)


def build_rag_chain():
    provider = os.getenv("LLM_PROVIDER", "anthropic")

    if provider == "anthropic":
        llm = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=1024,
        )
    else:
        llm = ChatOpenAI(
            model="gpt-4-turbo",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            max_tokens=1024,
        )

    retriever = get_retriever(top_k=5)

    chain = RetrievalQAWithSourcesChain.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": RAG_PROMPT},
        return_source_documents=True,
    )

    return chain
