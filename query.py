from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# MMR reduces redundant near-duplicate chunks vs. plain similarity search.
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20},
)

prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below. Cite the source
number [1], [2] etc. for each claim. If the context doesn't contain the
answer, say so explicitly — do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:"""
)

model = ChatAnthropic(model="claude-opus-4-8", max_tokens=2048)


def format_with_sources(docs):
    return "\n\n".join(
        f"[{i + 1}] (source: {d.metadata.get('source', 'unknown')})\n{d.page_content}"
        for i, d in enumerate(docs)
    )


chain = (
    {"context": retriever | format_with_sources, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)


def ask(question: str) -> str:
    return chain.invoke(question)


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or 'quit'): ")
        if q.lower() == "quit":
            break
        print("\n" + ask(q))
