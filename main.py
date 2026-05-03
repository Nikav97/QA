from langchain_community.chat_models import ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

from history import FileChatMessageHistory

DB_PATH = "vector_store"

# LLM (local)
llm = ChatOllama(
    model="llama3",
    temperature=0
)

# Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Vector store
vector_store = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings
)

retriever = vector_store.as_retriever(search_kwargs={"k": 4})


# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """Use ONLY the provided context to answer.
If the answer is not in context, say "I don't know".

Context:
{context}
"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Chain
chain = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(
            retriever.invoke(x["question"])
        )
    )
    | prompt
    | llm
    | StrOutputParser()
)


# History
def get_session_history(session_id: str):
    return FileChatMessageHistory(session_id)


chat_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
)


# CLI
def chat():
    session_id = input("Session ID: ")

    while True:
        question = input("\nYou: ")

        if question.lower() in ["exit", "quit"]:
            break

        response = chat_chain.invoke(
            {"question": question},
            config={"configurable": {"session_id": session_id}}
        )

        print(f"AI: {response}")


if __name__ == "__main__":
    chat()