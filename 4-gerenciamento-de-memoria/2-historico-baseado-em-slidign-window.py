from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.messages import trim_messages
from langchain_core.runnables import RunnableLambda

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that answers with a short joke when possible."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.9)


def prepare_inputs(payload: dict) -> dict:
   raw_history = payload["raw_history"]
   trimmed_history = trim_messages(
      raw_history,
      max_tokens=2,
      token_counter=len,
      strategy="last",
      include_system=True,
      start_on="human",
      #end_on=("human", "ai"),
      allow_partial=False,
   )
   return {"input": payload.get("input", ""), "history": trimmed_history}


prepare = RunnableLambda(prepare_inputs)

chain = prepare | prompt | llm

# gerenciador de histórico
session_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]


conversational_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="raw_history"
)

config = {"configurable": {"session_id": "abc123"}}

# primeira interação
response = conversational_chain.invoke(
    {"input": "My name is Isabele. Reply only with 'OK' and do not mention my name."},
    config
)
print("Response 1:", response.content)
print("-"*30)


# segunda interação
response2 = conversational_chain.invoke(
    {"input": "Tell me a one-sentece fun fact. Do not mention my name."},
    config
)
print("Response 2:", response2.content)
print("-"*30)

response3 = conversational_chain.invoke(
    {"input": "What is my name?"},
    config
)
print("Response 3:", response3.content)
print("-"*30)

