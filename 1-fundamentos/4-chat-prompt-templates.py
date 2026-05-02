from langchain.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

system = ("system", "You are an assistant than answer questions in a {style} style")
user = ("user", "{question}")

chat_prompt = ChatPromptTemplate.from_messages([
    system,
    user
])

message = chat_prompt.format(style="sarcastic", question="What is the capital of Brazil?")

for msg in message:
    print(f"{msg.type}: {msg.content}")

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp")
response = model.invoke(message)
print(response.content)