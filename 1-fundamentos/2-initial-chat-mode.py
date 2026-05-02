from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

llm = init_chat_model("gemini-3-flash", model_provider="google_genai",temperature=0.5)
message = llm.invoke("Hello world!")
print(message.content)