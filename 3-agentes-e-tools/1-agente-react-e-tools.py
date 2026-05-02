from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

@tool("calculator")
def calculator(expression: str) -> str:
    """Evaluate a simple mathematical expression and returns the result as a string."""
    try:
        result = eval(expression) # be careful with eval, it can be a security risk
    except Exception as e:
        return f"Error: Invalid expression - {str(e)}"
    return str(result)

@tool("web_search_mock")
def web_search(query: str) -> str:
    """Search the web for information about the capital of a country.
    Use this tool to answer any question about capitals of countries (e.g., Brazil, Argentina, Chile)."""

    data = {
        "Brazil": "Brasília.",
        "Argentina": "Buenos Aires",
        "Chile": "Santiago"
    }

    for country, capital in data.items():
        if country.lower() in query.lower():
            return f"The capital of {country} is {capital}"

    return "I don't know the capital of that country."

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5)
tools = [calculator, web_search]

system_prompt = """Only use the tools provided to answer questions, even if you know the answer.
If the information is not provided by the tools, say that you don't know.
Never search the internet. Only use the tools provided."""

agent = create_react_agent(llm, tools, prompt=system_prompt)

response = agent.invoke({"messages": [("human", "What is the capital of France?")]})
# response = agent.invoke({"messages": [("human", "How much is 2 + 2?")]})
print(response["messages"][-1].content)
