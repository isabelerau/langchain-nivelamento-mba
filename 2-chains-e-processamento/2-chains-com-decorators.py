from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import chain
from dotenv import load_dotenv

load_dotenv()

#@chain
#def square_number(x: int) -> int:
    #return x * x
@chain
def square_number(input_dict: dict) -> dict:
  x = input_dict["x"]
  return {"square_result": x * x}

#result = square_number.invoke(5)
#print(result)

question_template = PromptTemplate(
  input_variables=["name"],
  template="Hi, I`m {name}. Tell me a joke with my name!",
)

question_template2 = PromptTemplate(
  input_variables=["square_result"],
  template="Tell me about number {square_result}",
)

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", temperature=0.5)

chain = question_template | model
chain2 = square_number | question_template2 | model

result = chain.invoke({"name": "Isabele"})
print(result.content)

result2 = chain2.invoke({"x": 25})
print(result2.content)