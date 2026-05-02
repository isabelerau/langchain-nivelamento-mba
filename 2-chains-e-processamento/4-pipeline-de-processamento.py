from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

template_translate = PromptTemplate.from_template(
    input_variables=["input_text"],
    template="Translate the following text to English:\n ```{input_text}```"
)

template_summarize = PromptTemplate.from_template(
    input_variables=["text"],
    template="Summarize the following text in 4 words:\n ```{text}```\n\n\n"
)

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", temperature=0)

translate_chain = template_translate | llm | StrOutputParser()

summarize_chain = template_summarize | llm | StrOutputParser()

pipeline = {
    "text": translate_chain
} | summarize_chain

result = pipeline.invoke({"input_text": "LangChain é um framework para o desenvolvimento de aplicações de IA"})

print(result)
