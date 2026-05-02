from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()
text = """
LangChain é um framework que facilita o desenvolvimento de aplicações de IA, conectando modelos de linguagem a outras ferramentas e dados. Ele oferece componentes para processar entradas, gerenciar memória, buscar informações e orquestrar agentes, permitindo criar fluxos de trabalho complexos de forma modular e escalável. O framework é amplamente utilizado para construir chatbots, sistemas de resposta a perguntas, pipelines de processamento de texto e outras soluções baseadas em IA.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=70
)

docs = splitter.create_documents([text])

# print all parts
# for i, doc in enumerate(docs):
#     print(f"Documento {i+1}:")
#     print(doc.page_content)
#     print("-" * 50)

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", temperature=0)

# LCEL map stage: summarize each chunk
map_prompt = PromptTemplate.from_template("Write a concise summary of the following text:\n{context}")
map_chain = map_prompt | llm | StrOutputParser()   

def combine_docs_for_map(docs):
    return "\n".join([d.page_content for d in docs])
    
prepare_map_inputs = RunnableLambda(combine_docs_for_map)
#prepare_map_inputs = RunnableLambda(lambda x: [{"context": d.page_content} for d in docs])
map_stage = prepare_map_inputs | map_chain.map()

# LCEL reduce stage: combine summaries into one final summary
reduce_prompt = PromptTemplate.from_template("Combine the following summaries into a single, coherent summary:\n{summaries}")
reduce_chain = reduce_prompt | llm | StrOutputParser()

def combine_summaries(summaries):
    return "\n".join(summaries)

prepare_reduce_inputs = RunnableLambda(combine_summaries)
#prepare_reduce_inputs = RunnableLambda(lambda summaries: {"context": "\n".join(summaries)})
pipeline = map_stage | combine_summaries | reduce_chain

result = pipeline.invoke(docs)

print(result)
