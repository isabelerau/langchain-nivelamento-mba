from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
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

# for i, doc in enumerate(docs):
#     print(f"Documento {i+1}:")
#     print(doc.page_content)
#     print("-" * 50)

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", temperature=0)

chain = load_summarize_chain(llm, chain_type="stuff", verbose=False)

result = chain_summarize.invoke({"input_documents": docs})

print(result["output_text"])
