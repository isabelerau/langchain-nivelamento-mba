from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("5-loaders-e-banco-de-dados-vetorial/gemini-2-5.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    add_start_index=True,
)

chunks = splitter.split_documents(docs)

print(len(chunks))
# ao rodar python 5-loaders-e-banco-de-dados-vetorial/2-carregamento-de-pdf.py
# o resultado foi 587
# separou o doc em 587 chunks (pedaços)