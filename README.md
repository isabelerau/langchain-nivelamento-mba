# LangChain — Módulo de nivelamento do MBA Engenharia de Software com IA

Projeto de estudos sobre o framework **LangChain** com modelos **Gemini (Google)**, organizado em módulos progressivos que evoluem de chamadas simples a um LLM até aplicações de RAG com banco de dados vetorial.

## Estrutura

### Raiz

- [1-hello-world.py](1-hello-world.py) — primeira chamada a um LLM (Gemini).
- [docker-compose.yaml](docker-compose.yaml) — sobe Postgres com extensão `pgvector` para armazenar embeddings.
- `requirements.txt`, `.env`, `venv/` — dependências e ambiente.

### [1-fundamentos/](1-fundamentos/) — conceitos básicos

- [2-initial-chat-mode.py](1-fundamentos/2-initial-chat-mode.py) — inicialização genérica via `init_chat_model`.
- [3-prompt-templates.py](1-fundamentos/3-prompt-templates.py) — `PromptTemplate` com variáveis.
- [4-chat-prompt-templates.py](1-fundamentos/4-chat-prompt-templates.py) — `ChatPromptTemplate` com mensagens system/user.

### [2-chains-e-processamento/](2-chains-e-processamento/) — encadeamento (LCEL)

- [1-iniciando-com-chains.py](2-chains-e-processamento/1-iniciando-com-chains.py) — composição com pipe `|`.
- [2-chains-com-decorators.py](2-chains-e-processamento/2-chains-com-decorators.py) — funções como elos via `@chain`.
- [3-runnable-lambda.py](2-chains-e-processamento/3-runnable-lambda.py) — `RunnableLambda`.
- [4-pipeline-de-processamento.py](2-chains-e-processamento/4-pipeline-de-processamento.py) — pipeline traduzir → resumir.
- [5-sumarizacao.py](2-chains-e-processamento/5-sumarizacao.py) — sumarização "stuff".
- [6-sumarizacao-com-map-reduce.py](2-chains-e-processamento/6-sumarizacao-com-map-reduce.py) — sumarização map-reduce.
- [7-pipeline-de-sumarizacao.py](2-chains-e-processamento/7-pipeline-de-sumarizacao.py) — map-reduce manual em LCEL.

### [3-agentes-e-tools/](3-agentes-e-tools/) — agentes ReAct (LangGraph)

- [1-agente-react-e-tools.py](3-agentes-e-tools/1-agente-react-e-tools.py) — agente com tools (calculadora, busca mock).
- [2-agente-react-usando-prompt-hub.py](3-agentes-e-tools/2-agente-react-usando-prompt-hub.py) — mesmo agente usando prompt do LangChain Hub.

### [4-gerenciamento-de-memoria/](4-gerenciamento-de-memoria/) — memória de conversa

- [1-armazenamento-de-historico.py](4-gerenciamento-de-memoria/1-armazenamento-de-historico.py) — histórico por sessão com `RunnableWithMessageHistory`.
- [2-historico-baseado-em-slidign-window.py](4-gerenciamento-de-memoria/2-historico-baseado-em-slidign-window.py) — janela deslizante via `trim_messages`.

### [5-loaders-e-banco-de-dados-vetorial/](5-loaders-e-banco-de-dados-vetorial/) — RAG / vetorização


- [1-armazenamento-de-historico.py](4-gerenciamento-de-memoria/1-armazenamento-de-historico.py) — histórico por sessão com `RunnableWithMessageHistory`.
- [2-historico-baseado-em-slidign-window.py](4-gerenciamento-de-memoria/2-historico-baseado-em-slidign-window.py) — janela deslizante via `trim_messages`.

### [5-loaders-e-banco-de-dados-vetorial/](5-loaders-e-banco-de-dados-vetorial/) — RAG / vetorização

- [1-carregamento-usando-WebBaseLoader.py](5-loaders-e-banco-de-dados-vetorial/1-carregamento-usando-WebBaseLoader.py) — carrega página web e divide em chunks.
- [2-carregamento-de-pdf.py](5-loaders-e-banco-de-dados-vetorial/2-carregamento-de-pdf.py) — carrega PDF com `PyPDFLoader` e divide em chunks.
- [3-ingestao-pgvector.py](5-loaders-e-banco-de-dados-vetorial/3-ingestao-pgvector.py) — ingere PDF no Postgres/pgvector com embeddings do Gemini, em lotes com retry.
- [4-search-vector.py](5-loaders-e-banco-de-dados-vetorial/4-search-vector.py) — busca por similaridade no pgvector retornando top-k com score.
- `gemini-2-5.pdf` — documento usado nos exemplos.

## Em resumo

Trilha didática que evolui de:

1. **Chamada simples a um LLM**
2. **Prompts parametrizados**
3. **Chains/pipelines (LCEL)**
4. **Sumarização de textos longos**
5. **Agentes com tools (ReAct)**
6. **Memória conversacional**
7. **RAG com loaders, embeddings e busca vetorial em pgvector**

## Como executar

```bash
# Criar e ativar o virtualenv
python -m venv venv
source venv/bin/activate

# Instalar dependências
pip install -r requirements.txt

# Subir Postgres + pgvector (necessário para o módulo 5)
docker compose up -d

# Executar um exemplo
python 1-hello-world.py
```

Configure as variáveis no arquivo `.env` (ex.: `GOOGLE_API_KEY`, `PGVECTOR_URL`, `PGVECTOR_COLLECTION`, `EMBEDDING_MODEL`).
