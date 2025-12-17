# Sistema Agêntico de Análise Científica (RAG + MCP)

Este projeto implementa um pipeline de análise de artigos científicos que automatiza a classificação por área, extração de dados estruturados e geração de resenha crítica. A arquitetura utiliza o protocolo MCP (Model Context Protocol) para gerenciar o acesso à base de conhecimento vetorial.

# Arquitetura e Componentes
O sistema é dividido em três módulos principais para garantir a separação de responsabilidades:

Ingestão de Dados (setup_db.py): Responsável pelo carregamento de documentos, segmentação de texto (chunking) e geração de embeddings. Os dados são persistidos localmente em um banco vetorial ChromaDB.

Servidor MCP (mcp_server.py): Implementa a interface de comunicação que expõe as ferramentas de busca e recuperação de conteúdo para o agente, isolando a lógica de banco de dados da lógica de inferência.

Orquestração de Agentes (agent.py): Utiliza LangGraph para definir um grafo de estados onde diferentes nós realizam tarefas específicas (classificação, extração de JSON e escrita da resenha).

# Escolhas Técnicas
LangGraph / LangChain: Utilizados pela capacidade de gerenciar fluxos cíclicos e estados complexos, permitindo uma arquitetura multi-agente escalável.

Groq (LLaMA 3.3): Escolhido como provedor de LLM devido à baixa latência e precisão no seguimento de instruções para extração de formatos estruturados.

Hugging Face Embeddings: Implementados para processamento local de vetores, reduzindo a dependência de APIs externas para a fase de busca por similaridade.

Pydantic: Empregado para garantir que a extração do JSON siga rigorosamente o esquema definido no desafio, incluindo a manutenção de termos específicos solicitados.

# Instruções de Configuração

Requisitos

Python 3.10

Chave de API da Groq

# Instalação e Execução

Instalar dependências:

Bash
/caminho/para/python3.10 -m pip install -r requirements.txt
Inicializar Base de Dados: Este comando processa os artigos contidos em articles_source/ e cria o índice vetorial.

Bash
/caminho/para/python3.10 setup_db.py
Executar o Agente: Inicia o fluxo principal de análise.

Bash
/caminho/para/python3.10 agent.py
Estrutura do Repositório
agent.py: Lógica do agente e definição do grafo.

mcp_server.py: Servidor de ferramentas de contexto.

setup_db.py: Script de preparação e população do banco vetorial.

chroma_db/: Diretório contendo os vetores persistidos.

requirements.txt: Lista de dependências para reprodução do ambiente.

samples/: Exemplos de entrada e arquivos de saída gerados.

# Tratamento de Casos de Borda
O sistema trata automaticamente cenários onde o artigo enviado não pertence estritamente a uma das três áreas predefinidas, realizando uma classificação por aproximação baseada em similaridade semântica e documentando a divergência na resenha crítica gerada.

# Verificação do requirements.txt

Certifique-se de que o seu arquivo de requisitos contenha as seguintes bibliotecas contidas no arquivo @requirements.txt
