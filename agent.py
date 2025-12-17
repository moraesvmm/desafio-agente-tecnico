import os
import sys
from typing import TypedDict, List
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

caminho_script = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(caminho_script, '.env'))


if not os.getenv("GROQ_API_KEY"):
    print("❌ ERRO: Chave GROQ_API_KEY não encontrada no .env")
    sys.exit(1)


sys.path.append(caminho_script)
try:
    from mcp_server import search_articles, get_article_content
except ImportError:
    print("❌ Erro ao importar mcp_server.py")
    sys.exit(1)

# conf grok
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


class ArticleExtraction(BaseModel):
    problem: str = Field(alias="what problem does the artcle propose to solve?")
    steps: List[str] = Field(alias="step by step on how to solve it")
    conclusion: str = Field(alias="conclusion")

class AgentState(TypedDict):
    article_text: str
    classification: str
    context_data: str
    extraction_json: dict
    review: str

# agente

def classify_node(state: AgentState):
    print("--- 🧠 Agente: Classificando (via Groq) ---")
    prompt = ChatPromptTemplate.from_template(
        "Classifique o texto abaixo estritamente em uma destas áreas: 'Biologia', 'Física', 'Computação'.\n"
        "Retorne APENAS a palavra da área.\n\nTexto: {text}"
    )
    chain = prompt | llm
    result = chain.invoke({"text": state["article_text"][:1000]})
    return {"classification": result.content.strip()}

def context_retrieval_node(state: AgentState):
    print(f"--- 📡 MCP: Buscando contexto para {state['classification']} ---")
    try:
        search_result = search_articles(state["classification"]) 
        return {"context_data": search_result}
    except Exception as e:
        return {"context_data": f"Erro MCP: {e}"}

def extractor_node(state: AgentState):
    print("--- ⛏️  Agente: Extraindo JSON ---")
    structured_llm = llm.with_structured_output(ArticleExtraction)
    prompt = ChatPromptTemplate.from_template("Extraia os dados do texto:\n{text}")
    chain = prompt | structured_llm
    result = chain.invoke({"text": state["article_text"]})
    return {"extraction_json": result.model_dump(by_alias=True)}

def reviewer_node(state: AgentState):
    print("--- ✍️  Agente: Escrevendo Resenha ---")
    prompt = ChatPromptTemplate.from_template(
        "Escreva uma resenha crítica (PT-BR) sobre o artigo.\n"
        "Contexto: {context}\nArtigo alvo: {text}\n"
        "Estrutura: Pontos Positivos, Falhas, Conclusão."
    )
    chain = prompt | llm
    result = chain.invoke({
        "context": state["context_data"], 
        "text": state["article_text"]
    })
    return {"review": result.content}


workflow = StateGraph(AgentState)
workflow.add_node("classify", classify_node)
workflow.add_node("retrieve", context_retrieval_node)
workflow.add_node("extract", extractor_node)
workflow.add_node("review", reviewer_node)

workflow.set_entry_point("classify")
workflow.add_edge("classify", "retrieve")
workflow.add_edge("retrieve", "extract")
workflow.add_edge("extract", "review")
workflow.add_edge("review", END)

app = workflow.compile()

if __name__ == "__main__":
    input_article = """
    Title: New Quantum Computing Gates
    This paper proposes a new method for stabilizing qubits in quantum processors.
    We utilize a hybrid approach combining superconductors and photonics to reduce noise.
    The main problem addressed is the decoherence time in standard qubits.
    Methodology: We cooled the system to 15 millikelvin and applied a new pulse sequence.
    Conclusion: The stability increased by 40%, proving the viability of hybrid gates.
    """
    print(f"🚀 Iniciando Pipeline (Modo Gratuito)...\n")
    result = app.invoke({"article_text": input_article})
    
    print("\n################ RESULTADO ################")
    print(f"Classificação: {result['classification']}")
    print(f"JSON:\n{result['extraction_json']}")
    print(f"Resenha:\n{result['review']}")