from mcp.server.fastmcp import FastMCP
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings 
from dotenv import load_dotenv
import os

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))


embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embedding)

mcp = FastMCP("ScientificKnowledgeBase")

@mcp.tool()
def search_articles(query: str) -> str:
    """Busca artigos por similaridade semântica."""
    results = db.similarity_search_with_score(query, k=3)
    output = []
    for doc, score in results:
        output.append({
            "title": doc.metadata.get("title"),
            "area": doc.metadata.get("area"),
            "id": doc.metadata.get("source_id"),
            "relevance": round(score, 2)
        })
    return str(output)

@mcp.tool()
def get_article_content(article_id: str) -> str:
    """Retorna o conteúdo do artigo dado o ID."""
    results = db.get(where={"source_id": article_id})
    content = " ".join(results['documents']) if results['documents'] else "Conteúdo não encontrado."
    return content[:2000]

if __name__ == "__main__":
    mcp.run()