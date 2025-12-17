import os
import shutil
from reportlab.pdfgen import canvas
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_chroma import Chroma
from dotenv import load_dotenv


load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))


CHROMA_PATH = "./chroma_db"
SAMPLE_DIR = "./articles_source"


embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

MOCK_ARTICLES = [
    {"area": "Biologia", "title": "Cellular Respiration in Yeast", "content": "This study analyzes ATP production in yeast cells under anaerobic conditions..."},
    {"area": "Biologia", "title": "Genetics of Fruit Flies", "content": "We observe the hereditary traits of Drosophila melanogaster over 5 generations..."},
    {"area": "Biologia", "title": "Marine Ecosystems", "content": "The impact of rising temperatures on coral reefs and marine biodiversity..."},
    {"area": "Física", "title": "Quantum Entanglement", "content": "Exploring the non-local properties of particles in quantum mechanics states..."},
    {"area": "Física", "title": "Thermodynamics in Engines", "content": "Efficiency analysis of Carnot engines in high-pressure environments..."},
    {"area": "Física", "title": "Dark Matter Theories", "content": "Gravitational lensing suggests the presence of non-baryonic matter..."},
    {"area": "Computação", "title": "Neural Networks Optimization", "content": "Backpropagation adjustments using Adam optimizer for image recognition..."},
    {"area": "Computação", "title": "Distributed Systems", "content": "Consensus algorithms like Raft and Paxos in high-availability clusters..."},
    {"area": "Computação", "title": "Cybersecurity in IoT", "content": "Vulnerabilities in smart home devices and proposed encryption protocols..."}
]

def create_mock_pdfs():
    if not os.path.exists(SAMPLE_DIR):
        os.makedirs(SAMPLE_DIR)
    files = []
    for art in MOCK_ARTICLES:
        filename = f"{art['area']}_{art['title'].replace(' ', '_')}.pdf"
        filepath = os.path.join(SAMPLE_DIR, filename)
        c = canvas.Canvas(filepath)
        c.drawString(100, 800, f"Title: {art['title']}")
        c.drawString(100, 780, f"Area: {art['area']}")
        c.drawString(100, 750, art['content'] * 20)
        c.save()
        files.append({"path": filepath, "area": art['area'], "title": art['title']})
    return files

def ingest():

    if os.path.exists(CHROMA_PATH):
        print("🧹 Limpando banco de dados antigo...")
        shutil.rmtree(CHROMA_PATH)

    print("--- 1. Gerando PDFs de exemplo ---")
    files = create_mock_pdfs()
    
    print("--- 2. Lendo e Processando ---")
    documents = []
    for f in files:
        loader = PyPDFLoader(f["path"])
        docs = loader.load()
        for doc in docs:
            doc.metadata["area"] = f["area"]
            doc.metadata["title"] = f["title"]
            doc.metadata["source_id"] = f["path"]
        documents.extend(docs)
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(documents)
    
    print("--- 3. Salvando no Vector Store (Local/Free) ---")
    # huggingface para embeddings
    Chroma.from_documents(
        documents=splits,
        embedding=embedding_model,
        persist_directory=CHROMA_PATH
    )
    print(">>> Sucesso! Banco de dados criado.")

if __name__ == "__main__":
    ingest()