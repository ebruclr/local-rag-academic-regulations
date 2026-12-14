import shutil
import os
import re
from docling.document_converter import DocumentConverter
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "SAU-EgitimOgretimYonetmeligi.pdf"
MD_PATH = "SAU-EgitimOgretimYonetmeligi.md"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "bigdataproject4_sau_yonetmelik"

def main():
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    # PDF to .md
    if not os.path.exists(MD_PATH):
        print("1. PDF Docling ile Markdown'a dönüştürülüyor...")
        converter = DocumentConverter()
        result = converter.convert(PDF_PATH)
        markdown_text = result.document.export_to_markdown()
        with open(MD_PATH, "w", encoding="utf-8") as f:
            f.write(markdown_text)
    else:
        print("1. Mevcut Markdown dosyası okunuyor...")
        with open(MD_PATH, "r", encoding="utf-8") as f:
            markdown_text = f.read()

    # Chunking
    print("2. Metin tam MADDE bloklarına bölünüyor...")
    raw_sections = re.split(r'(?=\nMADDE \d+\s*-)', markdown_text)
    chunks = [
        Document(page_content=sec.strip(), metadata={"source": PDF_PATH})
        for sec in raw_sections if sec.strip()
    ]
    print(f"   Toplam {len(chunks)} adet tam madde chunk'ı oluşturuldu.")

    # ChromaDB vectors  
    print("3. Vektörler oluşturulup ChromaDB'ye kaydediliyor...")
    embeddings = OllamaEmbeddings(model="qwen3-embedding")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME
    )
    print("İşlem tamamlandı! Tüm maddeler bütün olarak ChromaDB'ye kaydedildi.")

if __name__ == "__main__":
    main()