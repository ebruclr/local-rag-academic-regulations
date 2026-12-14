import math
import re
from collections import Counter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "bigdataproject4_sau_yonetmelik"

STOPWORDS = {
    "nedir", "nelerdir", "kimler", "hangi", "nasıl", "kaç", "için", "ile",
    "veya", "gibi", "kadar", "olan", "olarak", "göre", "ilgili", "madde",
    "öğrenci", "öğrenciler", "öğrencilerin", "üniversite", "sakarya",
    "sınav", "sınavı", "sınavına", "sınavları", "ders", "dersler", "dönem"
}

def tokenize(text):
    words = re.findall(r'[a-zçğıöşü0-9]+', text.lower())
    return [w[:6] for w in words if len(w) > 2 and w not in STOPWORDS]

def hybrid_retrieve(vector_store, query, k=2):
    raw_data = vector_store.get()
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(raw_data["documents"], raw_data["metadatas"])
    ]

    vec_results = vector_store.similarity_search_with_score(query, k=len(all_docs))
    vec_scores = {doc.page_content: 1.0 / (1.0 + dist) for doc, dist in vec_results}

    query_tokens = tokenize(query)
    N = len(all_docs)
    doc_tokens_list = [tokenize(d.page_content) for d in all_docs]

    df = Counter(t for tokens in doc_tokens_list for t in set(tokens))

    scored_docs = []
    for doc, doc_tokens in zip(all_docs, doc_tokens_list):
        counts = Counter(doc_tokens)
        lex_score = sum(
            (1.0 + math.log(counts[qt])) * (math.log((N + 1) / (df[qt] + 0.5)) + 1.0)
            for qt in query_tokens if counts[qt] > 0
        )
        total = (lex_score * 0.8) + (vec_scores.get(doc.page_content, 0.0) * 2.0)
        scored_docs.append((total, doc))

    scored_docs.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored_docs[:k]]

def main():
    embeddings = OllamaEmbeddings(model="qwen3-embedding")
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    llm = ChatOllama(model="llama3.2", temperature=0.0)

    template = """Sen Sakarya Üniversitesi Eğitim-Öğretim Yönetmeliği asistanısın.
Aşağıdaki yönetmelik maddelerini dikkatlice oku ve soruyu SADECE bu metne göre Türkçe veya İngilizce olarak yanıtla.
Dikkat: Metindeki "alınır", "girebilir" ile "giremezler", "aranmaz" gibi olumlu ve olumsuz ifadeleri kesinlikle birbirine karıştırma. İlgili madde numarasını belirt.

Yönetmelik Maddeleri:
{context}

Soru: {question}

Yanıt:"""

    prompt = ChatPromptTemplate.from_template(template)

    print("=== SWE 307 Big Data Project 4: SAÜ Yönetmelik Asistanı ===")
    print("Çıkmak için 'q' yazın.\n")
    while True:
        soru = input("Sorunuz: ")
        if soru.strip().lower() == 'q':
            break
        if not soru.strip():
            continue

        docs = hybrid_retrieve(vector_store, soru, k=2)
        context_text = "\n\n---\n\n".join(doc.page_content for doc in docs)

        chain = prompt | llm | StrOutputParser()
        cevap = chain.invoke({"context": context_text, "question": soru})

        print(f"\nCevap:\n{cevap}\n")
        ilk_satir = docs[0].page_content.split('\n')[0][:100]
        print(f"[Kullanılan Ana Kaynak]: {ilk_satir}...")
        print("-" * 50)

if __name__ == "__main__":
    main()