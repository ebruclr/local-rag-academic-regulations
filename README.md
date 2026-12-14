# Local RAG Assistant for Sakarya University Academic Regulations

A local **Retrieval-Augmented Generation (RAG)** application for semantic search and question answering over Sakarya University's academic regulations (`SAU-EgitimOgretimYonetmeligi.pdf` and `SAU-EgitimOgretimYonetmeligi.md`).

## Project Structure

* `ingest.py`: Pipeline for processing source regulation documents and storing vector embeddings
* `query.py`: Query pipeline that retrieves relevant regulation sections and generates responses
* `SAU-EgitimOgretimYonetmeligi.pdf`: Source PDF of the academic regulations
* `SAU-EgitimOgretimYonetmeligi.md`: Processed Markdown version of the regulations
* `chroma_db/`: Persistent vector store directory (`chroma.sqlite3` and index files)

## How It Works

1. **Ingestion & Indexing (`ingest.py`):** Splits and processes the regulation documents into vector representations stored persistently under `chroma_db/`.
2. **Retrieval & Querying (`query.py`):** Retrieves the most relevant regulation passages from the vector database for user queries and passes them into the answer generation workflow.

## Setup & Usage

```bash
# 1. Clone the repository
git clone [https://github.com/ebruclr/local-rag-academic-regulations.git](https://github.com/ebruclr/local-rag-academic-regulations.git)
cd local-rag-academic-regulations

# 2. Install dependencies
# pip install -r requirements.txt

# 3. Ingest documents into the vector database
python ingest.py

# 4. Run queries against the regulations
python query.py
```

## Notes

* Exclude IDE metadata folders such as `.idea/` using a `.gitignore` file.
* Adjust whether `chroma_db/` is tracked in Git depending on repository size and workflow preferences.
````[cite: 1, 2]

İstersen CV'deki proje başlık ve maddelerini de İngilizce olarak hazırlayabilirim.
