# LCRag

LCRag turns LangChain documentation into a searchable index. It extracts and prepares the documentation, generates vector embeddings, stores them in ChromaDB, and provides a Streamlit app for semantic search.

The source content comes from [`langchain-ai/docs`](https://github.com/langchain-ai/docs/tree/main/src/oss/langchain), specifically `src/oss/langchain`. The pipeline uses `sentence-transformers/all-MiniLM-L6-v2` to create normalized 384-dimensional embeddings and ranks results by cosine similarity.

## Pipeline

Run the scripts in this order from the `scripts` directory:

| Order | Script | Purpose |
|---:|---|---|
| 1 | `extract_docs.py` | Extract Markdown and MDX pages from `langchain-ai/docs/src/oss/langchain` |
| 2 | `preprocess_docs.py` | Clean and normalize the extracted text |
| 3 | `chunk_docs.py` | Split documents into overlapping chunks of 1,000 characters |
| 4 | `generate_embeddings.py` | Convert chunks into 384-dimensional vectors |
| 5 | `inspect_dataset.py` | Display dataset size, source distribution, text lengths, and embedding dimensions |
| 6 | `inspect_removed_chunks.py` | List chunks shorter than 100 characters |
| 7 | `search_test.py` | Test semantic search with cosine similarity |
| 8 | `store_embeddings.py` | Store chunks, metadata, and embeddings in ChromaDB |

## Requirements

- Python
- A local clone of [`langchain-ai/docs`](https://github.com/langchain-ai/docs)

## Set up the environment

From the LCRag repository root, create a virtual environment and install the dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Clone the documentation repository alongside LCRag:

```powershell
git clone https://github.com/langchain-ai/docs.git
```

Set `SOURCE_DIR` in `scripts/extract_docs.py` to the `src/oss/langchain` directory in that clone. For example, if both repositories are in the same parent directory:

```text
C:\path\to\parent\docs\src\oss\langchain
```

Replace `C:\path\to\parent` with the actual directory that contains the `docs` clone. The extraction script reads Markdown (`.md`) and MDX (`.mdx`) files from this path.

## Build the index

Run the pipeline from the repository root:

```powershell
cd scripts
python extract_docs.py
python preprocess_docs.py
python chunk_docs.py
python generate_embeddings.py
python inspect_dataset.py
python inspect_removed_chunks.py
python search_test.py
cd ..
python scripts/store_embeddings.py
```

The first seven scripts run from `scripts` and write intermediate JSON files under `scripts/data`. Run `store_embeddings.py` from the repository root; it creates the persistent ChromaDB collection under `scripts/data/chroma_db`.

```text
scripts/data/
├── raw/
├── processed/
└── chroma_db/
```

## Run the search application

From the repository root:

```powershell
streamlit run app.py
```

Open the local URL displayed by Streamlit. Enter a question, choose the number of results, and select **Search**.

The application loads the `langchain_docs` collection and reports cosine similarity for each retrieved chunk.

## Test search from the terminal

The default query in `scripts/search_test.py` checks whether the system can retrieve chunks about LangChain agents and tools:

```powershell
cd scripts
python search_test.py
```

Additional queries can be enabled by uncommenting the sample calls in `search_test.py`.

## Project structure

```text
LCRag/
├── app.py
├── requirements.txt
├── scripts/
│   ├── extract_docs.py
│   ├── preprocess_docs.py
│   ├── chunk_docs.py
│   ├── generate_embeddings.py
│   ├── inspect_dataset.py
│   ├── inspect_removed_chunks.py
│   ├── search_test.py
│   └── store_embeddings.py
└── humanizer/
```

## Troubleshooting

- **ChromaDB is missing:** Run the pipeline through `store_embeddings.py` before starting Streamlit.
- **A source directory is not found:** Update `SOURCE_DIR` in `extract_docs.py` with an absolute path to the LangChain documentation.
- **The model download fails:** Check internet access and retry; the model is downloaded through `sentence-transformers`.
- **The pipeline reports no documents:** Confirm that the source directory contains `.md` or `.mdx` files.
- **Generated JSON files use the wrong location:** Run the pipeline scripts from the `scripts` directory so their relative paths resolve consistently.
