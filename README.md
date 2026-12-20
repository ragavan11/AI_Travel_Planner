# 🧭 AI Travel Planner using Generative AI and RAG

An AI-powered travel itinerary generator. The user enters a destination,
trip duration, budget level, and interests; the app retrieves relevant
travel knowledge (attractions, accommodation, food, transport, tips,
budgets) using **semantic search over a FAISS vector database**, then
asks an **LLM** to turn that retrieved context into a personalized,
day-wise itinerary — a complete Retrieval-Augmented Generation (RAG)
pipeline.

## Architecture

```
                ┌────────────────────────────┐
                │ travel_knowledge_base.json │  (10 destinations: attractions,
                └──────────┬─────────────────┘    hotels, food, transport, tips, budget)
                           │  chunked into ~80 small documents
                           ▼
                ┌──────────────────────┐
                │ sentence-transformers│  (all-MiniLM-L6-v2, 384-dim)
                │   EmbeddingModel     │
                └──────────┬───────────┘
                           ▼
                ┌─────────────────────┐
                │   FAISS IndexFlatIP │  <-- vector database (index/)
                └──────────┬──────────┘
                           ▲  cosine-similarity search
                           │
  User input (destination, duration, budget, interests)
                           │
                           ▼
                ┌─────────────────────┐
                │   Retrieved chunks  │  (top-k relevant context)
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │   LLM (Gemini /     │  --> Day-wise itinerary,
                │   OpenAI GPT)       │      budget breakdown, tips
                └─────────────────────┘
                           ▼
                ┌─────────────────────┐
                │   Streamlit UI      │
                └─────────────────────┘
```

## Project structure

```
ai-travel-planner/
├── app.py                       # Streamlit UI (entry point)
├── requirements.txt
├── .env.example                 # copy to .env and fill in one key
├── data/
│   └── travel_knowledge_base.json   # sample dataset (10 destinations)
├── index/                       # FAISS index gets saved here (auto-generated)
└── src/
    ├── config.py                # env-var driven settings
    ├── data_loader.py           # JSON -> chunked text documents
    ├── embeddings.py            # sentence-transformers wrapper
    ├── vector_store.py          # FAISS index build/search/save/load
    ├── llm_client.py            # Gemini / OpenAI abstraction
    ├── rag_pipeline.py          # retrieval + prompt + generation
    └── build_index.py           # standalone script to (re)build the index
```

## How the RAG pipeline works

1. **Chunking** (`data_loader.py`): each destination record is split into
   small, focused chunks — one per attraction, one per accommodation
   tier, one per food item, etc. — instead of embedding the whole record
   as a single blob. This makes retrieval far more precise.
2. **Embedding** (`embeddings.py`): every chunk is converted into a
   384-dimensional vector using the `all-MiniLM-L6-v2` transformer model
   (via `sentence-transformers`), running locally — no API key or cost.
3. **Indexing** (`vector_store.py`): all vectors are stored in a FAISS
   `IndexFlatIP` index (inner product on normalized vectors = cosine
   similarity), alongside their original text + metadata.
4. **Retrieval** (`rag_pipeline.py`): the user's destination/interests/
   budget are turned into a natural-language query, embedded, and used
   to search FAISS for the top-k most relevant chunks.
5. **Generation** (`llm_client.py` + `rag_pipeline.py`): the retrieved
   chunks are inserted into a prompt as grounding context, and the LLM
   (Gemini or OpenAI, your choice) generates the final itinerary.

## Setup

Open a terminal in the repository root. Use Python 3.12 and a virtual environment.

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
~~~

**macOS or Linux**

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -e .env || cp .env.example .env
~~~

Choose one provider in the local `.env` file. Leave the other key blank.

| LLM_PROVIDER | Key to set | Model setting |
|---|---|---|
| `gemini` | [GOOGLE_API_KEY](https://aistudio.google.com/apikey) | `GEMINI_MODEL` |
| `openai` | [OPENAI_API_KEY](https://platform.openai.com/api-keys) | `OPENAI_MODEL` |

Use a model available to your account. Keep `.env` private. The selected provider receives your trip preferences and retrieved text when you generate a plan. Usage charges may apply.

### Run

~~~sh
python -m streamlit run app.py
~~~

Enter a destination such as Goa and select **Generate itinerary**. The first request downloads the embedding model and builds a local index. Restart Streamlit after changing `.env`. If you change the data or embedding model, run `python -m src.build_index` before restarting. The index builder needs no provider key.

### Offline checks

Run `python -m unittest -v` to check the template, missing-key handling and index setup. These tests read the bundled knowledge base and use test doubles for the interface, embeddings and vector store. They make no network requests.

## Extending the project

- **Add destinations**: append more entries to
  `data/travel_knowledge_base.json` following the existing schema, then
  re-run `python -m src.build_index`.
- **Add real-time data**: swap the static JSON for live calls to flight/
  hotel APIs (e.g. Skyscanner, Amadeus, Google Places) inside
  `data_loader.py`.
- **Add PDF/Word export** of the generated itinerary.
- **Add a chat-style follow-up** ("make day 2 less packed") by keeping
  conversation history and re-running `rag_pipeline.py` with the new ask.

## Destination matching

Open **Available destinations** in the sidebar. Choose a city or a listed region such as Kerala. The planner checks names before any model download or provider call. It searches the small local index and keeps passages only for the matched destination. For an unsupported place it asks you to select a covered city.

Try Tokyo and inspect the retrieved notes. Try Reykjavík next. You should see an unsupported destination message without an API request. `python -m unittest -v` includes the real matching and prompt logic with simulated search and provider services.

## Desktop and mobile previews

The Project checks workflow captures desktop and mobile screenshots using demo inputs. Open a successful run in GitHub Actions and download the **screenshots** artifact, retained for 14 days. To reproduce locally, start the app using the command in the workflow, install Playwright for Python and run **python capture.py** with Google Chrome available.

[Architecture](ARCHITECTURE.md) · [Demo](DEMO.md) · [Checks](TEST_RESULTS.md) · [Changes](CHANGELOG.md)
