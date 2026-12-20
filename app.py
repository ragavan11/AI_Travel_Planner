"""
app.py
-------
Streamlit front-end for the AI Travel Planner.

Run with:
    streamlit run app.py

On first run, if no FAISS index exists yet under index/, the app builds
one automatically from data/travel_knowledge_base.json.
"""

import streamlit as st

from src import config
from src.data_loader import load_all_documents
from src.embeddings import EmbeddingModel
from src.vector_store import FaissVectorStore
from src.rag_pipeline import TravelPlannerRAG, matching_locations

st.set_page_config(page_title="AI Travel Planner", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model() -> EmbeddingModel:
    return EmbeddingModel(config.EMBEDDING_MODEL_NAME)

@st.cache_resource(show_spinner="Loading / building knowledge base index...")
def get_vector_store(_embedder: EmbeddingModel) -> FaissVectorStore:
    if FaissVectorStore.exists(str(config.INDEX_DIR)):
        return FaissVectorStore.load(str(config.INDEX_DIR))

    # Build the index on the fly if it doesn't exist yet.
    documents = load_all_documents(config.DATA_PATH)
    texts = [doc["text"] for doc in documents]
    embeddings = _embedder.encode(texts)

    store = FaissVectorStore(_embedder.dimension)
    store.add(embeddings, documents)
    store.save(str(config.INDEX_DIR))
    return store


@st.cache_resource(show_spinner=False)
def get_rag_pipeline(_embedder: EmbeddingModel, _store: FaissVectorStore) -> TravelPlannerRAG:
    return TravelPlannerRAG(_embedder, _store)

st.title("AI Travel Planner")
st.caption("Generative AI + RAG (FAISS + sentence-transformers + LLM) travel itinerary generator")

with st.sidebar:
    st.header("Trip preferences")

    catalogue = load_all_documents(config.DATA_PATH)
    locations = sorted({doc["metadata"]["destination"] for doc in catalogue})
    destination = st.text_input(
        "Destination",
        placeholder="e.g. Goa, Paris, Tokyo, Bali...",
        help="Enter a listed destination or its city name.",
    )
    with st.expander("Available destinations"):
        for location in locations:
            st.text(location)
    duration_days = st.number_input("Duration (days)", min_value=1, max_value=30, value=4)
    num_travelers = st.number_input("Number of travelers", min_value=1, max_value=20, value=2)
    budget_level = st.selectbox("Budget level", ["budget", "mid-range", "luxury"], index=1)
    interests = st.multiselect(
        "Interests",
        [
            "nature",
            "adventure",
            "history & heritage",
            "food",
            "beaches",
            "mountains",
            "city life",
            "arts & music",
            "sports",
            "nightlife",
            "religion & spirituality",
            "restaurants & cafes",
            "shopping",
            "relaxation",
            "culture",
            "wildlife",
            "photography",
        ],
        default=["food", "culture"],
    )

    generate_clicked = st.button("Generate itinerary", type="primary", use_container_width=True)

    st.divider()
    st.caption(f"LLM provider: **{config.LLM_PROVIDER}**")
    st.caption("Change LLM_PROVIDER / API keys in your .env file.")

if generate_clicked:
    if not destination.strip():
        st.warning("Please enter a destination first.")
        st.stop()

    if not matching_locations(destination, catalogue):
        st.warning("Choose a city from Available destinations. No matching travel notes were found.")
        st.stop()

    # Fail before downloading the model or building an index on a fresh install.
    key_name = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}.get(config.LLM_PROVIDER)
    if not key_name:
        st.error("Set LLM_PROVIDER to gemini or openai in .env and restart Streamlit.")
        st.stop()
    if not getattr(config, key_name).strip():
        st.error(f"Set {key_name} in .env and restart Streamlit. See .env.example for setup.")
        st.stop()

    try:
        embedder = get_embedding_model()
        store = get_vector_store(embedder)
        pipeline = get_rag_pipeline(embedder, store)
    except Exception:
        st.error(
            "Could not start the planner. Check the installed packages, the first model "
            "download and the index. Run python -m src.build_index to rebuild it."
        )
        st.stop()

    with st.spinner("Retrieving relevant travel info and generating your itinerary..."):
        try:
            result = pipeline.generate_itinerary(
                destination=destination.strip(),
                duration_days=int(duration_days),
                budget_level=budget_level,
                interests=interests,
                num_travelers=int(num_travelers),
            )
        except Exception:
            # Provider errors can contain request details. Keep them out of the UI.
            st.error(
                "Could not generate the itinerary. Check your connection, provider key, "
                "model access and usage limits. Restart Streamlit after editing .env."
            )
            st.stop()

    st.markdown(result["itinerary"])

    with st.expander("🔎 Retrieved context used for this itinerary (RAG transparency)"):
        for r in result["retrieved_context"]:
            meta = r["document"]["metadata"]
            st.markdown(
                f"**[{meta['category']}] {meta['destination']}** "
                f"(similarity score: {r['score']:.3f})\n\n{r['document']['text']}"
            )
            st.divider()
else:
    st.info(
        "👈 Fill in your trip preferences in the sidebar and click "
        "**Generate itinerary** to get a personalized, day-wise travel plan."
    )
    st.markdown(
        """
### How this works (RAG architecture)
1. Your destination + interests + budget are turned into a search query.
2. That query is embedded and matched against a **FAISS** vector index built
   from a travel knowledge base (attractions, hotels, food, transport, tips).
3. The most relevant chunks are retrieved and passed to an **LLM** as context.
4. The LLM generates a grounded, day-wise itinerary using that retrieved
   context instead of relying purely on its own (possibly outdated) memory.
"""
    )
