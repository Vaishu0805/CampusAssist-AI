import io
import time
import hashlib

import streamlit as st

from rag_engine import RAGEngine, FALLBACK


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CampusAssist AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f8fafc;
    color: #0f172a;
}

[data-testid="stSidebar"] {
    background-color: #eef2ff;
}

[data-testid="stSidebar"] * {
    color: #1e293b;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #1e3a8a;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 17px;
    color: #64748b;
    margin-bottom: 25px;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #1e293b;
}

[data-testid="stChatMessage"] {
    background-color: white;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stChatMessage"] p {
    color: #1e293b;
}

.stButton > button {
    border-radius: 8px;
    width: 100%;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "active_dataset" not in st.session_state:
    st.session_state.active_dataset = "default"


# ==========================================
# LOAD RAG ENGINE
# ==========================================

@st.cache_resource(max_entries=1)
def load_default_engine():

    return RAGEngine(
        "data/college_faq.csv"
    )


@st.cache_resource(max_entries=1)
def load_uploaded_engine(file_bytes, filename):

    file = io.BytesIO(file_bytes)

    file.name = filename

    return RAGEngine(file)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🎓 CampusAssist AI")

    st.caption(
        "Intelligent Dataset-Based Assistant"
    )

    st.divider()

    st.subheader("📂 Dataset")

    uploaded_file = st.file_uploader(
        "Upload your own dataset",
        type=["csv", "json"],
        help=(
            "The dataset must contain "
            "question and answer columns. "
            "Category is optional."
        )
    )

    try:

        with st.spinner(
            "Loading dataset and embedding model..."
        ):

            if uploaded_file is not None:

                file_bytes = uploaded_file.getvalue()

                dataset_id = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                if (
                    st.session_state.active_dataset
                    != dataset_id
                ):

                    st.session_state.messages = []

                    st.session_state.active_dataset = (
                        dataset_id
                    )

                engine = load_uploaded_engine(
                    file_bytes,
                    uploaded_file.name
                )

                st.success(
                    "Custom dataset loaded"
                )

                dataset_name = uploaded_file.name

            else:

                if (
                    st.session_state.active_dataset
                    != "default"
                ):

                    st.session_state.messages = []

                    st.session_state.active_dataset = (
                        "default"
                    )

                engine = load_default_engine()

                dataset_name = "college_faq.csv"

                st.success(
                    "Default dataset loaded"
                )

    except Exception as error:

        st.error(
            f"Dataset loading failed: {error}"
        )

        st.stop()

    st.caption(f"Active file: {dataset_name}")

    st.divider()

    st.subheader("⚙️ System Information")

    st.write("**Embedding Model**")

    st.code("all-MiniLM-L6-v2")

    st.write("**Language Model**")

    st.code(engine.model_name)

    st.write("**Vector Database**")

    st.code("FAISS")

    st.write("**LLM Runtime**")

    st.code("Ollama")

    st.divider()

    st.subheader("💬 Chat Controls")

    show_sources = st.checkbox(
        "Show retrieved sources",
        value=True
    )

    show_scores = st.checkbox(
        "Show similarity scores",
        value=True
    )

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.pending_question = None

        st.rerun()

    st.divider()

    st.caption(
        "Built with Python, Streamlit, "
        "FAISS, Sentence Transformers "
        "and Ollama."
    )


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    '🎓 CampusAssist AI'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent college information assistant '
    'powered by Retrieval-Augmented Generation'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# DASHBOARD METRICS
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Dataset Records",
        len(engine.df)
    )

with col2:

    st.metric(
        "Categories",
        engine.df["category"].nunique()
    )

with col3:

    st.metric(
        "Vector Dimensions",
        engine.index.d
    )

with col4:

    st.metric(
        "Indexed Documents",
        engine.index.ntotal
    )

st.divider()


# ==========================================
# NAVIGATION TABS
# ==========================================

chat_tab, dataset_tab, about_tab = st.tabs([
    "💬 AI Chatbot",
    "📊 Dataset Explorer",
    "ℹ️ About Project"
])


# ==========================================
# DISPLAY SOURCE INFORMATION
# ==========================================

def display_sources(sources):

    if not sources or not show_sources:
        return

    with st.expander(
        "📚 View Retrieved Sources"
    ):

        for source in sources:

            st.markdown(
                f"**Source ID:** "
                f"{source['source_id']}"
            )

            st.markdown(
                f"**Category:** "
                f"{source['category']}"
            )

            st.markdown(
                f"**Dataset Question:** "
                f"{source['question']}"
            )

            st.markdown(
                f"**Dataset Answer:** "
                f"{source['answer']}"
            )

            if show_scores:

                score = float(
                    source["score"]
                )

                st.write(
                    f"**Cosine Similarity:** "
                    f"{score:.4f}"
                )

                st.progress(
                    max(0.0, min(score, 1.0))
                )

                st.caption(
                    "Similarity measures semantic "
                    "relevance, not answer accuracy."
                )

            st.divider()


# ==========================================
# CHATBOT TAB
# ==========================================

with chat_tab:

    st.subheader(
        "Ask a question about your dataset"
    )

    if not st.session_state.messages:

        st.info(
            "👋 Hello! I am CampusAssist AI. "
            "Ask me questions about admissions, "
            "fees, hostels, examinations, "
            "placements or campus facilities."
        )

        st.markdown("#### Suggested Questions")

        examples = (
            engine.df["question"]
            .head(4)
            .tolist()
        )

        example_cols = st.columns(2)

        for i, example in enumerate(examples):

            with example_cols[i % 2]:

                if st.button(
                    example,
                    key=f"example_{i}",
                    use_container_width=True
                ):

                    st.session_state.pending_question = (
                        example
                    )

    # Display conversation history

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

            if message["role"] == "assistant":

                display_sources(
                    message.get("sources", [])
                )

                if "response_time" in message:

                    st.caption(
                        "Response time: "
                        f"{message['response_time']:.2f}s"
                    )

    # Receive question

    typed_question = st.chat_input(
        "Ask a question about the dataset..."
    )

    question = (
        typed_question
        or st.session_state.pending_question
    )

    st.session_state.pending_question = None

    if question and question.strip():

        question = question.strip()

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                start_time = time.perf_counter()

                with st.spinner(
                    "Searching dataset and "
                    "verifying the answer..."
                ):

                    result = engine.generate_answer(
                        question
                    )

                response_time = (
                    time.perf_counter()
                    - start_time
                )

                answer = result["answer"]

                sources = result["sources"]

                if answer == FALLBACK:

                    st.warning(answer)

                else:

                    st.markdown(answer)

                display_sources(sources)

                st.caption(
                    f"Response time: "
                    f"{response_time:.2f}s"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "response_time": response_time
                })

            except Exception as error:

                st.error(
                    f"Unable to generate answer: "
                    f"{error}"
                )

                st.caption(
                    "Make sure the Ollama server "
                    "is running."
                )


# ==========================================
# DATASET EXPLORER TAB
# ==========================================

with dataset_tab:

    st.subheader("📊 Dataset Explorer")

    st.write(
        "Explore the information available "
        "to the chatbot."
    )

    categories = sorted(
        engine.df["category"]
        .unique()
        .tolist()
    )

    selected_category = st.selectbox(
        "Filter by category",
        ["All Categories"] + categories
    )

    search_term = st.text_input(
        "Search dataset",
        placeholder="Enter a keyword..."
    )

    filtered_df = engine.df.copy()

    if selected_category != "All Categories":

        filtered_df = filtered_df[
            filtered_df["category"]
            == selected_category
        ]

    if search_term:

        search_mask = (
            filtered_df["question"].str.contains(
                search_term,
                case=False,
                regex=False,
                na=False
            )
            |
            filtered_df["answer"].str.contains(
                search_term,
                case=False,
                regex=False,
                na=False
            )
        )

        filtered_df = filtered_df[search_mask]

    st.write(
        f"Showing {len(filtered_df)} records"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader(
        "Dataset Category Distribution"
    )

    category_counts = (
        engine.df["category"]
        .value_counts()
    )

    st.bar_chart(category_counts)

    st.download_button(
        label="⬇️ Download Dataset",
        data=filtered_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="campusassist_dataset.csv",
        mime="text/csv"
    )


# ==========================================
# ABOUT PROJECT TAB
# ==========================================

with about_tab:

    st.subheader("About CampusAssist AI")

    st.markdown("""
### Project Overview

CampusAssist AI is a Retrieval-Augmented
Generation (RAG) chatbot that answers questions
using information from a structured dataset.

Unlike general-purpose chatbots, this application
is designed to restrict answers to the information
available in the uploaded dataset.

### System Architecture

1. Dataset loading and preprocessing using Pandas.
2. Text embedding using Sentence Transformers.
3. Vector indexing using FAISS.
4. Semantic retrieval of relevant records.
5. Source selection using an Ollama language model.
6. Grounding verification.
7. Answer and source presentation.

### Key Features

- Semantic search
- Dataset-grounded responses
- Source references
- Similarity scores
- Conversation history
- CSV and JSON dataset upload
- Dataset exploration
- Response time tracking

### Grounding Policy

If the required information is not available
in the dataset, the chatbot is designed to return:

> I could not find this information in the provided dataset.

### Limitations

Similarity thresholds and language model verification
can occasionally reject valid questions or select
an incorrect record. Evaluation is required to
measure the actual accuracy of the system.

### Dataset Disclaimer

The default college FAQ dataset is fictional
and is intended for academic demonstration.
It does not represent official university policies.
""")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer">'
    'CampusAssist AI | RAG-Based Dataset Chatbot '
    '| Academic Project'
    '</div>',
    unsafe_allow_html=True
)
