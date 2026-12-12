# CampusAssist-AI
# 🎓 CampusAssist AI

### Retrieval-Augmented Generation (RAG) Based Dataset Chatbot

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-blue)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-93.33%25-green)

## 📌 Project Overview

CampusAssist AI is an intelligent dataset-grounded chatbot
built using Retrieval-Augmented Generation (RAG).

The application allows users to ask natural-language questions
about college admissions, fees, hostels, examinations,
placements, library services and campus facilities.

Unlike traditional chatbots that rely on predefined keywords
or unrestricted language model responses, CampusAssist AI uses
semantic search, vector embeddings and language model-based
source selection to retrieve relevant dataset information.

The system includes grounding verification to reduce
unsupported and irrelevant responses.

## 🎯 Problem Statement

General-purpose language models can generate incorrect or
unsupported information when answering institution-specific
questions.

Students frequently need accurate information regarding
academic policies, fees, facilities and administrative
procedures.

CampusAssist AI addresses this problem by retrieving relevant
information from a structured dataset and restricting its
factual responses to available dataset records.

## 🚀 Features

- Natural-language question answering
- Retrieval-Augmented Generation pipeline
- Semantic search using Sentence Transformers
- FAISS vector similarity search
- Local LLM inference using Ollama
- Structured source selection
- Secondary grounding verification
- Unavailable-information rejection
- Source references and cosine similarity scores
- Interactive Streamlit chatbot
- Conversation history
- CSV and JSON dataset upload
- Dataset exploration and category filtering
- Dataset download
- Response time tracking
- Automated evaluation
- Interactive evaluation dashboard
- Downloadable evaluation reports

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Vector Database | FAISS |
| Language Model | Qwen 2.5 1.5B |
| LLM Runtime | Ollama |
| Deep Learning Framework | PyTorch |
| User Interface | Streamlit |
| Configuration | python-dotenv |
| Development Environment | GitHub Codespaces |
| Version Control | Git and GitHub |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[CSV or JSON Dataset] --> B[Data Preprocessing]
    B --> C[Sentence Transformer]
    C --> D[FAISS Vector Index]

    E[User Question] --> F[Question Embedding]
    F --> G[Semantic Similarity Search]
    D --> G

    G --> H[Top-K Retrieved Records]
    H --> I{Similarity Threshold}

    I -->|Rejected| J[Fallback Response]
    I -->|Accepted| K[Qwen LLM Source Selection]

    K --> L{Valid Source Selected?}
    L -->|No| J
    L -->|Yes| M{Exact FAQ Match?}

    M -->|Yes| O[Dataset Answer]
    M -->|No| N[Grounding Verification]

    N -->|Supported| O
    N -->|Unsupported| J

    O --> P[Streamlit Interface]
    J --> P
```

## ⚙️ RAG Workflow

### 1. Dataset Loading

The application loads structured CSV or JSON datasets
using Pandas.

Required fields:

- question
- answer

Optional field:

- category

The preprocessing stage removes invalid and duplicate
records and assigns unique source identifiers.

### 2. Document Embedding

The all-MiniLM-L6-v2 Sentence Transformer converts
dataset records into 384-dimensional numerical vectors.

Embeddings are normalized for cosine similarity search.

### 3. Vector Indexing

FAISS IndexFlatIP stores the normalized document embeddings
and performs efficient inner-product similarity search.

### 4. Semantic Retrieval

The user's question is converted into an embedding.

The system retrieves the top three relevant dataset
records using FAISS.

The initial retrieval threshold is 0.35, followed by
an answer-candidate threshold of 0.50.

### 5. LLM Source Selection

The retrieved context is passed to Qwen 2.5 1.5B
through Ollama.

The model selects a source identifier using a
structured JSON response.

Only valid retrieved source identifiers are accepted.

### 6. Grounding Verification

For non-exact FAQ matches, an additional LLM verification
step checks whether the selected dataset answer directly
addresses the user's question.

### 7. Answer Generation

The application returns the original answer from the
selected dataset record.

If no supported source is accepted, the application
returns the predefined fallback response.

## 🔒 Grounding Policy

The chatbot is designed to answer questions using only
information available in the dataset.

If the requested information cannot be supported,
the system returns:

> I could not find this information in the provided dataset.

The system uses:

- Similarity-based candidate filtering
- Structured source selection
- Source identifier validation
- Secondary grounding verification
- Extractive dataset responses

These mechanisms reduce unsupported responses but do not
guarantee perfect semantic correctness.

## 📂 Dataset

The default dataset contains 40 college FAQ records
covering categories such as:

- Admissions
- Fees
- Scholarships
- Hostel
- Library
- Examinations
- Academics
- Placements
- Transportation
- Campus Facilities

### Sample Dataset

| Question | Answer |
|---|---|
| What is the annual hostel fee? | The annual hostel fee is INR 80000 including food. |
| What is the minimum attendance requirement? | Students must maintain at least 75 percent attendance to appear for semester examinations. |
| How many books can a student borrow? | Students can borrow up to five books at a time. |

The default dataset is fictional and intended for
academic demonstration. It does not represent
official university policies.

## 📁 Project Structure

```text
CampusAssist-AI/
│
├── app.py
├── rag_engine.py
├── data_loader.py
├── evaluation.py
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── .gitignore
│
├── data/
│   └── college_faq.csv
│
├── tests/
│   └── test_questions.csv
│
├── pages/
│   └── 1_Evaluation_Dashboard.py
│
├── reports/
│   ├── evaluation_report.csv
│   └── evaluation_summary.txt
│
└── screenshots/
```

## 💻 Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Ollama
- Internet connection for initial model downloads
- Sufficient RAM for embedding and language models

### Step 1: Clone the Repository

```bash
git clone https://github.com/Vaishu0805/CampusAssist-AI.git
cd CampusAssist-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Linux or GitHub Codespaces:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Install Ollama

Download Ollama from:

https://ollama.com/download

For Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Step 5: Start Ollama

In a separate terminal:

```bash
ollama serve
```

If Ollama is already running, skip this command.

### Step 6: Download the Language Model

```bash
ollama pull qwen2.5:1.5b
```

### Step 7: Configure Environment Variables

Create a `.env` file in the project root:

```env
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:1.5b
```

### Step 8: Run the Application

```bash
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

For local development, open:

http://localhost:8501

For GitHub Codespaces, open forwarded port 8501.

## 🧪 Command-Line Testing

The RAG backend can be tested independently.

```bash
python rag_engine.py
```

Example:

Question:

How much attendance is required?

Answer:

Students must maintain at least 75 percent attendance
to appear for semester examinations.

Source ID: 20

Category: Examinations

Similarity: 0.561

## 📊 Automated Evaluation

Run:

```bash
python evaluation.py
```

The evaluation script tests direct questions,
paraphrased questions, missing-information questions
and out-of-domain questions.

The results are automatically saved to:

- reports/evaluation_report.csv
- reports/evaluation_summary.txt

## 📈 Evaluation Results

The following results were obtained using the
40-record default dataset and 15 test questions.

| Metric | Result |
|---|---:|
| Total Test Cases | 15 |
| Passed Test Cases | 14 |
| Failed Test Cases | 1 |
| Overall Accuracy | 93.33% |
| Grounding Test Accuracy | 93.33% |
| Answerable Question Accuracy | 90.00% |
| Unavailable Question Rejection Accuracy | 100.00% |
| Average Response Time | 3.08 seconds |

Grounding test accuracy is measured against expected
dataset answers and source identifiers. It is not an
independent semantic grounding assessment.

The reported metrics apply to this test dataset
and evaluation environment.

## 🔍 Sample Test Results

| Question | Expected Result | Status |
|---|---|---|
| How much attendance is required? | 75 percent | PASS |
| What is the annual hostel fee? | INR 80000 | PASS |
| How many books can I borrow? | Five books | FAIL |
| What is the fine for returning library books late? | Fallback response | PASS |
| Who is the CEO of Google? | Fallback response | PASS |

## 📊 Evaluation Dashboard

The Streamlit Evaluation Dashboard provides:

- Overall accuracy metrics
- Grounding test accuracy
- Answerable question accuracy
- Unavailable question rejection accuracy
- Pass and fail distribution
- Accuracy by question type
- Response time analysis
- Detailed test results
- Failed test analysis
- Downloadable reports

## 📸 Application Screenshots

### Chatbot Homepage

![Homepage](screenshots/01_homepage.png)

### Grounded Answer

![Grounded Answer](screenshots/02_grounded_answer.png)

### Source References

![Sources](screenshots/03_source_references.png)

### Fallback Response

![Fallback](screenshots/04_fallback_response.png)

### Dataset Explorer

![Dataset Explorer](screenshots/05_dataset_explorer.png)

### Evaluation Dashboard

![Dashboard](screenshots/07_evaluation_dashboard.png)

## ⚠️ Known Limitations

- Small language models may incorrectly reject valid
  paraphrased questions.
- Similarity thresholds may reject relevant records.
- Semantic similarity does not guarantee answer correctness.
- Local CPU inference may increase response latency.
- The current evaluation dataset contains only 15 questions.
- The system returns selected dataset answers rather than
  synthesizing complex answers across multiple records.

### Failed Test Root Cause

Question:

How many books can I borrow?

Expected answer:

Students can borrow up to five books at a time.

The FAISS retriever correctly identified source ID 17
with a cosine similarity score of 0.6999.

The Qwen language model also selected the correct source.

However, the secondary grounding verification incorrectly
classified the answer as unsupported, resulting in a
false negative.

This limitation is retained in the evaluation report
to ensure transparent reporting of system performance.

## 🔮 Future Enhancements

- Dedicated semantic entailment verification model
- Hybrid keyword and semantic retrieval
- Cross-encoder reranking
- Similarity threshold calibration
- Larger language model integration
- PDF and document-based RAG
- Multi-document answer synthesis
- Multilingual question answering
- Persistent vector storage
- User authentication
- Cloud deployment
- Larger independent evaluation datasets

## 🎓 Learning Outcomes

This project demonstrates practical experience in:

- Retrieval-Augmented Generation
- Large Language Model integration
- Semantic search
- Vector databases
- Natural Language Processing
- Prompt engineering
- Structured LLM responses
- Grounding and hallucination mitigation
- Python application development
- Streamlit dashboard development
- Automated software testing
- AI system evaluation

## 🏁 Conclusion

CampusAssist AI demonstrates how semantic retrieval
and language models can be combined to build a
dataset-grounded question-answering application.

The system achieved 93.33% accuracy across 15 test
questions and correctly rejected all five unavailable
information questions.

The project highlights both the practical benefits
and limitations of lightweight local RAG systems.

## 👩‍💻 Author

**CampusAssist AI — Academic RAG Project**

GitHub:
https://github.com/Vaishu0805

---

Built using Python, Streamlit, FAISS,
Sentence Transformers, Qwen and Ollama.

