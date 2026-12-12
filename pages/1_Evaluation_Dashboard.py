from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)


ROOT_DIR = Path(__file__).resolve().parents[1]

REPORT_FILE = (
    ROOT_DIR / "reports" / "evaluation_report.csv"
)

SUMMARY_FILE = (
    ROOT_DIR / "reports" / "evaluation_summary.txt"
)


st.title("📊 Evaluation Dashboard")

st.caption(
    "CampusAssist AI | RAG Performance Analysis"
)

st.info(
    "This dashboard displays actual results "
    "from the automated evaluation of the "
    "default college FAQ dataset."
)


# ==========================================
# LOAD EVALUATION REPORT
# ==========================================

if not REPORT_FILE.exists():

    st.warning(
        "Evaluation report not found."
    )

    st.code(
        "python evaluation.py",
        language="bash"
    )

    st.stop()


df = pd.read_csv(REPORT_FILE)

if df.empty:

    st.warning("Evaluation report is empty.")

    st.stop()


# ==========================================
# CALCULATE METRICS
# ==========================================

total = len(df)

passed = int(
    (df["status"] == "PASS").sum()
)

failed = total - passed

accuracy = passed / total * 100

grounding = (
    df["grounding_passed"]
    .astype(str)
    .str.lower()
    .eq("true")
    .mean() * 100
)

average_time = (
    df["response_time_seconds"].mean()
)

answerable = df[
    df["expected_source_id"] != 0
]

unavailable = df[
    df["expected_source_id"] == 0
]

answer_accuracy = (
    (answerable["status"] == "PASS").mean()
    * 100 if len(answerable) else 0
)

rejection_accuracy = (
    (unavailable["status"] == "PASS").mean()
    * 100 if len(unavailable) else 0
)


# ==========================================
# PERFORMANCE METRICS
# ==========================================

st.subheader("Performance Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Tests", total)

col2.metric("Passed Tests", passed)

col3.metric("Failed Tests", failed)

col4.metric(
    "Overall Accuracy",
    f"{accuracy:.2f}%"
)

col5, col6, col7, col8 = st.columns(4)

col5.metric(
    "Grounding Accuracy",
    f"{grounding:.2f}%"
)

col6.metric(
    "Answerable Accuracy",
    f"{answer_accuracy:.2f}%"
)

col7.metric(
    "Rejection Accuracy",
    f"{rejection_accuracy:.2f}%"
)

col8.metric(
    "Average Response Time",
    f"{average_time:.2f}s"
)

st.divider()


# ==========================================
# ACCURACY CHART
# ==========================================

st.subheader("Accuracy Analysis")

accuracy_data = pd.DataFrame({
    "Metric": [
        "Overall Accuracy",
        "Grounding Accuracy",
        "Answerable Accuracy",
        "Rejection Accuracy"
    ],
    "Accuracy (%)": [
        accuracy,
        grounding,
        answer_accuracy,
        rejection_accuracy
    ]
})

st.bar_chart(
    accuracy_data.set_index("Metric")
)

st.progress(accuracy / 100)

st.caption(
    f"{passed} out of {total} "
    "test cases passed."
)


# ==========================================
# TEST RESULT DISTRIBUTION
# ==========================================

left, right = st.columns(2)

with left:

    st.subheader("Pass vs Fail")

    status_data = pd.DataFrame({
        "Status": ["PASS", "FAIL"],
        "Count": [passed, failed]
    })

    st.bar_chart(
        status_data.set_index("Status")
    )

with right:

    st.subheader("Accuracy by Question Type")

    type_accuracy = (
        df.assign(
            correct=df["status"].eq("PASS")
        )
        .groupby("test_type")["correct"]
        .mean()
        .mul(100)
    )

    st.bar_chart(type_accuracy)


# ==========================================
# RESPONSE TIME ANALYSIS
# ==========================================

st.divider()

st.subheader("Response Time Analysis")

response_data = df[
    [
        "test_id",
        "response_time_seconds"
    ]
].set_index("test_id")

st.line_chart(response_data)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Fastest Response",
    f"{df['response_time_seconds'].min():.2f}s"
)

col2.metric(
    "Average Response",
    f"{average_time:.2f}s"
)

col3.metric(
    "Slowest Response",
    f"{df['response_time_seconds'].max():.2f}s"
)


# ==========================================
# DETAILED TEST RESULTS
# ==========================================

st.divider()

st.subheader("Detailed Test Results")

status_filter = st.selectbox(
    "Filter test results",
    ["All", "PASS", "FAIL"]
)

filtered_df = df.copy()

if status_filter != "All":

    filtered_df = filtered_df[
        filtered_df["status"] == status_filter
    ]

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# FAILED TEST ANALYSIS
# ==========================================

st.subheader("Failed Test Analysis")

failed_tests = df[
    df["status"] == "FAIL"
]

if failed_tests.empty:

    st.success(
        "All evaluation tests passed."
    )

else:

    for _, row in failed_tests.iterrows():

        with st.expander(
            f"Test {row['test_id']}: "
            f"{row['question']}"
        ):

            st.write(
                "**Expected Answer:**",
                row["expected_answer"]
            )

            st.write(
                "**Actual Answer:**",
                row["actual_answer"]
            )

            st.write(
                "**Expected Source ID:**",
                row["expected_source_id"]
            )

            st.write(
                "**Actual Source ID:**",
                row["actual_source_id"]
            )

            st.write(
                "**Similarity Score:**",
                row["similarity_score"]
            )

            if pd.notna(row.get("error")):

                st.write(
                    "**Error:**",
                    row["error"]
                )


# ==========================================
# REPORT DOWNLOADS
# ==========================================

st.divider()

st.subheader("Download Evaluation Reports")

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        label="Download Detailed CSV Report",
        data=REPORT_FILE.read_bytes(),
        file_name="evaluation_report.csv",
        mime="text/csv"
    )

with col2:

    if SUMMARY_FILE.exists():

        st.download_button(
            label="Download Evaluation Summary",
            data=SUMMARY_FILE.read_bytes(),
            file_name="evaluation_summary.txt",
            mime="text/plain"
        )


# ==========================================
# EVALUATION LIMITATIONS
# ==========================================

st.divider()

st.subheader("Evaluation Methodology")

st.markdown("""
- Correctness is evaluated against expected
  dataset answers and source IDs.
- Unavailable questions must return the
  exact fallback response.
- Grounding accuracy measures correctness
  against the expected dataset records.
- Response time includes retrieval and
  language model processing.
- These results apply only to the tested
  questions and default dataset.
- Similarity scores are not probabilities
  of answer correctness.
- A larger and more diverse test dataset
  is required to establish general reliability.
""")

st.caption(
    "CampusAssist AI | Academic RAG Project"
)
