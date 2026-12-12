import time
from pathlib import Path

import pandas as pd

from rag_engine import RAGEngine, FALLBACK


TEST_FILE = Path("tests/test_questions.csv")
REPORT_DIR = Path("reports")
REPORT_FILE = REPORT_DIR / "evaluation_report.csv"
SUMMARY_FILE = REPORT_DIR / "evaluation_summary.txt"


def run_evaluation():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tests = pd.read_csv(TEST_FILE)

    engine = RAGEngine(
        "data/college_faq.csv"
    )

    results = []

    print("\n" + "=" * 60)
    print("CAMPUSASSIST AI - AUTOMATED EVALUATION")
    print("=" * 60)

    for _, test in tests.iterrows():

        test_id = int(test["test_id"])
        question = str(test["question"])

        expected_id = int(
            test["expected_source_id"]
        )

        expected_keyword = str(
            test["expected_keyword"]
        )

        test_type = str(test["test_type"])

        print(
            f"\nTest {test_id}/{len(tests)}"
        )

        print("Question:", question)

        start_time = time.perf_counter()

        error_message = ""

        try:

            result = engine.generate_answer(
                question
            )

            actual_answer = result["answer"]

            sources = result["sources"]

            actual_id = (
                sources[0]["source_id"]
                if sources else 0
            )

            similarity = (
                sources[0]["score"]
                if sources else 0.0
            )

            if expected_id == 0:

                passed = (
                    actual_answer == FALLBACK
                    and actual_id == 0
                )

                expected_answer = FALLBACK

            else:

                expected_rows = engine.df[
                    engine.df["source_id"]
                    == expected_id
                ]

                if expected_rows.empty:

                    raise ValueError(
                        f"Expected source {expected_id} "
                        "is missing from the dataset."
                    )

                expected_answer = str(
                    expected_rows.iloc[0]["answer"]
                )

                passed = (
                    actual_id == expected_id
                    and actual_answer.strip()
                    == expected_answer.strip()
                )

            # Check whether the returned answer
            # is copied from the selected record.

            if actual_answer == FALLBACK:

                dataset_supported = (
                    actual_id == 0
                )

            else:

                dataset_supported = bool(
                    sources
                    and actual_answer
                    == sources[0]["answer"]
                )

            grounding_passed = (
                passed and dataset_supported
            )

        except Exception as error:

            actual_answer = "ERROR"
            expected_answer = expected_keyword
            actual_id = -1
            similarity = 0.0
            passed = False
            dataset_supported = False
            grounding_passed = False
            error_message = str(error)

        response_time = (
            time.perf_counter() - start_time
        )

        status = "PASS" if passed else "FAIL"

        results.append({
            "test_id": test_id,
            "question": question,
            "test_type": test_type,
            "expected_answer": expected_answer,
            "actual_answer": actual_answer,
            "expected_source_id": expected_id,
            "actual_source_id": actual_id,
            "similarity_score": round(
                similarity, 4
            ),
            "response_time_seconds": round(
                response_time, 2
            ),
            "dataset_supported": dataset_supported,
            "grounding_passed": grounding_passed,
            "status": status,
            "error": error_message
        })

        print("Expected:", expected_answer)
        print("Actual:", actual_answer)
        print("Result:", status)

        print(
            f"Response time: {response_time:.2f}s"
        )

    report = pd.DataFrame(results)

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    total = len(report)

    passed_count = int(
        (report["status"] == "PASS").sum()
    )

    failed_count = total - passed_count

    accuracy = (
        passed_count / total * 100
        if total else 0
    )

    grounding_accuracy = (
        report["grounding_passed"].mean()
        * 100 if total else 0
    )

    average_time = (
        report["response_time_seconds"].mean()
        if total else 0
    )

    unavailable = report[
        report["expected_source_id"] == 0
    ]

    rejection_accuracy = (
        (unavailable["status"] == "PASS").mean()
        * 100 if len(unavailable) else 0
    )

    answerable = report[
        report["expected_source_id"] != 0
    ]

    answer_accuracy = (
        (answerable["status"] == "PASS").mean()
        * 100 if len(answerable) else 0
    )

    summary = f"""
CAMPUSASSIST AI - EVALUATION SUMMARY
========================================

LLM Model: {engine.model_name}
Embedding Model: all-MiniLM-L6-v2
Vector Database: FAISS
Dataset Records: {len(engine.df)}

Total Tests: {total}
Passed Tests: {passed_count}
Failed Tests: {failed_count}

Overall Accuracy: {accuracy:.2f}%
Grounding Test Accuracy: {grounding_accuracy:.2f}%
Answerable Question Accuracy: {answer_accuracy:.2f}%
Unavailable Question Rejection Accuracy: {rejection_accuracy:.2f}%

Average Response Time: {average_time:.2f} seconds

Detailed Report:
{REPORT_FILE}

========================================
"""

    SUMMARY_FILE.write_text(
        summary,
        encoding="utf-8"
    )

    print(summary)

    print("Evaluation completed.")
    print("Reports saved successfully.")

    return report


if __name__ == "__main__":

    run_evaluation()
