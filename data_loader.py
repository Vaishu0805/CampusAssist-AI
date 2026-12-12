import pandas as pd
from pathlib import Path


def load_dataset(source):
    filename = getattr(source, "name", str(source))
    extension = Path(filename).suffix.lower()

    if extension == ".csv":
        df = pd.read_csv(source)

    elif extension == ".json":
        df = pd.read_json(source)

    else:
        raise ValueError("Only CSV and JSON files are supported.")

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    required_columns = ["question", "answer"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    # Remove missing records
    df = df.dropna(subset=required_columns).copy()

    # Remove unnecessary whitespace
    for column in required_columns:
        df[column] = df[column].astype(str).str.strip()

    # Remove empty records
    df = df[
        (df["question"] != "") &
        (df["answer"] != "")
    ]

    # Remove duplicate records
    df = df.drop_duplicates(
        subset=["question", "answer"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset contains no valid records.")

    if "category" not in df.columns:
        df["category"] = "General"

    df["category"] = df["category"].fillna("General")

    # Generate unique source IDs
    df["source_id"] = range(1, len(df) + 1)

    return df


def prepare_documents(df):
    documents = []

    for _, row in df.iterrows():

        document = (
            f"Category: {row['category']}\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}"
        )

        documents.append(document)

    return documents


if __name__ == "__main__":

    df = load_dataset("data/college_faq.csv")

    documents = prepare_documents(df)

    print("Dataset loaded successfully")
    print("Total records:", len(df))
    print("\nSample document:\n")
    print(documents[0])
