import pandas as pd
import numpy as np
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack


RAW_DATA_PATH = "C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_raw/amazon.csv"
OUTPUT_DIR = "C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing"


def load_data(path=RAW_DATA_PATH):
    df = pd.read_csv(path)
    return df


def clean_price(col):
    return (
        col.replace("₹", "", regex=True)
           .replace(",", "", regex=True)
           .astype(float)
    )


def preprocess_data(df):
    # === Cleaning ===
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    df["discounted_price"] = clean_price(df["discounted_price"])
    df["actual_price"] = clean_price(df["actual_price"])

    df["discount_percentage"] = (
        df["discount_percentage"]
        .str.replace("%", "")
        .astype(float)
    )

    df["rating_count"] = (
        df["rating_count"]
        .str.replace(",", "")
        .astype(float)
    )

    # === Handle Missing Values ===
    num_cols = df.select_dtypes(include=["float", "int"]).columns
    text_cols = df.select_dtypes(include=["object"]).columns

    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[text_cols] = df[text_cols].fillna("")

    # === Feature Engineering ===
    df["price_diff"] = df["actual_price"] - df["discounted_price"]
    df["review_length"] = df["review_content"].apply(len)

    # === TF-IDF ===
    tfidf = TfidfVectorizer(
        max_features=500,
        stop_words="english"
    )

    tfidf_features = tfidf.fit_transform(df["about_product"])

    X_numeric = df[
        ["discounted_price", "actual_price", "price_diff",
         "discount_percentage", "rating_count", "review_length"]
    ]

    X = hstack([X_numeric.values, tfidf_features])
    y = df["rating"]

    return X, y, tfidf


def split_and_save(X, y, tfidf, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    joblib.dump(X_train, f"{output_dir}/X_train.pkl")
    joblib.dump(X_test, f"{output_dir}/X_test.pkl")
    joblib.dump(y_train, f"{output_dir}/y_train.pkl")
    joblib.dump(y_test, f"{output_dir}/y_test.pkl")
    joblib.dump(tfidf, f"{output_dir}/tfidf.joblib")


def main():
    df = load_data()
    X, y, tfidf = preprocess_data(df)
    split_and_save(X, y, tfidf)


if __name__ == "__main__":
    main()
