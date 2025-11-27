# test/lab4_spark_word2vec_demo.py
import os
import re
import pickle
from pyspark.sql import SparkSession
from pyspark.ml.feature import Word2Vec as SparkWord2Vec
from pyspark.sql.functions import col, lower, regexp_replace, split

def preprocess_text_column(df, text_col="text"):
    df2 = df.withColumn("clean", lower(col(text_col)))
    df2 = df2.withColumn("clean", regexp_replace(col("clean"), r"[^a-z0-9\s]", " "))
    df2 = df2.withColumn("tokens", split(col("clean"), r"\s+"))
    return df2.select("tokens").where(col("tokens").isNotNull())

def main():
    input_path = r"D:\University\5_1_Subjects\NLP\c4-train.00000-of-01024-30K.json"
    assert os.path.exists(input_path), f"Missing {input_path}"

    spark = SparkSession.builder \
        .appName("Lab4SparkWord2Vec_NoWinutils") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    print("Loading dataset...")
    df = spark.read.json(input_path)

    if "text" not in df.columns:
        print("Columns:", df.columns)
        raise RuntimeError("No 'text' column found in dataset.")

    tokens_df = preprocess_text_column(df, text_col="text")
    tokens_df = tokens_df.filter(col("tokens").isNotNull())

    print("Sample tokens:")
    for row in tokens_df.limit(3).collect():
        print(row["tokens"][:15])

    vector_size = 100
    window_size = 5
    min_count = 2

    w2v = SparkWord2Vec(
        vectorSize=vector_size,
        minCount=min_count,
        windowSize=window_size,
        inputCol="tokens",
        outputCol="result"
    )
    model = w2v.fit(tokens_df)

    print("Model trained successfully!")

    try:
        synonyms = model.findSynonyms("computer", 5)
        print("\nTop 5 synonyms for 'computer':")
        for row in synonyms.collect():
            print(f"{row['word']:<15}  {row['similarity']:.4f}")
    except Exception:
        print("'computer' not in vocabulary.")

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    vectors_df = model.getVectors()
    local_vectors = vectors_df.toPandas()  
    pickle_path = os.path.join(out_dir, "spark_word2vec_vectors.pkl")
    local_vectors.to_pickle(pickle_path)

    print(f"Saved word vectors to {pickle_path}")
    print(f"Total vocab size: {len(local_vectors)}")

    spark.stop()
    print("Task 4 finished successfully without winutils.exe ")

if __name__ == "__main__":
    main()
