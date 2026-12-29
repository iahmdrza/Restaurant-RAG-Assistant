import json
from pathlib import Path

import chromadb

print("Importing Sentence Transformers...", flush=True)
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "menu.json"
CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "restaurant_menu"

MODEL_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
    / "snapshots"
    / "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
)

def load_menu():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        menu = json.load(file)

    if not isinstance(menu, list) or not menu:
        raise ValueError("Menu must be a non-empty JSON list.")

    print(f"Dataset loaded successfully: {len(menu)} foods")

    return menu


def load_embedding_model():

    print("\nLoading Embedding Model...", flush=True)

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    # کتابخانه ایی از پایتون هستش برای تبدیل متن به بردارهای عددی 
    model = SentenceTransformer(
        # ان مسیر را به رشته متنی تبدیل میکند str() تابع 
        str(MODEL_PATH),
        local_files_only=True
    )

    print("Embedding Model loaded successfully!")

    return model

    #و بررسی اطلاعات ذخیره ChromaDB این تابع وظیفه اتصال به پایگاه داده 
def initialize_chroma():

    print("\nConnecting to ChromaDB...", flush=True)
                    # اتصال به پایگاه داده
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )
    # شمارش اسناد
    count = collection.count()
    # بررسی تعداد اسناد
    if count != 40:
        raise ValueError(
            f"Unexpected document count: {count}. "
            "Expected 40. Database was not modified."
        )

    print("Database connected successfully!")
    print("Collection:", COLLECTION_NAME)
    print("Document Count:", count)

    return collection

def semantic_search(query, model, collection, top_k=3):

    print("\nSearching in ChromaDB...", flush=True)

    # Convert user question into embedding
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        where={"available": True},
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_foods = []

    for food_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        food = {
            "id": food_id,
            "document": document,
            "metadata": metadata,
            "distance": distance
        }

        retrieved_foods.append(food)

    return retrieved_foods

def display_results(query, results):

    print("\n" + "=" * 55)
    print("USER QUESTION:", query)
    print("=" * 55)

    if not results:
        print("No matching available foods found.")
        return

    for index, food in enumerate(results, start=1):

        metadata = food["metadata"]

        print(f"\nResult {index}")
        print("-" * 40)

        print("ID:", food["id"])
        print("Name:", metadata["name"])
        print("Description:", food["document"])
        print("Price:", metadata["price"])
        print("Calories:", metadata["calories"])
        print("Protein:", metadata["protein"])
        print("Category:", metadata["category"])
        print("Available:", metadata["available"])
        print("Distance:", round(food["distance"], 4))


def main():

    load_menu()

    model = load_embedding_model()

    collection = initialize_chroma()

    test_queries = [
        "یک غذای سالم با پروتئین بالا",
        "یک غذای مناسب ورزشکاران",
        "یک غذای دریایی"
    ]

    for query in test_queries:

        results = semantic_search(
            query=query,
            model=model,
            collection=collection,
            top_k=3
        )

        display_results(query, results)

if __name__ == "__main__":

    main()
