
from RAGG import load_embedding_model, initialize_chroma
from LLM import generate_rag_answer


def main():

    print("Loading Embedding Model...")
    embedding_model = load_embedding_model()

    print("\nConnecting to ChromaDB...")
    collection = initialize_chroma()

    print("\nRestaurant RAG Assistant is ready!")
    print("Type 'exit' or 'quit' to stop the program.")

    while True:

        query = input("\nYour question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not query:
            print("Please enter a question.")
            continue

        result = generate_rag_answer(
            query=query,
            embedding_model=embedding_model,
            collection=collection,
            llm_name="qwen2.5:3b",
            top_k=3
        )

        print("\n RAG ANSWER")
        print(result["answer"])

        print("\n RETRIEVED FOODS")

        for food in result["retrieved_foods"]:
            print("-", food["metadata"]["name"])


if __name__ == "__main__":
    main()
