
import requests
import json
from RAGG import semantic_search
from menu_analysis import find_extreme_item


OLLAMA_URL = "http://localhost:11434/api/generate"

def find_local_model(preferred=None):
    api = OLLAMA_URL.rsplit("/", 1)[0]
    response = requests.get(f"{api}/tags", timeout=5)
    response.raise_for_status()
    models = sorted(response.json()["models"], key=lambda model: model["name"] != preferred)
    fallback = None
    for model in models:
        name = model["name"]
        response = requests.post(f"{api}/show", json={"model": name}, timeout=5)
        response.raise_for_status()
        info = response.json()
        capabilities = info.get("capabilities", [])
        if "completion" not in capabilities or info.get("remote_host") or info.get("remote_model"):
            continue
        if name == preferred or "thinking" not in capabilities:
            return name
        fallback = fallback or name

    if fallback:
        return fallback
    raise RuntimeError("No local Ollama text model found.")


# Step 1: Check whether the question is related to the restaurant menu

def is_menu_related(query, llm_name=None):

    system_instruction = """
You are a query classifier for a restaurant menu assistant.

Classify the user's question based on these rules:

IN_SCOPE:
Questions about:
- Foods and drinks in the restaurant menu
- Food availability
- Ingredients and descriptions
- Food categories
- Prices
- Calories and protein
- Nutritional information
- Food recommendations based on the menu
- Comparisons between menu items

OUT_OF_SCOPE:
Questions about:
- Weather
- Programming and technology
- Politics
- General knowledge
- Mathematics
- Reservations and restaurant opening hours
- Delivery or order tracking
- Any topic unrelated to the available menu information
- Greetings and general small talk

Respond with exactly one of these labels:

IN_SCOPE
OUT_OF_SCOPE
"""

    payload = {
        "model": llm_name or find_local_model(),
        "system": system_instruction,
        "prompt": f"User question: {query}\nClassification:",
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 10
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    classification = result["response"].strip().upper()

    print("Classifier output:", repr(classification))

    return classification == "IN_SCOPE"


def get_numeric_menu_answer(query):

    query = query.lower().replace("ي", "ی").replace("ك", "ک")
    query = query.replace("\u200c", " ")

    metric = None
    operation = None
    metric_name = ""

    # Price: cheapest
    if any(word in query for word in [
        "cheapest",
        "lowest price",
        "ارزان ترین",
        "کمترین قیمت"
    ]):
        metric = "price"
        operation = "min"
        metric_name = "قیمت"

    # Price: most expensive
    elif any(word in query for word in [
        "most expensive",
        "highest price",
        "گران ترین",
        "بیشترین قیمت"
    ]):
        metric = "price"
        operation = "max"
        metric_name = "قیمت"

    # Protein: highest
    elif any(word in query for word in [
        "highest protein",
        "most protein",
        "high protein",
        "بیشترین پروتئین",
        "پروتئین بالا",
        "پر پروتئین"
    ]):
        metric = "protein"
        operation = "max"
        metric_name = "پروتئین"

    # Protein: lowest
    elif any(word in query for word in [
        "lowest protein",
        "least protein",
        "کمترین پروتئین"
    ]):
        metric = "protein"
        operation = "min"
        metric_name = "پروتئین"

    # Calories: lowest
    elif any(word in query for word in [
        "lowest calories",
        "least calories",
        "fewest calories",
        "کمترین کالری",
        "کم کالری ترین"
    ]):
        metric = "calories"
        operation = "min"
        metric_name = "کالری"

    # Calories: highest
    elif any(word in query for word in [
        "highest calories",
        "most calories",
        "بیشترین کالری"
    ]):
        metric = "calories"
        operation = "max"
        metric_name = "کالری"

    # If the question is not a supported numerical question
    if metric is None:
        return None

    # Include drinks only when the user explicitly asks for all menu items
    include_drinks = any(word in query for word in [
        "including drinks",
        "including beverages",
        "کل منو",
        "همراه نوشیدنی"
    ])

    # Search the complete menu.json dataset
    items = find_extreme_item(
        metric=metric,
        operation=operation,
        include_drinks=include_drinks
    )

    if not items:
        return None

    value = items[0][metric]

    if metric == "price":
        formatted_value = f"{value:,} تومان"

    elif metric == "protein":
        formatted_value = f"{value} گرم"

    else:
        formatted_value = f"{value} کالری"

    names = "، ".join(item["name"] for item in items)

    if operation == "min":
        comparison = "کمترین"
    else:
        comparison = "بیشترین"

    answer = (
        f"بر اساس بررسی کل منوی رستوران، "
        f"{names} دارای {comparison} مقدار {metric_name} است. "
        f"مقدار آن: {formatted_value}"
    )

    # Keep the same result structure used by main.py
    retrieved_foods = []

    for item in items:

        retrieved_foods.append({
            "id": str(item["id"]),
            "document": item["description"],
            "metadata": {
                "name": item["name"],
                "price": item["price"],
                "calories": item["calories"],
                "protein": item["protein"],
                "category": item["category"],
                "available": item["available"]
            }
        })

    return {
        "answer": answer,
        "retrieved_foods": retrieved_foods
    }

# Step 2: Generate the RAG answer

def generate_rag_answer(
    query,
    embedding_model,
    collection,
    llm_name=None,
    top_k=3
):

    # Step 2.1: Check the question scope

    llm_name = find_local_model(llm_name)
    if not is_menu_related(query, llm_name):
        print("Question rejected by scope classifier!")

        return {
            "answer": (
               "فقط درباره غذا باهام حرف بزن"
            ),
            "retrieved_foods": []
        }
# Check for numerical questions using the complete dataset

    numeric_result = get_numeric_menu_answer(query)

    if numeric_result is not None:

        print("Searching directly in menu.json...")

        return numeric_result
    # Step 2.2: Retrieve relevant foods from ChromaDB

    retrieved_foods = semantic_search(
        query=query,
        model=embedding_model,
        collection=collection,
        top_k=top_k
    )

    if not retrieved_foods:
        return {
            "answer": "غذای مرتبط و موجودی در منو پیدا نشد.",
            "retrieved_foods": []
        }

    # Step 2.3: Prepare structured restaurant information

    context_data = []

    for food in retrieved_foods:

        metadata = food["metadata"]

        if not metadata.get("available", False):
            continue

        food_info = {
            "name": metadata.get("name"),
            "description": food.get("document"),
            "price": metadata.get("price"),
            "calories": metadata.get("calories"),
            "protein": metadata.get("protein"),
            "category": metadata.get("category"),
            "available": metadata.get("available")
        }

        context_data.append(food_info)

    if not context_data:
        return {
            "answer": "غذای مرتبط و موجودی در منو پیدا نشد.",
            "retrieved_foods": retrieved_foods
        }

    context = json.dumps(
        context_data,
        ensure_ascii=False,
        indent=2
    )

    # Step 2.4: Define instructions for the LLM

    system_instruction = """
You are a restaurant menu assistant.

You must follow these rules strictly:

1. Answer the user in Persian.
2. Use ONLY the restaurant information provided in the context.
3. Never invent food names.
4. Never invent ingredients, side dishes, sauces, or cooking methods.
5. Never invent prices, calories, protein values, or other nutritional information.
6. Only recommend foods whose available field is true.
7. Only describe ingredients or characteristics explicitly mentioned
   in the food description.
8. If the context does not contain enough information to answer,
   clearly say that the menu does not provide enough information.
9. Do not use your general knowledge to complete missing information.
10. Do not claim that a food contains an ingredient unless the context
    explicitly confirms it.

The context is the only source of truth.
"""

    # Step 2.5: Build the prompt

    prompt = f"""
RESTAURANT MENU INFORMATION:

{context}

USER QUESTION:

{query}

Answer the user's question using only the restaurant menu information.

Remember:
Do not add any food, ingredient, side dish, or nutritional information
that is not explicitly present in the context.

YOUR ANSWER IN PERSIAN:
"""

    # Step 2.6: Send request to Ollama

    payload = {
        "model": llm_name,
        "system": system_instruction,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 0.1,
            "num_predict": 200
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    answer = result["response"].strip()

    if not answer:
        answer = "مدل نتوانست پاسخ مناسبی تولید کند."

    # Step 2.7: Return the final result

    return {
        "answer": answer,
        "retrieved_foods": retrieved_foods
    }
