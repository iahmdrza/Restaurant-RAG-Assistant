

import json
from pathlib import Path


MENU_PATH = Path(__file__).parent / "menu.json"


def load_menu():

    with open(MENU_PATH, "r", encoding="utf-8") as file:
        menu = json.load(file)

    return menu


def find_extreme_item(
    metric,
    operation="min",
    include_drinks=False
):

    menu = load_menu()

    available_items = [
        item for item in menu
        if item["available"] is True
    ]

    if not include_drinks:
        available_items = [
            item for item in available_items
            if item["category"] != "Drink"
        ]

    if operation == "min":
        extreme_value = min(
            item[metric] for item in available_items
        )

    elif operation == "max":
        extreme_value = max(
            item[metric] for item in available_items
        )

    else:
        raise ValueError("Operation must be 'min' or 'max'")

    results = [
        item for item in available_items
        if item[metric] == extreme_value
    ]

    return results
