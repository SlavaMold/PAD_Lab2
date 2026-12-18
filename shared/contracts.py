from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Ingredient(Contract):
    name: str = Field(min_length=1, max_length=150)
    quantity: Decimal | None = Field(default=None, gt=0, le=1000000, max_digits=14, decimal_places=4)
    unit: str = Field(default="по вкусу", min_length=1, max_length=35)
    original: str = Field(default="", max_length=500)


class RecipeInput(Contract):
    title: str = Field(min_length=2, max_length=250)
    content: str = Field(min_length=30, max_length=60000)
    servings: int = Field(default=1, ge=1, le=100)
    ingredients: list[Ingredient] = Field(default_factory=list, max_length=100)
    source: str = Field(default="manual", max_length=1500)
    source_type: Literal["manual", "web", "doc", "docx"] = "manual"
    provenance: dict = Field(default_factory=dict)


class PlanEntry(Contract):
    date: date
    meal: Literal["breakfast", "lunch", "dinner", "snack"]
    recipe_id: str = Field(min_length=1, max_length=80)
    servings: int = Field(default=1, ge=1, le=100)


class PlanInput(Contract):
    entries: list[PlanEntry] = Field(default_factory=list, max_length=100)


class AskInput(Contract):
    query: str = Field(min_length=3, max_length=1000)
    context_k: int = Field(default=5, ge=1, le=10)


def ingredients_from_text(text):
    """Conservative parser: unknown measures remain intact, no invented conversions."""
    import re
    result = []
    for line in text.splitlines():
        line = line.strip(" *\t")
        if not line:
            continue
        parts = re.split(r"\s+[—–-]\s+", line, maxsplit=1)
        name = parts[0][:150]
        rest = parts[1] if len(parts) == 2 else ""
        match = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(г|гр|кг|мл|л|шт\.?|ст\.л\.?|ч\.л\.?)", rest)
        if match:
            quantity = Decimal(match[1].replace(",", "."))
            unit = {"гр": "г", "шт.": "шт"}.get(match[2], match[2])
        else:
            quantity, unit = None, rest[:35] or "по вкусу"
        result.append(Ingredient(name=name, quantity=quantity, unit=unit, original=line[:500]).model_dump(mode="json"))
    return result
