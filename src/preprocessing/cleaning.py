import re
import unicodedata

BOILERPLATE = {
    "похожие рецепты", "видео рецепт", "оценить рецепт", "категории рецепта",
    "показать все комментарии", "добавить комментарий", "все права на материалы",
    "смотреть ещё лучшие рецепты", "запомнить и поделиться",
}


def normalize_text(text: str, *, web: bool = False) -> str:
    # NFC сохраняет дроби ½, степени, единицы измерения и исходные числа.
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"(?<=[а-яё])(?=[А-ЯЁ])", " ", text)
    text = re.sub(r"(?<=[.!?])(?=[А-ЯЁA-Z])", " ", text)
    text = re.sub(r"(?<=\))(?=[А-ЯЁA-Z])", " ", text)
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if web and line.casefold().rstrip(":") in BOILERPLATE:
            break
        if re.fullmatch(r"[*_\-=]{1,}", line):
            continue
        if not line and (not lines or not lines[-1]):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def section_type(line: str) -> str | None:
    label = re.sub(r"^#{1,6}\s*", "", line).strip().rstrip(":").casefold()
    if re.fullmatch(r"(?:состав(?:\s*/\s*ингредиенты)?|ингредиенты|продукты|ingredients)(?:\s*\([^)]*\))?", label):
        return "ingredients"
    if label in {"приготовление", "способ приготовления", "пошаговый рецепт", "инструкция", "directions", "instructions", "method"}:
        return "instructions"
    if label in {"пищевая ценность", "калорийность", "nutrition"}:
        return "nutrition"
    return None


def split_sections(text: str, title: str, *, web: bool = False) -> tuple[dict[str, str], list[str]]:
    buckets = {key: [] for key in ("description", "ingredients", "instructions", "nutrition")}
    current = "description"
    flags = []
    lines = text.splitlines()
    if lines and lines[0].casefold() == title.casefold():
        lines = lines[1:]
    for line in lines:
        kind = section_type(line)
        if kind:
            current = kind
            # Не теряем размер порции из заголовка и подписи пищевой ценности.
            if kind == "nutrition" or "(" in line:
                buckets[current].append(line)
            continue
        # Некоторые сайты дают пронумерованные шаги без заголовка раздела.
        step = re.match(
            r"^(?:шаг\s+\d+|\d+[.)]\s+(?:[а-яё]+(?:йте|ите|ьте)\b|mix\b|add\b|bake\b|heat\b))",
            line, re.IGNORECASE,
        )
        if web and current != "instructions" and step:
            current = "instructions"
            flags.append("inferred_instructions")
        buckets[current].append(line)
    return {key: "\n".join(value).strip() for key, value in buckets.items()}, sorted(set(flags))


def recipe_content(title: str, sections: dict[str, str]) -> str:
    labels = {"ingredients": "Состав", "instructions": "Приготовление", "nutrition": "Пищевая ценность"}
    parts = [title]
    for key, text in sections.items():
        if text:
            parts.append(text if key == "description" else f"## {labels[key]}\n{text}")
    return "\n\n".join(parts)
