from collections import Counter

from .errors import ParsingError
from .models import GrabResult, RawDocument
from .registry import Registry


def save_recipes(file_path: str, source_type: str, recipes: list[dict], registry: Registry) -> GrabResult:
    if not recipes:
        raise ParsingError("рецепты не найдены")
    result = GrabResult()
    occurrences = Counter()
    current_ids = set()
    for recipe in recipes:
        title = recipe["title"].strip()
        occurrences[title] += 1
        suffix = f" [#{occurrences[title]}]" if occurrences[title] > 1 else ""
        source_id = f"{file_path}::{title}{suffix}"
        current_ids.add(source_id)
        metadata = {"source_file": file_path, **recipe.get("metadata", {})}
        document = RawDocument(
            source_id=source_id, source_type=source_type, source=file_path,
            title=title, content=recipe["content"], extra_metadata=metadata,
        )
        if registry.store(document):
            result.documents.append(document)
        else:
            result.unchanged += 1
        result.warnings += bool(metadata.get("parser_warnings"))
    result.removed = registry.prune_source(file_path, current_ids)
    return result
