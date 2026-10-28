import json
from pathlib import Path

from src.common.documents import RawDocument, text_hash
from src.common.paths import portable_path, project_path
from src.common.storage import write_json_atomic, write_text_atomic


class Registry:
    def __init__(self, registry_path: str | Path = "registry.json"):
        self.registry_path = project_path(registry_path)
        self.data = self._load()

    def _load(self) -> dict:
        if not self.registry_path.exists():
            return {}
        data = json.loads(self.registry_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Реестр должен быть объектом JSON")
        return data

    def save(self) -> None:
        write_json_atomic(self.registry_path, self.data)

    compute_hash = staticmethod(text_hash)

    def is_new_or_changed(self, source_id: str, content: str) -> bool:
        existing = self.data.get(source_id)
        return (
            existing is None or existing["content_hash"] != text_hash(content)
            or not project_path(existing["raw_path"]).exists()
        )

    def store(self, document: RawDocument, raw_dir: str | Path = "data/raw") -> bool:
        """Сохраняет TXT и полный JSON; обновляет metadata даже без изменения текста."""
        changed = self.is_new_or_changed(document.source_id, document.content)
        previous = self.data.get(document.source_id, {})
        if previous.get("content_hash") == document.content_hash:
            document.updated_at = previous.get("updated_at", previous.get("last_fetched", document.updated_at))
        raw_path = project_path(raw_dir) / document.source_type / (text_hash(document.source_id)[:16] + ".txt")
        document.raw_path = portable_path(raw_path)
        json_path = raw_path.with_name(f"{raw_path.stem}.{document.content_hash[:16]}.json")
        write_json_atomic(json_path, document.to_dict())
        if changed or not raw_path.exists():
            write_text_atomic(raw_path, document.content)
        record = document.to_dict()
        record.pop("content")
        record["last_fetched"] = document.fetched_at
        record["document_path"] = portable_path(json_path)
        self.data[document.source_id] = record
        return changed

    def load_document(self, source_id: str) -> RawDocument:
        record = self.data[source_id]
        if record.get("document_path"):
            data = json.loads(project_path(record["document_path"]).read_text(encoding="utf-8"))
            document = RawDocument.from_dict(data)
            if document.source_id != source_id or document.content_hash != record["content_hash"]:
                raise ValueError("Документ не соответствует реестру")
            return document
        content = project_path(record["raw_path"]).read_text(encoding="utf-8")
        source, separator, title = source_id.partition("::")
        source_type = "web" if source.startswith(("https://", "http://")) else Path(source).suffix.lstrip(".")
        metadata = {"url" if source_type == "web" else "source_file": source}
        if not separator:
            title = next((line.strip() for line in content.splitlines() if line.strip()), source)[:160]
            metadata["title_inferred"] = True
        return RawDocument(
            source_id=source_id, source_type=source_type, source=source,
            title=title, content=content, content_hash=record["content_hash"],
            fetched_at=record["last_fetched"], updated_at=record["last_fetched"],
            raw_path=record["raw_path"], extra_metadata=metadata,
        )

    def migrate_document(self, document: RawDocument) -> None:
        """Дополняет старую запись, не меняя исходный TXT и дату сбора."""
        record = self.data[document.source_id]
        if record.get("document_path"):
            return
        document.raw_path = portable_path(document.raw_path)
        raw_path = project_path(document.raw_path)
        json_path = raw_path.with_name(f"{raw_path.stem}.{document.content_hash[:16]}.json")
        write_json_atomic(json_path, document.to_dict())
        record.update({key: value for key, value in document.to_dict().items() if key != "content"})
        record["document_path"] = portable_path(json_path)

    def prune_source(self, source: str, current_ids: set[str]) -> int:
        """Удаляет записи успешно перечитанного источника; оригиналы остаются."""
        removed = [key for key, value in self.data.items()
                   if value.get("source", key.split("::", 1)[0]) == source and key not in current_ids]
        for key in removed:
            del self.data[key]
        return len(removed)
