import hashlib
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone

SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class RawDocument:
    source_id: str
    source_type: str
    title: str
    content: str
    content_hash: str = ""
    fetched_at: str = field(default_factory=utc_now)
    raw_path: str = ""
    extra_metadata: dict = field(default_factory=dict)
    document_id: str = ""
    source: str = ""
    updated_at: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Неподдерживаемая версия документа")
        if self.source_type not in {"web", "doc", "docx"}:
            raise ValueError("Неизвестный тип источника")
        if not self.source_id or not self.title.strip() or not self.content.strip():
            raise ValueError("Пустой идентификатор, заголовок или текст документа")
        expected = text_hash(self.content)
        if self.content_hash and self.content_hash != expected:
            raise ValueError("Хеш документа не соответствует тексту")
        expected_id = text_hash(self.source_id)[:32]
        if self.document_id and self.document_id != expected_id:
            raise ValueError("ID документа не соответствует источнику")
        self.content_hash = expected
        self.document_id = expected_id
        self.source = self.source or self.source_id.split("::", 1)[0]
        self.updated_at = self.updated_at or self.fetched_at

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RawDocument":
        names = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})


@dataclass
class GrabResult:
    documents: list[RawDocument] = field(default_factory=list)
    unchanged: int = 0
    removed: int = 0
    warnings: int = 0

    @property
    def total(self) -> int:
        return len(self.documents) + self.unchanged
