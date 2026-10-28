import json
from src.common.documents import text_hash
from src.common.paths import project_path


class EvaluationError(Exception):
    """Короткая причина ошибки разметки/эксперимента."""


def read_corpus(path):
    rows = [json.loads(line) for line in project_path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    docs = {row["document_id"]: row for row in rows}
    if not docs or len(docs) != len(rows) or any(row["content_hash"] != text_hash(row["content"]) for row in rows):
        raise EvaluationError("неверный обработанный корпус")
    return docs


def load_questions(path, docs):
    serialized = project_path(path).read_text(encoding="utf-8-sig")
    data = json.loads(serialized)
    if data.get("schema_version") != 1 or not isinstance(data.get("questions"), list) or not data["questions"]:
        raise EvaluationError("неверный набор вопросов")
    seen = set()
    for question in data["questions"]:
        if (not isinstance(question.get("id"), str) or question["id"] in seen
                or not isinstance(question.get("query"), str) or not question["query"].strip()
                or type(question.get("answerable")) is not bool or question.get("split") not in {"dev", "test"}
                or not isinstance(question.get("evidence"), list)):
            raise EvaluationError("повторный ID или неверные поля вопроса")
        seen.add(question["id"])
        if question["answerable"] != bool(question["evidence"]):
            raise EvaluationError("answerable не соответствует эталонным фрагментам")
        for evidence in question["evidence"]:
            doc = docs.get(evidence.get("document_id"))
            if doc is None or evidence.get("document_content_hash") != doc["content_hash"]:
                raise EvaluationError("корпус изменился; обновите эталонную разметку")
            start, end = evidence.get("start"), evidence.get("end")
            if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc["content"])
                    or doc["content"][start:end] != evidence.get("text")):
                raise EvaluationError("эталонный фрагмент не соответствует исходному тексту")
    data["source_sha256"] = text_hash(serialized)
    return data


def validate_chunks(chunks, docs):
    seen = set()
    for chunk in chunks:
        doc = docs.get(chunk.get("document_id"))
        start, end = chunk.get("start_char"), chunk.get("end_char")
        if (doc is None or chunk.get("document_content_hash") != doc["content_hash"]
                or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc["content"])
                or doc["content"][start:end] != chunk.get("content") or chunk.get("chunk_id") in seen
                or chunk.get("content_hash") != text_hash(chunk["content"])):
            raise EvaluationError("коллекция не соответствует корпусу или содержит неверные offsets")
        seen.add(chunk["chunk_id"])


def relevant_ids(question, chunks):
    """Чанк релевантен при пересечении с отмеченным фрагментом. Полнота фактов считается отдельно."""
    return {chunk["chunk_id"] for chunk in chunks
            if any(chunk["document_id"] == evidence["document_id"]
                   and max(chunk["start_char"], evidence["start"]) < min(chunk["end_char"], evidence["end"])
                   for evidence in question["evidence"])}
