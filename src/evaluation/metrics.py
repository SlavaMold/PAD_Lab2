import math


def covered(evidence, hits):
    spans = sorted((max(evidence["start"], h["payload"]["start_char"]),
                    min(evidence["end"], h["payload"]["end_char"])) for h in hits
                   if h["payload"]["document_id"] == evidence["document_id"]
                   and max(evidence["start"], h["payload"]["start_char"]) < min(evidence["end"], h["payload"]["end_char"]))
    cursor = evidence["start"]
    for left, right in spans:
        if left > cursor:
            return False
        cursor = max(cursor, right)
    return cursor >= evidence["end"]


def metrics(question, hits, relevant, k):
    # ID дедуплицируются до расчёта; две копии одного чанка не повышают полноту.
    unique, seen = [], set()
    for hit in hits:
        key = hit["payload"]["chunk_id"]
        if key not in seen:
            unique.append(hit)
            seen.add(key)
    flags = [hit["payload"]["chunk_id"] in relevant for hit in unique]
    if not question["answerable"]:
        return {"precision": None, "recall": None, "hit_rate": None, "mrr": None, "ndcg": None,
                "evidence_coverage": None, "all_evidence": None, "empty_rate": float(not unique)}
    if not relevant:
        raise ValueError("нет релевантных чанков для положительного вопроса")
    found = sum(flags)
    dcg = sum(1 / math.log2(rank + 2) for rank, flag in enumerate(flags) if flag)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    facts = [covered(evidence, unique) for evidence in question["evidence"]]
    return {"precision": found / k, "recall": found / len(relevant), "hit_rate": float(found > 0),
            "mrr": next((1 / (index + 1) for index, flag in enumerate(flags) if flag), 0.0),
            "ndcg": dcg / ideal if ideal else 0.0,
            "evidence_coverage": sum(facts) / len(facts), "all_evidence": float(all(facts)), "empty_rate": None}
