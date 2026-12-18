import math
from time import perf_counter

from src.common.logging import get_logger
from src.common.progress import stage
from src.embeddings.bge_encoder import BGEEncoder, validate_vectors
from src.embeddings.config import load_config as embedding_config, encoder_spec, fingerprint
from src.vectorstore.config import load_config as store_config
from src.vectorstore.client import open_client, alias_targets, models, validate_collection
from src.vectorstore.indexer import collection_alias
from .config import RetrievalError

logger = get_logger("retriever")


class RetrieverSession:
    """Один клиент и encoder; физические коллекции фиксируются на время сессии."""

    def __init__(self, vectorstore_config="config/qdrant.yaml", embeddings_config="config/embeddings.yaml",
                 *, local=None, local_files_only=None, encoder=None):
        self.config = store_config(vectorstore_config, local=local)
        self.embedding_config = embedding_config(embeddings_config, local_files_only=local_files_only)
        self.model_fingerprint = fingerprint(encoder_spec(self.embedding_config))
        self.encoder = encoder if encoder is not None else BGEEncoder(self.embedding_config)
        self.profiles = {}
        self.client = None

    def __enter__(self):
        self._connection = open_client(self.config)
        self.client = self._connection.__enter__()
        return self

    def __exit__(self, *args):
        try:
            return self._connection.__exit__(*args)
        finally:
            self.client = None

    def profile(self, method, parameters):
        if self.client is None:
            raise RetrievalError("сессия поиска не открыта")
        alias = collection_alias(self.config, method, parameters)
        if alias not in self.profiles:
            target = alias_targets(self.client).get(alias)
            if target is None:
                raise RetrievalError("набор не проиндексирован; запустите Qdrant и индексацию")
            metadata = validate_collection(self.client, target, self.config)
            if (metadata.get("model_fingerprint") != self.model_fingerprint
                    or metadata.get("method") != method or metadata.get("parameters") != parameters):
                raise RetrievalError("модель или стратегия коллекции не соответствует запросу")
            self.profiles[alias] = {"alias": alias, "collection": target, "metadata": metadata}
        return self.profiles[alias]

    def encode_query(self, query):
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("вопрос не должен быть пустым")
        return validate_vectors([self.encoder.encode_query(query.strip())], 1,
                                self.embedding_config["dimension"], self.embedding_config["normalize_embeddings"])[0]

    def search(self, query, *, method, parameters, top_k=20, vector=None, exact=True,
               source_types=None, document_ids=None):
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("вопрос не должен быть пустым")
        if type(top_k) is not int or not 1 <= top_k <= 100 or type(exact) is not bool:
            raise RetrievalError("неверные top_k или exact")
        profile = self.profile(method, parameters)
        with stage("embedding", as_type="embedding", model=self.embedding_config["model_name"], input=query) as observation:
            values = self.encode_query(query) if vector is None else validate_vectors(
                [vector], 1, self.embedding_config["dimension"], self.embedding_config["normalize_embeddings"])[0]
            observation.update(metadata={"dimension": len(values)})
        api = models()
        conditions = [api.FieldCondition(key=key, match=api.MatchAny(any=list(items)))
                      for key, items in (("source_type", source_types), ("document_id", document_ids)) if items]
        started = perf_counter()
        with stage("vector_search", as_type="retriever", metadata={"top_k": top_k, "method": method}) as observation:
            response = self.client.query_points(
                collection_name=profile["collection"], query=values.tolist(), limit=top_k,
                with_payload=True, with_vectors=False,
                search_params=api.SearchParams(exact=exact) if self.config["mode"] == "server" else None,
                query_filter=api.Filter(must=conditions) if conditions else None,
            )
            observation.update(metadata={"found": len(response.points)})
        elapsed = perf_counter() - started
        hits = []
        for rank, point in enumerate(response.points, 1):
            payload = point.payload or {}
            if (payload.get("model_fingerprint") != self.model_fingerprint
                    or not isinstance(payload.get("content"), str) or not payload.get("document_id")
                    or not payload.get("chunk_id") or not math.isfinite(point.score)):
                raise RetrievalError("повреждены метаданные найденного фрагмента")
            hits.append({"id": str(point.id), "score": float(point.score), "retrieval_rank": rank, "payload": payload})
        return {"hits": hits, "search_seconds": elapsed, "alias": profile["alias"],
                "collection": profile["collection"], "model_fingerprint": self.model_fingerprint}

    def chunks(self, method, parameters):
        profile = self.profile(method, parameters)
        chunks, offset = [], None
        while True:
            points, offset = self.client.scroll(profile["collection"], limit=256, offset=offset,
                                                 with_payload=True, with_vectors=False)
            chunks.extend(point.payload for point in points)
            if offset is None:
                break
        if (len(chunks) != self.client.count(profile["collection"], exact=True).count
                or len({row["chunk_id"] for row in chunks}) != len(chunks)):
            raise RetrievalError("нарушена согласованность коллекции при оценке")
        return chunks
