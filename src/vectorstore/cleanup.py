from pathlib import Path

from .client import alias_targets, delete_collection, open_client, owned_metadata
from .config import VectorStoreError, load_config, resolve_path


def prepare_reset(root: Path, step_type, config_path=None):
    """Только чтение сервера при планировании; локальная БД покрыта очисткой data/."""
    path = resolve_path(config_path, root) if config_path is not None else root / "config/qdrant.yaml"
    if not path.exists():
        if config_path is not None:
            raise FileNotFoundError(2, "Конфигурация Qdrant не найдена", str(path))
        return step_type("Qdrant")
    config = load_config(path, root=root)
    if config["mode"] == "local":
        # Не открываем local-клиент: он создаёт .lock даже при предпросмотре.
        return step_type("Qdrant local (в data/)")
    prefix = config["collection_prefix"] + "__"
    with open_client(config) as client:
        names = [item.name for item in client.get_collections().collections if item.name.startswith(prefix)]
        records = 0
        for name in names:
            owned_metadata(client.get_collection(name), config)
            records += client.count(name, exact=True).count

    def reset():
        from .client import models

        api = models()
        with open_client(config) as client:
            # Перечитываем после планирования: пропавшие коллекции допустимы, новые — нет.
            existing = {item.name for item in client.get_collections().collections if item.name.startswith(prefix)}
            if existing - set(names):
                raise VectorStoreError("набор коллекций изменился; остановите pipeline и повторите сброс")
            remaining = existing.intersection(names)
            for name in remaining:
                owned_metadata(client.get_collection(name), config)
            aliases = alias_targets(client)
            # Не удаляем коллекцию, на которую указывает чужой alias.
            if any(target in remaining and not alias.startswith(prefix) for alias, target in aliases.items()):
                raise VectorStoreError("на коллекции проекта ссылается чужой alias")
            operations = [api.DeleteAliasOperation(delete_alias=api.DeleteAlias(alias_name=alias))
                          for alias, target in aliases.items() if target in remaining]
            if operations and not client.update_collection_aliases(change_aliases_operations=operations):
                raise VectorStoreError("не удалось удалить aliases проекта")
            for name in sorted(remaining):
                if not delete_collection(client, name):
                    raise VectorStoreError("не удалось удалить коллекцию проекта")

    return step_type("Qdrant", records=records, reset=reset)
