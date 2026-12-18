# API лабораторной №2

Все публичные пути ниже имеют префикс `/api` на Gateway (`http://127.0.0.1:8088`). JSON-запросы: `Content-Type: application/json`. После входа передавайте `Authorization: Bearer <access_token>`.

У каждого сервиса собственные OpenAPI и Swagger. Список ссылок через Gateway: `/api-docs`. Для Swagger выберите метод и заполните параметр заголовка `authorization` значением `Bearer ...`.

| Сервис | Метод и путь | Доступ и результат |
|---|---|---|
| Identity | POST `/auth/register` | Публичный; `{email,password,name}`; 201, роль всегда user |
| Identity | POST `/auth/login` | Публичный; `{email,password}`; JWT на один час |
| Identity | GET `/users/me` | Текущий профиль |
| Identity | PATCH `/users/me` | Изменение собственного имени `{name}` |
| Recipes | GET `/recipes?q=&offset=0&limit=50` | Авторизованный каталог; limit ≤ 100 |
| Recipes | GET `/recipes/{id}` | Рецепт, ингредиенты, происхождение, версия |
| Recipes | POST `/recipes` | Администратор; создание |
| Recipes | PUT `/recipes/{id}` | Администратор; полная замена данных, версия растёт при изменении |
| Recipes | DELETE `/recipes/{id}` | Администратор; мягкое удаление и событие |
| Recipes | POST `/imports` | Администратор; `{source: seed/input_docs/configured_web}`, 202 + ID |
| Recipes | GET `/imports/{id}` | Администратор; queued/running/completed/failed и счётчики |
| Collections | GET `/collections` | Только свои подборки |
| Collections | POST `/collections` | Создание `{name}` |
| Collections | PUT `/collections/{id}/recipes/{rid}` | Добавление, повтор безопасен |
| Collections | DELETE `/collections/{id}/recipes/{rid}` | Удаление рецепта из подборки |
| Collections | DELETE `/collections/{id}` | Удаление своей подборки |
| Planning | GET `/plans` | Только свои планы |
| Planning | POST `/plans` | Создание меню, снимки рецептов, событие |
| Planning | PUT `/plans/{id}` | Полная замена своего меню и новая версия |
| Planning | DELETE `/plans/{id}` | Удаление меню и событие удаления покупок |
| Shopping | GET `/shopping-lists` | Только свои списки; ID совпадает с ID плана |
| Shopping | PATCH `/shopping-lists/{id}/items/{item_id}` | `{checked: true/false}` |
| Assistant | GET `/assistant/status` | Состояние индекса, модели и Langfuse |
| Assistant | POST `/assistant/queries` | `{query,context_k}`; 202 + ID фонового задания |
| Assistant | GET `/assistant/queries/{id}` | Состояние своего задания и результат |
| Assistant | DELETE `/assistant/queries/{id}` | Удаление своего временного задания |
| Assistant | POST `/assistant/reconcile` | Администратор; восстановление копии каталога по REST |

Внутренние `GET /internal/recipes` и `/internal/recipes/{id}` доступны в Docker-сети с заголовком `X-Service-Key`. Gateway их не маршрутизирует и не пересылает такой ключ из браузера.

## Примеры тел

Рецепт:

```json
{
  "title": "Курица с рисом",
  "content": "Нарезать 400 г курицы. Приготовить с рисом. Выход — две порции.",
  "servings": 2,
  "ingredients": [
    {"name": "Курица", "quantity": "400", "unit": "г"},
    {"name": "Рис", "quantity": "200", "unit": "г"}
  ],
  "source": "manual",
  "source_type": "manual",
  "provenance": {}
}
```

План:

```json
{
  "entries": [
    {"date": "2026-12-10", "meal": "dinner", "recipe_id": "ID-рецепта", "servings": 4}
  ]
}
```

Виды приёмов пищи: `breakfast`, `lunch`, `dinner`, `snack`. В примере покупки потребуют 800 г курицы и 400 г риса. Количества передаются десятичными строками, суммируются Decimal и остаются раздельными при разных единицах измерения.

## Ошибки

Единая форма: `{ "error": "Краткая причина", "request_id": "..." }`. Ошибки валидации дополнительно содержат список `fields`, без копирования пароля или полного входного тела.

| Код | Значение |
|---|---|
| 401 | Токен отсутствует, повреждён или истёк |
| 403 | Нет роли администратора / недопустимый Origin |
| 404 | Объект не существует или принадлежит другому пользователю |
| 409 | Дубликат / конфликт ограничений БД |
| 413 | Запрос больше допустимого лимита |
| 422 | Неверные поля / отсутствующий рецепт в плане |
| 429 | Лимит Gateway / очередь Assistant заполнена |
| 503 | Недоступна зависимость, RAG выключен или индекс ещё не готов |
| 504 | Таймаут межсервисного вызова |

## Контракт события

```json
{
  "id": "UUID-события",
  "type": "RecipeUpdated",
  "schema_version": 1,
  "request_id": "ID-запроса",
  "created_at": 0,
  "payload": {"id": "ID-рецепта", "version": 2}
}
```

`RecipeUpdated`/`RecipeDeleted` передают полный снимок рецепта. `MealPlanUpdated` — ID плана, владельца, версию, записи со снимками ингредиентов и флаг удаления. В payload нет паролей и токенов. Inbox хранит обработанные ID, версия объекта защищает от запоздавших старых изменений. Доставка как минимум однократная; формулировка «ровно один раз» не используется.
