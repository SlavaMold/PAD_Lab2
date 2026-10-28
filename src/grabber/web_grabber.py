import requests
from bs4 import BeautifulSoup
import trafilatura

from .errors import SourceForbiddenError, SourceUnavailableError, SourceNotFoundError, ParsingError
from .retry import retry_on_failure
from .logger import get_logger
from .models import GrabResult, RawDocument
from .registry import Registry

logger = get_logger()

TRAILING_BOILERPLATE_MARKERS = [
    "похожие рецепты",
    "видео рецепт",
    "оценить рецепт",
    "категории рецепта",
    "показать все комментарии",
    "добавить комментарий",
    "все права на материалы",
    "смотреть ещё лучшие рецепты",
    "запомнить и поделиться",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Educational RAG project; recipe-grabber/1.0)"
}

def _trim_leading_boilerplate(text: str, title: str) -> str:
    """Обрезает всё до первого вхождения заголовка - убирает меню/навигацию в начале."""
    if not title:
        return text
    idx = text.find(title)
    return text[idx:] if idx > 0 else text


def _trim_trailing_boilerplate(text: str) -> str:
    """Обрезает текст на первом найденном маркере 'хвостового' мусора."""
    lower = text.lower()
    positions = [lower.find(m) for m in TRAILING_BOILERPLATE_MARKERS]
    positions = [p for p in positions if p != -1]
    return text[:min(positions)].strip() if positions else text



@retry_on_failure(max_attempts=3, initial_delay=2.0)
def fetch_page(url: str) -> str:
    """Скачивает сырой HTML по URL. Поднимает SourceUnavailableError для временных сбоев."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
    except requests.exceptions.Timeout:
        raise SourceUnavailableError("таймаут загрузки")
    except requests.exceptions.ConnectionError:
        raise SourceUnavailableError("ошибка соединения")

    if response.status_code == 403:
        raise SourceForbiddenError("HTTP 403: доступ запрещён")
    if response.status_code == 404:
        raise SourceNotFoundError("HTTP 404: страница не найдена")
    if response.status_code == 429 or response.status_code >= 500:
        raise SourceUnavailableError(f"HTTP {response.status_code}: источник недоступен")

    if response.status_code >= 400:
        raise SourceForbiddenError(f"HTTP {response.status_code}: ошибка загрузки")
    return response.text


def parse_recipe_html(html: str, url: str) -> tuple[str, str]:
    try:
        clean_text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            # favor_precision убрали - ломал recall на russianfood.com
        )
        metadata = trafilatura.extract_metadata(html)
        title = metadata.title.strip() if metadata and metadata.title else None
        if not title:
            soup = BeautifulSoup(html, "html.parser")
            title_tag = soup.find("h1") or soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag else url

        if not clean_text or len(clean_text) < 50:
            raise ParsingError("извлечено слишком мало текста")

        clean_text = _trim_leading_boilerplate(clean_text, title)
        clean_text = _trim_trailing_boilerplate(clean_text)

        if len(clean_text) < 50:
            raise ParsingError("после очистки осталось мало текста")

        return title, clean_text.strip()

    except ParsingError:
        raise
    except Exception as e:
        raise ParsingError("не удалось разобрать HTML") from e
    

def grab_web_source(url: str, registry: Registry) -> GrabResult:
    html = fetch_page(url)
    title, clean_text = parse_recipe_html(html, url)
    doc = RawDocument(
        source_id=url,
        source_type="web",
        title=title,
        content=clean_text,
        content_hash=registry.compute_hash(clean_text),
        extra_metadata={"url": url},
    )

    changed = registry.store(doc)
    return GrabResult(documents=[doc] if changed else [], unchanged=int(not changed))
