import re
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from docx import Document as DocxDocument

from .errors import SourceNotFoundError, ParsingError, ConversionError
from .logger import get_logger
from src.common.paths import project_path
from .models import GrabResult
from .persistence import save_recipes
from .registry import Registry

logger = get_logger()

TEMP_CONVERTED_DIR = project_path("data/temp_converted")

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

SOFFICE_PATH = shutil.which("soffice") or r"C:\Program Files\LibreOffice\program\soffice.exe"


# ---------- Конвертация .doc -> .docx ----------

def convert_doc_to_docx(doc_path: str, output_dir: Path | None = None) -> str:
    if not Path(SOFFICE_PATH).exists() and shutil.which("soffice") is None:
        raise ConversionError("LibreOffice не найден")

    output_dir = output_dir or TEMP_CONVERTED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [SOFFICE_PATH, f"-env:UserInstallation={(output_dir / 'profile').resolve().as_uri()}",
         "--headless", "--norestore", "--nofirststartwizard", "--convert-to", "docx",
         "--outdir", str(output_dir), str(project_path(doc_path))],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        _, stderr = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        # soffice запускает дочерний процесс: убираем всё своё дерево при таймауте.
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        if process.poll() is None:
            process.kill()
        process.communicate()
        raise ConversionError("таймаут конвертации")

    if process.returncode != 0:
        logger.debug("LibreOffice: %s", stderr)
        raise ConversionError("ошибка конвертации DOC")

    converted_path = output_dir / (Path(doc_path).stem + ".docx")
    if not converted_path.exists():
        raise ConversionError("LibreOffice не создал DOCX")

    return str(converted_path)


# ---------- Извлечение текста из текстовых блоков (карточек) ----------

def get_text(element) -> str:
    parts = []
    for node in element.iter():
        if node.tag == f"{W_NS}t":
            parts.append(node.text or "")
        elif node.tag in {f"{W_NS}br", f"{W_NS}cr"}:
            parts.append("\n")
        elif node.tag == f"{W_NS}tab":
            parts.append(" ")
        elif node.tag == f"{W_NS}p" and parts:
            parts.append("\n")
    return "\n".join(line.strip() for line in "".join(parts).splitlines()).strip()


def significant_words(text: str) -> set:
    return set(re.findall(r"[а-яё]{4,}", text.lower()))


def extract_recipe_cards(docx_path: str) -> list[dict]:
    """
    Извлекает рецепты из docx, где текст хранится в text box'ах (карточки).
    Возвращает список {"title": str, "ingredients": str, "instructions": str}.
    """
    doc = DocxDocument(docx_path)
    raw_blocks = list(doc.element.iter(f"{W_NS}txbxContent"))

    if not raw_blocks:
        raise ParsingError("текстовые карточки не найдены")

    # Дедупликация: AlternateContent даёт по 2 копии каждого блока
    unique_blocks = []
    seen_texts = set()
    for block in raw_blocks:
        full_text = get_text(block).strip()
        if full_text and full_text not in seen_texts:
            seen_texts.add(full_text)
            unique_blocks.append((block, full_text))

    title_cards = []
    prep_texts = []

    i = 0
    while i < len(unique_blocks):
        block, text = unique_blocks[i]

        if text.startswith("Приготовление"):
            clean = text.removeprefix("Приготовление").lstrip(": \n").strip()
            prep_texts.append({"text": clean, "used": False})
            i += 1
            continue

        paragraphs = list(block.iter(f"{W_NS}p"))
        para_texts = [get_text(p) for p in paragraphs]
        para_texts = [p for p in para_texts if p.strip()]
        title = para_texts[0] if para_texts else "Без названия"
        ingredients = "\n".join(para_texts[1:])

        # Быстрый путь: следующий блок сразу - инструкция
        instructions = ""
        if i + 1 < len(unique_blocks) and unique_blocks[i + 1][1].startswith("Приготовление"):
            next_text = unique_blocks[i + 1][1]
            instructions = next_text.removeprefix("Приготовление").lstrip(": \n").strip()
            prep_texts.append({"text": instructions, "used": True})
            i += 1

        title_cards.append({
            "title": title.strip(),
            "ingredients": ingredients.strip(),
            "instructions": instructions.strip(),
        })
        i += 1

    # Fallback: сопоставление "разъехавшихся" карточек по ключевым словам
    for card in title_cards:
        if card["instructions"]:
            continue
        ing_words = significant_words(card["ingredients"] + " " + card["title"])
        best_score, best_idx = 0, None
        for idx, prep in enumerate(prep_texts):
            if prep["used"]:
                continue
            score = len(ing_words & significant_words(prep["text"]))
            if score > best_score:
                best_score, best_idx = score, idx
        if best_idx is not None and best_score >= 2:
            card["instructions"] = prep_texts[best_idx]["text"]
            prep_texts[best_idx]["used"] = True
            card["heuristic_match"] = True
            logger.debug("Сопоставление по словам: %s (score=%d)", card["title"], best_score)

    for card in title_cards:
        if not card["instructions"]:
            logger.debug("Не найдена инструкция: %s", card["title"])

    return title_cards


# ---------- Полный цикл для одного .doc файла ----------

def grab_doc_source(file_path: str, registry: Registry) -> GrabResult:
    if not project_path(file_path).exists():
        raise SourceNotFoundError("файл не найден")
    # Изолированная папка исключает чтение старого результата и коллизии имён.
    TEMP_CONVERTED_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP_CONVERTED_DIR) as temporary:
        docx_path = convert_doc_to_docx(file_path, Path(temporary))
        cards = extract_recipe_cards(docx_path)
    return save_recipes(file_path, "doc", recipes_from_cards(cards), registry)


def recipes_from_cards(cards: list[dict]) -> list[dict]:
    recipes = []
    for card in cards:
        flags = []
        if not card["ingredients"]:
            flags.append("missing_ingredients")
        if not card["instructions"]:
            flags.append("missing_instructions")
        if card.get("heuristic_match"):
            flags.append("heuristic_instruction_match")
        recipes.append({
            "title": card["title"],
            "content": f"{card['title']}\n\n## Состав\n{card['ingredients']}\n\n## Приготовление\n{card['instructions']}",
            "metadata": {"parser_warnings": flags},
        })
    return recipes
