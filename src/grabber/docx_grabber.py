from pathlib import Path

from docx import Document as DocxDocument
from docx.text.paragraph import Paragraph

from src.common.paths import project_path
from .errors import SourceNotFoundError, ParsingError
from .models import GrabResult
from .persistence import save_recipes
from .registry import Registry

RECIPE_TITLE_STYLES = {"Heading 1", "Заголовок 1", "Title", "Название"}
SUBSECTION_STYLES = {"Heading 2", "Heading 3", "Заголовок 2", "Заголовок 3"}


def read_docx_file(file_path: str):
    path = project_path(file_path)
    if not path.exists():
        raise SourceNotFoundError("файл не найден")
    try:
        return DocxDocument(str(path))
    except Exception as error:
        raise ParsingError("не удалось открыть DOCX") from error


def split_into_recipes(doc, file_path: str) -> list[tuple[str, str]]:
    recipes = []
    current_title = None
    current_lines = []
    preamble = []
    # Параграфы и таблицы читаются в исходном порядке, а не отдельными списками.
    for block in doc.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            style = block.style.name if block.style is not None else ""
        else:
            rows = []
            for row in block.rows:
                cells = []
                seen_cells = set()
                for cell in row.cells:
                    if cell._tc not in seen_cells:
                        seen_cells.add(cell._tc)
                        cells.append(cell.text.strip())
                rows.append(" | ".join(value for value in cells if value))
            text = "\n".join(rows).strip()
            style = ""
        if not text:
            continue
        if style in RECIPE_TITLE_STYLES:
            if current_title is not None:
                recipes.append((current_title, "\n".join(current_lines)))
            current_title, current_lines = text, []
        else:
            line = f"\n## {text}" if style in SUBSECTION_STYLES else text
            if current_title is None:
                preamble.append(line)
            else:
                current_lines.append(line)
    if current_title is not None:
        recipes.append((current_title, "\n".join(current_lines)))
    if not recipes:
        recipes = [(Path(file_path).stem, "\n".join(preamble))]
    if not any(content.strip() for _, content in recipes):
        raise ParsingError("в DOCX нет текста рецептов")
    return recipes


def grab_docx_source(file_path: str, registry: Registry) -> GrabResult:
    doc = read_docx_file(file_path)
    from .doc_grabber import W_NS, extract_recipe_cards, recipes_from_cards
    if any(True for _ in doc.element.iter(f"{W_NS}txbxContent")):
        recipes = recipes_from_cards(extract_recipe_cards(str(project_path(file_path))))
    else:
        recipes = []
        for title, content in split_into_recipes(doc, file_path):
            if not content.strip():
                raise ParsingError("найден рецепт без текста")
            recipes.append({"title": title, "content": f"{title}\n\n{content}"})
    return save_recipes(file_path, "docx", recipes, registry)
