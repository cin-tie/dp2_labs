import base64
from io import BytesIO
from pathlib import Path
import re
import matplotlib.figure
import nbformat
import streamlit


def render_fig(fig: matplotlib.figure.Figure) -> None:
    """Рендерит фигуру Matplotlib напрямую в Base64 без обращения к /media/."""
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    streamlit.markdown(
        f'<img src="data:image/png;base64,{b64}" '
        f'style="max-width: 100%; height: auto; display: block; margin: 0.5rem 0;">',
        unsafe_allow_html=True,
    )


def _clean_base64(raw_data: str | list | bytes) -> str:
    """Приводит данные Base64 к чистой однострочной строке."""
    if isinstance(raw_data, list):
        raw_data = "".join(raw_data)
    elif isinstance(raw_data, bytes):
        raw_data = raw_data.decode("utf-8", errors="ignore")

    raw_data = raw_data.strip().replace("\n", "").replace("\r", "")
    if "base64," in raw_data:
        raw_data = raw_data.split("base64,", 1)[1]

    missing_padding = len(raw_data) % 4
    if missing_padding:
        raw_data += "=" * (4 - missing_padding)

    return raw_data


def _render_base64_image(
    raw_data: str | list | bytes, mime: str, alt: str = ""
) -> None:
    """Надежно отображает Base64-изображение напрямую в HTML без зависимости от /media/."""
    try:
        clean_b64 = _clean_base64(raw_data)
        base64.b64decode(clean_b64, validate=False)
        streamlit.markdown(
            f'<img src="data:{mime};base64,{clean_b64}" alt="{alt}" '
            f'style="max-width: 100%; height: auto; display: block; margin: 0.5rem 0;">',
            unsafe_allow_html=True,
        )
    except Exception as e:
        streamlit.error(f"Ошибка отображения {mime}: {e}")


def _render_markdown_cell(source: str, cell: dict, notebook_dir: Path) -> None:
    """Рендерит Markdown-ячейку с поддержкой вложений (attachments) и локальных фото."""
    attachments = cell.get("attachments", {})
    pattern = re.compile(r"!\[(.*?)\]\((.*?)\)")
    last_idx = 0

    for match in pattern.finditer(source):
        text_before = source[last_idx : match.start()]
        if text_before.strip():
            streamlit.markdown(text_before)

        alt_text, img_target = match.group(1), match.group(2).strip()

        if img_target.startswith("attachment:"):
            att_name = img_target.removeprefix("attachment:")
            att_data = attachments.get(att_name, {})
            rendered = False
            for mime in ("image/png", "image/jpeg", "image/gif", "image/webp"):
                if mime in att_data:
                    _render_base64_image(att_data[mime], mime, alt=alt_text)
                    rendered = True
                    break
            if not rendered:
                streamlit.warning(f"Вложение не найдено: {att_name}")

        elif img_target.startswith(("http://", "https://")):
            streamlit.image(img_target, caption=alt_text or None)

        else:
            img_path = (notebook_dir / img_target).resolve()
            if img_path.exists():
                mime = (
                    "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
                )
                b64_bytes = base64.b64encode(img_path.read_bytes()).decode("utf-8")
                _render_base64_image(b64_bytes, mime, alt=alt_text)
            else:
                streamlit.warning(f"Файл изображения не найден: {img_target}")

        last_idx = match.end()

    remaining_text = source[last_idx:]
    if remaining_text.strip():
        streamlit.markdown(remaining_text)


def _normalize_output_data(raw: str | list | dict) -> str:
    """Объединяет список строк вывода в одну строку."""
    if isinstance(raw, list):
        return "".join(str(item) for item in raw)
    if isinstance(raw, dict):
        return str(raw)
    return str(raw) if raw is not None else ""


def render_notebook(path: str | Path) -> None:
    path = Path(path)

    if not path.exists():
        streamlit.error(f"Notebook не найден: {path}")
        return

    try:
        with path.open("r", encoding="utf-8") as f:
            notebook = nbformat.read(f, as_version=4)
    except Exception as e:
        streamlit.error(f"Ошибка чтения файла: {e}")
        return

    for cell in notebook.get("cells", []):
        cell_type = cell.get("cell_type", "")
        source = _normalize_output_data(cell.get("source", ""))

        if cell_type == "markdown":
            _render_markdown_cell(source, cell, path.parent)

        elif cell_type == "code":
            with streamlit.expander("Code", expanded=True):
                streamlit.code(source, language="python")

            for output in cell.get("outputs", []):
                output_type = output.get("output_type", "")

                if output_type == "stream":
                    text = _normalize_output_data(output.get("text", ""))
                    if text.strip():
                        with streamlit.container(border=True):
                            streamlit.text(text)

                elif output_type == "error":
                    traceback = "\n".join(output.get("traceback", []))
                    with streamlit.container(border=True):
                        streamlit.error(traceback)

                elif output_type in ("execute_result", "display_data"):
                    data = output.get("data", {})

                    # 1. Растровые изображения
                    image_rendered = False
                    for mime in ("image/png", "image/jpeg", "image/gif", "image/webp"):
                        if mime in data:
                            _render_base64_image(data[mime], mime)
                            image_rendered = True
                            break

                    if image_rendered:
                        continue

                    # 2. Векторные изображения (SVG)
                    if "image/svg+xml" in data:
                        svg = _normalize_output_data(data["image/svg+xml"])
                        streamlit.html(svg)
                        continue

                    # 3. Markdown (любой ключ с markdown: text/markdown, text/x-markdown и др.)
                    md_keys = [k for k in data if "markdown" in k.lower()]
                    md_rendered = False
                    for mk in md_keys:
                        markdown = _normalize_output_data(data[mk])
                        if markdown.strip():
                            with streamlit.container(border=True):
                                _render_markdown_cell(markdown, cell, path.parent)
                            md_rendered = True
                            break

                    if md_rendered:
                        continue

                    # 4. HTML (таблицы pandas, IPython.display.HTML и т.д.)
                    if "text/html" in data:
                        html = _normalize_output_data(data["text/html"])
                        if html.strip():
                            streamlit.html(html)
                            continue

                    # 5. Обычный текст (fallback)
                    if "text/plain" in data:
                        text = _normalize_output_data(data["text/plain"])
                        if text.strip() == "<IPython.core.display.Markdown object>":
                            # Выводим диагностику всех полей output, чтобы увидеть, где лежит текст
                            streamlit.warning(
                                f"Найден объект Markdown без text/markdown. Ключи output: {dict(output)}"
                            )
                        elif text.strip():
                            with streamlit.container(border=True):
                                streamlit.text(text)
