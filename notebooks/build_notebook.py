"""Сборка ноутбука из py-файла в «percent»-формате (маркеры ячеек «# %%»).

Ноутбук отчёта удобнее вести и править как обычный Python-файл: без вложенных
кавычек и JSON. Этот скрипт режет файл по маркерам и пишет .ipynb через nbformat;
исполнение — как у остальных ноутбуков проекта:

    .venv-gpu/bin/python -m nbconvert --to notebook --execute --inplace notebooks/<имя>.ipynb

Маркеры (строкой, с начала строки):
    # %% [markdown]   — ячейка текста; строки текста начинаются с «# »
    # %%              — ячейка кода

Запуск из корня проекта:
    .venv-gpu/bin/python notebooks/build_notebook.py <файл.py> <ноутбук.ipynb>
"""

import argparse
from pathlib import Path

import nbformat


MARKDOWN = "# %% [markdown]"
CODE = "# %%"


def split_cells(source):
    """[(тип, текст), ...] по маркерам; текст до первого маркера — ячейка кода."""
    cells = []
    kind, lines = None, []
    for line in source.splitlines():
        if line.startswith(MARKDOWN) or line.rstrip() == CODE:
            if kind is not None or any(line.strip() for line in lines):
                cells.append((kind or "code", lines))
            kind = "markdown" if line.startswith(MARKDOWN) else "code"
            lines = []
        else:
            lines.append(line[2:] if kind == "markdown" and line.startswith("# ") else line)
    if kind is not None or any(line.strip() for line in lines):
        cells.append((kind or "code", lines))
    return [(kind, "\n".join(lines).strip("\n")) for kind, lines in cells
            if any(line.strip() for line in lines)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="py-файл с маркерами «# %%»")
    parser.add_argument("notebook", type=Path, help="куда записать .ipynb")
    args = parser.parse_args()

    cells = []
    for kind, text in split_cells(args.source.read_text(encoding="utf-8")):
        if kind == "markdown":
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            cells.append(nbformat.v4.new_code_cell(text))
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    args.notebook.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, args.notebook)
    print(f"{args.notebook.name}: ячеек {len(cells)} "
          f"(текст {sum(cell.cell_type == 'markdown' for cell in cells)})")


if __name__ == "__main__":
    main()
