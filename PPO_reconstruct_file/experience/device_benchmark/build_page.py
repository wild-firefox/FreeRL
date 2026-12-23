"""从实验说明和计时汇总生成可离线打开的报告，不运行训练或测速。"""

import csv
import json
import re
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parent


def render(text):
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    html = html.replace("<table>", '<div class="scroll" tabindex="0"><table>')
    html = html.replace("</table>", "</table></div>")
    return re.sub(r'<img [^>]*src="([^"]+)"[^>]*>', r'<a class="plot" href="\1">\g<0></a>', html)


def build():
    with (ROOT / "results/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    intro, *chapters = re.split(r"(?=^## )", readme, flags=re.MULTILINE)
    resources = next(line for line in intro.splitlines() if "(results/summary.csv)" in line)
    sections = []
    for chapter in chapters:
        number = re.match(r"## (\d+)\.", chapter)[1]
        sections.append(f'<section id="part-{number}">{render(chapter)}</section>')

    page = (ROOT / "page.html.in").read_text(encoding="utf-8")
    page = page.replace("@@CHAPTERS@@", "\n".join(sections))
    page = page.replace("@@RESOURCES@@", render(resources))
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    page = page.replace("@@ROWS@@", data)
    (ROOT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build()
