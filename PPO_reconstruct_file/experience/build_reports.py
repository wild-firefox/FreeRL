"""从 speed、walker 的 README 和 CSV 生成两份离线报告。依赖 Python-Markdown。"""
import csv
import json
import re
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent


def build(name, filename):
    folder = HERE / name
    source = (folder / "README.md").read_text(encoding="utf-8")
    title = source.splitlines()[0].removeprefix("# ")
    intro, *chapters = re.split(r"(?=^## \d+\. )", source, flags=re.M)
    lead = intro.strip().split("\n\n", 2)[2]
    toc, sections = [], []
    for number, chapter in enumerate(chapters, 1):
        heading = chapter.splitlines()[0].removeprefix("## ")
        if not heading.startswith(f"{number}. "):
            raise ValueError(heading)
        toc.append(f'<a href="#part-{number}">{heading}</a>')
        content = markdown.markdown(chapter, extensions=["tables", "fenced_code", "sane_lists"])
        content = content.replace("<table>", '<div class="scroll" tabindex="0"><table>').replace("</table>", "</table></div>")
        content = re.sub(r'<img [^>]*src="([^"]+)"[^>]*>', r'<a class="plot" href="\1">\g<0></a>', content)
        sections.append(f'<section id="part-{number}">{content}</section>')

    with (folder / filename).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    keys = ("env", "seed", "first") if name == "speed" else ("group", "seed")
    expected = 30 if name == "speed" else 60
    if len(rows) != expected or len({tuple(r[k] for k in keys) for r in rows}) != expected:
        raise ValueError(f"{filename} 应有 {expected} 条不同记录")
    template = (HERE / "report.html.in").read_text(encoding="utf-8")
    # 每个报告仅保留自己的交互区和绘图代码。
    page = re.sub(r"<!--(speed|walker)-->(.*?)<!--end-->", lambda m: m[2] if m[1] == name else "", template, flags=re.S)
    fields = dict(title=title, intro=markdown.markdown(lead), toc="\n".join(toc),
                  chapters="\n".join(sections), csv=filename,
                  data=json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"))
    page = re.sub(r"@@(\w+)@@", lambda m: fields[m[1]], page)
    (folder / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build("speed", "timings.csv")
    build("walker", "scores.csv")
