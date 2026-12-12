#!/usr/bin/env python3
"""Regenerate the two static indexes. Python standard library only."""
import json
from datetime import date
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parent.parent
source = root / "site-source"
notes = json.loads((source / "notes.json").read_text(encoding="utf-8"))
for note in notes:
    date.fromisoformat(note["date"])
    assert note["url"].startswith("/posts/") and note["url"].endswith("/")
    assert (root / note["url"].lstrip("/") / "index.html").is_file(), note["url"]
assert len({note["url"] for note in notes}) == len(notes), "Duplicate note URL"
notes.sort(key=lambda note: note["date"], reverse=True)
shell = (source / "page.html").read_text(encoding="utf-8")
css = (source / "index.css").read_text(encoding="utf-8").rstrip()

def entries(items):
    return '<ul class="entries">\n' + '\n'.join(
        '<li><time datetime="{date}">{date}</time><a href="{url}">{title}</a></li>'.format(
            **{key: escape(value) for key, value in note.items()}
        ) for note in items
    ) + '\n</ul>'

def render(path, title, heading, subtitle, template, items):
    body = (source / template).read_text(encoding="utf-8").rstrip().replace("{{entries}}", entries(items))
    values = dict(title=escape(title), heading=escape(heading), subtitle=subtitle, css=css, body=body)
    page = shell
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")

render(root / "index.html", "Laurens Weitkamp", "LAURENS WEITKAMP",
       "<p>Research, Engineering &amp; Other Notes</p>", "home.html", notes[:3])
render(root / "archive/index.html", "Archive — Laurens Weitkamp", "ARCHIVE",
       "<p>Laurens Weitkamp</p>", "archive.html", notes)
