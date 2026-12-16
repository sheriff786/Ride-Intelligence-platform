"""Render a Markdown doc (with Mermaid diagrams) to PDF through headless Edge/Chrome.

    python scripts/docs/md_to_pdf.py docs/ml_architecture.md            -> docs/ml_architecture.pdf

The Markdown is the source; re-run this after editing it so the PDF stays in step.
Diagrams are drawn by Mermaid (loaded from jsDelivr) before the page is printed.
"""
from __future__ import annotations

import html
import pathlib
import re
import subprocess
import sys

import markdown

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1b1b1b; }
h1 { font-size: 21pt; border-bottom: 3px solid #1f4e79; padding-bottom: 6px; color: #1f4e79; }
h2 { font-size: 15pt; color: #1f4e79; margin-top: 26px; border-bottom: 1px solid #c9d6e3; padding-bottom: 3px;
     page-break-after: avoid; }
h3 { font-size: 12pt; color: #2e5c8a; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 14px; font-size: 9pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th { background: #1f4e79; color: #fff; text-align: left; padding: 5px 6px; }
td { border-bottom: 1px solid #dde3ea; padding: 4px 6px; vertical-align: top; }
tr:nth-child(even) td { background: #f5f8fb; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #eef2f6; padding: 1px 3px; border-radius: 3px; }
pre { background: #f3f5f7; border: 1px solid #dde3ea; padding: 8px; font-size: 8.8pt; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
.mermaid { text-align: center; margin: 12px 0; page-break-inside: avoid; }
.mermaid svg { max-width: 100%; max-height: 880px; height: auto; }
.keep { page-break-inside: avoid; break-inside: avoid; }   /* a heading stays with its diagram */
.meta { color: #555; font-size: 9pt; margin-bottom: 14px; }
"""


def render(md_path: pathlib.Path) -> pathlib.Path:
    text = md_path.read_text(encoding="utf-8")
    blocks: list[str] = []

    def keep_mermaid(m: re.Match) -> str:
        blocks.append(m.group(1))
        return f"\n\nMERMAIDBLOCK{len(blocks) - 1}\n\n"

    text = re.sub(r"```mermaid\n(.*?)```", keep_mermaid, text, flags=re.S)
    # Links to other repo files are not useful inside a PDF: keep their text only.
    text = re.sub(r"\[([^\]]+)\]\((?!https?://)[^)]+\)", r"\1", text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    for i, src in enumerate(blocks):
        body = body.replace(f"<p>MERMAIDBLOCK{i}</p>", f'<pre class="mermaid">{html.escape(src)}</pre>')
    # keep "<h2>..</h2>" (or h3) directly followed by a diagram together on one page
    body = re.sub(r'(<h[23][^>]*>.*?</h[23]>\s*)(<pre class="mermaid">.*?</pre>)', r'<div class="keep">\1\2</div>', body, flags=re.S)

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{md_path.stem}</title>
<style>{CSS}</style></head><body>{body}
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({{ startOnLoad: false, theme: "default", flowchart: {{ useMaxWidth: true, htmlLabels: true }} }});
  await mermaid.run({{ querySelector: ".mermaid" }});
  document.body.setAttribute("data-ready", "1");
</script></body></html>"""
    html_path = md_path.with_suffix(".print.html")
    html_path.write_text(page, encoding="utf-8")

    pdf_path = md_path.with_suffix(".pdf")
    browser = next((b for b in BROWSERS if pathlib.Path(b).exists()), None)
    if browser is None:
        sys.exit("no Edge or Chrome found")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=20000", "--run-all-compositor-stages-before-draw",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)
    html_path.unlink()
    return pdf_path


if __name__ == "__main__":
    out = render(pathlib.Path(sys.argv[1]).resolve())
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
