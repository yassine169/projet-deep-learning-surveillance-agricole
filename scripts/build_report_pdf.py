"""Convertit docs/rapport/rapport.md en PDF (docs/rapport/rapport.pdf), via
Markdown -> HTML (bibliotheque "markdown") -> PDF (xhtml2pdf, pur Python, voir
docs/justification_outils.md pour le choix de cet outil plutot que
pandoc/weasyprint).

Usage : .venv/Scripts/python scripts/build_report_pdf.py
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown
from xhtml2pdf import pisa

REPORT_DIR = Path("docs/rapport")
MD_PATH = REPORT_DIR / "rapport.md"
PDF_PATH = REPORT_DIR / "rapport.pdf"

CSS = """
@page {
    size: A4;
    margin: 2cm 1.8cm 2.2cm 1.8cm;
    @frame footer_frame {
        -pdf-frame-content: footer_content;
        bottom: 0.7cm; margin-left: 1.8cm; margin-right: 1.8cm; height: 1cm;
    }
}
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 20pt; color: #1b4332; margin-top: 0; }
h2 { font-size: 15pt; color: #1b4332; border-bottom: 1.5pt solid #95d5b2; padding-bottom: 3pt; margin-top: 22pt; }
h3 { font-size: 12.5pt; color: #2d6a4f; margin-top: 14pt; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; }
th, td { border: 0.5pt solid #999; padding: 4pt 6pt; font-size: 8.5pt; text-align: left; }
th { background-color: #1b4332; color: white; }
tr:nth-child(even) { background-color: #f2f6f4; }
img { max-width: 100%; }
code { background-color: #eee; padding: 0 3pt; font-family: Courier, monospace; font-size: 8.5pt; }
pre { background-color: #f4f4f4; padding: 6pt; font-size: 8pt; border: 0.5pt solid #ccc; }
blockquote { border-left: 3pt solid #95d5b2; padding-left: 8pt; color: #444; margin-left: 0; }
hr { border: none; border-top: 0.5pt solid #ccc; margin: 14pt 0; }
.title-page { text-align: center; margin-top: 4cm; }
.title-page h1 { font-size: 26pt; }
"""

FOOTER_HTML = """
<div id="footer_content" style="text-align:center;font-size:8pt;color:#777;">
Page <pdf:pagenumber> / <pdf:pagecount> — Projet 7, Surveillance agricole par télédétection — Tâche 3
</div>
"""


def fix_image_paths(html: str, base_dir: Path) -> str:
    """Convertit les chemins d'image relatifs en chemins absolus file:// pour xhtml2pdf."""

    def _replace(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "file://")):
            return match.group(0)
        abs_path = (base_dir / src).resolve()
        return match.group(0).replace(src, abs_path.as_uri())

    return re.sub(r'<img[^>]*src="([^"]+)"', _replace, html)


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc"])
    body_html = fix_image_paths(body_html, REPORT_DIR)

    full_html = f"""<html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body>
{FOOTER_HTML}
{body_html}
</body></html>"""

    with PDF_PATH.open("wb") as f:
        result = pisa.CreatePDF(full_html, dest=f)

    if result.err:
        raise RuntimeError(f"Erreurs xhtml2pdf : {result.err}")
    print(f"PDF genere : {PDF_PATH} ({PDF_PATH.stat().st_size // 1024} Ko)")


if __name__ == "__main__":
    main()
