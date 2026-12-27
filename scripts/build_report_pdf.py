"""Script officiel qui convertit un rapport Markdown (docs/rapport/*.md) en PDF.

Chaine utilisee : Markdown -> HTML (librairie "markdown") -> PDF (librairie "xhtml2pdf").
On ajoute juste une feuille de style CSS et un pied de page avec numero de page.
Usage : python -m scripts.build_report_pdf --source rapport.md --label "Tache 3"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import markdown
from xhtml2pdf import pisa

REPORT_DIR = Path("docs/rapport")

# Style visuel du PDF final (mise en page A4, couleurs des titres/tableaux, pied de page...)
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

def footer_html(label: str) -> str:
    """Construit le petit bloc HTML du pied de page (numero de page + nom du projet)."""
    return f"""
<div id="footer_content" style="text-align:center;font-size:8pt;color:#777;">
Page <pdf:pagenumber> / <pdf:pagecount> — Projet 7, Surveillance agricole par télédétection — {label}
</div>
"""


def fix_image_paths(html: str, base_dir: Path) -> str:
    """Remplace les chemins d'images relatifs (ex. "figures/x.png") par des chemins absolus.

    xhtml2pdf a besoin d'un chemin absolu (ou d'une URL) pour retrouver une image sur le
    disque ; sans ca, les images du rapport Markdown n'apparaitraient pas dans le PDF.
    """

    def _replace(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "file://")):
            return match.group(0)  # deja une URL/chemin absolu, rien a faire
        abs_path = (base_dir / src).resolve()
        return match.group(0).replace(src, abs_path.as_uri())

    return re.sub(r'<img[^>]*src="([^"]+)"', _replace, html)


def main() -> None:
    """Lit le fichier Markdown indique, le convertit en PDF avec le style et le pied de page,
    et l'enregistre a cote du fichier source (meme nom, extension .pdf)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="rapport.md", help="Fichier markdown dans docs/rapport/")
    parser.add_argument("--label", default="Tache 3", help="Libelle affiche en pied de page")
    args = parser.parse_args()

    md_path = REPORT_DIR / args.source
    pdf_path = md_path.with_suffix(".pdf")

    md_text = md_path.read_text(encoding="utf-8")
    # "tables"/"fenced_code" = support des tableaux et blocs de code Markdown ; "toc" = table des matieres
    body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc"])
    body_html = fix_image_paths(body_html, REPORT_DIR)

    full_html = f"""<html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body>
{footer_html(args.label)}
{body_html}
</body></html>"""

    with pdf_path.open("wb") as f:
        result = pisa.CreatePDF(full_html, dest=f)  # fait le vrai rendu HTML -> PDF

    if result.err:
        raise RuntimeError(f"Erreurs xhtml2pdf : {result.err}")
    print(f"PDF genere : {pdf_path} ({pdf_path.stat().st_size // 1024} Ko)")


if __name__ == "__main__":
    main()
