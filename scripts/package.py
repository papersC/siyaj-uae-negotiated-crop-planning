"""Build the complete research package and a standalone Overleaf bundle."""
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
overleaf = root / "Siyaj_Overleaf.zip"
complete = root / "Siyaj_complete_package.zip"

paper_files = [root / "paper" / n for n in ["main.tex", "references.bib", "table_main.tex", "table_ablation.tex"]]
paper_files += sorted((root / "paper" / "figures").glob("*.pdf"))
with zipfile.ZipFile(overleaf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in paper_files:
        z.write(p, p.relative_to(root / "paper"))

excluded = {".tools", ".venv", ".git", "__pycache__"}
with zipfile.ZipFile(complete, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not p.is_file() or any(part in excluded for part in rel.parts):
            continue
        if p.suffix in {".zip", ".pyc"}:
            continue
        if p.parent == root / "paper" and p.suffix in {".aux", ".log", ".out", ".blg", ".bbl"}:
            continue
        z.write(p, Path("siyaj-uae-negotiated-crop-planning") / rel)
    z.write(overleaf, "siyaj-uae-negotiated-crop-planning/paper/overleaf-bundle.zip")

for p in [overleaf, complete]:
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        print(p, len(z.namelist()), "files", p.stat().st_size, "bytes")
