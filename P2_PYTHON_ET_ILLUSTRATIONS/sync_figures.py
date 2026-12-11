"""Copy notebook figures into the standalone and two-part LaTeX projects."""
from pathlib import Path
from shutil import copy2

project = Path(__file__).resolve().parent
parent = project.parent
figures = project / "figures"
targets = [
    parent / "P2_CODE_SOURCE_RAPPORT_LATEX_EN",
    parent / "GP_COMPLETE_EN" / "Part2",
]
for target in targets:
    if not target.is_dir():
        continue
    (target / "figures").mkdir(exist_ok=True)
    for image in figures.glob("*.png"):
        copy2(image, target / "figures" / image.name)
    cover = figures / "00_cover_surface.png"
    if cover.exists():
        (target / "ILLUSTRATIONS").mkdir(exist_ok=True)
        copy2(cover, target / "ILLUSTRATIONS" / "INTRO.png")
        if target.name == "Part2":
            copy2(cover, target.parent / "INTRO.png")
    print("Updated", target)
