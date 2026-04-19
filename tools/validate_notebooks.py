from pathlib import Path
import nbformat

root = Path(__file__).resolve().parents[1]
for nb in root.rglob('*.ipynb'):
    nbformat.read(nb, as_version=4)
print('All notebooks are valid JSON.')
