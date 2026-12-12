"""校验发行版数据、Notebook 格式与代码语法，不运行学生代码。"""

import hashlib
import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = Path(__file__).with_name("data_sha256.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))
    for name, digest in files.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"文件缺失或校验失败，请重新获取 {name}")

    labs = "一 二 三 四 五 六 七 八 九 十 十一".split()
    for number in labs:
        paths = list(ROOT.glob(f"实验{number}：*/*.ipynb"))
        if len(paths) != 1:
            raise SystemExit(f"请检查实验{number}目录，应有一份课程 Notebook。")
        path = paths[0]
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        for i, cell in enumerate(nb.cells, 1):
            if cell.cell_type == "code":
                compile(cell.source, f"{path.name} 第 {i} 个单元", "exec")
        source = path.with_name("starter.py")
        compile(source.read_text(encoding="utf-8-sig"), str(source), "exec")
    print(f"校验通过。共 {len(labs)} 份 Notebook 和起步代码，{len(files)} 份数据文件。")
    print("此检查不执行训练。请在补全函数后另行运行 tools/check_work.py。")


if __name__ == "__main__":
    main()
