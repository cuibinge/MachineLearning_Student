"""实验十。使用本目录自带的 Fashion-MNIST 训练数据。"""

import gzip
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
FASHION_NAMES = ("T恤", "长裤", "套头衫", "连衣裙", "外套",
                 "凉鞋", "衬衫", "运动鞋", "包", "短靴")


def _read_fashion(folder):
    csv = folder / "fashion-mnist_train.csv"
    images = folder / "train-images-idx3-ubyte.gz"
    labels = folder / "train-labels-idx1-ubyte.gz"
    if not (images.is_file() and labels.is_file()) and csv.is_file():
        frame = pd.read_csv(csv, dtype=np.float32)
        y = frame.pop("label").to_numpy()
        X = frame.to_numpy()
    else:
        if not (images.is_file() and labels.is_file()):
            raise FileNotFoundError("请按数据获取提示.md 准备 CSV 或两份 gzip 文件。")
        with gzip.open(images, "rb") as f:
            if struct.unpack(">4I", f.read(16)) != (2051, 60000, 28, 28):
                raise ValueError("图像文件头与训练集不符")
            X = np.frombuffer(f.read(), dtype=np.uint8).reshape(60000, 784)
        with gzip.open(labels, "rb") as f:
            if struct.unpack(">2I", f.read(8)) != (2049, 60000):
                raise ValueError("标签文件头与训练集不符")
            y = np.frombuffer(f.read(), dtype=np.uint8)
    if X.shape != (60000, 784) or y.shape != (60000,) or set(y) != set(range(10)):
        raise ValueError("请核对 60000 行、784 个像素和标签 0 到 9。")
    if not (np.isfinite(X).all() and X.min() >= 0 and X.max() <= 255):
        raise ValueError("像素应为 0 到 255 之间的有限数。")
    return X, y


def load_data(source="fashion", folder=HERE):
    """返回 X (n, d) 与 y (n,)，X 已按像素固定上界缩放。"""
    if source == "fashion":
        X, y = _read_fashion(Path(folder))
        rows, _ = train_test_split(np.arange(len(y)), train_size=12000,
                                   stratify=y, random_state=42)
        X, y, scale = X[rows], y[rows], 255
    else:
        raise ValueError("本实验使用 fashion 数据。")
    return X.astype(np.float32) / scale, y.astype(int)


def build_model(n_features=784, hidden=32, seed=42):
    """返回未拟合的 MLPClassifier。输入维数由首次 partial_fit 的 X 决定。"""
    if n_features < 1:
        raise ValueError("请核对输入图像的像素数。")
    # TODO: 根据任务二定义网络和优化参数。不要在这里拟合模型。
    raise NotImplementedError


def train_epochs(model, train, val, epochs=12):
    """train、val 均为 (X, y)。返回每轮记录及验证损失最低时的模型副本。"""
    # TODO: 逐轮训练，记录两组损失及验证准确率，记得保存最佳轮次。
    raise NotImplementedError


if __name__ == "__main__":
    X, y = load_data()
    print("Fashion-MNIST", X.shape, y.shape, "各类数量", np.bincount(y))
    print("请按题面进一步划分为训练、验证和内部测试集。")
