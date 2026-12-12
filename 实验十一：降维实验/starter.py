"""实验十一。运行此文件检查本地 Iris 与可复现的同心圆样本。"""

from pathlib import Path

import numpy as np
from sklearn.datasets import make_circles


def load_data():
    table = np.loadtxt(Path(__file__).resolve().with_name("iris.csv"), delimiter=",", skiprows=1)
    if table.shape != (150, 5) or set(table[:, -1]) != {0, 1, 2} or not np.isfinite(table).all():
        raise ValueError("请检查 iris.csv 的维度、特征和标签。")
    iris = table[:, :-1], table[:, -1].astype(int)
    circles = make_circles(n_samples=400, factor=0.3, noise=0.05, random_state=42)
    return iris, circles


def rbf_kernel(x, z, gamma=1.0):
    """两个一维向量输入，返回一个标量。"""
    # TODO: 实现高斯核，检查距离、对称性和 gamma 的作用。
    raise NotImplementedError


def make_reducers(n_components):
    """返回包含 PCA、LDA 与 KernelPCA 三个未训练对象的字典。"""
    # TODO: 为每组数据分别创建实例，核方法使用自己写的 rbf_kernel。
    raise NotImplementedError


def evaluate_representation(train, test):
    """train 和 test 各为 (X, y)。返回测试预测、概率及指标。"""
    # TODO: 统一分类器的设置，注意只在训练集上学习变换。
    raise NotImplementedError


if __name__ == "__main__":
    for name, (X, y) in zip(("Iris", "Circles"), load_data()):
        print(name, X.shape, "各类数量", np.bincount(y))
    print("请先验证高斯核，再对每组数据独立划分。")
