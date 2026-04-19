import numpy as np

class SVM:
    def __init__(self, C=1.0):
        self.C = C
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        # TODO: 可实现简化 SMO 或调用你自己的线性 SVM 解法
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

class KernelSVM(SVM):
    def rbf_kernel(self, x1, x2, gamma=0.5):
        # TODO
        raise NotImplementedError

if __name__ == "__main__":
    # TODO: 构造或读取数据，完成线性 SVM 与核 SVM 实验
    pass
