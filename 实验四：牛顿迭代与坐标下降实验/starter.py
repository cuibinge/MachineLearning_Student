import numpy as np
import pandas as pd

def newton_demo(w0=-1.5, eps=1e-3, max_iter=20):
    # TODO: 对 f(w)=w^2 进行牛顿迭代
    raise NotImplementedError

class CoordinateLasso:
    def __init__(self, lam=1.0, epochs=1000):
        self.lam = lam
        self.epochs = epochs
        self.w = None

    def soft_threshold(self, z, gamma):
        # TODO
        raise NotImplementedError

    def fit(self, X, y):
        # TODO: 坐标下降求解 Lasso
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

if __name__ == "__main__":
    # TODO: 读取 auto_mpg.csv，完成预测
    pass
