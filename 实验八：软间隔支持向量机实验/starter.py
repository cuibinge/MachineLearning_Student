import numpy as np

class SoftSVM:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        # TODO: 实现软间隔 SVM
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

class SoftSVMGD:
    def __init__(self, C=1.0, lr=0.01, epochs=500):
        self.C = C
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        # TODO: 基于 hinge loss 的次梯度下降
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

if __name__ == "__main__":
    # TODO: 读取 spamTrain.mat / spamTest.mat，训练并评估
    pass
