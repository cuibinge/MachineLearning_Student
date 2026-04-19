import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

def load_price_data():
    data_path = Path("linear_regression/price_info.csv")
    # TODO: 读取数据并返回 X, y
    raise NotImplementedError

def train_model(X_train, y_train):
    # TODO: 训练线性回归模型
    raise NotImplementedError

def evaluate_model(model, X_test, y_test):
    # TODO: 计算 MSE、MAE、R2
    raise NotImplementedError

if __name__ == "__main__":
    # TODO: 补全完整流程：加载数据、划分、训练、预测、绘图、打印指标
    pass
