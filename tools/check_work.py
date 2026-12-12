"""离线自测。补全对应的 starter.py 后，在仓库根目录运行 python tools/check_work.py 1。"""

import argparse
import sys
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def array(value, shape, name):
    a = np.asarray(value)
    require(a.shape == shape, f"{name} 的形状应为 {shape}，实际为 {a.shape}")
    require(np.isfinite(a).all(), f"{name} 出现非有限值")
    return a


def probabilities(value, shape):
    p = array(value, shape, "概率矩阵")
    require(((0 <= p) & (p <= 1)).all(), "概率超出 [0, 1]")
    require(np.allclose(p.sum(axis=1), 1), "每个样本的概率之和应为 1")
    return p


# 四个角点。每列均值为零、方差为一。
X = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
Y = np.array([1., 3., 5., 7.])
LABELS = np.array([-1, -1, 1, 1])


def check_1(s):
    x = np.array([[3.], [1.], [4.], [2.]])
    y = np.array([2., 6., 0., 4.])
    pair = array(s.fit_line(x, y), (2,), "斜率和截距")
    require(np.allclose(pair, [-2, 8]), "请用负斜率、非零截距的直线核对 fit_line")
    line, mean, params = s.leave_one_out(x, y)
    require(np.allclose(array(line, (4,), "留一直线预测"), y), "留一预测需对应原行序")
    require(np.allclose(array(mean, (4,), "均值预测"), [10/3, 2, 4, 8/3]), "请检查每折均值")
    require(np.allclose(array(params, (4, 2), "各折参数"), pair), "共线样本各折参数应相同")
    y[0] += 10
    require(np.isclose(s.leave_one_out(x, y)[0][0], 2), "被留出行的标签改变了自身预测")


def check_2(s):
    ridge = s.RidgeClosedForm(lam=0).fit(X, Y)
    require(np.allclose(array(ridge.predict(X), (4,), "Ridge 预测"), Y), "请核对无惩罚的平面拟合")
    lasso = s.LassoSGD(epochs=5).fit(X, Y)
    array(lasso.predict(X[:2]), (2,), "Lasso 预测")
    require(len(lasso.objective_history) >= 5, "请记录每轮的 Lasso 目标")
    require(np.isfinite(lasso.objective_history).all(), "Lasso 目标出现非有限值")


def check_3(s):
    single = s.SGDReg(epochs=2).fit(X, Y)
    p = array(single.predict(X), (4,), "SGD 预测")
    require(np.array_equal(single.update_history, [4, 8]), "请核对 SGD 累计更新次数")
    array(single.loss_history, (2,), "SGD 每轮训练 MSE")
    for size, updates in [(1, [4, 8]), (3, [2, 4])]:
        model = s.MiniBatchGDReg(epochs=2, batch_size=size).fit(X, Y)
        q = array(model.predict(X), (4,), "小批量预测")
        require(model.samples_seen == 8, "两轮应完整处理两次训练集，请检查末批")
        require(np.array_equal(model.update_history, updates), f"批量 {size} 的累计更新次数有误")
        array(model.loss_history, (2,), "每轮训练 MSE")
        if size == 1:
            require(np.allclose(p, q), "相同初值和样本顺序下，批量为 1 时两种预测应一致")


def check_4(s):
    steps, reason = s.newton_demo(w0=0.)
    require(len(steps) == 1 and reason, "初值已满足停止条件，应只记录起点与停止原因")
    model = s.CoordinateLasso()
    for z in (-0.5, 0., 0.5):
        require(np.isclose(model.soft_threshold(z, 0.5), 0), "请核对软阈值边界")
    require(np.isclose(model.soft_threshold(-2., 0.5), -1.5), "请核对负数的软阈值")
    model.fit(X, Y)
    array(model.predict(X), (4,), "坐标下降预测")
    h = model.objective_history
    require(len(h) and np.isfinite(h).all() and np.all(np.diff(h) <= 1e-8), "请检查每轮训练目标")


def check_5(s):
    with np.errstate(over="raise", invalid="raise"):
        p = array(s.sigmoid(np.array([-1000., 0., 1000.])), (3,), "sigmoid")
    require(np.allclose(p, [0, 0.5, 1]), "请核对 sigmoid 的两端和零点")
    require(np.isclose(array(s.sigmoid(0.), (), "标量 sigmoid"), 0.5), "请核对标量输入")
    x = np.column_stack([np.ones(4), X])
    for t, label in [(0.5, 1), (0.6, 0)]:
        pred = array(s.predict(x, np.zeros(3), threshold=t), (4,), "二分类预测")
        require(np.all(pred == label), f"请核对零权重、阈值 {t} 的判定")
    array(s.stoc_grad_ascent(x, np.array([0, 0, 1, 1]), n_iter=2), (3,), "权重")


def check_6(s):
    labels = np.array([4, 0, 4])
    code = probabilities(s.one_hot(labels, 9), (3, 9))
    require(np.isin(code, [0, 1]).all() and np.array_equal(code.argmax(1), labels), "独热编码有误")
    scores = np.array([[1., 0., 2.], [1001., 1000., 1002.]])
    p = probabilities(s.softmax(scores), scores.shape)
    require(np.allclose(p[0], p[1]) and p[0, 2] > p[0, 0] > p[0, 1], "核对平移不变性与概率排序")
    x = np.random.default_rng(42).normal(size=(9, 2))
    model = s.SoftmaxRegressor(epochs=3).fit(x, np.arange(9))
    array(model.loss_history, (3,), "每轮交叉熵")
    proba = probabilities(model.predict_proba(x[:2]), (2, 9))
    require(np.array_equal(model.predict(x[:2]), proba.argmax(1)), "类别与概率最大列不一致")


def check_7(s):
    for model in (s.SVM(), s.KernelSVM()):
        k = array(model.kernel_matrix(X, X[:2]), (4, 2), "交叉核矩阵")
        require(np.allclose(k, model.kernel_matrix(X[:2], X).T), "交换输入后核矩阵应转置")
        if isinstance(model, s.KernelSVM):
            require(np.allclose(k.diagonal(), 1) and k[0, 0] > k[1, 0] > k[3, 0], "请检查高斯核")
        else:
            require(np.allclose(k[:, 0], [2, 0, 0, -2]), "请检查线性核")
        model.fit(X, LABELS)
        a = array(model.alpha, (4,), "对偶系数")
        require(a.min() >= -1e-6 and a.max() <= model.C + 1e-6, "对偶系数越界")
        require(a.max() > 0, "四个可分样本上未发现有效的成对更新")
        require(abs(a @ LABELS) < 1e-6, "对偶等式约束被破坏")
        for j in (1, 2):
            lo, hi = model.bounds(0, j)
            require(lo - 1e-6 <= a[j] <= hi + 1e-6, "当前系数应在可行区间内")
        scores = array(model.decision_function(X), (4,), "决策分数")
        pred = array(model.predict(X), (4,), "SVM 预测")
        require(np.isin(pred, [-1, 1]).all() and np.array_equal(pred == 1, scores >= 0), "核对分数符号")
        if not isinstance(model, s.KernelSVM):
            w = model.linear_weights()
            array(model.w if w is None else w, (2,), "线性权重")


def check_8(s):
    x = (X + 1) / 2
    for model in (s.SoftSVM(C=2.), s.SoftSVMGD(C=2., epochs=3)):
        model.w = np.zeros(2)
        require(np.isclose(model.objective(x, LABELS), 2.), "零参数时请核对平均损失与 C")
        require(np.all(array(model.predict(x), (4,), "零分预测") == 1), "请核对零分判定")
        model.fit(x, LABELS)
        array(model.objective(x, LABELS), (), "训练目标")
        require(np.isin(array(model.predict(x), (4,), "邮件预测"), [-1, 1]).all(), "请检查标签编码")


def check_9(s):
    x = np.arange(4.).reshape(-1, 1)
    tree = s.CART(max_depth=1).fit(x, np.array([2., 2., 8., 8.]))
    pred = array(tree.predict(np.array([[1.5], [1.6]])), (2,), "树回归预测")
    require(np.allclose(pred, [2, 8]), "请核对最优阈值及恰等于阈值时的分支")
    tree = s.CART(task="classification").fit(np.ones_like(x), np.array([0, 1, 0, 1]))
    require(np.isclose(tree.impurity(np.ones(4, dtype=int)), 0), "纯节点的熵应为零")
    require(np.allclose(array(tree.leaf_values(x), (4,), "叶子概率"), 0.5), "请核对常量特征的叶子")
    require(np.all(array(tree.predict(x), (4,), "树分类预测") == 1), "请核对概率恰为 0.5 的判定")


def check_10(s):
    from sklearn.neural_network import MLPClassifier

    model = s.build_model(n_features=64, hidden=32, seed=42)
    require(isinstance(model, MLPClassifier), "build_model 应返回 MLPClassifier")
    x = np.random.default_rng(42).random((20, 64))
    model.partial_fit(x, np.tile(np.arange(10), 2), classes=np.arange(10))
    probabilities(model.predict_proba(x[:3]), (3, 10))


def check_11(s):
    x, near, far = np.array([[1., 2.], [2., 2.], [1., 4.]])
    k = s.rbf_kernel
    a = array(k(x, near), (), "高斯核值")
    require(np.isclose(k(x, x), 1) and np.isclose(a, k(near, x)), "请核对对角值和对称性")
    require(0 < k(x, far) < a < 1, "请核对远近样本的核值")
    require(0 < k(x, near, gamma=2.) < a, "请核对 gamma 是否生效")


CHECKS = (check_1, check_2, check_3, check_4, check_5, check_6,
          check_7, check_8, check_9, check_10, check_11)


def main():
    parser = argparse.ArgumentParser(description="只用微型样本检查指定实验的 starter.py，不下载数据。")
    parser.add_argument("number", type=int, choices=range(1, 12), help="实验编号 1 至 11")
    number = parser.parse_args().number
    name = "一 二 三 四 五 六 七 八 九 十 十一".split()[number - 1]
    root = Path(__file__).resolve().parents[1]
    paths = list(root.glob(f"实验{name}：*/starter.py"))
    if len(paths) != 1:
        parser.error(f"请确认根目录下只有一份实验{name}的 starter.py")
    sys.path.insert(0, str(paths[0].parent))
    try:
        import starter

        CHECKS[number - 1](starter)
    except NotImplementedError as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        method = tb.tb_frame.f_code.co_name
        obj = tb.tb_frame.f_locals.get("self")
        if obj is not None:
            method = f"{type(obj).__name__}.{method}"
        sys.exit(f"实验{name}尚未完成，请补全 {method}（第 {tb.tb_lineno} 行）后重试。")
    except Exception as exc:
        sys.exit(f"实验{name}自测失败，{type(exc).__name__}：{exc}")
    print(f"实验{name}的微型样本自测通过。请继续完成正式实验和报告。")


if __name__ == "__main__":
    main()
