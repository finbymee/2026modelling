# Q3 Independent Solver

Q3 是 Problem 3 的独立长时间求解项目，不 import Q1/Q2 项目文件。

## 模型

继承 Problem 2 的 fixed-radius 状态相关热湿耦合 PDE：

\[
\rho(C)c_p(C)T_t=\frac1r(rk(C)T_r)_r,
\qquad
C_t=\frac1r(rD(C,T)C_r)_r.
\]

干燥完成判据：

\[
M(t)=\max_r C(r,t),\qquad
t_d=\inf\{t:M(t)<0.15\}.
\]

## Production configuration

```text
N = 1600
Δr = 20 mm / 1600 = 0.0125 mm
Δt = 0.0625 s, t < 600 s
Δt = 5 s,       t ≥ 600 s
scheme = variable-step BDF2
first step = Backward Euler
```

## Environment

- `0≤t≤14400 s`：附件1分段线性插值；
- `t>14400 s`：长期准稳态环境，默认 `50 °C / 0.05 kg/kg`；
- 支持尾段平均值、±1°C、±0.005 kg/kg 和 smooth transition sensitivity cases。

## 运行完整 production 与 validation

```bash
python main.py
```

输出：

```text
output/result3.xlsx
output/result3_hardened.xlsx
output/result3_before_hardening.xlsx
output/validation_report.json
output/paper_table5.csv
output/numerical_summary.txt
```

## Regression tests

```bash
python -m unittest discover -s . -p "test_q3.py" -v
```

测试覆盖：

- variable-step BDF2 coefficient；
- forced Picard failure；
- negative/zero/NaN/Inf moisture；
- non-positive/NaN/Inf Kelvin temperature；
- output alignment；
- smoke threshold event。

## 依赖

- numpy
- scipy
- pandas
- openpyxl
- matplotlib（可选，用于后续绘图）
