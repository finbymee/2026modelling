# Q2 Independent Solver

本目录包含 2026 高教社杯数学建模竞赛 A 题 Problem 2 的独立 Python 求解器。代码不依赖、不修改 Problem 1 文件。

## 数学模型

内部温度统一使用 Kelvin，水分浓度使用 kg/kg：

\[
\rho(C)c_p(C)\frac{\partial T}{\partial t}
=\frac1r\frac{\partial}{\partial r}\left(rk(C)\frac{\partial T}{\partial r}\right),
\]

\[
\frac{\partial C}{\partial t}
=\frac1r\frac{\partial}{\partial r}\left(rD(C,T)\frac{\partial C}{\partial r}\right).
\]

材料关系来自附录3：

\[
\rho(C)=650+128C,
\]

\[
c_p(C)=1450+2736\frac{C}{C+1},
\]

\[
k(C)=0.21+0.38\frac{C}{C+1},
\]

\[
D(C,T)=2.4\times10^{-3}e^{-0.45/C}e^{-3850/T}.
\]

边界为中心对称条件和表面 Robin 条件。Problem 2 不考虑尺寸收缩，附件2不参与计算。

## 数值方法

- Node-centered finite volume method；
- Backward Euler；
- Jacobi-type Picard iteration；
- 三对角稀疏线性系统；
- Picard 容差：温度 \(10^{-7}\) K，水分 \(10^{-8}\)；
- 最大 Picard 迭代次数：100；
- 不收敛时拒绝当前时间步并将时间步减半。

## 输入数据

输入文件：

```text
data/附件1.xlsx
```

附件1覆盖 0～14400 s。Problem 2 只使用 0～10800 s，采样点之间采用分段线性插值，不进行外推。

## 默认配置

验证流程自动比较：

- 空间网格：0.25 mm、0.125 mm，必要时 0.0625 mm；
- 时间步：0.25 s、0.125 s。

最终正式网格由验证结果决定，不预先固定。

## 运行

在本目录下运行：

```bash
python main.py
```

该命令会执行完整 Q2 simulation、validation、结果输出和绘图。

如只按指定网格运行并跳过 validation：

```bash
python main.py --skip-validation --dr 0.00025 --dt 0.25
```

运行 smoke tests：

```bash
python -m unittest discover -s . -p "test_q2.py" -v
```

运行 code-hardening 集成回归测试（包含 production 与 reference validation，耗时较长）：

```bash
python -m unittest discover -s . -p "test_hardening.py" -v
```


运行最后一轮 refinement validation（不覆盖原始 `result2.xlsx` 和 `validation_report.json`）：

```bash
python run_refined_validation.py
```

## 输出文件



```text
output/result2.xlsx
output/paper_tables.csv
output/validation_report.json
output/numerical_summary.txt
output/figures/
```

`result2.xlsx` 包含：

- 工作表“温度”；
- 工作表“水分浓度”；
- 时间 0～10800 s，每 1 s；
- 空间 0～2.0 cm，每 0.1 cm；
- 温度输出单位为 °C；
- 水分输出单位为 kg/kg；
- 仅在导出 Excel 时保留四位小数。

## 验证内容

`validation_report.json` 包含：

- numerical_settings；
- grid_convergence；
- time_convergence；
- full_time_error_scan；
- physical_checks；
- material_property_ranges；
- surface_residuals；
- picard_statistics；
- runtime_statistics；
- final_recommended_configuration。

## Python 依赖

见 `requirements.txt`：

- numpy
- scipy
- pandas
- openpyxl
- matplotlib
