# 03 · 双语言数值核验

[首页](../README.zh-CN.md) · [时间留出实验](README.zh-CN.md)

复算主实验的四轮模拟：在根目录运行 `python -m temporal.holdout --engine octave --no-plot`，已有 MATLAB 时可将 octave 替换为 matlab。Python 负责选参，两种实现用相同天气和参数执行。包含重复训练期在内的 6,570 个模拟日，五个输出在本次 Octave 对照中逐值一致。只有 1,460 个留出日用于评分。

## 用 12 天算清雪包里的水

**雪融化了，为什么没有水流出雪包？**　[English](parity.md)

![12 天合成降水与气温驱动下，雪包内固态和液态储量、融雪和出水量的变化](event.png)

| 日期 | 发生了什么 | 当天出水 |
|:---|:---|---:|
| 第 3 天 | 融雪 2 mm，剩余 23 mm 固态积雪能留住 2.3 mm 液态水，全部融水都留在雪包里。 | 0 mm |
| 第 4 天 | 气温下降，0.5 mm 液态水重新冻结。 | 0 mm |
| 第 5 天 | 阈值温度下按降雨处理。3 mm 降雨加上 1.5 mm 留存水，超过 2.35 mm 持水上限。当天没有融雪。 | 2.15 mm |

[每日输入](event.csv) · [Python 计算](../../temporal/snow.py) · [MATLAB 计算](../../temporal/snow.m) · [核验脚本](../../temporal/check.py)

## 在没有 MATLAB 的电脑上复算

使用 Python 3.10 或以上版本，无需联网和额外依赖。从项目根目录运行：

```bash
python -m temporal.check
python -m unittest temporal.test_snow -v
```

第一条命令把 Python 的结果与保存的 12 天 [Octave 输出](octave-event.csv)逐项比较，没有现场运行第二种语言。带表头的逐日结果写入 `output/temporal/parity/event.csv`。安装 Matplotlib 后执行 `python -m temporal.event_plot` 可以重新绘图。

## 现场运行两种实现

选择已安装的运行环境，执行 `python -m temporal.check --engine matlab` 或 `python -m temporal.check --engine octave`。测试包括上述 12 天和 100 组各 365 天的合成气象序列。每组从空雪包开始。

逐日比较固态储量、液态储量、流向土壤的水、融雪和再冻结，另查水量守恒和持水上限。实测运行环境为 **Python 与 GNU Octave 8.4.0**，共核对 182,560 对数值，最大绝对差为 0 mm，水量平衡最大残差约为 8.14 × 10⁻¹³ mm。没有使用 MathWorks MATLAB 实机验证。

这是研究生水文实验中雪模块的整理版，案例输入均为合成数据，不包含课程实测序列或完整流域产汇流模型。实现一致不代表能准确预测未来雪季。[模型背景：Seibert 与 Vis，2012](https://hess.copernicus.org/articles/16/3315/2012/hess-16-3315-2012.pdf#page=2)。
