# 从色卡测量到 `.cube` 的完整方法

## 1. 输入数据

该方法需要两组已经对齐的数据：

1. 色卡在目标相机编码空间中的 RGB，例如 Log 视频色块 RGB；
2. 同一批色块在当前光源下的目标 XYZ，例如反射率与实测光谱积分结果。

此外需要一条编码值到相对线性值的灰轴曲线。该曲线可以来自已知 Log 公式、灰阶曝光序列，或者 HLG/RAW 配对估计。

## 2. 为什么不能直接用色卡 RGB 拟合 `.cube`

Log RGB 不是线性相机响应。直接从 Log RGB 拟合 XYZ 会把 tone curve、颜色串扰和曝光尺度混在一起，容易在训练色块上得到低误差，却在其他亮度处产生非物理外推。

因此先逐通道执行单调逆 tone curve：

```text
RGB_linear_camera = T_inverse(RGB_encoded)
```

再拟合近似线性 Camera RGB 到光源下 XYZ：

```text
XYZ_source = Phi(RGB_linear_camera) @ C
```

其中 `Phi` 可选择：

| 模型 | 特征 |
|---|---|
| 3x3 | R, G, B |
| 3x7 | R, G, B, RG, GB, BR, 1 |
| 3x9 | R, G, B, RG, GB, BR, R2, G2, B2 |

3x7/3x9 必须配合 Ridge 和整次拍摄留一验证，避免用更高自由度记忆单帧色块。

## 3. 从 XYZ 到显示 RGB

如果训练目标处于实测光源白点，先执行 Bradford 色适应：

```text
XYZ_D65 = M_Bradford(source_white -> D65) @ XYZ_source
```

再转换到线性 sRGB，并执行 sRGB OETF：

```text
RGB_linear_sRGB = XYZ_D65 @ M_XYZ_to_sRGB
RGB_display = sRGB_OETF(clip(RGB_linear_sRGB))
```

## 4. 中性轴约束

多项式模型在训练范围外可能让灰轴发生偏色或局部亮度回折。项目在 LUT 主对角线及可配置邻域内：

1. 计算连续模型的灰轴输出亮度；
2. 使用单调累积上包络消除反向亮度步；
3. 将该邻域输出约束为 `R=G=B`。

该约束只作用于中性邻域，不对整个色域去饱和。

## 5. `.cube` 采样与验证

在 `[0,1]^3` 上生成规则 RGB 网格，`.cube` 行顺序为蓝色最外层、绿色居中、红色变化最快。对每个网格点执行完整连续变换并写入文件。

写出后必须重新读取 `.cube`，以三线性插值应用到训练和验证色块，再计算：

- 平均、中位数、P95、最大 CIEDE2000；
- 10001 点灰轴反向步数；
- 灰轴最大通道差；
- 输出范围与非有限值。

这一步能发现网格分辨率、插值、端点、裁切和通道顺序问题。

## 6. 空间平场边界

标准 3D LUT 的输入只有 `(R,G,B)`，不能表示 `(x,y)`。因此镜头阴影、灯光上下渐变或局部白场曲面必须作为独立预处理：

```text
encoded image
-> spatial flat-field correction
-> chart-trained .cube
```

把只对某一构图有效的二维平场错误外推到整幅画面，会比不校正产生更大的系统误差。

