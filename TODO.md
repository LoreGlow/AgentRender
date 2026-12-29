# TODO

## Unreal Engine benchmark methodology

In the [alpha.3 validation](docs/VALIDATION.md#unreal-engine), native UE repeats and accelerated renders each passed 0/24 comparisons per tier against a native reference. Both paths can fail the absolute thresholds even on a stationary camera. Equal pass counts do not establish equivalent image quality.

- [ ] Measure how much native renders vary with frame timing, sample index, render history and asset streaming. Change one factor at a time and keep fixed-sample diagnostics separate from normal gameplay.
- [ ] Test how much error the accelerated path adds beyond native variation. Specify acceptable differences and sample sizes for each tier before evaluating held-out scenes. Report uncertainty and retain the current absolute checks.
- [ ] Validate static rerenders, local edits and moving game scenes separately. Publish native repeat results alongside candidate results, including failed samples, temporal consistency and frame latency.

## UE 评测方法

[alpha.3 实测](docs/VALIDATION.md#unreal-engine)中，原生 UE 复测和加速版分别对比同一张原生参考图，三档均为 0/24。即使相机静止，原生重绘自身也会超出绝对画质门槛。两边通过数相同，仍不足以证明画质等价。

- [ ] 逐项排查帧时间、采样序号、渲染历史和资源流送对原生重绘的影响。固定采样诊断与正常游戏运行分开评测。
- [ ] 研究如何量化加速路径相对原生波动引入的额外误差。先确定每档可接受的差异和样本量，再用未参与调优的场景验证。报告统计不确定性，保留现有绝对画质检查。
- [ ] 分别验证静态重绘、局部编辑和动态游戏场景。并列公开原生复测与加速版的结果，包含失败样本、时序一致性和帧延迟。
