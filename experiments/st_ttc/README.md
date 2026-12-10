# ST-TTC in BasicTS

本目录独立实现 ST-TTC（频谱幅相校正 + 延迟监督在线更新）。入口为
`experiments/evaluate_st_ttc.py`。不依赖 `large_scale_scenario` 的代码、`.conf`、
`flow*.npz`、坐标文件或邻接矩阵，不改变 BasicTS 的训练代码及 STID 模型。

## 运行

在 BasicTS 根目录及原训练环境运行，提供**训练该权重时使用的 BasicTS 配置**。
`--checkpoint` 必须是已有 BasicTS checkpoint（包含 `model_state_dict`），严格加载；
不自动改模型层数、嵌入维度或输入特征。`--help` 不需要加载训练依赖。

```bash
# 一次比较普通测试和 ST-TTC（默认 --mode both）
python experiments/evaluate_st_ttc.py \
  -c baselines/STID/SD.py \
  -ckpt checkpoints/your_run/STID_best_val_MAE.pt \
  --gpus 0 --mode both --batch-size 64 \
  --output-dir experiments/results/st_ttc_sd_run1

# 只运行 ST-TTC
python experiments/evaluate_st_ttc.py \
  -c baselines/STID/SD.py \
  -ckpt checkpoints/your_run/STID_best_val_MAE.pt \
  --gpus 0 --mode ttc --groups 4 --ttc-lr 0.0001

# 普通测试；CPU 运行示例
python experiments/evaluate_st_ttc.py \
  -c baselines/STID/SD.py \
  -ckpt checkpoints/your_run/STID_best_val_MAE.pt \
  --device-type cpu --mode none
```

checkpoint 路径只是示例，需替换为实际文件。运行使用下列现有配置，不需新增 conf：

| 数据集 | BasicTS 配置 |
| --- | --- |
| SD | `baselines/STID/SD.py` |
| GBA | `baselines/STID/GBA.py` |
| GLA | `baselines/STID/GLA.py` |
| CA | `baselines/STID/CA.py` |
| PORTAL | `baselines/STID/Portal.py` |

数据来自配置指定的 `datasets/<dataset_name>/data.dat` 和 `desc.json`。
使用 BasicTS 自身的数据划分、历史/预测窗口、ZScoreScaler、FORWARD_FEATURES、
TARGET_FEATURES 和指标。时间特征直接来自 data.dat，保持训练时的编码方式，
不重新生成 TE，也不手动拼接特征。请使用与训练相同的数据文件与节点顺序。

当前支持 `SimpleTimeSeriesForecastingRunner`，以及 BasicTS 的
`TimeSeriesForecastingDataset` / `SampleTimeSeriesForecastingDataset`。
STID 已有集成验证；使用自定义 runner、归纳学习或自定义不规则时间数据集时，需要另写适配。
这是测试阶段校正，不重新训练骨干网络，也不生成新的骨干权重。

## 算法与时间顺序

1. 骨干模型始终 eval、冻结参数；批量生成标准化预测 `[B,H,N,C]`。
2. 在预测时间轴做 rFFT，对每个节点/通道、每个频率组应用
   `Y * (1 + lambda_amp) * exp(1j * lambda_phi)`，再做 irFFT。
   两组参数初始为零，因此初始校正为恒等变换（除 FFT 舍入误差）。
3. 校正作用在标准化预测上。在线损失按 BasicTS 的 RESCALE 和 TRAIN.LOSS
   设置计算，并沿用 NULL_VAL 缺失值掩码；STID 配置使用 masked MAE。
4. 每个样本代表一个预测时刻。设其时刻为 `i * sample_stride`，
   标签在该时刻加 H 后才全部可用。每次预测之前，仅用已成熟的旧样本各更新一次 Adam。
   当前样本和未成熟样本的标签不会参与当前预测的校正。
5. 预测、延迟队列和更新按样本顺序执行；batch size 仅控制骨干推理的批量大小。
   在确定性、样本独立的 eval 模型上，不同 batch size 的结果仅有浮点舍入差异。
   强制顺序采样、保留最后不足一批的样本，支持整数 sample_stride。
6. 一轮评估结束后不额外利用仍未成熟的标签。再次测试会重新初始化校正器。

默认 `groups=4`，`ttc_lr=1e-4`。频点数为 `H//2+1`，groups 不得超过频点数。
分组沿用原实现：前 G-1 组各包含 `M//G` 个频点，剩余全部归最后一组。
例如 H=12、G=4 时各组为 1、1、1、4 个频点。多目标通道各自具有校正参数。

原 large_scale 实现以 batch 数作为延迟；本实现改为真实样本时钟，避免 batch size
影响标签可用时机。batch_size=1、sample_stride=1 时，与原算法对预测产生作用的
更新时机一致。缓存已冻结模型的预测替代重复推理旧样本。

## 输出

默认在 checkpoint 所在目录创建 `st_ttc/<时间戳>/`；指定的输出目录必须为空。
每种模式独立加载相同权重，不共享在线状态，不覆盖 checkpoint：

- `summary.csv` / `summary.json`：普通测试与 TTC 的总体指标、运行时间和更新次数。
- `none/`、`ttc/`：各自的 `test_metrics.json`（含配置要求的 horizon 指标）、
  `evaluation_info.json`、测试日志及 `test_results.npz`。
- `ttc/ttc_corrector.pt`：最终校正参数和计数，用于分析，不是骨干模型或可精确续跑的完整在线状态。

`--no-save-results` 不写大型预测数组，但仍计算并保存指标。和 BasicTS 标准评估一样，
当前会在内存中汇总预测、目标和输入以计算全量指标；该开关不代表流式/恒定内存评估。
默认指标计算位置沿用 `EVAL.USE_GPU`。

## 验证

在已安装本项目依赖的环境中：

```bash
python -m unittest experiments.st_ttc.test_core experiments.st_ttc.test_runner -v
```

core 测试覆盖恒等、原公式等价、梯度、标签延迟、stride 与未成熟标签隔离。
集成测试使用临时合成的 BasicTS data.dat/desc.json、真实 STID、ZScoreScaler 和
BasicTS checkpoint 加载，校验普通结果一致性、骨干冻结、批量不变性和结果保存。
这些测试不代表已完成 SD/GBA/GLA/CA 全量数据或 GPU 上的精度实验。
