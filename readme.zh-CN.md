# MoEFI

[English](readme.md) | **简体中文**

MoEFI 是面向多模态遥感影像分类的 PyTorch 实验项目，结合高光谱影像（HSI）与 LiDAR、RGB、DSM 或 SAR 等互补数据，通过双分支编码、特征融合和对比学习完成像素级地物分类。训练与评估入口分别为 [main.ipynb](main.ipynb) 和 [test.ipynb](test.ipynb)。

## 方法概览

- **双分支编码**：分别提取 HSI 与辅助模态的空间、光谱特征，提供 ResNet18 和 DINO 系列 ViT 实现。
- **数据增强**：使用随机裁剪、水平／垂直翻转；对比学习的 HSI 分支额外使用光谱混合、光谱 CutMix、波段丢弃、噪声和光谱偏移。
- **联合优化**：以跨模态 InfoNCE、融合特征的双视图 NT-Xent，以及带标签平滑的分类交叉熵共同训练编码器。
- **融合模块**：`models/modules.py` 提供模态专属／共享专家、Top-k 门控路由、门控融合和交叉注意力等实现，便于开展融合方式对比。

<!-- 当前默认 `resNet2` 的前向传播使用 **两模态特征逐元素相加 + 注意力池化**；`SpMoE` 已实例化，但调用处仍被注释。ViT 分支目前也使用特征相加。若开展 MoE 实验，需要在对应编码器中切换融合调用，并同步可视化路径。 -->

默认训练目标（`awl=False`）：

```text
L = λ_contra × (L_InfoNCE(view1) + L_InfoNCE(view2) + L_NT-Xent(fused_view1, fused_view2))
    + λ_super × L_CE
```
<!-- 
其中，融合特征对比项将各单模态投影作为额外负样本；默认 `λ_contra=0.1`、`λ_super=1.0`。正交损失和 KL 蒸馏在当前训练函数中均置为 0。 -->

![MoEFI 整体框架：双分支编码、稀疏专家路由、模态对齐与感知，以及监督分类](visulization/framework.png)

*图 1. MoEFI 整体框架。增强后的输入分别经过两个模态编码器，稀疏路由器选择模态专属专家与融合专家，并通过模态对齐、模态感知和监督分类共同引导表征学习。*

## 项目结构

```text
MoEFI/
├── main.ipynb                 # 数据准备、联合训练、验证和最终测试
├── test.ipynb                 # 加载已有权重、测试与分类图绘制
├── loadData/                  # MAT 数据读取、归一化、PCA、样本划分及增强
├── models/
│   ├── CNNBase.py             # 双分支 ResNet18 编码器
│   ├── vision_transformer_dino.py
│   ├── dinov2_encoder.py      # DINOv2 编码器变体
│   ├── dinov3_encoder.py      # DINOv3 编码器变体
│   ├── modules.py             # 投影头、分类头、融合模块与正则化模块
│   ├── MS2CANet/              # 对比模型
│   ├── dinov2Layers/          # DINOv2 基础层
│   └── dinov3/                # DINOv3 相关实现
├── option/opt.py              # 基础参数
├── utils/                     # 损失函数、训练、评估、权重保存与可视化
├── pretrained/                # 预训练权重存放位置
├── visulization/              # 框架图与分类结果对比图
└── result/                    # 实验配置、日志和模型权重
```

## 环境与数据

使用 Python 3.10 或更高版本，并安装与本机 CUDA 环境匹配的 PyTorch、torchvision。其余主要依赖如下；仓库目前未提供锁定版本的环境文件。

```bash
pip install numpy scipy scikit-learn matplotlib spectral rasterio pillow thop jupyterlab
```

<!-- 当前训练函数直接调用 `.cuda()`，训练需要 CUDA GPU。Notebook 默认指定物理 GPU `1`，单卡机器需将首个单元格中的 GPU 列表改为 `[0]`，并在导入项目模块和 PyTorch **之前**设置 `CUDA_VISIBLE_DEVICES`。 -->

<!-- 由于本地 DINOv3 代码包含 `from dinov3...` 的导入，从项目根目录启动时，将 `models/` 加入模块搜索路径，避免依赖原作者机器上的绝对路径：

```bash
cd /home/icclab/Documents/lqw/MoEFI
PYTHONPATH="$PWD/models${PYTHONPATH:+:$PYTHONPATH}" jupyter lab
``` -->

当前双模态数据管线支持以下数据集，可从 [Google Drive 下载数据](https://drive.google.com/drive/folders/1imjiGsfdOm-9G8RXm0HyVYaUV2ty9Ykr?usp=drive_link)。文件名和 MAT 变量名以 `loadData/data_reader.py` 为准。

| `dataset_name` | 输入模态 | 数据位置（相对 `args.path_data`） |
| --- | --- | --- |
| `Houston_2013` | HSI + LiDAR | `Houston/` |
| `Houston_2018` | HSI + RGB | `Houston/` |
| `Augsburg` | HSI + SAR | `Augsburg/` |
| `Berlin` | HSI + SAR | `Berlin/` |

以默认 `Houston_2013` 为例：

```text
DatasetMMF/
└── Houston/
    ├── Houston_HSI_2013.mat   # 变量 Houston，形状 H × W × C
    ├── Houston_LiDAR_2013.mat # 变量 LiDAR，形状 H × W × C_aux
    ├── Houston_GT_2013.mat    # 变量 Houston_GT
    ├── HoustonTRLabel2013.mat # 变量 TRLabel
    └── HoustonTSLabel2013.mat # 变量 TSLabel
```

<!-- 两模态应空间对齐，标签为同尺寸二维矩阵，`0` 表示背景，类别从 `1` 开始。Houston 2013 的 LiDAR 输入需保留通道维。HSI 使用逐像素 L2 归一化；当前辅助输入按通道数处理：单通道使用 Min-Max 归一化，三通道除以 255，其余使用逐像素 L2 归一化。默认对 HSI 做 PCA，再通过对称填充提取邻域 patch。 -->

<!-- 表格对应当前启用的双模态读取器：Houston 2018 读取 `Houston/Houston2018_rgb.tif`，Augsburg 读取 `Augsburg/data_SAR_HR.mat`。源码中另有 LiDAR／DSM 替代输入和三模态读取器，使用时需适配当前双输入训练管线。 -->

<!-- `data_reader.py` 还包含单模态数据集读取器，但当前 `data_pipe.get_data()` 和训练入口要求双模态输入，使用单模态数据需另行适配。 -->

预训练权重需单独准备：

权重下载：[Google Drive](https://drive.google.com/drive/folders/1r1epLA3HNeOk4BiqxQ81Xu5iIJ9_jM8v?usp=drive_link)。

| 骨干 | 权重来源／文件 | 当前代码中的位置 |
| --- | --- | --- |
| `resNet2` | torchvision 的 ResNet18 默认权重 | 首次构建时自动下载至 torch 缓存 |
| `vit_dino_s` | `dinov2_vits14_pretrain.pth` | `MoEFI/pretrained/` |
| `origin_dinov2` | `dinov2_vits14_pretrain.pth` | `MoEFI/pretrained/` |
| `origin_dinov3` | `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` | `MoEFI/pretrained/` |

请从项目根目录运行 Notebook，以便正确解析相对权重路径。`vit_dino_s` 在 `models/vision_transformer_dino.py` 中仍使用绝对权重路径，移动项目后需相应修改。

## 训练与评估

以下示例使用 `resNet2`。当前保存的 `main.ipynb` 选择了 `origin_dinov2`，每次实验请显式设置 `args.backbone`。

1. 训练前，先修改 [option/opt.py](option/opt.py) 中已有的 `path_data` 和 `result_path` 默认值，确保与本机路径一致。`path_data` 是数据集根目录（包含 `Houston/` 等子目录），`result_path` 是实验结果保存的根目录。例如：

   ```python
   parser.add_argument('--path_data', type=str, default="/path/to/DatasetMMF")
   parser.add_argument('--result_path', default="/path/to/MoEFI/result")
   ```

   `opt.get_args()` 使用 `parse_args('')`，当前不读取命令行参数。Notebook 会读取这些默认值，并在 `args.result_path` 下自动创建每次实验的目录。

2. 打开 `main.ipynb`，在参数单元格中读取配置、设置数据集和骨干，并调用 `get_model_config(args)`。

   ```python
   args = opt.get_args()
   args.dataset_name = "Houston_2013"
   args.backbone = "resNet2"
   get_model_config(args)
   args.split_type = "ratio"
   random_seed.set_random_seed(seed=args.seed, deterministic=True)
   ```

3. 先执行数据加载单元格，再依次执行 `model` 和 `Training` 标题下的模型构建与训练单元格。默认从预定义训练掩码中按类别取 90% 用于监督训练，其余用于验证；最终测试使用预定义测试掩码。

4. 执行 `main.ipynb` 中 `Validation` 标题下的评估单元格，加载验证损失最低的 `test_loss.pth`，在测试集上输出分类报告和 Kappa。独立评估时打开 `test.ipynb`，修改 `args.result_dir`，并使数据集、PCA、骨干及分类头配置与训练一致。该 Notebook 当前提供 `resNet2`、`vit_dino_s` 和 `MS2CANet` 的构建分支。

5. 如需分类图，执行 `test.ipynb` 的“绘图”单元格；`main.ipynb` 中的 `Draw`、`Draw loss curve` 和 `TSNE` 标题下也分别提供了分类图、损失曲线和 t-SNE 示例，可按需取消相关代码的注释。

训练参考参数与骨干配置：

| 参数 | 参考设置 |
| --- | --- |
| 数据集／骨干 | `Houston_2013` / `resNet2` |
| 随机种子 | `2304`；`ratio` 划分函数内部另固定为 `23` |
| HSI PCA 维数 | `15` |
| 原始 patch／训练裁剪 | ResNet：`13 / 11`；ViT：`6 / 4` |
| 特征维数 | ResNet：`512`；ViT：`384` |
| Batch size／Epochs | `64 / 50` |
| 优化器 | AdamW，学习率 `1e-3`，权重衰减 `1e-3` |
| 学习率调度 | 5 个 epoch 线性预热，随后 StepLR，`step_size=30`、`gamma=0.7` |
| 标签平滑 | `0.1` |

`get_model_config()` 会覆盖 patch、裁剪大小和 PCA 维数等参数，自定义值应在调用后设置。`MS2CANet` 虽有模型和训练分支，但未纳入该配置函数，使用时需手动配置。

<!-- 复现实验时需留意：当前对比数据集由整幅 GT 的非背景位置构建，包含测试区域的影像 patch，但不使用其类别计算对比损失；PCA 也在整幅影像上拟合。这属于利用整幅场景影像的设置，比较实验时应保持一致。`ratio` 划分模式保留完整测试掩码；其他划分模式需核对测试采样逻辑。 -->

<!-- `main.ipynb` 中 `Load weights` 标题下的单元格目前只加载模型参数。继续训练时还需设置 `epoch_start = checkpoint['epoch'] + 1`；如需完整恢复训练状态，还应恢复优化器与调度器状态。 -->

## 输出与实验记录

每次训练在 `result/<时间>-<骨干>_<数据集>/` 下保存：

| 文件 | 内容 |
| --- | --- |
| `args.json` | 实验目录创建时的参数快照 |
| `log.csv` | 每轮训练损失、各损失分量、训练／验证精度及耗时 |
| `test_loss.pth` | 验证损失最低的模型，包含编码器、分类头、投影头及优化器状态 |
| `model_last.pth` | 最后一个 epoch 的模型状态 |
| `log_final.csv` | 测试集各类 Precision、Recall、F1、总体精度和 Kappa |

<!-- 训练日志中的 `test_loss`、`test_accuracy` 实际对应验证集。训练损失记录为该轮最后一个 batch 的值；CSV 使用 GBK 编码。`args.json` 写入早于模型构建单元格，模型构建后修改的参数需结合 Notebook 核对。 -->

<!-- 仓库现有 Houston 2013 / ResNet 实验日志如下，仅作为历史记录；不同记录对应的代码状态未完整保存，不代表当前代码的重复实验统计。OA 为报告中的 accuracy，AA 为 macro recall，均按日志保留精度换算。 -->


OA 为报告中的 accuracy，AA 为 macro recall:
| 实验目录 | OA (%) | AA (%) | Kappa |
| --- | ---: | ---: | ---: |
| `08-24-11-12-resNet2_Houston_2013` | 95.01 | 95.84 | 0.9459 |
| `09-19-20-56-resNet2_Houston_2013` | 91.74 | 93.28 | 0.9103 |
| `09-28-20-56-resNet2_Houston_2013` | 95.08 | 95.49 | 0.9467 |

![Houston 2013 场景及对比方法与 MoEFI 的分类结果](visulization/H3.png)

*图 2. Houston 2013 分类结果的定性对比。左侧为参考场景及选定区域；分类图从左到右，上排依次为 MDL、MS2CANet、S2ENet、FusAtNet 和 CrossHL，下排依次为 HCTNet、DSHFNet、MIViT、SHNet 和 MoEFI。不同颜色表示不同地物类别。*

## Citation

If you use **VPRef**, its data, or the accompanying implementations, please cite:

```bibtex
@article{liu2026multimodal,
  title={Multimodal feature interaction for remote sensing data land cover classification},
  author={Liu, Quanwei and Huang, Tao and Dong, Yanni and Xiang, Wei},
  journal={Neurocomputing},
  pages={135593},
  year={2026},
  publisher={Elsevier}
}
```


## Friend Links

- [**PatchwiseClsFra**](https://github.com/quanweiliu/PatchwiseClsFra): an open-source implementation for HSI classification and HSI, SAR, LiDAR fusion Classification.
- [**TilewiseSegFra**](https://github.com/quanweiliu/TilewiseSegFra): an open-source implementation for multimodal semantic segmentation.
