# MoEFI

**English** | [简体中文](readme.zh-CN.md)

MoEFI is a PyTorch research project for multimodal remote sensing image classification. It combines hyperspectral imagery (HSI) with complementary data such as LiDAR, RGB, DSM, or SAR through dual-branch encoding, feature fusion, and contrastive learning to classify land cover at the pixel level. Training and evaluation are provided in [main.ipynb](main.ipynb) and [test.ipynb](test.ipynb), respectively.

## Method

- **Dual-branch encoding**: Extract spatial and spectral features from HSI and an auxiliary modality using ResNet18 or DINO-based ViT encoders.
- **Data augmentation**: Apply random cropping and horizontal/vertical flips. The HSI branch additionally uses spectral mixing, spectral CutMix, band dropout, noise, and spectral shifts during contrastive learning.
- **Joint optimization**: Train the encoder with cross-modal InfoNCE, two-view NT-Xent on fused features, and classification cross-entropy with label smoothing.
- **Fusion modules**: `models/modules.py` includes modality-specific/shared experts, Top-k routing, gated fusion, and cross-attention for fusion experiments.

<!-- The default resNet2 forward pass currently uses element-wise addition of modality features followed by attention pooling. SpMoE is instantiated, but its forward calls are commented out. The ViT branches also use feature addition. To run MoE experiments, switch the fusion calls in the relevant encoder and update its visualization path accordingly. -->

The default training objective (`awl=False`) is:

```text
L = λ_contra × (L_InfoNCE(view1) + L_InfoNCE(view2) + L_NT-Xent(fused_view1, fused_view2)) + λ_super × L_CE
```

<!-- The fused-feature contrastive term uses individual modality projections as additional negatives. The default weights are `λ_contra=0.1` and `λ_super=1.0`. Orthogonal and KL distillation losses are both set to zero in the current training function. -->

![MoEFI framework with dual-branch encoders, sparse expert routing, modality alignment and awareness, and supervised classification](visulization/framework.png)

*Figure 1. Overview of the MoEFI framework. Augmented inputs pass through separate modality encoders. A sparse router selects modality-specific and fusion experts, while modality alignment, modality awareness, and supervised classification guide representation learning.*

## Project Structure

```text
MoEFI/
├── main.ipynb                 # Data preparation, joint training, validation, and final testing
├── test.ipynb                 # Checkpoint evaluation and classification maps
├── loadData/                  # MAT loading, normalization, PCA, sampling, and augmentation
├── models/
│   ├── CNNBase.py             # Dual-branch ResNet18 encoder
│   ├── vision_transformer_dino.py
│   ├── dinov2_encoder.py      # DINOv2 encoder variant
│   ├── dinov3_encoder.py      # DINOv3 encoder variant
│   ├── modules.py             # Projection/classification heads, fusion, and regularization
│   ├── MS2CANet/              # Comparison model
│   ├── dinov2Layers/          # DINOv2 building blocks
│   └── dinov3/                # DINOv3 implementation
├── option/opt.py              # Base configuration
├── utils/                     # Losses, training, evaluation, checkpoints, and visualization
├── pretrained/                # Pretrained weights
├── visulization/              # Framework and classification comparison figures
└── result/                    # Experiment configurations, logs, and checkpoints
```

## Environment and Data

Use Python 3.10 or later and install PyTorch and torchvision compatible with your CUDA environment. Install the remaining main dependencies below. The repository does not currently provide a version-locked environment file.

```bash
pip install numpy scipy scikit-learn matplotlib spectral rasterio pillow thop jupyterlab
```

<!-- The training functions call `.cuda()` directly, so training requires a CUDA GPU. The notebooks select physical GPU `1` by default. On a single-GPU machine, change the GPU list in the first cell to `[0]` and set `CUDA_VISIBLE_DEVICES` **before** importing project modules or PyTorch. -->

<!-- The local DINOv3 implementation contains `from dinov3...` imports. Add `models/` to the module search path when launching from the project root to avoid relying on absolute paths from the author's machine:

```bash
cd /home/icclab/Documents/lqw/MoEFI
PYTHONPATH="$PWD/models${PYTHONPATH:+:$PYTHONPATH}" jupyter lab
``` -->

The current dual-modality data pipeline supports the following datasets. Download the data from [Google Drive](https://drive.google.com/drive/folders/1imjiGsfdOm-9G8RXm0HyVYaUV2ty9Ykr?usp=drive_link); exact filenames and MAT variable names are defined in `loadData/data_reader.py`.

| `dataset_name` | Input modalities | Location relative to `args.path_data` |
| --- | --- | --- |
| `Houston_2013` | HSI + LiDAR | `Houston/` |
| `Houston_2018` | HSI + RGB | `Houston/` |
| `Augsburg` | HSI + SAR | `Augsburg/` |
| `Berlin` | HSI + SAR | `Berlin/` |

For the default `Houston_2013` dataset:

```text
DatasetMMF/
└── Houston/
    ├── Houston_HSI_2013.mat   # Variable: Houston; shape: H × W × C
    ├── Houston_LiDAR_2013.mat # Variable: LiDAR; shape: H × W × C_aux
    ├── Houston_GT_2013.mat    # Variable: Houston_GT
    ├── HoustonTRLabel2013.mat # Variable: TRLabel
    └── HoustonTSLabel2013.mat # Variable: TSLabel
```

<!-- Both modalities must be spatially aligned. Label maps must be two-dimensional arrays with matching spatial dimensions, with `0` for background and class indices starting at `1`. Keep the channel dimension in the Houston 2013 LiDAR input. HSI uses per-pixel L2 normalization. The current auxiliary-input preprocessing depends on channel count: Min-Max normalization for one channel, division by 255 for three channels, and per-pixel L2 normalization otherwise. By default, PCA is applied to HSI, followed by symmetric padding for neighborhood patch extraction. -->

The table reflects the active two-modality readers: Houston 2018 currently loads `Houston/Houston2018_rgb.tif`, and Augsburg loads `Augsburg/data_SAR_HR.mat`. LiDAR/DSM alternatives and three-modality readers are also present in the source, but require adapting the current two-input training pipeline.

`data_reader.py` also contains single-modality dataset readers. The current `data_pipe.get_data()` and training entry point require two modalities, so single-modality experiments need additional adaptation.

Prepare pretrained weights separately:

Model weights download: [Google Drive](https://drive.google.com/drive/folders/1r1epLA3HNeOk4BiqxQ81Xu5iIJ9_jM8v?usp=drive_link).

| Backbone | Weight source / file | Location in the current code |
| --- | --- | --- |
| `resNet2` | Default torchvision ResNet18 weights | Downloaded to the torch cache on first construction |
| `vit_dino_s` | `dinov2_vits14_pretrain.pth` | `MoEFI/pretrained/` |
| `origin_dinov2` | `dinov2_vits14_pretrain.pth` | `MoEFI/pretrained/` |
| `origin_dinov3` | `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` | `MoEFI/pretrained/` |

Run the notebooks from the project root so that relative weight paths resolve correctly. The `vit_dino_s` implementation still uses an absolute weight path in `models/vision_transformer_dino.py`; update it if the project is moved.

## Training and Evaluation

The example below uses `resNet2`. The saved `main.ipynb` currently selects `origin_dinov2`; set `args.backbone` explicitly for each experiment.

1. Before training, edit the existing `path_data` and `result_path` defaults in [option/opt.py](option/opt.py) to match your local paths. `path_data` is the dataset root (containing folders such as `Houston/`), and `result_path` is the root directory for experiment outputs. For example:

   ```python
   parser.add_argument('--path_data', type=str, default="/path/to/DatasetMMF")
   parser.add_argument('--result_path', default="/path/to/MoEFI/result")
   ```

   `opt.get_args()` uses `parse_args('')` and currently does not read command-line arguments. The notebook reads these defaults and creates each experiment directory under `args.result_path`.

2. Open `main.ipynb`, load the configuration, set the dataset and backbone in the configuration cell, and call `get_model_config(args)`.

   ```python
   args = opt.get_args()
   args.dataset_name = "Houston_2013"
   args.backbone = "resNet2"
   get_model_config(args)
   args.split_type = "ratio"
   random_seed.set_random_seed(seed=args.seed, deterministic=True)
   ```

3. Run the data loading cells, followed by the cells under `model` and `Training`. By default, 90% of each class in the predefined training mask is used for supervised training, with the remainder used for validation. Final testing uses the predefined test mask.

4. Run the evaluation cell under `Validation` in `main.ipynb` to load `test_loss.pth`, the checkpoint with the lowest validation loss, and produce a test classification report and Kappa score. For standalone evaluation, open `test.ipynb`, update `args.result_dir`, and match the dataset, PCA, backbone, and classification head settings to training. That notebook currently includes construction branches for `resNet2`, `vit_dino_s`, and `MS2CANet`.

5. To generate classification maps, run the cells under “绘图” in `test.ipynb`. `main.ipynb` also provides examples under `Draw`, `Draw loss curve`, and `TSNE` for classification maps, loss curves, and t-SNE plots, respectively. Uncomment the relevant code as needed.

Reference training parameters and backbone settings:

| Parameter | Reference setting |
| --- | --- |
| Dataset / backbone | `Houston_2013` / `resNet2` |
| Random seed | `2304`; the `ratio` sampling function separately fixes its seed to `23` |
| HSI PCA components | `15` |
| Input patch / training crop | ResNet: `13 / 11`; ViT: `6 / 4` |
| Feature dimension | ResNet: `512`; ViT: `384` |
| Batch size / epochs | `64 / 50` |
| Optimizer | AdamW, learning rate `1e-3`, weight decay `1e-3` |
| Learning rate schedule | 5-epoch linear warmup, then StepLR with `step_size=30`, `gamma=0.7` |
| Label smoothing | `0.1` |

`get_model_config()` overrides settings including patch size, crop size, and PCA components. Apply custom values after calling it. `MS2CANet` has model and training branches but is not included in this configuration function, so its settings must be supplied manually.

<!-- For reproducibility, the current contrastive dataset samples all non-background positions in the full GT map, including image patches from the test region, without using their class labels in the contrastive loss. PCA is also fitted on the full scene. Keep this full-scene image access setting consistent when comparing experiments. The `ratio` split preserves the full test mask; check test sampling behavior before using other split modes. -->

<!-- The checkpoint-loading cell under `Load weights` in `main.ipynb` currently loads model parameters only. To continue training, also set `epoch_start = checkpoint['epoch'] + 1`. Restoring the full training state additionally requires restoring the optimizer and scheduler states. -->

## Outputs and Experiment Records

Each training run saves files under `result/<time>-<backbone>_<dataset>/`:

| File | Contents |
| --- | --- |
| `args.json` | Parameter snapshot taken when the experiment directory is created |
| `log.csv` | Per-epoch training losses, loss components, training/validation accuracy, and timing |
| `test_loss.pth` | Checkpoint with the lowest validation loss, including encoder, classification head, projection heads, and optimizer state |
| `model_last.pth` | Model state from the final epoch |
| `log_final.csv` | Per-class test precision, recall, F1, overall accuracy, and Kappa |

<!-- The training log fields `test_loss` and `test_accuracy` refer to the validation set. Recorded training losses are from the final batch of each epoch. CSV files use GBK encoding. `args.json` is written before model construction; check the notebook for parameters changed afterward. -->

<!-- The repository contains the following historical Houston 2013 / ResNet logs. The exact code state for each run was not fully preserved, so these are historical records rather than repeated-run statistics for the current implementation.  -->


OA is the reported accuracy, and AA is macro recall:
| Experiment directory | OA (%) | AA (%) | Kappa |
| --- | ---: | ---: | ---: |
| `08-24-11-12-resNet2_Houston_2013` | 95.01 | 95.84 | 0.9459 |
| `09-19-20-56-resNet2_Houston_2013` | 91.74 | 93.28 | 0.9103 |
| `09-28-20-56-resNet2_Houston_2013` | 95.08 | 95.49 | 0.9467 |

![Houston 2013 scene and classification maps from comparison methods and MoEFI](visulization/H3.png)

*Figure 2. Qualitative comparison on Houston 2013. The left panel shows the reference scene and the selected region. Classification maps are arranged left to right: MDL, MS2CANet, S2ENet, FusAtNet, and CrossHL in the top row; HCTNet, DSHFNet, MIViT, SHNet, and MoEFI in the bottom row. Colors indicate land-cover classes.*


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


