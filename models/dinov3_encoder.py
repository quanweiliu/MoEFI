# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.init
import torch.nn as nn
from torch import Tensor, nn
import torch.nn.functional as F

import sys
sys.path.append("/home/icclab/Documents/lqw/AML/models")

# from dinov3.layers import LayerScale, Mlp, PatchEmbed, RMSNorm, RopePositionEmbedding, SelfAttentionBlock, SwiGLUFFN
# from dinov3.utils import named_apply

from .dinov3.layers import LayerScale, Mlp, PatchEmbed, RMSNorm, RopePositionEmbedding, SelfAttentionBlock, SwiGLUFFN
from .dinov3.utils import named_apply

logger = logging.getLogger("dinov3")

ffn_layer_dict = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}

norm_layer_dict = {
    "layernorm": partial(nn.LayerNorm, eps=1e-6),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-5),
    "rmsnorm": RMSNorm,
}

dtype_dict = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def init_weights_vit(module: nn.Module, name: str = ""):
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, LayerScale):
        module.reset_parameters()
    if isinstance(module, PatchEmbed):
        module.reset_parameters()
    if isinstance(module, RMSNorm):
        module.reset_parameters()


class DinoVisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: float | None = None,
        pos_embed_rope_max_period: float | None = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: float | None = None,
        pos_embed_rope_jitter_coords: float | None = None,
        pos_embed_rope_rescale_coords: float = 2,
        pos_embed_rope_dtype: str = "fp32",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: float = 1.0e-05,
        norm_layer: str = "layernormbf16",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 4,
        mask_k_bias: bool = True,
        untie_cls_and_patch_norms: bool = False,
        untie_global_and_local_cls_norm: bool = False,
        device: Any | None = None,
        **ignored_kwargs,
    ):
        # n_storage_tokens: int = 4,   # 这类 token 在一些 ViT 工作里也叫 register tokens
        # 给模型一个“额外的全局信息缓存区”， 让 patch tokens 不必承担所有全局聚合压力，
        # 降低 cls token 过载，有时能提高泛化、稳定性（尤其是自监督）
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        norm_layer_cls = norm_layer_dict[norm_layer]

        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )

        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(torch.empty(1, n_storage_tokens, embed_dim, device=device))
        logger.info(f"using base={pos_embed_rope_base} for rope new")
        logger.info(f"using min_period={pos_embed_rope_min_period} for rope new")
        logger.info(f"using max_period={pos_embed_rope_max_period} for rope new")
        logger.info(f"using normalize_coords={pos_embed_rope_normalize_coords} for rope new")
        logger.info(f"using shift_coords={pos_embed_rope_shift_coords} for rope new")
        logger.info(f"using rescale_coords={pos_embed_rope_rescale_coords} for rope new")
        logger.info(f"using jitter_coords={pos_embed_rope_jitter_coords} for rope new")
        logger.info(f"using dtype={pos_embed_rope_dtype} for rope new")
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=dtype_dict[pos_embed_rope_dtype],
            device=device,
        )
        logger.info(f"using {ffn_layer} layer as FFN")
        ffn_layer_cls = ffn_layer_dict[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        blocks_list = [
            SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio_sequence[i],
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=drop_path_rate,
                norm_layer=norm_layer_cls,
                act_layer=nn.GELU,
                ffn_layer=ffn_layer_cls,
                init_values=layerscale_init,
                mask_k_bias=mask_k_bias,
                device=device,
            )
            for i in range(depth)
        ]

        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)

        # This norm is applied to everything, or when untying, to patch and mask tokens.
        self.norm = norm_layer_cls(embed_dim)

        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        if untie_cls_and_patch_norms:
            # When untying, this norm is applied to CLS tokens and registers.
            self.cls_norm = norm_layer_cls(embed_dim)
        else:
            self.cls_norm = None

        self.untie_global_and_local_cls_norm = untie_global_and_local_cls_norm
        if untie_global_and_local_cls_norm:
            # When untying, this norm is applied to local CLS tokens and registers.
            # This norm is never used during eval.
            self.local_cls_norm = norm_layer_cls(embed_dim)
        else:
            self.local_cls_norm = None
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

    def init_weights(self):
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        named_apply(init_weights_vit, self)

    def prepare_tokens_with_masks(self, x: Tensor, masks=None) -> Tuple[Tensor, Tuple[int]]:
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)

        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens
        else:
            storage_tokens = torch.empty(
                1,
                0,
                cls_token.shape[-1],
                dtype=cls_token.dtype,
                device=cls_token.device,
            )

        x = torch.cat(
            [
                cls_token.expand(B, -1, -1),
                storage_tokens.expand(B, -1, -1),
                x,
            ],
            dim=1,
        )

        return x, (H, W)

    def forward_features_list(self, x_list: List[Tensor], masks_list: List[Tensor]) -> List[Dict[str, Tensor]]:
        x = []
        rope = []
        for t_x, t_masks in zip(x_list, masks_list):
            t2_x, hw_tuple = self.prepare_tokens_with_masks(t_x, t_masks)
            x.append(t2_x)
            rope.append(hw_tuple)
        for _, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = [self.rope_embed(H=H, W=W) for H, W in rope]
            else:
                rope_sincos = [None for r in rope]
            x = blk(x, rope_sincos)
        all_x = x
        output = []
        for idx, (x, masks) in enumerate(zip(all_x, masks_list)):
            if self.untie_cls_and_patch_norms or self.untie_global_and_local_cls_norm:
                if self.untie_global_and_local_cls_norm and self.training and idx == 1:
                    # Assume second entry of list corresponds to local crops.
                    # We only ever apply this during training.
                    x_norm_cls_reg = self.local_cls_norm(x[:, : self.n_storage_tokens + 1])
                elif self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(x[:, : self.n_storage_tokens + 1])
                else:
                    x_norm_cls_reg = self.norm(x[:, : self.n_storage_tokens + 1])
                x_norm_patch = self.norm(x[:, self.n_storage_tokens + 1 :])
            else:
                x_norm = self.norm(x)
                x_norm_cls_reg = x_norm[:, : self.n_storage_tokens + 1]
                x_norm_patch = x_norm[:, self.n_storage_tokens + 1 :]
            output.append(
                {
                    "x_norm_clstoken": x_norm_cls_reg[:, 0],
                    "x_storage_tokens": x_norm_cls_reg[:, 1:],
                    "x_norm_patchtokens": x_norm_patch,
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return output

    def forward_features(self, x: Tensor | List[Tensor], masks: Optional[Tensor] = None) -> List[Dict[str, Tensor]]:
        if isinstance(x, torch.Tensor):
            return self.forward_features_list([x], [masks])[0]
        else:
            return self.forward_features_list(x, masks)

    def _get_intermediate_layers_not_chunked(self, x: Tensor, n: int = 1) -> List[Tensor]:
        # 把指定层的原始 token 输出抓出来”的底层函数
        x, (H, W) = self.prepare_tokens_with_masks(x)
        # If n is an int, take the n last blocks. If it's a list, take them
        output, total_block_len = [], len(self.blocks)
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        for i, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = self.rope_embed(H=H, W=W)
            else:
                rope_sincos = None
            x = blk(x, rope_sincos)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        *,
        n: Union[int, Sequence] = 1,  # Layers or n last layers to take
        reshape: bool = False,
        return_class_token: bool = False,
        return_extra_tokens: bool = False,
        norm: bool = True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        # 获取中间输出的对外接口
        outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs_normed = []
            for out in outputs:
                if self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(out[:, : self.n_storage_tokens + 1])
                    x_norm_patch = self.norm(out[:, self.n_storage_tokens + 1 :])
                    outputs_normed.append(torch.cat((x_norm_cls_reg, x_norm_patch), dim=1))
                else:
                    outputs_normed.append(self.norm(out))
            outputs = outputs_normed
        class_tokens = [out[:, 0] for out in outputs]
        extra_tokens = [out[:, 1 : self.n_storage_tokens + 1] for out in outputs]
        outputs = [out[:, self.n_storage_tokens + 1 :] for out in outputs]
        if reshape:
            B, _, h, w = x.shape
            outputs = [
                out.reshape(B, h // self.patch_size, w // self.patch_size, -1).permute(0, 3, 1, 2).contiguous()
                for out in outputs
            ]
        if not return_class_token and not return_extra_tokens:
            return tuple(outputs)
        elif return_class_token and not return_extra_tokens:
            return tuple(zip(outputs, class_tokens))
        elif not return_class_token and return_extra_tokens:
            return tuple(zip(outputs, extra_tokens))
        elif return_class_token and return_extra_tokens:
            return tuple(zip(outputs, class_tokens, extra_tokens))

    def forward(self, *args, is_training: bool = False, **kwargs) -> List[Dict[str, Tensor]] | Tensor:
        ret = self.forward_features(*args, **kwargs)
        if is_training:
            return ret
        else:
            return self.head(ret["x_prenorm"])
            return self.head(ret["x_norm_clstoken"])


# def dino_v3_small(bands1, bands2=None, n_classes=2, classification="Multi", patch_size=16, **kwargs):
#     model = DinoVisionTransformer(
#         patch_size=patch_size,
#         in_chans=bands1,
#         embed_dim=384,
#         depth=12,
#         num_heads=6,
#         ffn_ratio=4,
#         **kwargs,
#     )
    
#     load_transformer(model, "/home/icclab/Documents/lqw/AML/pretrained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
#     return model


# def dino_v3_base(bands1, bands2=None, n_classes=2, classification="Multi", patch_size=16, **kwargs):
#     model = DinoVisionTransformer(
#         patch_size=patch_size,
#         in_chans=bands1,
#         embed_dim=768,
#         depth=12,
#         num_heads=12,
#         ffn_ratio=4,
#         **kwargs,
#     )
    
#     load_transformer(model, "/home/icclab/Documents/lqw/Multimodal_Segmentation/Downstream-Dinov2/pretrained/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
#     return model


# def dino_v3_large(bands1, bands2=None, n_classes=2, classification="Multi", patch_size=16, **kwargs):
#     model = DinoVisionTransformer(
#         patch_size=patch_size,
#         in_chans=bands1,
#         embed_dim=1024,
#         depth=24,
#         num_heads=16,
#         ffn_ratio=4,
#         **kwargs,
#     )
    
#     load_transformer(model, "/home/icclab/Documents/lqw/Multimodal_Segmentation/Downstream-Dinov2/pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
#     return model


# def vit_so400m(patch_size=16, **kwargs):
#     model = DinoVisionTransformer(
#         patch_size=patch_size,
#         embed_dim=1152,
#         depth=27,
#         num_heads=18,
#         ffn_ratio=3.777777778,
#         **kwargs,
#     )
#     return model


# def vit_huge2(patch_size=16, **kwargs):
#     model = DinoVisionTransformer(
#         patch_size=patch_size,
#         embed_dim=1280,
#         depth=32,
#         num_heads=20,
#         ffn_ratio=4,
#         **kwargs,
#     )
#     return model


# def vit_giant2(patch_size=16, **kwargs):
#     """
#     Close to ViT-giant, with embed-dim 1536 and 24 heads => embed-dim per head 64
#     """
#     model = DinoVisionTransformer(
#         patch_size=patch_size,
#         embed_dim=1536,
#         depth=40,
#         num_heads=24,
#         ffn_ratio=4,
#         **kwargs,
#     )
#     return model


# def vit_7b(patch_size=16, **kwargs):
#     model = DinoVisionTransformer(
#         patch_size=patch_size,
#         embed_dim=4096,
#         depth=40,
#         num_heads=32,
#         ffn_ratio=3,
#         **kwargs,
#     )
#     return model


def load_transformer(model, pretrained_path):
    state_dict = torch.load(pretrained_path, map_location="cpu", weights_only=True)
    if "model" in state_dict:
        state_dict = state_dict["model"]

    # 关键：跳过 patch_embed。
    # 预训练是 in_chans=3 / patch_size=16，而这里是 in_chans=15 / patch_size=2，
    # proj.weight 形状对不上；其余 12 个 block、norm、token 全部照常加载。
    # DINOv3 用的是 RoPE（无参数位置编码），所以没有任何 pos_embed 需要处理。
    state_dict = {
        k: v for k, v in state_dict.items()
        if not k.startswith("patch_embed")
    }

    msg = model.load_state_dict(state_dict, strict=False)
    # 只关注除了 patch_embed 之外的缺失键，避免刷屏
    missing = [k for k in msg.missing_keys if not k.startswith("patch_embed")]
    print("✅ Transformer weights loaded (patch_embed skipped, random init).")
    print("   missing (except patch_embed):", missing)
    print("   unexpected:", msg.unexpected_keys)


dino_backbones = {
    'dinov3_s':{
        'name':'dinov3_vits16',
        'embedding_size':384,
        'patch_size':16
    },
    'dinov3_b':{
        'name':'dinov3_vitb16',
        'embedding_size':768,
        'patch_size':16
    },
    'dinov3_l':{
        'name':'dinov3_vitl16',
        'embedding_size':1024,
        'patch_size':16
    },
    'dinov3_g':{
        'name':'dinov3_vit7b16',
        'embedding_size':1536,
        'patch_size':16
    },
}


class Vit_base(nn.Module):
    def __init__(self, channell, channel2, img_size=6, patch_size=2, selected_layers=[0,1,2,3,4,5,6,7,8,9,10,11], **kwargs):
        super(Vit_base, self).__init__()
        
        self.model1 = DinoVisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=channell,
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=4,
        **kwargs,
    )
        
        self.model2 = DinoVisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=channel2,
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=4,
        **kwargs,
    )
        # adjust along the input image size
        # self.SpMoE = ModalitySpecificMoE_ViT(10)

        # load_selected_blocks(self.model1, "pretrained/dinov2_vits14_pretrain.pth", selected_layers=selected_layers)
        # load_selected_blocks(self.model2, "pretrained/dinov2_vits14_pretrain.pth", selected_layers=selected_layers)
        load_transformer(self.model1, "pretrained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
        load_transformer(self.model2, "pretrained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")

    def get_visulization(self, x, y):
        x1 = self.model1(x)
        y1 = self.model2(y)
        # print(x1.shape, y1.shape)  # 2, 37, 384
        center = x1 + y1

        return x1, y1, center
    

    def forward(self, x, y):
        x1 = self.model1(x)
        y1 = self.model2(y)
        # print(x1.shape, y1.shape)  # 2, 37, 384

        center = x1 + y1
        # center = self.SpMoE(x1, y1)   
        # print(x1.shape, y1.shape, center.shape)

        xoutput = x1[:, 0]
        youtput = y1[:, 0]
        output = center[:, 0]

        return xoutput, youtput, output



# class conv_head(nn.Module):
#     def __init__(self, embedding_size=384, num_classes=5):
#         super(conv_head, self).__init__()
#         self.segmentation_conv = nn.Sequential(
#             nn.Upsample(scale_factor=2),
#             nn.Conv2d(embedding_size, 64, (3,3), padding=(1,1)),
#             nn.Upsample(scale_factor=2),
#             nn.Conv2d(64, num_classes, (3,3), padding=(1,1)),
#         )

#     def forward(self, x):
#         x = self.segmentation_conv(x)
#         # x = torch.sigmoid(x)
#         return x

# class LinearClassifier(nn.Module):
#     def __init__(self, embedding_size = 384, num_classes = 5):
#         super(LinearClassifier, self).__init__()
#         self.segmentation_conv = nn.Sequential(
#             nn.Conv2d(embedding_size, num_classes, (1,1), padding=(1,1)),
#         )

#     def forward(self, x):
#         x = self.segmentation_conv(x)
#         # x = torch.sigmoid(x)
#         return x


# class dinov3_2_freeze_single(nn.Module):
#     def __init__(self, bands1, bands2=None, n_classes=2, classification="Multi", backbone='dinov3_s', head='conv', backbones=dino_backbones):
#         super(dinov3_2_freeze_single, self).__init__()
#         self.backbones = backbones
#         if backbone == "dinov3_s":
#             self.backbone = dino_v3_small(bands1, bands2=None, n_classes=n_classes, classification="Multi")
#         elif backbone == "dinov3_b":
#             self.backbone = dino_v3_base(bands1, bands2=None, n_classes=n_classes, classification="Multi")
#         elif backbone == "dinov3_l":
#             self.backbone = dino_v3_large(bands1, bands2=None, n_classes=n_classes, classification="Multi")
        
#         # self.backbone.eval()
#         # for param in self.backbone.parameters():
#         #     param.requires_grad = False

#         self.num_classes =  n_classes # add a class for background if needed
#         self.embedding_size = self.backbones[backbone]['embedding_size']
#         self.patch_size = self.backbones[backbone]['patch_size']

#         # self.head = conv_head(self.embedding_size*2, self.num_classes)
#         self.head = conv_head(self.embedding_size, self.num_classes)
#         # self.head = LinearClassifier(self.embedding_size, self.num_classes)
#         self.classification = classification

#     def forward(self, x):
#         batch_size = x.shape[0]
#         H, W = x.shape[2], x.shape[3]
#         mask_dim = (x.shape[2] / self.patch_size, x.shape[3] / self.patch_size) 

#         with torch.no_grad():
#             x = self.backbone.forward_features(x)['x_norm_patchtokens'].permute(0,2,1)
#             x = x.reshape(batch_size, self.embedding_size, \
#                           int(mask_dim[0]), int(mask_dim[1]))
#         x = self.head(x)

#         upsampled_logits = F.interpolate(
#             x, 
#             size=(H, W), 
#             mode='bilinear', 
#             align_corners=False
#         )

#         if self.classification == "Multi":
#             return upsampled_logits
#         elif self.classification == "Binary":
#             return F.sigmoid(upsampled_logits)
#         # return upsampled_logits



if __name__ == "__main__":
    img_size = 6
    x = torch.randn(2, 15, img_size, img_size).cuda()  # batch size=2
    y = torch.randn(2, 1, img_size, img_size).cuda()  # batch size=2
    model = Vit_base(channell=15, channel2=1, img_size=img_size).cuda()
    output1, outpu2, output3 = model(x, y)
    print("output shape:", output1.shape, outpu2.shape, output3.shape)  # [2, 37, 384] from cls



# if __name__ == "__main__":
#     img_size = 256
#     input = torch.randn(4, 3, img_size, img_size).cuda()
#     model = dino_v3_small(bands1=3, bands2=None, n_classes=6, classification="Multi", patch_size=16).cuda()
#     # model = dino_v3_base(bands1=3, bands2=None, n_classes=6, classification="Multi", patch_size=16).cuda()
#     # model = dino_v3_large(bands1=3, bands2=None, n_classes=6, classification="Multi", patch_size=16).cuda()

#     # model = dinov3_2_freeze_single(bands1=1, bands2=None, n_classes=6, classification="Multi", backbone='dinov3_s').cuda()
#     # model = dinov3_2_freeze_single(bands1=3, bands2=None, n_classes=6, classification="Multi", backbone='dinov3_b').cuda()
#     # model = dinov3_2_freeze_single(bands1=3, bands2=None, n_classes=6, classification="Multi", backbone='dinov3_l').cuda()
    
#     output = model(input)
#     print("Output shape:", output.shape)
#     itermediate_out = model.get_intermediate_layers(input, n=4, reshape=True)
#     print("Intermediate output shapes:", [feat.shape for feat in itermediate_out])

#     # patch_size = 16
#     # bands1 = 3
#     # model = DinoVisionTransformer(
#     #     patch_size=patch_size,
#     #     in_chans=bands1,
#     #     embed_dim=384,
#     #     depth=12,
#     #     num_heads=6,
#     #     ffn_ratio=4,
#     # )

#     # for i, block in enumerate(model.blocks):
#     #     print(f"Block {i}:")
#     #     print("attn.q:", block.attn.qkv)
#         # print("attn.q:", block.attn.q)
#         # print("attn.v:", block.attn.v)

#     # print("model", model.blocks)
