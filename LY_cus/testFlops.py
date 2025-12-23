import yaml
import json
import pandas as pd


import paddle
import paddle.nn as nn
from ppcls.arch.backbone.model_zoo import cswin_transformer
from ppcls.arch.backbone.legendary_models import mobilenet_v3
from ppcls.arch.backbone.model_zoo import mobilevit
from ppcls.arch.backbone.legendary_models import pp_lcnet
from ppcls.arch.backbone.model_zoo import res2net_vd
from ppcls.arch.backbone.legendary_models import resnet
from ppcls.arch.backbone.legendary_models import swin_transformer
# 定义一个列表来存储所有模型
dict_models = {
    "CSWinTransformer_tiny_224": {
        "model": cswin_transformer.CSWinTransformer_tiny_224,
        "input_size": [1, 3, 224, 224]
    },
    "CSWinTransformer_base_224": {
        "model": cswin_transformer.CSWinTransformer_base_224,
        "input_size": [1, 3, 224, 224]
    },
    "CSWinTransformer_large_224": {
        "model": cswin_transformer.CSWinTransformer_large_224,
        "input_size": [1, 3, 224, 224]
    },
    "CSWinTransformer_base_384": {
        "model": cswin_transformer.CSWinTransformer_base_384,
        "input_size": [1, 3, 384, 384]
    },
    "CSWinTransformer_large_384": {
        "model": cswin_transformer.CSWinTransformer_large_384,
        "input_size": [1, 3, 384, 384]
    },
    "MobileNetV3_small_x1_0": {
        "model": mobilenet_v3.MobileNetV3_small_x1_0,
        "input_size": [1, 3, 192, 256]
    },
    "MobileViT_XXS": {
        "model": mobilevit.MobileViT_XXS,
        "input_size": [1, 3, 256, 256]
    },
    "MobileViT_XS": {
        "model": mobilevit.MobileViT_XS,
        "input_size": [1, 3, 256, 256]
    },
    "MobileViT_S": {
        "model": mobilevit.MobileViT_S,
        "input_size": [1, 3, 256, 256]
    },
    "PPLCNet_x1_0": {
        "model": pp_lcnet.PPLCNet_x1_0,
        "input_size": [1, 3, 192, 256]
    },
    "Res2Net200_vd_26w_4s": {
        "model": res2net_vd.Res2Net200_vd_26w_4s,
        "input_size": [1, 3, 192, 256]
    },
    "ResNet34": {
        "model": resnet.ResNet34,
        "input_size": [1, 3, 192, 256]
    },
    "ResNet50": {
        "model": resnet.ResNet50,
        "input_size": [1, 3, 192, 256]
    },
    "ResNet101": {
        "model": resnet.ResNet101,
        "input_size": [1, 3, 192, 256]
    },
    "ResNet152": {
        "model": resnet.ResNet152,
        "input_size": [1, 3, 192, 256]
    },
    "SwinTransformer_tiny_patch4_window7_224": {
        "model": swin_transformer.SwinTransformer_tiny_patch4_window7_224,
        "input_size": [1, 3, 224, 224]
    },
    "SwinTransformer_base_patch4_window7_224": {
        "model": swin_transformer.SwinTransformer_base_patch4_window7_224,
        "input_size": [1, 3, 224, 224]
    },
    "SwinTransformer_large_patch4_window7_224": {
        "model": swin_transformer.SwinTransformer_large_patch4_window7_224,
        "input_size": [1, 3, 224, 224]
    },
    "SwinTransformer_base_patch4_window12_384": {
        "model": swin_transformer.SwinTransformer_base_patch4_window12_384,
        "input_size": [1, 3, 384, 384]
    },
    "SwinTransformer_large_patch4_window12_384": {
        "model": swin_transformer.SwinTransformer_large_patch4_window12_384,
        "input_size": [1, 3, 384, 384]
    }
}

models = [
    cswin_transformer.CSWinTransformer_tiny_224,
    cswin_transformer.CSWinTransformer_base_224,
    cswin_transformer.CSWinTransformer_large_224,
    cswin_transformer.CSWinTransformer_base_384,
    cswin_transformer.CSWinTransformer_large_384,
    mobilenet_v3.MobileNetV3_small_x1_0,
    mobilevit.MobileViT_XXS,
    mobilevit.MobileViT_XS,
    mobilevit.MobileViT_S,
    pp_lcnet.PPLCNet_x1_0,
    res2net_vd.Res2Net200_vd_26w_4s,
    resnet.ResNet34,
    resnet.ResNet50,
    resnet.ResNet101,
    resnet.ResNet152,
    swin_transformer.SwinTransformer_tiny_patch4_window7_224,
    swin_transformer.SwinTransformer_base_patch4_window7_224,
    swin_transformer.SwinTransformer_large_patch4_window7_224,
    swin_transformer.SwinTransformer_base_patch4_window12_384,
    swin_transformer.SwinTransformer_large_patch4_window12_384,
]

def print_flops_adaptive_units(value, unit_prefixes=["", "k", "M", "G", "T"]):
    for prefix in unit_prefixes:
        if abs(value) < 1000:
            break
        value /= 1000
    print(f"{value:.3f} {prefix}FLOPs")
    return value, prefix

def print_params_adaptive_units(value):
    for prefix in ["", "k", "M", "G"]:
        if abs(value) < 1000:
            break
        value /= 1000
    print(f"{value:.3f} {prefix}Params")
    return value, prefix

result_list = []

for model in dict_models:
    model_name = model
    print(f"model_name: {model_name}")
    testNet = dict_models[model_name]["model"](pretrained=False, class_num=40)  # 加载预训练模型可能会影响FLOPs和参数数量
    
    # 计算FLOPs
    FLOPs = paddle.flops(testNet, dict_models[model_name]["input_size"], print_detail=True)  # 计算FLOPs
    flops_value, flops_prefix = print_flops_adaptive_units(FLOPs)

    # 计算参数数量
    params = int(sum(p.numel() for p in testNet.parameters()))
    params_value, params_prefix = print_params_adaptive_units(params)
    
    result_list.append(
        {
            "model_name": model_name,
            "FLOPs": FLOPs,
            "flops_value": flops_value,
            "FLOPs_prefix": flops_prefix,
            "params": params,
            "params_value": params_value,
            "params_prefix": params_prefix
        }
    )

df = pd.DataFrame(result_list)
df.to_csv('LY_cus/statis/model_flops_params.csv', index=False, header=True)
