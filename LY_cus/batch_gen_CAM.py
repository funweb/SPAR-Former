import os
import paddle
from draw_features import Res2Net_vd
from draw_CAM import draw_CAM

import pandas as pd


import paddle
import paddle.nn as nn
from LY_cus.backbone_cus import cswin_transformer
from LY_cus.backbone_cus import mobilenet_v3
from LY_cus.backbone_cus import mobilevit
from LY_cus.backbone_cus import pp_lcnet
from LY_cus.backbone_cus import res2net_vd
from LY_cus.backbone_cus import resnet
from LY_cus.backbone_cus import swin_transformer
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


for model in dict_models:
    model_name = model
    print(f"model_name: {model_name}")
    model_name = "PPLCNet_x1_0"
    model_name = "SwinTransformer_tiny_patch4_window7_224"
    model_re2 = dict_models[model_name]["model"](pretrained=False, class_num=40)
    
    # model_re2 = Res2Net50_vd_26w_4s(class_dim=4)
    # /home/musk/project/code/Paddle_attribute/PaddleClas/output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MLL/PPLCNet_x1_0
    # Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MLL
    dataset_name = "Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MLL"
    model_path = os.path.join(f"./output/{dataset_name}/{model_name}/epoch_60.pdparams")
    modelre2_state_dict = paddle.load(model_path)
    model_re2.set_state_dict(modelre2_state_dict, use_structured_name=True)
    use_gpu = True

    paddle.set_device('gpu:0') if use_gpu else paddle.set_device('cpu')

    model_re2.eval()


    img_name = "061142.jpg"
    

    img_input_dir = "../upar_challenge/data/PA100k/data"
    img_imput_path = os.path.join(img_input_dir, img_name)
    img_output_dir = "./LY_cus"
    print(os.getcwd())
    img_out_path = os.path.join(img_output_dir, os.path.basename(img_name))
    draw_CAM(model_re2, img_imput_path, img_out_path, transform=None, visual_heatmap=True)
