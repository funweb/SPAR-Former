from PIL import Image
import argparse

import os

import paddle
import paddle.vision.transforms as T
from paddle.vision.models import mobilenet_v2

from paddle import fluid

from LY_cus.tools.cam import EigenCAM
# from tools.cam import EigenCAM

from PIL import Image
import paddle
import numpy as np
import cv2
import matplotlib.pyplot as plt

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
        "input_size": [224, 224],
        "visual_layer": "norm",
    },
    "CSWinTransformer_base_224": {
        "model": cswin_transformer.CSWinTransformer_base_224,
        "input_size": [224, 224],
        "visual_layer": "norm",
    },
    "CSWinTransformer_large_224": {
        "model": cswin_transformer.CSWinTransformer_large_224,
        "input_size": [224, 224],
        "visual_layer": "stages.3",  # ['patch_embedding', 'stages', 'norm', 'head']
    },
    "CSWinTransformer_base_384": {
        "model": cswin_transformer.CSWinTransformer_base_384,
        "input_size": [384, 384],
        "visual_layer": "norm",
    },
    "CSWinTransformer_large_384": {
        "model": cswin_transformer.CSWinTransformer_large_384,
        "input_size": [384, 384],
        "visual_layer": "norm",
    },
    "MobileNetV3_small_x1_0": {
        "model": mobilenet_v3.MobileNetV3_small_x1_0,
        "input_size": [192, 256],
        "visual_layer": "norm",
    },
    "MobileViT_XXS": {
        "model": mobilevit.MobileViT_XXS,
        "input_size": [256, 256],
        # ['conv3x3', 'mv2_block_1', 'mv2_block_2', 'mv2_block_3', 'mv2_block_4', 'mv2_block_5', 'mvit_block_1', 'mv2_block_6', 'mvit_block_2', 'mv2_block_7', 'mvit_block_3', 'conv1x1', 'pool', 'dropout', 'linear']
        "visual_layer": "mvit_block_3",  # conv1x1  # mvit_block_3.conv4.act
    },
    "MobileViT_XS": {
        "model": mobilevit.MobileViT_XS,
        "input_size": [256, 256],
        "visual_layer": "mvit_block_3.conv4.act",
    },
    "MobileViT_S": {
        "model": mobilevit.MobileViT_S,
        "input_size": [256, 256],
        "visual_layer": "mvit_block_3.conv4.act",
    },
    "PPLCNet_x1_0": {
        "model": pp_lcnet.PPLCNet_x1_0,
        "input_size": [192, 256],
        "visual_layer": "blocks6",  # ['conv1', 'blocks2', 'blocks3', 'blocks4', 'blocks5', 'blocks6', 'avg_pool', 'last_conv', 'hardswish', 'dropout', 'flatten', 'fc']
    },
    "Res2Net200_vd_26w_4s": {
        "model": res2net_vd.Res2Net200_vd_26w_4s,
        "input_size": [192, 256],
        # ['conv1_1', 'conv1_2', 'conv1_3', 'pool2d_max', 
        # 'bb_0_0', 'bb_0_1', 'bb_0_2', 'bb_1_0', 'bb_1_1', 'bb_1_2', 'bb_1_3', 'bb_1_4', 'bb_1_5', 'bb_1_6', 'bb_1_7', 'bb_1_8', 'bb_1_9', 'bb_1_10', 'bb_1_11', 
        # 'bb_2_0', 'bb_2_1', 'bb_2_2', 'bb_2_3', 'bb_2_4', 'bb_2_5', 'bb_2_6', 'bb_2_7', 'bb_2_8', 'bb_2_9', 'bb_2_10', 'bb_2_11', 'bb_2_12', 'bb_2_13', 'bb_2_14', 'bb_2_15', 'bb_2_16', 'bb_2_17', 'bb_2_18', 'bb_2_19', 'bb_2_20', 'bb_2_21', 'bb_2_22', 'bb_2_23', 'bb_2_24', 'bb_2_25', 'bb_2_26', 'bb_2_27', 'bb_2_28', 'bb_2_29', 'bb_2_30', 'bb_2_31', 'bb_2_32', 'bb_2_33', 'bb_2_34', 'bb_2_35', 'bb_2_36', 'bb_2_37', 'bb_2_38', 'bb_2_39', 'bb_2_40', 'bb_2_41', 'bb_2_42', 'bb_2_43', 'bb_2_44', 'bb_2_45', 'bb_2_46', 'bb_2_47', 
        # 'bb_3_0', 'bb_3_1', 'bb_3_2', 'pool2d_avg', 'out']
        "visual_layer": "bb_3_2",
    },
    "ResNet34": {
        "model": resnet.ResNet34,
        "input_size": [192, 256],
        "visual_layer": "blocks",
    },
    "ResNet50": {
        "model": resnet.ResNet50,
        "input_size": [192, 256],
        "visual_layer": "blocks",  # ['stem', 'max_pool', 'blocks', 'avg_pool', 'flatten', 'fc']
    },
    "ResNet101": {
        "model": resnet.ResNet101,
        "input_size": [192, 256],
        "visual_layer": "blocks",  # ['stem', 'max_pool', 'blocks', 'avg_pool', 'flatten', 'fc']
    },
    "ResNet152": {
        "model": resnet.ResNet152,
        "input_size": [192, 256],
        "visual_layer": "blocks",  # ['stem', 'max_pool', 'blocks', 'avg_pool', 'flatten', 'fc']
    },
    "SwinTransformer_tiny_patch4_window7_224": {
        "model": swin_transformer.SwinTransformer_tiny_patch4_window7_224,
        "input_size": [224, 224],
        "visual_layer": "norm",  # ['patch_embed', 'pos_drop', 'layers', 'norm', 'avgpool', 'head']
    },
    "SwinTransformer_base_patch4_window7_224": {
        "model": swin_transformer.SwinTransformer_base_patch4_window7_224,
        "input_size": [224, 224],
        "visual_layer": "norm",  # ['patch_embed', 'pos_drop', 'layers', 'norm', 'avgpool', 'head']
    },
    "SwinTransformer_large_patch4_window7_224": {
        "model": swin_transformer.SwinTransformer_large_patch4_window7_224,
        "input_size": [224, 224],
        "visual_layer": "norm",  # ['patch_embed', 'pos_drop', 'layers', 'norm', 'avgpool', 'head']
    },
    "SwinTransformer_base_patch4_window12_384": {
        "model": swin_transformer.SwinTransformer_base_patch4_window12_384,
        "input_size": [384, 384],
        "visual_layer": "norm",  # ['patch_embed', 'pos_drop', 'layers', 'norm', 'avgpool', 'head']
    },
    "SwinTransformer_large_patch4_window12_384": {
        "model": swin_transformer.SwinTransformer_large_patch4_window12_384,
        "input_size": [384, 384],
        "visual_layer": "norm",  # ['patch_embed', 'pos_drop', 'layers', 'norm', 'avgpool', 'head']
    }
}

def main(model, model_name, dataset_name, img_input_path, img_output_dir, visual_layer, img_size, use_gpu=True):

    preprocess = T.Compose(
        [
            T.Resize(img_size),  # 将图像的尺寸调整为256像素。
            T.CenterCrop(img_size),  # 从调整后的图像（256x256）中剪切出中心的一部分（224x224）。
            T.ToTensor(),  # 将PIL图像或NumPy ndarray转换为torch.Tensor，并且将图像的PIL Mode或NumPy dtype将为torch.float32。
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # 对图像的每个颜色通道进行标准化，使用给定的均值和标准差。这些值是针对ImageNet数据集的RGB通道的均值和标准差。标准化是许多图像处理和机器学习任务中的常见步骤，它可以帮助模型更好地理解输入数据。
        ]
    )
    
    model_path = os.path.join(f"./output_brief/{dataset_name}/{model_name}/epoch_60.pdparams")
    print(f"model_path: {model_path}!")
    if not os.path.exists(model_path):
        print(f"model_path: {model_path} not exists!")
        return
    model_state_dict = paddle.load(model_path)
    # model = swin_transformer.SwinTransformer_tiny_patch4_window7_224(pretrained=False, class_num=40)
    model.set_state_dict(model_state_dict, use_structured_name=True)

    paddle.set_device('gpu:0') if use_gpu else paddle.set_device('cpu')
    model.eval()

    # cam_obj = EigenCAM(model, arg.d, preprocess, arg.layer)  # 'features.18.0'
    # features.18.0
    # blocks5.5: PPLNet
    # norm: swin transformer
    cam_obj = EigenCAM(model, use_gpu, preprocess, visual_layer)  # 
    
    # img_name = "PA100k/data/096094.jpg"

    print("layer Name to plot heatmap:", cam_obj.layer_name)
    print("img:", img_input_path)

    img = Image.open(img_input_path).convert("RGB")
    # output is torch Tensor, overlay is ndarray
    output, overlay = cam_obj.get_heatmap(img)
    print("\nPredict label:", output.max(1).item())

    # Image.fromarray(overlay).show()  # wsl 中执行后 VSCode 无法显示或者卡死
    plt.imshow(overlay)
    plt.show()
    print(f"superimposed_img: {overlay.shape}")
    
    if not os.path.exists(img_output_dir):
        os.makedirs(img_output_dir)
        
    img_outpput_path = os.path.join(img_output_dir, os.path.basename(img_input_path))
    cv2.imwrite(img_outpput_path, overlay)  # 将图像保存到硬盘
    print(f"img_outpput_path: {img_outpput_path}")


"""
use:
    python show.py -d cpu -img assets/n01669191_46.JPEG -layer features.18.0
    
    # model path is a file including weight and architecture.
    python show.py -d cpu -img assets/n01669191_46.JPEG -layer {layer name} -m {your model path}
"""
if __name__ == "__main__":
    img_input_dir = "./deploy/images/PULC/person_attribute"
    
    img_list = os.listdir(img_input_dir)
    for img_name in img_list:
        for dict_models_key in dict_models:
            if dict_models_key != "CSWinTransformer_large_224":
                continue
            fluid.dygraph.disable_dygraph()  # 防止动态图模式下变量名称一样导致的问题。https://github.com/PaddlePaddle/Paddle/issues/30856
            fluid.dygraph.enable_dygraph()
            
            model_name = dict_models_key
            model = dict_models[dict_models_key]["model"](pretrained=False, class_num=40)
            input_size = dict_models[dict_models_key]["input_size"]
            visual_layer = dict_models[dict_models_key]["visual_layer"]
            
            
            # model_name = "PPLCNet_x1_0"
            # model = pp_lcnet.PPLCNet_x1_0(pretrained=False, class_num=40)
            # visual_layer = "blocks5.5"

            # model_name = "SwinTransformer_tiny_patch4_window7_224"
            # model = swin_transformer.SwinTransformer_tiny_patch4_window7_224(pretrained=False, class_num=40)
            # visual_layer = "norm"
            
            dataset_name = "Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MAA"
            # dataset_name = "Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MLL"
            # dataset_name = "Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-None"
            # img_name = "0802_c4s4_030685_01.jpg"
            
            img_input_path = os.path.join(img_input_dir, img_name)
            if os.path.isdir(img_input_path):
                print(f"img_input_path: {img_input_path} is a directory!")
                continue
            img_output_dir = f"./LY_cus/visual_CAM/{dataset_name}/{model_name}/{visual_layer}"
            
            main(model, model_name, dataset_name, img_input_path, img_output_dir, visual_layer, input_size, use_gpu=True)
