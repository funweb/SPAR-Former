from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import os
import sys

from ppcls.utils import config
from ppcls.engine.engine import Engine
from paddle import fluid

from easydict import EasyDict as edict
import copy


dataset_name_list = ["Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2", 
                        "Train_Market1501_test_PA100k_PETA_RAP2", 
                        "Train_PA100k_test_Market1501_PETA_RAP2", 
                        "Train_PETA_test_Market1501_PA100k_RAP2", 
                        "Train_RAP2_test_Market1501_PETA_PA100k",
                        "Train_Market1501_PA100k_PETA_test_RAP2", 
                        "Train_Market1501_PA100k_RAP2_test_PETA", 
                        "Train_Market1501_PETA_RAP2_test_PA100k", 
                        "Train_PA100k_PETA_RAP2_test_Market1501",]


def main(current_dataset_label_name, current_method, method_config, default_args):
    dataset_label_dir = f"../upar_challenge/data/UPAR_dataset"
    train_cls_label_path = os.path.join(dataset_label_dir, current_dataset_label_name+'_trainval.txt')
    val_cls_label_path = os.path.join(dataset_label_dir, current_dataset_label_name+'_test.txt')
    
    with open(train_cls_label_path, "r") as f:
        lines = f.readlines()
        train_lines = len(lines)
    with open(val_cls_label_path, "r") as f:
        lines = f.readlines()
        val_lines = len(lines)
    
    total_lines = train_lines + val_lines
    print(f"dataset name: {current_dataset_label_name}, train_lines: {train_lines}, val_lines: {val_lines}, total_lines: {total_lines}")
        
    args = copy.deepcopy(edict(default_args))
    args.override = args.override+[f"Arch.name={current_method}", 
                     f"DataLoader.Train.sampler.batch_size={method_config['batch_size']}",
                     f"DataLoader.Eval.sampler.batch_size={method_config['batch_size']}",
                     f"Global.epochs={method_config['epoch']}", 
                     f"Global.output_dir=./output/{current_dataset_label_name}-{method_config['cusFlag']}",
                     f"Global.save_interval={max(1, method_config['epoch'] // 2)}",  # 训练期间一共保存2次
                     f"Global.eval_interval={max(1, method_config['epoch'] // 10)}", # 训练期间一共评估10次
                     f"Global.print_batch_step={max(1, train_lines // method_config['batch_size'] // 5)}",  # 训练期间每个 epoch 一共打印5次
                     f"Arch.pretrained={method_config['pretrained'] if 'pretrained' in method_config.keys() else False}",
                     f"Global.checkpoints={method_config['checkpoints'] if 'checkpoints' in method_config.keys() else None}",
                     f"Global.pretrained_model={method_config['pretrained_model'] if 'pretrained_model' in method_config.keys() else None}",
                     f"DataLoader.Train.dataset.cls_label_path={train_cls_label_path}",
                     f"DataLoader.Eval.dataset.cls_label_path={val_cls_label_path}",
                ]
    
    print(f"LY_cus: args: {args}")
    config_V = config.get_config(args.config, overrides=args.override, show=False)
    config_V.profiler_options = args.profiler_options
    engine = Engine(config_V, mode="train")
    engine.train()
    fluid.dygraph.disable_dygraph()  # 防止动态图模式下变量名称一样导致的问题。https://github.com/PaddlePaddle/Paddle/issues/30856
    fluid.dygraph.enable_dygraph()

    


if __name__ == "__main__":
    default_args = {
    "config": "./ppcls/configs/PULC/person_attribute/ConvNeXt-LY_UPAR.yaml",
    "override": [],  # ['Global.pretrained_model=output/UPAR/ResNet200_vd/best_model']
    "profiler_options": None
    }
    default_dataset_label_name = "Train_Market1501_test_PA100k_PETA_RAP2"
    
    dict_cus = {
        "ConvNeXt_tiny_BS": 64,
        "ConvNeXt_tiny_epoch": 1,
    }

    # https://codeup.aliyun.com/5f9d76805dbd287006142bb1/DL/paddle/PaddleClas/blob/release/2.5/docs/zh_CN/models/ImageNet1k/MobileViT.md
    # https://codeup.aliyun.com/5f9d76805dbd287006142bb1/DL/paddle/PaddleClas/tree/release/2.5/ppcls/configs/ImageNet/Res2Net
    # https://codeup.aliyun.com/5f9d76805dbd287006142bb1/DL/paddle/PaddleClas/blob/release/2.5/ppcls/arch/backbone/model_zoo/res2net_vd.py
    # https://paddleclas.readthedocs.io/zh_CN/latest/models/ResNet_and_vd.html
    dict_method = {
        "ConvNeXt_tiny": True,
    }
    
    
    # 不同的 cell 中自指定调用方法
    current_method = "Res2Net50_26w_4s"
    assert current_method in dict_method.keys(), f"{current_method} not in {dict_method.keys()}"
    if dict_method[current_method]:
        main(current_method, default_args, dict_method, dict_cus, dataset_label_name=default_dataset_label_name)
