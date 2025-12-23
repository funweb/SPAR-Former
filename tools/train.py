# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import os
import sys
__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(__dir__, '../')))

from ppcls.utils import config
from ppcls.engine.engine import Engine

import time


if __name__ == "__main__":
    args = config.parse_args()
    config = config.get_config(
        args.config, overrides=args.override, show=False)
    
    #LY: for custom datasets, you need to modify the following lines or delete them
    dataset_name_list = ["Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2", 
                        "Train_Market1501_test_PA100k_PETA_RAP2", 
                        "Train_PA100k_test_Market1501_PETA_RAP2", 
                        "Train_PETA_test_Market1501_PA100k_RAP2", 
                        "Train_RAP2_test_Market1501_PETA_PA100k",
                        "Train_Market1501_PA100k_PETA_test_RAP2", 
                        "Train_Market1501_PA100k_RAP2_test_PETA", 
                        "Train_Market1501_PETA_RAP2_test_PA100k", 
                        "Train_PA100k_PETA_RAP2_test_Market1501",
                        "ImageNet1K",
                        "test"]

    dataset_label_dir = f"../upar_challenge/data/UPAR_dataset"
    train_cls_label_path = config.DataLoader.Train.dataset.cls_label_path
    val_cls_label_path = config.DataLoader.Eval.dataset.cls_label_path
    with open(train_cls_label_path, "r") as f:
        lines = f.readlines()
        train_lines = len(lines)
    with open(val_cls_label_path, "r") as f:
        lines = f.readlines()
        val_lines = len(lines)
    total_lines = train_lines + val_lines
    train_cls_label_dir, train_cls_label_name  = os.path.split(train_cls_label_path)
    val_cls_labal_dir, val_cls_label_name = os.path.split(val_cls_label_path)
    train_cls_dataset_name = train_cls_label_name.split("_trainval.")[0]
    val_cls_dataset_name = val_cls_label_name.split("_test.")[0]
    
    assert train_cls_label_dir == val_cls_labal_dir, f"{train_cls_label_dir} and {val_cls_labal_dir} dataset path should be the same"
    assert train_cls_dataset_name == val_cls_dataset_name and train_cls_dataset_name in dataset_name_list, f"{train_cls_dataset_name} and {val_cls_dataset_name} dataset name should be the same and in dataset_name_list"
    print(f"dataset name: {train_cls_dataset_name}, train_lines: {train_lines}, val_lines: {val_lines}, total_lines: {total_lines}")
    config.Global.save_interval = max(1, config.Global.epochs // 2)  # 训练期间一共保存2次
    config.Global.eval_interval = max(1, config.Global.epochs // 10) # 训练期间一共评估10次
    config.Global.print_batch_step = max(1, train_lines // config.DataLoader.Train.sampler.batch_size // 5)  # 训练期间每个 epoch 一共打印5次
    assert list(config.Loss.Train[0].keys())[0] == list(config.Loss.Eval[0].keys())[0], f"config.Loss.Train '{config.Loss.Train}' should be the same as config.Loss.Eval '{config.Loss.Eval}'"
    output_flag = args.config.split("-")[-1].split(".")[0]  # 将额外的参数添加到末尾
    loss_function_postfix = ["MLL", "MAA", "MAA_01", "MAA_02", "MAA_03", "MAA_04", "MAA_05", "MAA_06", "MAA_07", "MAA_08", "MAA_09", "None", "FocalLoss", "XBN", "mean", "pre"]
    assert output_flag in loss_function_postfix, f"output_flag should not be {output_flag}, whish must be one of {loss_function_postfix}"
    config.Global.output_dir = os.path.join("output", f"{train_cls_dataset_name}-{output_flag}") # Global.output_dir

    if os.path.exists(os.path.join(config.Global.output_dir, config.Arch.name, "latest.pdparams")):
        print(f'exists {os.path.join(config.Global.output_dir, config.Arch.name, "latest.pdparams")}')
        config.Global.checkpoints=os.path.join(config.Global.output_dir, config.Arch.name, "latest")
        time.sleep(10)

    """
        在PaddleClas中，Global.pretrained_model和Arch.pretrained都与预训练模型有关，但它们表示的含义和用途有所不同。
        Global.pretrained_model表示待评估的模型的预训练模型文件路径。当需要做模型评估时，需要加载整个模型的权重。这通常在你想使用预训练的模型进行微调或测试时使用。
        Arch.pretrained，这通常表示模型是否使用预训练的backbone。如果Arch.pretrained为True，则使用预训练的backbone，否则不使用。
        总的来说，Global.pretrained_model关注的是整个模型的预训练权重，而Arch.pretrained关注的是模型是否使用预训练的backbone。
        
        Global.checkpoints参数用于设置断点检查的路径。在训练过程中，PaddleClas会自动将训练过程中的权重、参数和状态保存到该路径下。当你想从某个断点继续训练时，可以将Global.checkpoints参数设置为之前保存的断点路径，然后重新启动训练即可。
        例如，如果你想从断点5继续训练，可以将Global.checkpoints参数设置为"./output/RecModel/epoch_5"，PaddleClas会自动将之前保存的断点5的权重、参数和状态加载出来，并继续进行训练。
    """
    #end of LY
    
    config.profiler_options = args.profiler_options
    engine = Engine(config, mode="train")
    engine.train()
