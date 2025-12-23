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

import numpy as np
from sklearn.metrics import accuracy_score as accuracy_metric

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(__dir__, '../')))

from ppcls.utils import config
from ppcls.engine.engine import Engine

import pandas as pd
from LY_cus.tools.extractInfo4jupyter import output_dataset_dir_list, loss_function_postfix_list, method_list


if __name__ == "__main__":
    args = config.parse_args()
    config = config.get_config(
        args.config, overrides=args.override, show=False)
    
    if not os.path.exists(config.Global.pretrained_model+".pdparams"):
        exit("note: Please check the pretrained_model path: {}".format(config.Global.pretrained_model+".pdparams"))
    
    
    # 'output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MAA/CSWinTransformer_large_224/epoch_60'
    _, dataset_postfix_name, method, _ = config.Global.pretrained_model.split("/")
    dataset_postfix = dataset_postfix_name.split("-")[-1]
    dataset_name = config.DataLoader.Eval.dataset.cls_label_path.split("/")[-1].split(r"_test.")[0]  # 根据 cls_label_path 确定数据集名称
    
    result_dir = "LY_cus/statis"
    Pertinence_flag = ""
    if "ATTRMetric" in config.Metric.Eval[0]:  # 用的是 ATTRMetric 评价指标
        if config.Metric.Eval[0]["ATTRMetric"] is not None and "Pertinence" in config.Metric.Eval[0]["ATTRMetric"]:  # 存在新增加的字段
            if config.Metric.Eval[0]["ATTRMetric"]["Pertinence"] is True:  # 如果是有针对性的设置评价指标
                Pertinence_flag = "-Pertinence" 
    result_path = os.path.join(result_dir, f"{os.environ['MACHINE_FLAG']}-eval_result{Pertinence_flag}.csv")
    
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    
    if os.path.exists(result_path):
        metric_df = pd.read_csv(result_path)
        
        # 提取指定的列
        cols = ["dataset_name", "loss_name", "method"]
        values = [dataset_name, dataset_postfix, method]
        # 判断是否包含指定条件的行
        condition = (metric_df["dataset_name"] == dataset_name) & (metric_df["loss_name"] == dataset_postfix) & (metric_df["method"] == method)
        df_match = metric_df.loc[condition]
        if len(df_match) != 0:
            exit("note: The dataset_name, dataset_postfix, method already exists in the result file: {}".format(result_path))
    else:
        metric_df = pd.DataFrame()
    
    
    engine = Engine(config, mode="eval")
    result = engine.eval()  # 保存 eval 的结果
    
    result_list, label_target_pred_list = result
    ma, label_f1, label_pos_recall, label_neg_recall, instance_f1, instance_acc, instance_prec, instance_recall = result_list
    
    metric_new_dict = {
        "MACHINE_FLAG": os.environ['MACHINE_FLAG'], 
        "dataset_name": dataset_name,
        "dataset_index": output_dataset_dir_list.index(dataset_name),
        "loss_name": dataset_postfix,
        "loss_index": loss_function_postfix_list.index(dataset_postfix),
        "method": method,
        "method_index": method_list.index(method),
        "current_epoch": 0,
        "ma": ma,
        "label_f1": label_f1,
        "label_pos_recall": label_pos_recall,
        "label_neg_recall": label_neg_recall,
        "instance_f1": instance_f1,
        "instance_acc": instance_acc,
        "instance_prec": instance_prec,
        "instance_recall": instance_recall,
    }
    
    
    metric_new_df = pd.DataFrame([metric_new_dict])
    metric_new_df = pd.concat([metric_df, metric_new_df], axis=0)
    
    metric_new_df.drop_duplicates(subset=['MACHINE_FLAG','dataset_name', 'loss_name', 'method'], keep='last', inplace=True)
    metric_new_df.to_csv(result_path, index=False)
    
    recoder_targets, recoder_preds, recoder_preds_probs, per_label_ma, per_label_f1, per_label_pos_recall, per_label_neg_recall, per_label_acc, per_instance_f1, per_instance_acc, per_instance_prec, per_instance_recall = label_target_pred_list
    recoder_targets_path_prefix = os.path.join(result_dir, f"{os.environ['MACHINE_FLAG']}-{dataset_name}-{dataset_postfix}-{method}-eval_result{Pertinence_flag}_targets")
    if len(recoder_targets.shape) == 3:
        recoder_targets = recoder_targets[:,0,:]
    np.save(f'{recoder_targets_path_prefix}.npy', recoder_targets)
    np.savetxt(f'{recoder_targets_path_prefix}.csv', recoder_targets, fmt='%d', delimiter=',')
    recoder_preds_path_prefix = os.path.join(result_dir, f"{os.environ['MACHINE_FLAG']}-{dataset_name}-{dataset_postfix}-{method}-eval_result{Pertinence_flag}_preds")
    np.save(f'{recoder_preds_path_prefix}.npy', recoder_preds)
    np.savetxt(f'{recoder_preds_path_prefix}.csv', recoder_preds, fmt='%d', delimiter=',')
    recoder_preds_probs_path_prefix = os.path.join(result_dir, f"{os.environ['MACHINE_FLAG']}-{dataset_name}-{dataset_postfix}-{method}-eval_result{Pertinence_flag}_preds_probs")
    np.save(f'{recoder_preds_probs_path_prefix}.npy', recoder_preds_probs)
    np.savetxt(f'{recoder_preds_probs_path_prefix}.csv', recoder_preds_probs, fmt='%5f', delimiter=',')
    
    per_label_df = pd.DataFrame({
        'per_label_ma': per_label_ma,  
        'per_label_f1': per_label_f1,  
        'per_label_pos_recall': per_label_pos_recall,
        'per_label_neg_recall': per_label_neg_recall,
        'per_label_acc': per_label_acc,
    })
    per_label_df_path_prefix = os.path.join(result_dir, f"{os.environ['MACHINE_FLAG']}-{dataset_name}-{dataset_postfix}-{method}-eval_result{Pertinence_flag}_per_label")
    per_label_df.to_csv(f'{per_label_df_path_prefix}.csv', index=False)
    
    per_instance_df = pd.DataFrame({
        'per_instance_f1': per_instance_f1,
        'per_instance_acc': per_instance_acc,
        'per_instance_prec': per_instance_prec,
        'per_instance_recall': per_instance_recall,
    })
    per_instance_df_path_prefix = os.path.join(result_dir, f"{os.environ['MACHINE_FLAG']}-{dataset_name}-{dataset_postfix}-{method}-eval_result{Pertinence_flag}_per_instance")
    per_instance_df.to_csv(f'{per_instance_df_path_prefix}.csv', index=False)
    
    print(f"save result to {result_path} successfully! and save recoder results to {recoder_targets_path_prefix}.*, {recoder_preds_path_prefix}.*, {recoder_preds_probs_path_prefix}.*, {per_label_df_path_prefix}.*, {per_instance_df_path_prefix}.* successfully!")
    
    pass

