import os
import pandas as pd
import numpy as np
from sklearn.metrics import multilabel_confusion_matrix
from sklearn.metrics import jaccard_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score


RESULT_DIR = "LY_cus/statis"
MACHINE_FLAG = "wsl2"
VALNAMES=["Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2", "Train_Market1501_PA100k_PETA_RAP2_test_Market1501", "Train_Market1501_PA100k_PETA_RAP2_test_PA100k", "Train_Market1501_PA100k_PETA_RAP2_test_PETA", "Train_Market1501_PA100k_PETA_RAP2_test_RAP2"]
LOSS_TYPES=["None", "MLL", "MAA", "MAA_01", "MAA_02", "MAA_03", "MAA_04", "MAA_05", "MAA_06", "MAA_07", "MAA_08", "MAA_09"]
METHOD_NAME = "CSWinTransformer_large_224"

# 文件名字类似于：LY_cus/statis/wsl2-Train_Market1501_PA100k_PETA_RAP2_test_RAP2-MAA_01-CSWinTransformer_large_224-eval_result_per_instance.csv
"""
for VALNAME in VALNAMES:
    for LOSS_TYPE in LOSS_TYPES:
        eval_result_per_instance = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_per_instance.csv", index_col=None, header=0)
        eval_result_per_label = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_per_label.csv", index_col=None, header=0)
        eval_result_preds = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_preds.csv", index_col=None, header=None)
        eval_result_preds_probs = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_preds_probs.csv", index_col=None, header=None)
        eval_result_targets = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_targets.csv", index_col=None, header=None)
        
        print(f"eval_result_per_instance: {eval_result_per_instance.head()}")
        print(f"eval_result_per_label: {eval_result_per_label.head()}")
        print(f"eval_result_preds: {eval_result_preds.head()}")
        print(f"eval_result_preds_probs: {eval_result_preds_probs.head()}")
        print(f"eval_result_targets: {eval_result_targets.head()}")
        
        pass
"""

per_label_list = ['per_label_ma', 'per_label_f1', 'per_label_pos_recall', 'per_label_neg_recall', 'per_label_acc']
for per_label in per_label_list:
    for VALNAME in VALNAMES:
        statis_label_dict = {}
        for LOSS_TYPE in LOSS_TYPES:
            eval_result_per_label = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_per_label.csv", index_col=None, header=0)
            statis_label_dict[LOSS_TYPE] = eval_result_per_label[per_label]
            
        statis_label_ma_df = pd.DataFrame(statis_label_dict)
        eval_result_targets = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_targets.csv", index_col=None, header=None)
        statis_label_ma_df.insert(0, 'item_sum', eval_result_targets.sum())
        reindex_list = ['item_sum', 'None', 'MLL', 'MAA_01', 'MAA_02', 'MAA_03', 'MAA_04', 'MAA_05', 'MAA_06', 'MAA_07', 'MAA_08', 'MAA_09', 'MAA']
        statis_label_ma_df = statis_label_ma_df.reindex(columns=reindex_list)
        
        statis_label_ma_df.to_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{METHOD_NAME}-{per_label}.csv", index=True)
        print(f"save to {RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{METHOD_NAME}-{per_label}.csv")

per_instance_list = ['per_instance_f1', 'per_instance_acc', 'per_instance_prec', 'per_instance_recall']
for per_instance in per_instance_list:
    for VALNAME in VALNAMES:
        statis_instance_dict = {}
        for LOSS_TYPE in LOSS_TYPES:
            eval_result_per_instance = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_per_instance.csv", index_col=None, header=0)
            statis_instance_dict[LOSS_TYPE] = eval_result_per_instance[per_instance]
            
        statis_instance_df = pd.DataFrame(statis_instance_dict)
        eval_result_targets = pd.read_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{LOSS_TYPE}-{METHOD_NAME}-eval_result_targets.csv", index_col=None, header=None)
        statis_instance_df.insert(0, 'item_sum', eval_result_targets.apply(lambda x: x.sum(), axis=1))
        reindex_list = ['item_sum', 'None', 'MLL', 'MAA_01', 'MAA_02', 'MAA_03', 'MAA_04', 'MAA_05', 'MAA_06', 'MAA_07', 'MAA_08', 'MAA_09', 'MAA']
        statis_instance_df = statis_instance_df.reindex(columns=reindex_list)
        
        statis_instance_df.to_csv(f"{RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{METHOD_NAME}-{per_instance}.csv", index=True)
        print(f"save to {RESULT_DIR}/{MACHINE_FLAG}-{VALNAME}-{METHOD_NAME}-{per_instance}.csv")
        