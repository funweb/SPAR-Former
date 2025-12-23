import re, yaml
import os
import time
import logging
import pandas as pd
from datetime import datetime
import numpy as np

import shutil


# NOTSET（0）、DEBUG（10）、INFO（20）、WARNING（30）、ERROR（40）、CRITICAL（50
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s:%(levelname)10s:%(message)s", datefmt="%d-%M-%Y %H:%M:%S")

paddle_log_begin = "\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: "  # 暂时无用

output_base_dir = "output"

output_dataset_dir_list = [
    "Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2", 
    "Train_Market1501_test_PA100k_PETA_RAP2", 
    "Train_PA100k_test_Market1501_PETA_RAP2", 
    "Train_PETA_test_Market1501_PA100k_RAP2", 
    "Train_RAP2_test_Market1501_PETA_PA100k",
    "Train_Market1501_PA100k_PETA_test_RAP2", 
    "Train_Market1501_PA100k_RAP2_test_PETA", 
    "Train_Market1501_PETA_RAP2_test_PA100k", 
    "Train_PA100k_PETA_RAP2_test_Market1501",
    "Train_Market1501_PA100k_PETA_RAP2_test_Market1501",  # 用于存放额外自做的数据集
    "Train_Market1501_PA100k_PETA_RAP2_test_PA100k",
    "Train_Market1501_PA100k_PETA_RAP2_test_PETA",
    "Train_Market1501_PA100k_PETA_RAP2_test_RAP2",
    "temp",  # 仅仅为了测试所用
]
method_list = [
    "MobileViT_XXS",
    "MobileViT_XS",
    "MobileViT_S",
    "PPLCNet_x1_0",
    "ResNet50",
    "ResNet101",
    "Res2Net200_vd_26w_4s",
    "SwinTransformer_tiny_patch4_window7_224",
    "SwinTransformer_large_patch4_window7_224",
    "CSWinTransformer_large_224",
    "CSWinTransformer_large_384",
]

loss_function_postfix_list = ["None", "MLL", "MAA", "MAA_01", "MAA_02", "MAA_03", "MAA_04", "MAA_05", "MAA_06", "MAA_07", "MAA_08", "MAA_09"]

status_list = ["runing", "waiting", "failed", "incomplete", "complete"]

static_status_yaml = """
runing:  # 运行中的训练方法
  MAA:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []
  MLL:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []

waiting:  # 未来可以根据运行的bash文件，判断是否在等待训练的序列中
  MAA:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []
  MLL:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []

failed:  # 训练失败的方法
  MAA:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []
  MLL:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []

incomplete:  # 完成训练，但是未完成结果切分的方法
  MAA:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []
  MLL:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []

complete:  # 已经完成训练结果切分的方法
  MAA:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []
  MLL:
    Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2: []
    Train_Market1501_test_PA100k_PETA_RAP2: []
    Train_PA100k_test_Market1501_PETA_RAP2: []
    Train_PETA_test_Market1501_PA100k_RAP2: []
    Train_RAP2_test_Market1501_PETA_PA100k: []
    Train_Market1501_PA100k_PETA_test_RAP2: []
    Train_Market1501_PA100k_RAP2_test_PETA: []
    Train_Market1501_PETA_RAP2_test_PA100k: []
    Train_PA100k_PETA_RAP2_test_Market1501: []
"""

def initYAML():
    """
    output_dataset_dir_list = [
        "Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2", 
        "Train_Market1501_test_PA100k_PETA_RAP2", 
        "Train_PA100k_test_Market1501_PETA_RAP2", 
        "Train_PETA_test_Market1501_PA100k_RAP2", 
        "Train_RAP2_test_Market1501_PETA_PA100k",
        "Train_Market1501_PA100k_PETA_test_RAP2", 
        "Train_Market1501_PA100k_RAP2_test_PETA", 
        "Train_Market1501_PETA_RAP2_test_PA100k", 
        "Train_PA100k_PETA_RAP2_test_Market1501",
    ]
    status_list = ["runing", "waiting", "failed", "incomplete", "complete"]
    loss_function_postfix_list = ["MLL", "MAA", "MAA_01", "MAA_04", "MAA_07", "None"]
    """
    init_status = {}
    for status in status_list:
        init_status.update(
            {status: {}}
        )
        for loss_function_postfix in loss_function_postfix_list:
            init_status[status].update(
                {loss_function_postfix: {}}
            )
            for output_dataset_dir in output_dataset_dir_list:
                init_status[status][loss_function_postfix].update({
                    output_dataset_dir: []
                    })
    y = yaml.load(yaml.dump(init_status, allow_unicode=True), Loader=yaml.FullLoader)
    # print(y)
    return y


# 将多个train.log切分为多个文件
def split_train_log(output_base_dir, dataset_postfix_name, method, log_name="train.log"):
    file_path = os.path.join(output_base_dir, dataset_postfix_name, method, log_name)
    shutil.copy2(file_path, os.path.join(output_base_dir, dataset_postfix_name, method, log_name+".bak"))
    
    end_line = False
    new_lines = []
    
    with open(file_path, "r") as f:
        lines = f.readlines()
        for line in lines:
            new_lines.append(line)
            if end_line:
                break
            if line.endswith(f"{method}/epoch_60\n"):
                print(f"train.log: {line}")
                end_line = True
    # print(f"new_lines: {new_lines}")
    
    assert end_line, f"train.log: {os.path.join(output_base_dir, dataset_postfix_name, method)} has not finished training"
    
    with open(file_path, "w") as f:
        f.writelines(new_lines)
        

# 判断是否已经训练完成
def is_finished_train(output_base_dir, dataset_postfix_name, method):
    file_name_list = os.listdir(os.path.join(output_base_dir, dataset_postfix_name, method))
    if "epoch_60.pdparams" in file_name_list:  # 已经训练到 60 epoch，说明训练已经完成
        return True
    else:
        return False

# 判断是否一个 train.log 文件包含多个训练的数据集
def judge_with_githubInfo(output_base_dir, dataset_postfix_name, method):
    with open(os.path.join(output_base_dir, dataset_postfix_name, method, "train.log"), "r") as f:
        log_total = f.read()
        if len(log_total.split(r"[Epoch 60][best metric")) > 2:  # 如果通过 "[Epoch 60][best metric" 字符串进行分割，分割出来的数量大于2，则说明包含多个训练数据集
            return True
        else:
            return False

# 判断是否已经经过前期的处理完成
def is_finished_deal_old(output_base_dir, dataset_postfix_name, method):
    # if f"{dataset_postfix_name}-{method}-loss.csv" in file_name_list:  # 以 loss 为代表进行判断  #  Train_RAP2_test_Market1501_PETA_PA100k-PPLCNet_x1_0-MLL-loss.csv
    file_name_list = os.listdir(os.path.join(output_base_dir, dataset_postfix_name, method))
    if f"{dataset_postfix_name.split('-')[0]}-{method}-{dataset_postfix_name.split('-')[1]}-loss.csv" in file_name_list:  # 以 loss 为代表进行判断
        return True
    else:
        print(f"{dataset_postfix_name.split('-')[0]}-{method}-{dataset_postfix_name.split('-')[1]}-loss.csv")
        return False

def is_finished_deal_new(output_base_dir, dataset_postfix_name, method):
    file_name_list = os.listdir(os.path.join(output_base_dir, dataset_postfix_name, method))
    if "train.log.bak" in file_name_list:  # 以 loss 为代表进行判断
        return True
    else:
        return False

# 清楚已经生成的描述性信息文件
def clear_file(output_base_dir, dataset_postfix_name, method):
    for file_name in os.listdir(os.path.join(output_base_dir, dataset_postfix_name, method)):
        if file_name.startswith("Train_"):
            os.remove(os.path.join(os.path.join(output_base_dir, dataset_postfix_name, method), file_name))  # 因为原先的明明不统一，因此删除。

# 整理以前的文件结构到统一的现代结构
def deal_old_file_structure(output_base_dir, dataset_postfix_name, method):                    
    if is_finished_train(output_base_dir, dataset_postfix_name, method):
        if is_finished_deal_old(output_base_dir, dataset_postfix_name, method):
            print(f"{os.path.join(output_base_dir, dataset_postfix_name, method)} has finished dealing with loss.csv")
            
            clear_file(output_base_dir, dataset_postfix_name, method)
            
            split_train_log(output_base_dir, dataset_postfix_name, method, "train.log")
        
        elif judge_with_githubInfo(output_base_dir, dataset_postfix_name, method):
            split_train_log(output_base_dir, dataset_postfix_name, method, "train.log")            
        elif is_finished_deal_new(output_base_dir, dataset_postfix_name, method):
            print(f"++++++++++++++++++++++++++++ {os.path.join(output_base_dir, dataset_postfix_name, method)} has finished dealing with train.log")
        else:
            print(f"--------------------------- {os.path.join(output_base_dir, dataset_postfix_name, method)} has not finished dealing with loss.csv")
            
    else:
        print(f"============================= {os.path.join(output_base_dir, dataset_postfix_name, method)} has not finished training")


# 1.首先切分出针对每一个数据集的日志，将每一个数据集的日志写入到对应的文件中 (注意：此方法仅仅针对 jupyter 格式训练的文件夹，因为其将所有的log保存到了一起，并分布在各个文件夹中)
## TODO: 这个方法已经摒弃，因为 jupyter 格式的训练，已经不再使用了
def split_total_log(method_dir, total_log_name="train.log"):
    ## 因为每一个方法开始时，都是以：[2023/10/17 01:13:19] ppcls INFO: 开头的。因此以这个为标志进行切分
    ## 注意：切分后第一个元素为空，因此需要去掉
    with open(os.path.join(method_dir, total_log_name), 'r') as f:
        log_total = f.read()
    # 使用正则表达式匹配时间和信息
    pattern_LogBegin = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: \n')
    log_based_datasets = pattern_LogBegin.split(log_total)  # 每一个数据集的日志

    for i, line in enumerate(log_based_datasets):
        if line == '':  # 为了避免以后忘记第一行的空，因此加上这个判断作为提示
            print(f"empty line: {line}")
            continue
        pattern_out_dir = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO:\s+output_dir :(.*)')
        out_dir = pattern_out_dir.search(line).group(1).strip()  # 每一个方法的输出目录
        out_dir_name = out_dir.split('/')[-1]
        logging.debug(f"out_dir: {out_dir}, out_dir_name: {out_dir_name}")
        
        flag_cus = out_dir_name.split("/")[-1].split("-")
        dataset_name = flag_cus[0]
        if len(flag_cus) == 1 or flag_cus[-1] == "MLL":
            flag_post = "MLL"
        elif len(flag_cus) == 2 and flag_cus[-1] == "MAA" or flag_cus[-1] == "MultiLabelLoss4AttributeAware":
            flag_post = "MAA"
        else:
            flag_post = flag_cus[-1]  # 前面的 if判断 主要用来消除前期代码的不规范性。规范化训练之后就不需要前面的 if判断 了。
            
        
        pattern_mathod = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO:\s+name :(.*)')  # 这个注意，存在多个name，只匹配第一个
        mathod_name = pattern_mathod.search(line).group(1).strip()  # 每一个方法的名称
        logging.debug(f"mathod_name: {mathod_name}")
        
        log_file_name = f"{dataset_name}-{mathod_name}-{flag_post}.log"
        logging.debug(f"log_file_name: {log_file_name}")
        
        submethod_dir = os.path.join("output", f"{dataset_name}-{flag_post}", mathod_name)

        log_file_path = os.path.join(submethod_dir, f"{log_file_name}")
        with open(log_file_path, 'w') as fw:
            #TODO: 添加路径
            logging.info(f"\n\n{i:3} 即将写入 {'分步训练的配置文件':15}: {log_file_path}")
            time.sleep(1)
            fw.writelines(line)
        
        gen_information(method_dir=submethod_dir, log_name=log_file_name)
    
    print("success!")


"""
用于从 train.log 中提取信息，但是已经将 train.py 重命名为相应格式的名称了 [dataset_name-method-loss]
"""
def gen_information(base_dir, dataset_postfix_name, method_name, log_name = "train.log"):
    if not is_finished_train(output_base_dir, dataset_postfix_name, method):  # 如果还没有训练完，则不进行处理
        return False, False, False, False
    
    with open(os.path.join(base_dir, dataset_postfix_name, method_name, log_name), "r") as fr:
        log_sub = fr.read()
    # 配置文件的结束标志：[2023/10/17 09:47:35] ppcls INFO: train with paddle 2.4.2 and device Place(gpu:0)
    pattern_config_and_content = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: train with paddle .*\n')
    log_config_process = pattern_config_and_content.split(log_sub)  # 防止多次训练出现的配置文件
    config = log_config_process[0]  # 配置文件位于最开始
    for log_config_process_content in log_config_process:  # 训练过程文件位于最后包含 "[Eval][Epoch 60][Avg]" 字符串的分段中，因为存在如果已经训练完毕，但又一次训练的情况，会在最后载入 "latest" 模型
        if "[Eval][Epoch 60][Avg]" in log_config_process_content:
            content = log_config_process_content
            break

    ###################### 先处理网络配置config ######################
    config_yaml = ""
    pattern_config_v = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: (.*)\n')
    v_list = pattern_config_v.findall(config)
    for v in v_list:
        if v.endswith("-------"):  # TODO: 不知道为什么会有一行噪声！
            continue
        config_yaml+=f"{v}\n"
    config_yaml = yaml.load(config_yaml, Loader=yaml.FullLoader)

    config_file_name = f"{dataset_postfix_name}-{method_name}-config.yaml"
    with open(os.path.join(base_dir, dataset_postfix_name, method_name, config_file_name), "w") as fw:
        logging.info(f"即将写入 {'网络配置文件':15}: {config_file_name}")
        time.sleep(1)
        yaml.dump(config_yaml, fw)

    # 然后处理训练数据内容，重点是 content 的内容
    ###################### loss 变化，示例：######################
    # [2023/10/17 09:50:09] ppcls INFO: [Train][Epoch 1/60][Avg]MultiLabelLoss: 21.49604, loss: 21.49604
    pattern_loss = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: \[Train\]\[Epoch (\d+)/(\d+)\]\[Avg\](.*)\n')
    losses_list = pattern_loss.findall(content)
    losses_info_list = []
    for losses in losses_list:
        current_epoch, total_epoch, loss_info = losses
        # 匹配各个loss
        pattern_loss_value = re.compile(r'(\w+):\s([\d.]+)')
        loss_k_v = pattern_loss_value.findall(loss_info)
        loss_dict = {key: float(value) for key, value in loss_k_v}
        loss_dict.update({
            "current_epoch": current_epoch,
            "total_epoch": total_epoch
        })
        losses_info_list.append(loss_dict)
        
    loss_df = pd.DataFrame(losses_info_list)
    column_order = ['total_epoch', 'current_epoch'] + [col for col in loss_df.columns if col not in ['total_epoch', 'current_epoch', 'loss']] + ['loss']
    loss_df = loss_df[column_order]
    loss_df_name = f"{dataset_postfix_name}-{method_name}-loss.csv"
    print(f"即将写入 {'loss变化信息文件':15}: {loss_df_name}")
    time.sleep(1)
    loss_df.to_csv(os.path.join(base_dir, dataset_postfix_name, method_name, loss_df_name), index=False)


    ###################### metric 变化，示例：######################
    # 1. [2023/10/17 10:18:29] ppcls INFO: [Eval][Epoch 12][Avg]evalres: ma: 0.65242 label_f1: 0.41090 label_pos_recall: 0.37925 label_neg_recall: 0.92558 instance_f1: 0.76601 instance_acc: 0.63097 instance_prec: 0.80625 instance_recall: 0.72959
    # 如果有 ema 的话，那就会出现两行。规律是：epoch是一样的，第一行是avg，第二行是ema
    pattern_metric = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: \[Eval\]\[Epoch (\d+)\]\[Avg\]evalres: (.*)\n')
    metrics_list = pattern_metric.findall(content)
    metrics_info_list = []
    keep_epoch = 0
    for metrics in metrics_list:
        current_epoch, metric_info = metrics
        # 匹配各个metric
        pattern_metric_value = re.compile(r'(\w+):\s([\d.]+)')
        metric_k_v = pattern_metric_value.findall(metric_info)
        
        if current_epoch == keep_epoch:  # 因为有 ema ，因此这样处理。
            metric_dict = metrics_info_list[-1].update({key+"_ema": float(value) for key, value in metric_k_v})
        else:
            metric_dict = {key: float(value) for key, value in metric_k_v}
            metric_dict.update({
                "current_epoch": current_epoch,
            })
            metrics_info_list.append(metric_dict)
        
        keep_epoch = current_epoch
        
    metric_df = pd.DataFrame(metrics_info_list)
    column_order = ['current_epoch'] + [col for col in metric_df.columns if col not in ['current_epoch']]
    metric_df = metric_df[column_order]
    metric_df_name = f"{dataset_postfix_name}-{method_name}-metric.csv"
    print(f"即将写入 {'matrices文件':15}: {metric_df_name}")
    time.sleep(1)
    metric_df.to_csv(os.path.join(base_dir, dataset_postfix_name, method_name, metric_df_name), index=False)


    ###################### 其他信息，例如 paddle 版本，训练耗时等 ######################
    # [2023/10/17 09:47:35] ppcls INFO: train with paddle 2.4.2 and device Place(gpu:0)
    pattern_paddle_version = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: train with paddle (.*) and device Place.*\n')
    paddle_version = pattern_paddle_version.search(log_sub).group(1).strip()  # 从总的日志中获取
    logging.debug(f"paddle_version: {paddle_version}")

    pattern_time = re.compile(r'\[(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})\].*\n')
    time_list = pattern_time.findall(log_sub)  # 从总的日志中获取
    end_time = time_list[-1]  # 2023/10/17 12:24:11
    begin_time = time_list[0]  # 2023/10/17 09:47:35
    # 时间相减，计算中间消耗的时间
    # 将日期时间字符串转换为 datetime 对象
    end_time = datetime.strptime(end_time, "%Y/%m/%d %H:%M:%S")
    begin_time = datetime.strptime(begin_time, "%Y/%m/%d %H:%M:%S")
    # 计算时间间隔
    time_consuming = end_time - begin_time

    # 计算时间间隔的天、小时、分钟和秒
    days = time_consuming.days
    seconds = time_consuming.seconds
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    logging.debug(f"时间间隔为: {days} 天, {hours} 小时, {minutes} 分钟, {seconds} 秒")

    # 训练数据集和测试数据集数量统计
    # 训练数据集
    pattern_train_sample_num = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: \[Train\]\[Epoch \d+/(\d+)\]\[Iter: \d+/(\d+)\].*\n')
    train_sample_num_list = pattern_train_sample_num.findall(content)
    epoch = train_sample_num_list[0][0]
    train_sample_num = train_sample_num_list[0][1]
    logging.debug(f"epoch: {epoch}, train sample num: {train_sample_num}")
    pattern_test_sample_num = re.compile(r'\[\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] ppcls INFO: \[Eval\]\[Epoch \d+\]\[Iter: \d+/(\d+)\].*\n')
    test_sample_num_list = pattern_test_sample_num.findall(content)
    test_sample_num = test_sample_num_list[0]
    logging.debug(f"test sample num: {test_sample_num}")

    # 训练数据集和测试数据集的名字
    train_dataset_name, test_dataset_name = dataset_postfix_name.split("-")[0][6:].split("_test_")  # 
    logging.debug(f"train_dataset_name: {train_dataset_name}, test_dataset_name: {test_dataset_name}")

    # 记录训练时的ips，示例：[2023/10/17 09:48:39] ppcls INFO: [Train][Epoch 1/60][Iter: 1444/3612]lr(LinearWarmup): 0.00000800, MultiLabelLoss: 28.10256, loss: 28.10256, batch_cost: 0.04168s, reader_cost: 0.00014, ips: 767.81002 samples/s, eta: 2:29:32
    pattern_ips = re.compile(r'.*ips: (\d+\.\d+) samples/s')
    ips_array = np.array(pattern_ips.findall(content), dtype=np.float32)
    # 计算去除异常值之后的均值和方差
    # 计算均值和标准差
    ips_mean = np.mean(ips_array)
    ips_std = np.std(ips_array)
    # 定义异常值的阈值（例如，如果值与均值的偏差超过2倍标准差，则被认为是异常值）
    threshold = 2 * ips_std
    # 去除异常值
    filtered_data = [x for x in ips_array if abs(x - ips_mean) <= threshold]

    # 计算去除异常值后的均值和标准差
    filtered_mean = np.mean(filtered_data)
    filtered_std = np.std(filtered_data)

    # 打印结果
    logging.debug(f"ips_mean: {ips_mean}, ips_std, {ips_std}, filtered_mean, {filtered_mean}, filtered_std, {filtered_std}")

    process_information_yaml = {
        "paddle_version": paddle_version,
        "time": {
            "time_consuming_second": time_consuming.total_seconds(),
            "time_consuming_style": f"{days} day {hours}:{minutes}:{seconds}"
        },
        "data":{
            "train":{
            "train_dataset_name": train_dataset_name,
            "train_sample_num": int(train_sample_num),
            "ips": {
                "ips_mean": float(ips_mean),
                "ips_std": float(ips_std),
            }
            },
            "test": {
                "test_dataset_name": test_dataset_name,
                "test_sample_num": int(test_sample_num),
            },
        },
        "epoch": epoch,
    }
    process_information_yaml_name = f"{dataset_postfix_name}-{method_name}-process_info.yaml"
    with open(os.path.join(base_dir, dataset_postfix_name, method_name, process_information_yaml_name), "w") as fw:
        logging.info(f"即将写入 {'训练过程信息文件:':15} {process_information_yaml_name}")
        time.sleep(1)
        yaml.dump(process_information_yaml, fw)
    
    return config_yaml, loss_df, metric_df, process_information_yaml


def check_status(machine_name=os.environ["MACHINE_FLAG"], deal_falg=False):
    # static_status_dict = yaml.load(open("LY_cus/check_default.yaml", "r"), Loader=yaml.FullLoader)
    # static_status_dict = yaml.load(static_status_yaml, Loader=yaml.FullLoader)
    static_status_dict = initYAML()
    stattic_status_df = pd.DataFrame(columns=['static_status_flag','output_dataset_dir','dataset_index', 'method_name','loss_flag', 'machine_name'])

    
    for output_dataset_dir in output_dataset_dir_list:
        for loss_flag in loss_function_postfix_list:
            if os.path.exists(os.path.join('output', f"{output_dataset_dir}-{loss_flag}")):
                for method_name in os.listdir(os.path.join('output', f"{output_dataset_dir}-{loss_flag}")):
                    if method_name == "vdl":
                        print(f"skip: {method_name}")
                        continue
                    # 这一行决定了要遍历哪些已有方法目录的文件，因此造成未来可训练的方法不可见。
                    method_dir = os.path.join('output', f"{output_dataset_dir}-{loss_flag}", method_name)
                    
                    result_file_list = os.listdir(method_dir)
                    if "train.log" in result_file_list:
                        if "epoch_60.pdparams" in result_file_list:
                            if f"{output_dataset_dir}-{method_name}-{loss_flag}.log" in result_file_list:
                                assert f"{output_dataset_dir}-{method_name}-{loss_flag}-config.yaml" in result_file_list, f"{output_dataset_dir}-{method_name}-{loss_flag}-config.yaml does not exist"
                                assert f"{output_dataset_dir}-{method_name}-{loss_flag}-loss.csv" in result_file_list, f"{output_dataset_dir}-{method_name}-{loss_flag}-loss.csv does not exist"
                                assert f"{output_dataset_dir}-{method_name}-{loss_flag}-metric.csv" in result_file_list, f"{output_dataset_dir}-{method_name}-{loss_flag}-metric.csv does not exist"
                                assert f"{output_dataset_dir}-{method_name}-{loss_flag}-process_info.yaml" in result_file_list, f"{output_dataset_dir}-{method_name}-{loss_flag}-process_info.yaml does not exist"
                                static_status_flag = "complete"
                                # print(f"已经处理完毕: {method_name}")
                            else:
                                static_status_flag = "incomplete"
                                # print(f"等待切分日志文件: {output_dataset_dir}-{method_name}-{loss_flag}")
                        else:
                            # print(f"请主动检查是否训练完整 / 或者正在训练中: {output_dataset_dir}-{method_name}-{loss_flag}")
                            static_status_flag = "runing"                        
                    else:
                        static_status_flag = "failed"
                        # print(f"请主动检查是否仅仅包含方法目录，并没有发现训练文件: {method_dir}")
                    
                    static_status_dict[static_status_flag][loss_flag][output_dataset_dir].append(f"{output_dataset_dir}-{method_name}-{loss_flag}")
                    stattic_status_row = {
                        'dataset_index': output_dataset_dir_list.index(output_dataset_dir),
                        'static_status_flag': static_status_flag,
                        'output_dataset_dir': output_dataset_dir,
                        'method_name': method_name,
                        'loss_flag': loss_flag,
                        'machine_name': machine_name,
                    }
                    stattic_status_df.loc[len(stattic_status_df.index)] = stattic_status_row
            else:
                print(f"skip: {output_dataset_dir}-{loss_flag}, because it does not exist")
    print(yaml.dump(static_status_dict))
    if not os.path.exists(os.path.join("LY_cus", "statis")):
        os.makedirs(os.path.join("LY_cus", "statis"))
    yaml.dump(static_status_dict, open(f"LY_cus/statis/{machine_name}-check_static.yaml", "w"))
    stattic_status_df = stattic_status_df.sort_values(by=['method_name', 'dataset_index'])
    print(stattic_status_df)
    stattic_status_df.to_csv(f"LY_cus/statis/{machine_name}-check_static.csv", index=False)
                

if __name__ == "__main__":
    
    # 第一行已经将相应的 jupyter 文件执行完毕，因此后续将弃用
    # split_total_log(method_dir="output/Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2-MAA/PPLCNet_x1_0", total_log_name="train.log")
    
    #check_status("MACHINE_NAME")
    
    # gen_information(method_dir="output/Train_Market1501_test_PA100k_PETA_RAP2/PPLCNet_x1_0", log_name="Train_Market1501_PA100k_PETA_test_RAP2-PPLCNet_x1_0.log")
    
    
    config_yaml_all = dict()
    loss_df_all = pd.DataFrame(columns=["MACHINE_FLAG", "dataset_name", "dataset_index", "loss_name", "loss_index", "method", "method_index", "total_epoch", "current_epoch", "MultiLabelLoss", "MLL4AA", "loss"])
    metric_df_all = pd.DataFrame(columns=["MACHINE_FLAG", "dataset_name", "dataset_index", "loss_name", "loss_index", "method", "method_index", "current_epoch", "ma", "label_f1", "label_pos_recall", "label_neg_recall", "instance_f1", "instance_acc", "instance_prec", "instance_recall"])
    process_information_yaml_all = dict()
    
    for postfix in loss_function_postfix_list:
        for output_dataset_name in output_dataset_dir_list:
            dataset_postfix_name = output_dataset_name+"-"+postfix
            if os.path.exists(os.path.join(output_base_dir, dataset_postfix_name)):            
                for method in os.listdir(os.path.join(output_base_dir, dataset_postfix_name)):  # 遍历方法
                    deal_old_file_structure(output_base_dir, dataset_postfix_name, method)  # 标准化文件结构
                    #TODO: 目前每运行一次就生成一次，后期需要判断是否需要重新生成
                    config_yaml, loss_df, metric_df, process_information_yaml = gen_information(output_base_dir, dataset_postfix_name, method, "train.log")  # 生成描述性信息文件
                    
                    if config_yaml is False:  # 如果还没有训练完，则不进行处理
                        continue
                    
                    config_yaml_all.update({f"{dataset_postfix_name}-{method}": config_yaml})
                    process_information_yaml_all.update({f"{dataset_postfix_name}-{method}": process_information_yaml})
                    dataset_name = dataset_postfix_name.split("-")[0]
                    dataset_postfix = dataset_postfix_name.split("-")[1]
                    loss_df = loss_df.assign(
                        MACHINE_FLAG=os.environ["MACHINE_FLAG"], 
                        dataset_name=dataset_name, 
                        loss_name=dataset_postfix,
                        loss_index=loss_function_postfix_list.index(dataset_postfix),
                        dataset_index=output_dataset_dir_list.index(dataset_name),
                        method=method,
                        method_index=method_list.index(method)
                        )
                    loss_df_all = pd.concat([loss_df_all, loss_df])
                    metric_df = metric_df.assign(
                        MACHINE_FLAG=os.environ["MACHINE_FLAG"], 
                        dataset_name=dataset_name, 
                        loss_name=dataset_postfix,
                        loss_index=loss_function_postfix_list.index(dataset_postfix),
                        dataset_index=output_dataset_dir_list.index(dataset_name),
                        method=method,
                        method_index=method_list.index(method)
                        )
                    metric_df_all = pd.concat([metric_df_all, metric_df])
    
    if not os.path.exists(os.path.join("LY_cus", "statis")):
        os.makedirs(os.path.join("LY_cus", "statis"))
        
    with open(os.path.join("LY_cus", "statis", f"{os.environ['MACHINE_FLAG']}-config.yaml"), "w") as fw:
        yaml.dump(config_yaml_all, fw)    
    with open(os.path.join("LY_cus", "statis", f"{os.environ['MACHINE_FLAG']}-process_information.yaml"), "w") as fw:
        yaml.dump(process_information_yaml_all, fw)
    loss_df_all.to_csv(os.path.join("LY_cus", "statis", f"{os.environ['MACHINE_FLAG']}-loss.csv"), index=False)
    metric_df_all.to_csv(os.path.join("LY_cus", "statis", f"{os.environ['MACHINE_FLAG']}-metric.csv"), index=False)
    
    print("success")
    
    
