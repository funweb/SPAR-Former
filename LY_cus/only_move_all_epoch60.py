import os
import shutil

base_dir = "/media/musk/T1Data/"  # 移动硬盘的路径

# /media/musk/T1Data/3090TI/project/code/Paddle_attribute/PaddleClas/output
output_dir_list = [  # 存放 output 文件夹路径
                   "/media/musk/T1Data/3090TI/project/code/Paddle_attribute/PaddleClas/output",
                    "/media/musk/T1Data/1080TI/output",
                    "/media/musk/T1Data/liyang",
                    "/media/musk/T1Data/ly_ygc",
                    "/media/musk/T1Data/V100/output_V100",
                    "/media/musk/T1Data/wsl2",
                    "/media/musk/T1Data/ZRZ/output",
                    ]

dataset_name_list = [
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

# None MLL MAA_01 MAA_04 MAA_07 MAA
loss_flag_list = ["None", "MLL", "MAA", "MAA_01", "MAA_04", "MAA_07"]

for output_dir in output_dir_list:
    for dataset_name in dataset_name_list:
        for loss_flag in loss_flag_list:
            method_dir = os.path.join(output_dir, dataset_name+"-"+loss_flag)
            if os.path.exists(method_dir):
                method_list = os.listdir(method_dir)
                for method_name in method_list:
                    if method_name != "vdl":
                        print(f"dataset_name: {dataset_name}, loss_flag: {loss_flag}, method_name: {method_name}")
                        
                        all_file = os.listdir(os.path.join(method_dir, method_name))
                        output_brief_dir = os.path.join("output_brief", dataset_name+"-"+loss_flag, method_name)
                        if not os.path.exists(output_brief_dir):
                            os.makedirs(output_brief_dir)
                        
                        for f in all_file:
                            if not f.startswith("latest") and not f.startswith("best_model") and not f.startswith("epoch_30") and not f.startswith(r"."):
                                source_path = os.path.join(method_dir, method_name, f)
                                target_path = os.path.join(output_brief_dir, f)
                                if os.path.exists(target_path):
                                    continue
                                print(f"copy {source_path} --> {target_path}")
                                if f == "vdl":
                                    shutil.copytree(os.path.join(method_dir, method_name, f), os.path.join(output_brief_dir, f))
                                else:
                                    shutil.copy(source_path, target_path)
                                
                        # assert 0
                                