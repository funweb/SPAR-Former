import os

base_dir = os.path.join("..", "PaddleClas", "output")

dataset_list = ["Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2", "Train_Market1501_test_PA100k_PETA_RAP2", "Train_PA100k_test_Market1501_PETA_RAP2", "Train_PETA_test_Market1501_PA100k_RAP2", "Train_RAP2_test_Market1501_PETA_PA100k", "Train_Market1501_PA100k_PETA_test_RAP2", "Train_Market1501_PA100k_RAP2_test_PETA", "Train_Market1501_PETA_RAP2_test_PA100k", "Train_PA100k_PETA_RAP2_test_Market1501"]

del_method_output_list = ["CSWinTransformer_mean_large_224", "CSWinTransformer_XBN_large_224"]

# LOSS_TYPES=["None", "MLL", "MAA", "MAA_01", "MAA_02", "MAA_03", "MAA_04", "MAA_05", "MAA_06", "MAA_07", "MAA_08", "MAA_09"] 
LOSS_TYPES = "MAA_07"
for d in dataset_list:
    for del_method_output in del_method_output_list:
        del_dir = os.path.join(base_dir, d+"-"+LOSS_TYPES, del_method_output)
        if os.path.exists(del_dir):
            # os.system(f"rm -rf {del_dir}")
            print(f"delete {del_dir}")
        else:
            print(f"{del_dir} not exists")