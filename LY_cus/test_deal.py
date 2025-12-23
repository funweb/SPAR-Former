import os
import pandas as pd


base_dir = os.path.join("..")
print(os.path.abspath(base_dir))
print(os.listdir(base_dir))

file_path = os.path.join(base_dir, "all_eval_result.csv")

df = pd.read_csv(file_path, sep=",", header=0, engine='python')
print(df)
# 'MACHINE_FLAG', 'dataset_name', 'dataset_index', 'loss_name',
#    'loss_index', 'method', 'method_index', 'current_epoch', 'ma',
#    'label_f1', 'label_pos_recall', 'label_neg_recall', 'instance_f1',
#    'instance_acc', 'instance_prec', 'instance_recall'
# print(df.columns)

# ('MobileViT_XXS', 0), 
# ('MobileViT_XS', 1), 
# ('MobileViT_S', 2), 
# ('PPLCNet_x1_0', 3)
# ('ResNet50', 4), 
# ('ResNet101', 5), 
# ('Res2Net200_vd_26w_4s', 6), 
# ('SwinTransformer_tiny_patch4_window7_224', 7), 
# ('SwinTransformer_large_patch4_window7_224', 8), 
# ('CSWinTransformer_large_224', 9), 
# print(set(list(zip(df["method"], df["method_index"]))))

# 'Train_Market1501_PA100k_PETA_RAP2_test_Market1501'
# 'Train_Market1501_PA100k_PETA_RAP2_test_PA100k'
# 'Train_Market1501_PA100k_PETA_RAP2_test_PETA'
# 'Train_Market1501_PA100k_PETA_RAP2_test_RAP2'
# 'Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2'
# 'Train_Market1501_test_PA100k_PETA_RAP2'
# 'Train_PA100k_test_Market1501_PETA_RAP2'
# 'Train_PETA_test_Market1501_PA100k_RAP2'
# 'Train_RAP2_test_Market1501_PETA_PA100k'
# 'Train_Market1501_PA100k_PETA_test_RAP2'
# 'Train_Market1501_PA100k_RAP2_test_PETA'
# 'Train_Market1501_PETA_RAP2_test_PA100k'
# 'Train_PA100k_PETA_RAP2_test_Market1501'
# print(df.dataset_name.unique())


method = [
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
    ]


def get_info(dataset_name, method):
    df_constrain = df[(df["dataset_name"] == dataset_name) & (df["method"] == method)]
    df_constrain_sort = df_constrain.sort_values(by = ['dataset_index','loss_index', 'method_index'],ascending=True)
    return df_constrain_sort

    # df_constrain_sort = df_constrain[["loss_name", "method", "ma", "instance_f1", "instance_acc", "instance_prec", "instance_recall"]]
    # pd.options.display.precision = 5
    # print(df_constrain.to_string(index=False))
    # print("\n")


## 交叉验证
dataset_name = [
    "Train_Market1501_test_PA100k_PETA_RAP2",
    'Train_PA100k_test_Market1501_PETA_RAP2',
    'Train_PETA_test_Market1501_PA100k_RAP2',
    'Train_RAP2_test_Market1501_PETA_PA100k'
    ]

df_contrain_all = pd.DataFrame()
for d in dataset_name:
    for m in method:
        df_contrain = get_info(d, m)
        df_contrain_all = pd.concat([df_contrain_all, df_contrain], axis=0)

df_contrain_all.to_csv(os.path.join(base_dir, "CV.csv"))

## 留一验证
dataset_name = [
    'Train_Market1501_PA100k_PETA_test_RAP2',
    'Train_Market1501_PA100k_RAP2_test_PETA',
    'Train_Market1501_PETA_RAP2_test_PA100k',
    'Train_PA100k_PETA_RAP2_test_Market1501',
]

print("aaaaaaaaaaaaa")
print(df)
df_contrain_all = pd.DataFrame()
for d in dataset_name:
    for m in method:
        df_contrain = get_info(d, m)
        df_contrain_all = pd.concat([df_contrain_all, df_contrain], axis=0)

df_contrain_all.to_csv(os.path.join(base_dir, "LOO.csv"))