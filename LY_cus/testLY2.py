import pandas as pd
import os


dataset_dir = "../upar_challenge/data/UPAR_dataset"

# with open(os.path.join(dataset_dir, "Market1501_all.txt")) as f:
#     train_list = f.readlines()

statis_list = ["dataset_name", "dataset_index", "count"] + [i for i in range(0, 40)]
df_statis = pd.DataFrame(columns=statis_list)
df_statis_sort = pd.DataFrame(columns=statis_list)


dataset_name_list = [dataset_name for dataset_name in os.listdir(dataset_dir) if os.path.isfile(os.path.join(dataset_dir, dataset_name)) and dataset_name.endswith(r".txt")]

dataset_name_list.sort()

for dataset_name in dataset_name_list:
    print(f"dataset_name: {dataset_name}")
    # name_flag 参考：/home/musk/project/code/Paddle_attribute/PaddleClas/ppcls/data/postprocess/attr_rec.py
    df_data = pd.read_csv(os.path.join(dataset_dir, dataset_name), sep="\t|,", header=None, engine='python')
    
    df_info = pd.DataFrame(columns=statis_list)
    df_info.loc[0, "dataset_name"] = os.path.splitext(dataset_name)[0]
    df_info.loc[0, "dataset_index"] = dataset_name_list.index(dataset_name)
    df_info.loc[0, "count"] = len(df_data)
    for i in range(1, 41):
        try:
            df_info.iloc[0, i+2] = df_data.iloc[:, i].value_counts()[1]
        except:
            df_info.iloc[0, i+2] = 0
    
    df_statis = pd.concat([df_statis, df_info], axis=0)
    
    
    df_info_sort = df_info.copy()
    df_info_sample_sort = df_info.iloc[0, 3:].sort_values(ascending=False)
    for i in range(1, 41):
        df_info_sort.iloc[0, i+2] = df_info_sample_sort.iloc[i-1]
    df_statis_sort = pd.concat([df_statis_sort, df_info_sort], axis=0)

# 没有对值进行排序
df_statis.T.to_csv(os.path.join(dataset_dir, "dataset_sample_statis.csv"), index=False)

column_sums = df_statis.iloc[:, 3:].sum(axis=0)
df_sample_sort = df_statis.iloc[:, [0,1,2]+(column_sums.sort_values(ascending=False).index+3).tolist()]
df_sample_sort.T.to_csv(os.path.join(dataset_dir, "dataset_sample_statis_IndexSort.csv"), index=False)

# 针对每一行，在列[2:] 中，根据值的大小进行排序
df_statis_sort.T.to_csv(os.path.join(dataset_dir, "dataset_sample_statis_CountSort.csv"), index=False)

print("done")