# 函数名称：train_paddleclas
# 功能：封装基于深度学习的paddleclas训练命令
# 参数：
#   $1：配置文件名称
#   $2：方法变量
#   $3：训练数据集标签列表名称

# 注释：
#   获取配置文件
#   获取方法变量
#   获取训练数据集标签列表
#   获取验证数据集标签列表
#   构建训练命令
#   执行训练命令

export PATH=/home/musk/anaconda3/envs/paddledetection_attr/bin:$PATH  # 这个 PATH 是为了 nvidia 引用而设置的

function train_paddleclas() {
  # 检查参数个数
  if [ "$#" -ne 6 ]; then
    echo "Usage: train_paddleclas <config_file> <method_name> <dataset_name> <loss_name> <Pertinence true or false>"  # loss_name 可以为: None, MLL, MAA_01, MAA_04, MAA_07, MAA
    exit 9  # 参数数量不对，echo $? 为 9
  fi

  # 获取配置文件
  config_path=./ppcls/configs/PULC/person_attribute/$1  # 是个 yaml 文件

  # 获取方法变量
  method_name=$2

  # 获取训练数据集标签列表
  train_dataset_label_path=../upar_challenge/data/UPAR_dataset/$4_trainval.txt

  # 获取验证数据集标签列表
  eval_dataset_label_path=../upar_challenge/data/UPAR_dataset/$4_test.txt
  eval_model_path=output/$3-$5/$2/epoch_60

  # 通用参数配置
  universal="-o DataLoader.Train.sampler.batch_size=32 -o DataLoader.Eval.sampler.batch_size=32 -o Global.epochs=60 -o Arch.pretrained=True -o Global.checkpoints=None -o Global.pretrained_model=$eval_model_path -o Global.use_visualdl=True -o Global.output_dir=output/UPAR_dataset"

  # 是否使用新的评价指标
  Pertinence=$6

  if [ "$Pertinence" == "True" ]; then
    # universal="$universal -o Metric.Eval.0.ATTRMetric.Pertinence=True -o Metric.Eval.0.ATTRMetric.Pertinence_group=[[0,1,2], [4,5,6], [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32], [33, 34]]"
    universal="$universal -o Metric.Eval.0.ATTRMetric.Pertinence=True -o Metric.Eval.0.ATTRMetric.Pertinence_group=\[\[10,1,2\],\ \[4,5,6\],\ \[8,\ 9,\ 10,\ 11,\ 12,\ 13,\ 14,\ 15,\ 16,\ 17,\ 18,\ 19\],\ \[21,\ 22,\ 23,\ 24,\ 25,\ 26,\ 27,\ 28,\ 29,\ 30,\ 31,\ 32\],\ \[33,\ 34\]\]"
  else
    universal="$universal -o Metric.Eval.0.ATTRMetric.Pertinence=False"
  fi

  # 构建训练命令
  train_cmd="python tools/eval.py -c $config_path -o Arch.name=$method_name -o DataLoader.Train.dataset.cls_label_path=$train_dataset_label_path -o DataLoader.Eval.dataset.cls_label_path=$eval_dataset_label_path $universal"

  # 执行训练命令
  ## 打印命令行参数
  echo -e "\n\n\033[1;32m关键参数如下: \033[0m"
  echo "  配置文件：$config_path"
  echo "  方法: $method_name"
  echo "  训练数据集: $train_dataset_label_path"
  echo "  测试数据集: $eval_dataset_label_path"
  echo -e "\n\n\033[1;32m执行训练命令: \033[0m"
  echo "  $train_cmd"
  sleep 1
  eval $train_cmd
}

# 函数交互提示
# 使用方法：
#   train_paddleclas <配置文件名称> <方法变量> <训练数据集标签列表名称>
#   例如：
#     train_paddleclas MobileViT-UPAR-MAA.yaml MobileViT_S Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2

# 参数说明：
#   $1：配置文件名称，如 MobileViT-UPAR-MAA.yaml
#   $2：方法变量，如 MobileViT_S
#   $3：训练数据集标签列表名称，如 Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2

# 在其他地方调用
# 导入 train_paddleclas 函数
# 	source ./train_paddleclas.sh

# 训练 MobileViT-UPAR-MAA 模型
# 	train_paddleclas MobileViT-UPAR-MAA.yaml MobileViT_S Train_Market1501_PA100k_PETA_RAP2_test_Market1501_PA100k_PETA_RAP2
