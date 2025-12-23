# PaddleClas 全流程示例

> <https://github.com/PaddlePaddle/PaddleClas/blob/release/2.5/docs/zh_CN/models/PULC/PULC_person_attribute.md>
> <https://codeup.aliyun.com/5f9d76805dbd287006142bb1/DL/paddle/PaddleClas/blob/release/2.5/docs/zh_CN/models/PULC/PULC_person_attribute.md>

## 1. 模型和应用场景介绍

该案例提供了用户使用 PaddleClas 的超轻量图像分类方案（PULC，Practical Ultra Lightweight image Classification）快速构建轻量级、高精度、可落地的人体属性识别模型。该模型可以广泛应用于行人分析、行人跟踪等场景。

下表列出了不同人体属性识别模型的相关指标，前三行展现了使用 SwinTransformer_tiny、Res2Net200_vd_26w_4s 和 MobileNetV3_small_x0_35 作为 backbone 训练得到的模型的相关指标，第四行至第七行依次展现了替换 backbone 为 PPLCNet_x1_0、使用 SSLD 预训练模型、使用 SSLD 预训练模型 + EDA 策略、使用 SSLD 预训练模型 + EDA 策略 + SKL-UGI 知识蒸馏策略训练得到的模型的相关指标。

| 模型 | mA（%） | 延时（ms） | 存储（M） | 策略 |
|-------|-----------|----------|---------------|---------------|
| Res2Net200_vd_26w_4s  | 81.25 | 77.51  | 293 | 使用ImageNet预训练模型 |
| SwinTransformer_tiny  | 80.17 | 89.51  | 111 | 使用ImageNet预训练模型 |
| MobileNetV3_small_x0_35  | 70.79 | 2.90  | 1.7 | 使用ImageNet预训练模型 |
| PPLCNet_x1_0  | 76.31 | 2.01  | 7.1 | 使用ImageNet预训练模型 |
| PPLCNet_x1_0  | 77.31 | 2.01  | 7.1 | 使用SSLD预训练模型 |
| PPLCNet_x1_0  | 77.71 | 2.01  | 7.1 | 使用SSLD预训练模型+EDA策略|
| <b>PPLCNet_x1_0<b>  | <b>78.59<b> | <b>2.01<b>  | <b>7.1<b> | 使用SSLD预训练模型+EDA策略+SKL-UGI知识蒸馏策略|

从表中可以看出，backbone 为 Res2Net200_vd_26w_4s 和 SwinTransformer_tiny 时精度较高，但是推理速度较慢。将 backbone 替换为轻量级模型 MobileNetV3_small_x0_35 后，速度可以大幅提升，但是精度也大幅下降。将 backbone 替换为 PPLCNet_x1_0 时，精度较 MobileNetV3_small_x0_35 高 5.5%，于此同时，速度更快。在此基础上，使用 SSLD 预训练模型后，在不改变推理速度的前提下，精度可以提升 1%，进一步地，当融合EDA策略后，精度可以再提升 0.4%，最后，在使用 SKL-UGI 知识蒸馏后，精度可以继续提升 0.88%。此时，PPLCNet_x1_0 的精度与 SwinTransformer_tiny 仅相差1.58%，但是速度快 44 倍。关于 PULC 的训练方法和推理部署方法将在下面详细介绍。

**备注：**

* 延时是基于 Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz 测试得到，开启 MKLDNN 加速策略，线程数为10。
* 关于PP-LCNet的介绍可以参考[PP-LCNet介绍](../ImageNet1k/PP-LCNet.md)，相关论文可以查阅[PP-LCNet paper](https://arxiv.org/abs/2109.15099)。

## 2. 准备工作

### 2.1 变量

```bash
export CUDA_VISIBLE_DEVICES=0
export ATTRIBUTE_DIR=${HOME}/project/code/Paddle_attribute/PaddleClas
export OWN_FLAG=LY_cus
export OWN_DIR=${ATTRIBUTE_DIR}/${OWN_FLAG}

```

### 2.2 创建环境

```bash
conda create -n paddledetection_attr python=3.8 -y
conda activate paddledetection_attr
```

### 2.3 安装 paddlepaddle-gpu

更多的版本需求，请参照[飞桨官网安装文档](https://www.paddlepaddle.org.cn/install/quick)中的说明进行操作。

```bash
conda install paddlepaddle-gpu==2.4.2 cudatoolkit=11.6 -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/Paddle/ -c conda-forge -y
```

### 2.4 安装 paddleclas

```bash
pip3 install paddleclas
```

## 3. 快速体验模型

### 3.1 下载 PULC 测试数据

```bash
mkdir -p ${OWN_FLAG}/download/PULC
wget https://paddleclas.bj.bcebos.com/data/PULC/pulc_demo_imgs.zip -O ${OWN_FLAG}/download/PULC/pulc_demo_imgs.zip
mkdir -p ${OWN_FLAG}/dataset_test/PULC
unzip ${OWN_FLAG}/download/PULC/pulc_demo_imgs.zip -d ${OWN_FLAG}/dataset_test/PULC
```

### 3.2 快速测试

在 `shell bash` 中预测

```bash
paddleclas --model_name=person_attribute --infer_imgs=LY_cus/dataset_test/PULC/pulc_demo_imgs/person_attribute/090004.jpg
# paddleclas --model_name=person_attribute --infer_imgs=${OWN_FLAG}/dataset_test/PULC/pulc_demo_imgs/person_attribute/090004.jpg
```

在 `python` 中预测

**备注**：`model.predict()` 为可迭代对象（`generator`），因此需要使用 `next()` 函数或 `for` 循环对其迭代调用。每次调用将以 `batch_size` 为单位进行一次预测，并返回预测结果, 默认 `batch_size` 为 1，如果需要更改 `batch_size`，实例化模型时，需要指定 `batch_size`，如 `model = paddleclas.PaddleClas(model_name="person_attribute",  batch_size=2)`, 使用默认的代码返回结果示例如下：

```bash
>>> result
[{'attributes': ['Male', 'Age18-60', 'Back', 'Glasses: False', 'Hat: False', 'HoldObjectsInFront: False', 'Backpack', 'Upper: LongSleeve UpperPlaid', 'Lower:  Trousers', 'No boots'], 'output': [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1], 'filename': 'pulc_demo_imgs/person_attribute/090004.jpg'}]
```

```python
import paddleclas
model = paddleclas.PaddleClas(model_name="person_attribute")
result = model.predict(input_data="pulc_demo_imgs/person_attribute/090004.jpg")  # 路径需要根据需要修改
print(next(result))
```

## 4. 训练与评估

### 4.1 下载公开数据集 [pa100k 数据集](https://www.v7labs.com/open-datasets/pa-100k)

部分数据可视化如下所示。

<div align="center">
<img src="../../../images/PULC/docs/person_attribute_data_demo.png"  width = "500" />
</div>

我们将原始数据转换成了 PaddleClas 多标签可读的数据格式，可以直接下载。

进入 PaddleClas 目录。

```bash
wget https://paddleclas.bj.bcebos.com/data/PULC/pa100k.tar -O ${OWN_FLAG}/download/PULC/pa100k.tar
tar -xvf ${OWN_FLAG}/download/PULC/pa100k.tar -C ${OWN_FLAG}/dataset/PULC
```

### 4.2 训练

```bash
python3 -m paddle.distributed.launch --gpus="0" tools/train.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY.yaml
python3 -m paddle.distributed.launch --gpus="0" tools/train.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY_UPAR.yaml
```

### 4.3 评估

```bash
python3 tools/eval.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY.yaml -o Global.pretrained_model="output/pa100k/PPLCNet_x1_0/best_model"
python3 tools/eval.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY_UPAR.yaml -o Global.pretrained_model="output/UPAR/PPLCNet_x1_0/best_model"
```

### 4.4 预测

```bash
python3 tools/infer.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY.yaml -o Global.pretrained_model=output/pa100k/PPLCNet_x1_0/best_model
python3 tools/infer.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY_UPAR.yaml -o Global.pretrained_model=output/UPAR/PPLCNet_x1_0/best_model
```

> 说明, 如果要自己定义输出的后处理, 则需要更改: `ppcls/data/postprocess/attr_rec.py` 和 `ppcls/data/postprocess/__init__.py` 函数
> <https://github.com/PaddlePaddle/PaddleDetection/blob/0128c6d6ef0c846bcbb272960d8b20d80948f3fa/docs/advanced_tutorials/customization/pphuman_attribute.md>
> 更改： /home/musk/project/code/Paddle_attribute/PaddleClas/ppcls/engine/evaluation/classification.py 以便于可视化 train 过程。

## 5. 模型压缩

### 5.1 SKL-UGI 知识蒸馏

SKL-UGI 知识蒸馏是 PaddleClas 提出的一种简单有效的知识蒸馏方法，关于该方法的介绍，可以参考[SKL-UGI 知识蒸馏](../../training/advanced/ssld.md)。

#### 5.1.1 教师模型训练

复用 `ppcls/configs/PULC/person_attribute/PPLCNet_x1_0.yaml` 中的超参数，训练教师模型。

验证集的最佳指标为 `80.10%` 左右，当前教师模型最好的权重保存在 `output/ResNet101_vd/best_model.pdparams`。

训练脚本如下：

```bash
python3 -m paddle.distributed.launch --gpus="0" tools/train.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY.yaml -o Arch.name=ResNet101_vd
python3 -m paddle.distributed.launch --gpus="0" tools/train.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY_UPAR.yaml -o Arch.name=ResNet101_vd
```

```bash
# 测试一下
python3 tools/eval.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY_UPAR.yaml -o Global.pretrained_model="output/UPAR/ResNet101_vd/best_model"
```

#### 5.1.2 蒸馏训练

配置文件`ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_Distillation.yaml`提供了`SKL-UGI知识蒸馏策略`的配置。该配置将`ResNet101_vd`当作教师模型，`PPLCNet_x1_0`当作学生模型。

验证集的最佳指标为 `78.5%` 左右，当前模型最好的权重保存在 `output/DistillationModel/best_model_student.pdparams`。

训练脚本如下：

```bash
python3 -m paddle.distributed.launch --gpus="0" tools/train.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_Distillation_LY.yaml -o Arch.models.0.Teacher.pretrained=output/ResNet101_vd/best_model
```

## 6. 超参搜索

在 [4.2 节] 和 [5.1 节] 所使用的超参数是根据 PaddleClas 提供的 `超参数搜索策略` 搜索得到的，如果希望在自己的数据集上得到更好的结果，可以参考[超参数搜索策略](../../training/PULC.md#4-超参搜索)来获得更好的训练超参数。

**备注：** 此部分内容是可选内容，搜索过程需要较长的时间，您可以根据自己的硬件情况来选择执行。如果没有更换数据集，可以忽略此节内容。

## 7. 模型推理部署

### 7.1 推理模型准备

Paddle Inference 是飞桨的原生推理库， 作用于服务器端和云端，提供高性能的推理能力。相比于直接基于预训练模型进行预测，Paddle Inference可使用MKLDNN、CUDNN、TensorRT 进行预测加速，从而实现更优的推理性能。更多关于Paddle Inference推理引擎的介绍，可以参考[Paddle Inference官网教程](https://www.paddlepaddle.org.cn/documentation/docs/zh/guides/infer/inference/inference_cn.html)。

当使用 Paddle Inference 推理时，加载的模型类型为 inference 模型。本案例提供了两种获得 inference 模型的方法，如果希望得到和文档相同的结果，请选择[直接下载 inference 模型](#6.1.2)的方式。

#### 7.1.1 基于训练得到的权重导出 inference 模型

此处，我们提供了将权重和模型转换的脚本，执行该脚本可以得到对应的 inference 模型：

```bash
python3 tools/export_model.py -c ./ppcls/configs/PULC/person_attribute/PPLCNet_x1_0_LY.yaml -o Global.pretrained_model=output/DistillationModel/best_model_student -o Global.save_inference_dir=deploy/models/PPLCNet_x1_0_person_attribute_infer
```

执行完该脚本后会在 `deploy/models/` 下生成 `PPLCNet_x1_0_person_attribute_infer` 文件夹。

**备注：** 此处的最佳权重是经过知识蒸馏后的权重路径，如果没有执行知识蒸馏的步骤，最佳模型保存在`output/PPLCNet_x1_0/best_model.pdparams`中。

`models` 文件夹下应有如下文件结构：

```bash
├── PPLCNet_x1_0_person_attribute_infer
│   ├── inference.pdiparams
│   ├── inference.pdiparams.info
│   └── inference.pdmodel
```

#### 7.1.2 直接下载 inference 模型

[7.1 小节] 提供了导出 inference 模型的方法，此处也提供了该场景可以下载的 inference 模型，可以直接下载体验。
解压完毕后，`models` 文件夹下应有如下文件结构：

```bash
├── person_attribute_infer
│   ├── inference.pdiparams
│   ├── inference.pdiparams.info
│   └── inference.pdmodel
```

```bash
mkdir -p ${OWN_FLAG}/download/deploy/models
mkdir -p ${OWN_FLAG}/deploy/models
wget https://paddleclas.bj.bcebos.com/models/PULC/person_attribute_infer.tar -O ${OWN_FLAG}/download/deploy/models/person_attribute_infer.tar && tar -xf ${OWN_FLAG}/download/deploy/models/person_attribute_infer.tar -C ${OWN_FLAG}/deploy/models
```

### 7.2 基于 Python 预测引擎推理

#### 7.2.1 预测单张图像

返回工程路径下的 `deploy` 目录，运行下面的命令，对图像 `./images/PULC/person_attribute/090004.jpg` 进行行人属性识别。

> 注意： `deploy` 目录下

```bash
# 使用下面的命令使用 GPU 进行预测
#python python/predict_cls.py -c configs/PULC/person_attribute/inference_person_attribute.yaml -o Global.use_gpu=True
python python/predict_cls.py -c configs/PULC/person_attribute/inference_person_attribute_LY.yaml -o Global.use_gpu=True  # 如果是自己训练的模型，需要修改配置文件中的 inference_model_dir 字段
# 使用下面的命令使用 CPU 进行预测
python python/predict_cls.py -c configs/PULC/person_attribute/inference_person_attribute.yaml -o Global.use_gpu=False
```

#### 7.2.2 基于文件夹的批量预测

如果希望预测文件夹内的图像，可以直接修改配置文件中的 `Global.infer_imgs` 字段，也可以通过下面的 `-o` 参数修改对应的配置。

```bash
# 使用下面的命令使用 GPU 进行预测，如果希望使用 CPU 预测，可以在命令后面添加 -o Global.use_gpu=False
python python/predict_cls.py -c configs/PULC/person_attribute/inference_person_attribute.yaml -o Global.infer_imgs="./images/PULC/person_attribute/"
```

### 7.3 基于 C++ 预测引擎推理

PaddleClas 提供了基于 C++ 预测引擎推理的示例，您可以参考[服务器端 C++ 预测](../../deployment/image_classification/cpp/linux.md)来完成相应的推理部署。如果您使用的是 Windows 平台，可以参考[基于 Visual Studio 2019 Community CMake 编译指南](../../deployment/image_classification/cpp/windows.md)完成相应的预测库编译和模型预测工作。

### 7.4 服务化部署

Paddle Serving 提供高性能、灵活易用的工业级在线推理服务。Paddle Serving 支持 RESTful、gRPC、bRPC 等多种协议，提供多种异构硬件和多种操作系统环境下推理解决方案。更多关于Paddle Serving 的介绍，可以参考[Paddle Serving 代码仓库](https://github.com/PaddlePaddle/Serving)。

PaddleClas 提供了基于 Paddle Serving 来完成模型服务化部署的示例，您可以参考[模型服务化部署](../../deployment/image_classification/paddle_serving.md)来完成相应的部署工作。

### 7.5 端侧部署

Paddle Lite 是一个高性能、轻量级、灵活性强且易于扩展的深度学习推理框架，定位于支持包括移动端、嵌入式以及服务器端在内的多硬件平台。更多关于 Paddle Lite 的介绍，可以参考[Paddle Lite 代码仓库](https://github.com/PaddlePaddle/Paddle-Lite)。

PaddleClas 提供了基于 Paddle Lite 来完成模型端侧部署的示例，您可以参考[端侧部署](../../deployment/image_classification/paddle_lite.md)来完成相应的部署工作。

### 7.6 Paddle2ONNX 模型转换与预测

Paddle2ONNX 支持将 PaddlePaddle 模型格式转化到 ONNX 模型格式。通过 ONNX 可以完成将 Paddle 模型到多种推理引擎的部署，包括TensorRT/OpenVINO/MNN/TNN/NCNN，以及其它对 ONNX 开源格式进行支持的推理引擎或硬件。更多关于 Paddle2ONNX 的介绍，可以参考[Paddle2ONNX 代码仓库](https://github.com/PaddlePaddle/Paddle2ONNX)。

PaddleClas 提供了基于 Paddle2ONNX 来完成 inference 模型转换 ONNX 模型并作推理预测的示例，您可以参考[Paddle2ONNX 模型转换与预测](../../deployment/image_classification/paddle2onnx.md)来完成相应的部署工作。

## 目录

* [paddle2onnx 模型转化与预测](#paddle2onnx-模型转化与预测)
  * [1. 环境准备](#1-环境准备)
  * [2. 模型转换](#2-模型转换)
  * [3. onnx 预测](#3-onnx-预测)

## 1. 环境准备

需要准备 Paddle2ONNX 模型转化环境，和 ONNX 模型预测环境。

Paddle2ONNX 支持将 PaddlePaddle inference 模型格式转化到 ONNX 模型格式，算子目前稳定支持导出 ONNX Opset 9~11。
更多细节可参考 [Paddle2ONNX](https://github.com/PaddlePaddle/Paddle2ONNX#paddle2onnx)

* 安装 Paddle2ONNX

    ```shell
    pip install paddle2onnx
    ```

* 安装 ONNX 推理引擎

    ```shell
    pip install onnxruntime
    ```

下面以刚刚训练完成的 `deploy/models/PPLCNet_x1_0_person_attribute_infer` 为例，介绍如何将 PaddlePaddle inference 模型转换为 ONNX 模型，并基于 ONNX 引擎预测。

## 2. 模型转换

* ResNet50_vd inference模型下载

    略

* 模型转换

    使用 Paddle2ONNX 将 Paddle 静态图模型转换为 ONNX 模型格式：

    ```shell
    paddle2onnx --model_dir=./models/PPLCNet_x1_0_person_attribute_infer/     --model_filename=inference.pdmodel     --params_filename=inference.pdiparams --save_file=./models/PPLCNet_x1_0_person_attribute_infer/inference.onnx --opset_version=10     --enable_onnx_checker=True

    ```

转换完毕后，生成的ONNX 模型 `inference.onnx` 会被保存在 `./models/PPLCNet_x1_0_person_attribute_infer/` 路径下

## 3. onnx 预测

执行如下命令：

```shell
python python/predict_cls.py -c configs/PULC/person_attribute/inference_person_attribute_LY.yaml -o Global.use_onnx=True -o Global.use_gpu=False -o Global.inference_model_dir=./models/PPLCNet_x1_0_person_attribute_infer
```

结果如下：

```bash
090004.jpg:      {'attributes': ['Male', 'Age18-60', 'Back', 'Glasses: False', 'Hat: False', 'HoldObjectsInFront: False', 'Backpack', 'Upper: LongSleeve UpperPlaid', 'Lower:  Trousers', 'No boots'], 'output': [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1]}
```
