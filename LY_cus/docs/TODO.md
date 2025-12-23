# 实验进程记录

## 实验目标

### paddle 项目知识

- [x] 1. 了解 `paddleClas` 项目的数据集划分方式
- [x] 2. 了解 `paddleClas` 项目的数据集格式
- [x] 3. 了解 `paddleClas` 项目的数据集预处理方式
- [x] 4. 了解 `paddleClas` 项目的数据集加载方式
- [x] 5. 了解 `paddleClas` 项目的数据集训练方式
- [x] 6. 了解 `paddleClas` 项目的数据集评估方式
- [ ] 7. 了解 `paddleClas` 项目的数据集推理方式
- [ ] 8. 了解 `paddleClas` 项目的数据集导出方式
- [ ] 9. 了解 `paddleClas` 项目的数据集部署方式

### 人物属性识别数据集

- [x] 1. 了解 `upar_dataset` 数据集的划分方式
- [x] 2. 了解 `upar_dataset` 数据集的数据格式
- [x] 3. 了解 `upar_dataset` 数据集的数据预处理方式
- [x] 4. 了解 `upar_dataset` 数据集的数据加载方式

### 人物属性识别方法研究

- [ ] 1. 复现论文：`UPAR: Unified Pedestrian Attribute Recognition and Person Retrieval` 和 `Rethinking of pedestrian attribute recognition: A reliable evaluation under zero-shot pedestrian identity setting` 中的方法和优化策略在 UPAR 数据集上的实验结果
- [ ] 2. 通过 `paddleClas` 项目中的 `ResNet50_vd` 模型在 UPAR 数据集上的实验结果，与论文中的实验结果进行对比

## TODO list

测试 paddle 中多种方法, 针对每个实验：

1. 交叉测试多种方法在多个数据集上的效果
2. 获得相应的结果，进一步分析 UPAR 论文实验
3. 对比相关 sota 方法

- [ ] 测试 `Rethinking` 中相关方法在 `upar_dataset` 数据集上的实验结果
- [ ] 测试 `Rethinking` 中相关方法在 `paddleClas` 项目中的实验结果
- [ ] 测试 `PaddleClas` 项目中的模型在 `upar_dataset` 数据集上的实验结果
  - [ ] `ResNet50_vd`

## 关键点

`PaddleClas` 中:

1. 加载预训练模型的代码位于: `ppcls/arch/backbone/legendary_models/pp_lcnet.py -> _load_pretrained(pretrained, model, model_url, use_ssld) :337` 中;
2. 数据集载入过程中出现路径错误的时候给予提示，更改了 `ppcls/data/dataloader/multilabel_dataset.py` 中的提示，增加了3句：`f"{self._cls_path} not exists"` 用来提示路径的配置;
3. 配置新的人物属性识别的后处理类: `ppcls/data/postprocess/__init__.py` 的 `PersonAttribute_UPAR`, 然后方法在 `ppcls/data/postprocess/attr_rec.py` 中实现了类 `class PersonAttribute_UPAR(object)`
4. 评估的返回值问题: `ppcls/engine/evaluation/classification.py` 的函数 `classification_eval(engine, epoch_id=0)` 中更改了返回的值类型. 原来返回的是 `return engine.eval_metric_func.attr_res()[0]` ,将其更改为了 `return engine.eval_metric_func.attr_res()` . 具体调用是在 `ppcls/engine/engine.py` 文件中. (目前估计有两处)

`PaddleDetection` 中:

1. 新增加了配置文件 `deploy/pipeline/config/infer_cfg_pphuman_LY_UPAR.yml` 测试性能;

`Rethink_of_PAR` 中:

1. 文件 `dataset/augmentation.py` 最后的 `assert False, 'xxxxxx'` 是什么意思呢? TODO: 分析代码并优化.
2. `dataset/pedes_attr/pedes.py`
    1. 首先增加数据集需要更新 `assert cfg.DATASET.NAME in ['PETA', 'PA100k', 'RAP', 'RAP2'], f'dataset name {cfg.DATASET.NAME} is not exist'`;
    2. `if 'label_idx' not in dataset_info.keys():` 中提到要判断属性字段 `label_idx`;
    3. 更新数据集的路径: `self.root_path`;
    4. 更改索引的类型: `# self.img_idx = dataset_info.partition[split]` -> `self.img_idx = np.array(dataset_info.partition[split], dtype=np.int8)`;
3. `models/backbone/swin_transformer.py` 更改预训练模型的路径;
4. `models/backbone/vit.py` 更改预训练模型的路径;

## 日常记录

2023年7月4日:
    今天已经将 `upar_dataset` 数据集整理分类好，其已经可以适用于 `paddleClas` 和 `Rethink` 两个项目中，注意在 `Rethink` 项目中，其数据集的划分方式与 `paddleClas` 项目中的划分方式不同。
    初步测试了 `Rethinking` 方法在 `upar_dataset` 数据集上的实验结果，其结果与论文中的结果相差较大，需要进一步调整参数，以及检查代码是否存在问题。
    1.

代码整理并上传至 `Codeup`

试验记录: [实验结果过程记录](https://thoughts.aliyun.com/workspaces/6492f7f3acfc93001a08e61a/folders/64a4108258c5ce00011dffd5)
