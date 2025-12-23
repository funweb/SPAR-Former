# 增加/编辑 yaml 配置文件的注意事项

1. Global 中注意 image_shape； 添加： use_multilabel: True
2. Arch 中 pretrained: True
3. Loss 中损失函数的选择
4. Optimizer 遵循 ppcls/configs/ImageNet 文件夹下的配置
5. DataLoader 中增加数据增强方法，包括 Train 和 Eval

```yaml
        - ResizeImage:
            size: [192, 256]
        - Padv2:
            size: [212, 276]
            pad_mode: 1
            fill_value: 0
        - RandomCropImage:
            size: [192, 256]
```

6. Infer 中后处理方法

```yaml
  PostProcess:
    name: PersonAttribute
    threshold: 0.5  #default threshold
    glasses_threshold: 0.3  #threshold only for glasses
    hold_threshold: 0.6 #threshold only for hold
```

7. Metric 评价指标

```yaml
Metric:
  Eval:
    - ATTRMetric:

```


## 方法列表

```yaml
ppcls/configs/ImageNet/ResNet:
- ResNet50
- ResNet101
- ResNet200_vd

MobileNetV3-UPAR-MAA:
- MobileNetV3_large_x1_0
- MobileNetV3_small_x1_0
```

## 评价指标

```yaml
Metric:
  Eval:
    - ATTRMetric:
        Pertinence: False
        Pertinence_group: [[0,1,2], [4,5,6], [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32], [33, 34]]
```