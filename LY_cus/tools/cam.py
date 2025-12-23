import math
import paddle
import paddle.nn as nn

import cv2
import numpy as np
from PIL import Image
import paddle
import numpy as np
import cv2
import matplotlib.pyplot as plt



class CAM:
    '''
    Base Class
    '''
    def __init__(self, model, use_gpu, preprocess, layer_name=None):  
        if layer_name is None:
            self.layer_name = self._get_layer_name(model) 
        else:
            self.layer_name = layer_name
            
        # self.model = model.eval().to(device)
        paddle.set_device('gpu:0') if use_gpu else paddle.set_device('cpu')
        model.eval()
        self.model = model
        self.prep = preprocess
        self.feature = {}

        self._register_hook()
        
    def get_heatmap(self, img):
        pass
                                         
        """
        获取深度学习模型中的层名称，该模型应用于绘制热图。
            1. 该函数通过迭代模型的层并查找全局平均池化层之前的最后一层来工作。
                在全局平均池化之前绘制最后一层的热图可以显示输入图像的哪些部分对模型的预测最重要。
                为更深的层绘制热图可以显示模型如何将来自输入图像不同部分的信息组合起来进行预测。
            2. 如果找不到此类层，则函数将引发ValueError异常。否则，函数将返回图层的名称。
        """
    def _get_layer_name(self, model):
        layer_name = None
        print(f"self.model.named_sublayers(): \n{self.model.named_sublayers()}")
        for name, module in model.named_sublayers():  # named_sublayers, parameters  # torch 中为： model.named_modules
            # Turn off inplace computation for all modules
            # 在 PyTorch 中，inplace 是一个可选参数，表示是否在原地执行操作。
            #   如果设置为 True，则操作将直接修改输入张量，而不是创建一个新的张量。
            #   这可以减少计算和内存开销，但也可能会导致意外的错误。
            if hasattr(module, 'inplace'):
                module.inplace = False

            # If the module is a GAP layer, store the name of the previous module
            if isinstance(module, (nn.AdaptiveAvgPool2d, nn.AvgPool2d)):
                layer_name = last_name
            last_name = name
        
        # If no GAP layer is found, raise a ValueError
        if layer_name is None:
            raise ValueError('Defaultly use the last layer before global average ' 
                             'pooling to plot heatmap. However, There is no such '
                             'layer in this model.\n'
                             'So you need to specify the layer to plot heatmap.\n'
                             'Arg "layer_name" is the layer you should specify.\n'
                             'Generally, the layer is deeper, the interpretaton ' 
                             'is better.')

        return layer_name

    # def _forward_hook(self, module, x, y):
    #     self.feature['output'] = y
    
    def _forward_hook(self, module, input, output):
        self.feature['output'] = output

    def _register_hook(self):
        """
        对代码进行了修改，可以指定大层最后一层作为可视化的层
        """
        print(f"self.model.named_sublayers(): \n{list(self.model._sub_layers)}")
        pre_name = ''  # 用于记录上一层的名称
        pre_model = ''  # 用于记录上一层的模型
        diff_flag = False  # 用于记录是否找到了指定的层
        for name, module in self.model.named_sublayers():  # torch: named_modules
            if name.startswith(self.layer_name):
                if diff_flag is False:
                    diff_flag = True
                pre_name = name
                pre_model = module
                # module.register_forward_hook(self._forward_hook)
                # module.register_forward_pre_hook(self._forward_hook)
            if diff_flag and not name.startswith(self.layer_name):  # 如果找到了指定的层，且当前层不是指定的层
                print(f"hook name: {pre_name}")
                pre_model.register_forward_post_hook(self._forward_hook)  # 注册钩子函数

                break
        else:
            print(f"self.model.named_sublayers(): \n{list(self.model._sub_layers)}")
            raise ValueError(f'There is no layer named "{self.layer_name}" in the model')

    def _check(self, feature):
        print(f"feature.shape: {feature.shape}")
            
        if feature.ndim != 4 or feature.shape[2] * feature.shape[3] == 1:
            raise ValueError(f'Got invalid shape of feature map: {feature.shape}, '
                              'please specify another layer to plot heatmap.') 


"""
在 EigenCAM 函数中，特征的形状为 (batch_size, channel_num, height, width)。
在计算热图时，特征首先会被降维为 (batch_size, channel_num, 1, 1)。
然后，特征会与第一个主成分相乘，并对结果求和。
这将得到一个形状为 (batch_size, channel_num, height, width) 的热图。

Returns:
    _type_: _description_
"""
class EigenCAM(CAM):
    def __init__(self, model, use_gpu, preprocess, layer_name=None):
        super().__init__(model, use_gpu, preprocess, layer_name)

    def get_heatmap(self, img):
        with paddle.no_grad():
            # 计算热图。
            #   该函数首先使用预处理函数对输入图像进行预处理，并将预处理后的图像转换为 PyTorch 张量。
            #   然后，该函数使用模型对图像进行预测，并获取模型的输出。
            #   接着，该函数获取模型输出的特征，并检查特征的形状是否正确。
            tensor = self.prep(img)[None, ...]  # 将预处理后的输入图像转换为形状为 (1, C, H, W) 的张量，并将其复制到指定的设备上。
            output = self.model(tensor)
            feature = self.feature['output']
            
            if feature.ndim == 3:  # 应用于 transformer 网络
                # transformer 为：B L C
                feature = feature.transpose([0, 2, 1])  # B C L
                B, C, L = feature.shape
                H = W = int(math.sqrt(L))
                # 由 B C L 转换为 B C H W
                feature = feature.reshape([B, C, H, W])
            
            self._check(feature)
            
            # 使用 PCA 对特征进行降维。
            #   该函数使用 PyTorch 的 torch.linalg.svd() 函数对特征进行奇异值分解，并获取特征的第一个主成分。
            _, _, vT = paddle.linalg.svd(feature)
            v1 = vT[:, :, 0, :][..., None, :]  # 获取特征的第一个主成分，并将其转换为形状为 (batch_size, channel_num, 1, W) 的张量。
            
            # 计算热图。该函数将特征与第一个主成分相乘，并对结果求和。这将得到一个表示图像中重要区域的热图。
            repeat_times = [1, 1, v1.shape[3], 1]
            # 使用 paddle.repeat 函数对 v1 进行重复操作
            repeated_feature = paddle.tile(v1, repeat_times)
            cam = feature @ repeated_feature
            # cam = feature @ v1.repeat(1, 1, v1.shape[3], 1)  # 将特征与第一个主成分相乘，并对结果求和。这将得到一个形状为 (batch_size, channel_num, width, width) 的热图。
            
            cam = cam.sum(1)  # 对所有的通道进行相加
            # 对热图进行后处理。
            #   该函数将热图的值归一化为 0 到 255 之间的值，并将其转换为 NumPy 数组。
            #   然后，该函数使用 OpenCV 将热图调整为与输入图像相同的大小，并使用 OpenCV 将热图应用于输入图像，以生成叠加图像。
            cam -= cam.min()
            cam = cam / cam.max() * 255
            cam = cam.cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
            cam = cv2.resize(cam, img.size)
            cam = cv2.applyColorMap(cam, cv2.COLORMAP_JET)        

            # 如果输入图像不是 NumPy 数组，则将其转换为 NumPy 数组。
            if not isinstance(img, np.ndarray):
                img = np.asarray(img)

            # 生成叠加图像。该函数将输入图像和热图进行叠加，并将叠加结果转换为 NumPy 数组。
            overlay = np.uint8(0.6 * img + 0.4 * cam)
            # overlay = np.uint8(0.8 * img + 0.2 * cam)

        return output, overlay
    
