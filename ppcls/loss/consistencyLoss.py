import numpy as np
import paddle

from ppcls.loss.multilabelloss import MultiLabelLoss

def check_tensor_dim(target_tensor, output_numpy=2):  
    # 将Tensor转换为numpy数组以获取维度信息  
    numpy_target = paddle.to_tensor(target_tensor).numpy()  
    
    if numpy_target.ndim == output_numpy:  # 说明维度相同
        return numpy_target
    # 检查维度  
    elif numpy_target.ndim == 3 and output_numpy == 2:  # 如果是2维  
        # 如果维度大于网络输出的维度，则说明当前label的维度为3，目标维度为2，因此需要删除第二个维度
        numpy_target = numpy_target[:, 0, :]
        return numpy_target
    else:  
        # 否则报警  
        print("Invalid dimension, please check the tensor dimension.")


def cal_loss(output, target, reduction='mean'):
    eps = 1e-12
    # cur_weights = target * paddle.exp(1 - weights) + (1 - target) * paddle.exp(weights)
    # loss = cur_weights * (target * paddle.log(output + eps)) + ((1 - target) * paddle.log(1 - output + eps))
    loss = (target * paddle.log(output + eps).numpy()) + ((1 - target) * (paddle.log(1 - output + eps)).numpy())
    loss = paddle.Tensor(loss)

    if reduction is 'mean':
        return paddle.neg(paddle.mean(loss))
    elif reduction is 'sum':
        return paddle.neg(paddle.mean(loss))
    else:
        return paddle.neg(loss)  
    

class ConsistencyLoss(paddle.nn.Layer):
    def __init__(self, alpha=0.2):
        super(ConsistencyLoss, self).__init__()
        ## for SSC regularization
        self.NUM_ATTR = 40
        self.memory_semantic = paddle.zeros([self.NUM_ATTR, 1152]).cuda()
        self.memory_spatial = paddle.zeros([self.NUM_ATTR, 49]).cuda()

        self.alpha = alpha
        self.semantic_loss = SemanticConsistencyLoss()
        self.spatial_loss = SpatialConsistencyLoss()
        
        self.sigmoid = paddle.nn.Sigmoid()
        
        self.ci = 0
        
        self.MLL = MultiLabelLoss(weight_ratio=True, size_sum=True)

    def forward(self, outputs_tuple, gt_label, attr_len=40):
        outputs, feature, fc_weights = outputs_tuple
        fc_weights = fc_weights.T
        
        # print(f"LY: outputs.shape: {outputs.shape}, gt_label.shape: {gt_label.shape}")
        MLLloss = self.MLL(outputs, gt_label)["MultiLabelLoss"]
        
        if self.ci < 600:
            self.ci += 1
            return {"ConsistencyLossPre": MLLloss}
        
        gt_label = check_tensor_dim(gt_label, 2)        
        
        semantic_loss, self.memory_semantic = self.semantic_loss(outputs, gt_label, attr_len, feature, fc_weights, self.memory_semantic)
        spatial_loss, self.memory_spatial = self.spatial_loss(outputs, gt_label, attr_len, feature, fc_weights, self.memory_spatial)

        return {"ConsistencyLossPost": self.alpha * semantic_loss + (1 - self.alpha) * spatial_loss + 0.1*MLLloss}


class SemanticConsistencyLoss(paddle.nn.Layer):
    def __init__(self):
        super(SemanticConsistencyLoss, self).__init__()
        self.criterion_mse = paddle.nn.MSELoss()  # 创建均方误差（MSE）损失函数。
        self.thres = 0

    def forward(self, outputs, gt_label, attr_len, feature, fc_weights, memory_semantic):
        losses = paddle.zeros(shape=[attr_len], dtype=paddle.float32)  # 将losses张量初始化为零。
        
        b, hw, c = feature.shape
        h = w = int(np.sqrt(hw))
        feature = feature.transpose([0, 2, 1])  # [B, C, H*W]
        feature = feature.reshape([b, c, h, w])  # [B, C, H, W]  # 获取特征图的批量大小、通道数、高度和宽度。
        
        count = 0  # 将计数变量初始化为零。
        for a in range(attr_len):  # 遍历属性：
            all = []  # 为所有语义特征和具有该属性的行人的语义特征初始化空列表。
            quality = []
            for i, label in enumerate(gt_label):  # 从BS中取出单个行人，遍历行人：
                if label[a] == 1:  # 如果行人具有该属性：
                    cam = fc_weights[a].matmul(feature[i].reshape([c, h * w])).reshape((h, w))  # 计算行人和该属性的空间注意力图。
                    semantic = paddle.einsum('hw, chw -> c', cam, feature[i]) / (h * w)  # 计算行人的平均语义特征。
                    all.append(semantic)  # 将平均语义特征添加到所有语义特征列表中。
                    if outputs[i][a] > self.thres:  # 如果预测的属性概率大于阈值：
                        quality.append(semantic)  # 将平均语义特征添加到具有该属性的行人的语义特征列表中

            if not quality == []:  # 如果具有该属性的行人的语义特征列表不为空：
                count += 1  # 计数变量加一。
                quality = paddle.stack(quality)  # 将具有该属性的行人的语义特征列表转换为张量。
                quality = paddle.mean(quality, 0)  # 计算具有该属性的行人的平均语义特征。
                all = paddle.stack(all)  # 将所有语义特征列表转换为张量。
                all = paddle.mean(all, 0)  # 计算所有行人的平均语义特征。
                all = all / paddle.norm(all, 2)  # 将所有行人的平均语义特征归一化为单位长度。
                if paddle.mean(memory_semantic[a]) == 0:  # 如果该属性的平均语义特征的记忆为零：
                    losses[a] += self.criterion_mse(all, quality/paddle.norm(quality, 2))  # 计算该属性的平均语义特征和具有该属性的行人的平均语义特征之间的均方误差。
                    memory_semantic[a] = quality.detach().clone()  # 将具有该属性的行人的平均语义特征的记忆设置为该属性的平均语义特征。
                else:  # 如果该属性的平均语义特征的记忆不为零：
                    pre_q = memory_semantic[a] / paddle.norm(memory_semantic[a])  # 将该属性的平均语义特征的记忆归一化为单位长度。
                    quality = quality / paddle.norm(quality, 2)  # 将具有该属性的行人的平均语义特征归一化为单位长度。
                    quality = pre_q * (1 - 0.9) + 0.9 * quality  # 计算具有该属性的行人的平均语义特征的记忆。
                    losses[a] += self.criterion_mse(all, quality)  # 计算该属性的平均语义特征和具有该属性的行人的平均语义特征之间的均方误差。
                    memory_semantic[a] = quality.detach().clone()  # 将具有该属性的行人的平均语义特征的记忆设置为该属性的平均语义特征。

        if count == 0:  # 如果计数变量为零：
            return paddle.tensor([0.0], requires_grad=True).cuda(), memory_semantic  # 返回零损失和具有该属性的行人的平均语义特征的记忆。
        else:
            return losses.sum(), memory_semantic  # 返回损失和具有该属性的行人的平均语义特征的记忆。


class SpatialConsistencyLoss(paddle.nn.Layer):
    def __init__(self):
        super(SpatialConsistencyLoss, self).__init__()
        self.criterion_mse = paddle.nn.MSELoss()  # 创建均方误差（MSE）损失函数。
        self.thres = 0

    def forward(self, outputs, gt_label, attr_len, feature, fc_weights, memory_spatial):
        losses = paddle.zeros(shape=[attr_len], dtype=paddle.float32)  # 将losses张量初始化为零。
        
        b, hw, c = feature.shape
        h = w = int(np.sqrt(hw))
        feature = feature.transpose([0, 2, 1])  # [B, C, H*W]
        feature = feature.reshape([b, c, h, w])  # [B, C, H, W]  # 获取特征图的批量大小、通道数、高度和宽度。
        
        count = 0  # 将计数变量初始化为零。
        for a in range(attr_len):  # 遍历属性：
            all = []  # 为所有空间注意力图和具有该属性的行人的空间注意力图初始化空列表。
            quality = []  # 为具有该属性的行人的空间注意力图初始化空列表。
            for i, label in enumerate(gt_label):  # 遍历行人：
                if label[a] == 1:  # 如果行人具有该属性：
                    cam = fc_weights[a].matmul(feature[i].reshape([c, h * w]))  # 计算行人和该属性的空间注意力图。
                    all.append(cam)  # 将空间注意力图添加到所有空间注意力图列表中。
                    if outputs[i][a] > self.thres:  # 如果预测的属性概率大于阈值：
                        quality.append(cam)  # 将空间注意力图添加到具有该属性的行人的空间注意力图列表中。

            if not quality == []:  # 如果具有该属性的行人的空间注意力图列表不为空：
                count += 1  # 计数变量加一。
                quality = paddle.stack(quality)  # 将具有该属性的行人的空间注意力图列表转换为张量。
                quality = paddle.mean(quality, 0)  # 计算具有该属性的行人的平均空间注意力图。
                all = paddle.stack(all)  # 将所有空间注意力图列表转换为张量。
                all = paddle.mean(all, 0)  # 计算所有行人的平均空间注意力图。
                all = all / paddle.norm(all, 2)  # 将所有行人的平均空间注意力图归一化为单位长度。
                if paddle.mean(memory_spatial[a]) == 0:  # 如果该属性的平均空间注意力图的记忆为零：
                    losses[a] += self.criterion_mse(all, quality/paddle.norm(quality, 2))  # 计算该属性的平均空间注意力图和具有该属性的行人的平均空间注意力图之间的均方误差。
                    memory_spatial[a] = quality.detach().clone()  # 将具有该属性的行人的平均空间注意力图的记忆设置为该属性的平均空间注意力图。
                else:  # 如果该属性的平均空间注意力图的记忆不为零：
                    pre_q = memory_spatial[a] / paddle.norm(memory_spatial[a])  # 将该属性的平均空间注意力图的记忆归一化为单位长度。
                    quality = quality / paddle.norm(quality, 2)  # 将具有该属性的行人的平均空间注意力图归一化为单位长度。
                    quality = pre_q * (1 - 0.9) + 0.9 * quality  # 计算具有该属性的行人的平均空间注意力图的记忆。
                    losses[a] += self.criterion_mse(all, quality)  # 计算该属性的平均空间注意力图和具有该属性的行人的平均空间注意力图之间的均方误差。
                    memory_spatial[a] = quality.detach().clone()  # 将具有该属性的行人的平均空间注意力图的记忆设置为该属性的平均空间注意力图。

        if count == 0:  # 如果计数变量为零：
            return paddle.tensor([0.0], requires_grad=True).cuda(), memory_spatial  # 返回零损失和具有该属性的行人的平均空间注意力图的记忆。
        else:  # 如果计数变量不为零：
            return losses.sum(), memory_spatial  # 返回损失和具有该属性的行人的平均空间注意力图的记忆。
        