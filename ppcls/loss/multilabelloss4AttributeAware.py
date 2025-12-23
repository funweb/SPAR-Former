import paddle
import paddle.nn as nn
import paddle.nn.functional as F

"""
根据给定的正负样本比例计算样本权重
    首先，函数计算正样本的权重pos_weights和负样本的权重neg_weights，通过将targets与1 - ratio相乘得到正样本权重，将1 - targets与ratio相乘得到负样本权重。
    然后，将正样本权重和负样本权重相加，并经过指数运算得到最终的样本权重weights。
    最后，对于RAP数据加载器，如果targets的元素为2（表示带有或不带有平滑的标签），则将这些权重置为0，以确保权重在有效范围内。
    输出为计算得到的样本权重weights，形状与输入的真实标签targets相同。
input:
    targets：真实标签，形状为[N, 1]或[N, C]，其中N是批量大小，C是类别数。
    ratio：正负样本的比例。
output:
    weights：样本权重，形状与targets相同。
"""
def ratio2weight(targets, ratio, alpha=1):
    
    # paddle 中原始的实现
    pos_weights = targets * (1. - ratio)
    neg_weights = (1. - targets) * ratio
    weights = paddle.exp(neg_weights + pos_weights)

    # for RAP dataloader, targets element may be 2, with or without smooth, some element must great than 1
    weights = weights - weights * (targets > 1)
    
    # print(f"LY_Paddle: ratio2weight: weights: {weights}")
    
    # ---- AAAI ---- Z. Tan, Y. Yang, J. Wan, G. Guo, and S. Z. Li, “Relation-aware pedestrian attribute recognition with graph convolutional networks,” in Proc. AAAI Conf. Artif. Intell., vol. 34, no. 07, 2020, pp. 12 055–12 062
    # print(f"type(targets): {type(targets)}, rype(ratio): {type(ratio)}")
    # ratio[ratio == 0] = 1e-6  # 为了避免出现0，将0替换为1e-6
    # ratio[ratio == 1] = 0.9999  # 为了避免出现1，将1替换为0.9999

    # pos_weights = paddle.sqrt(1 / (2 * paddle.sqrt(ratio))) * targets
    # neg_weights = paddle.sqrt(1 / (2 * (1 - paddle.sqrt(ratio)))) * (1 - targets)
    # weights = (pos_weights + neg_weights)/2
    # weights = paddle.where(targets > 1, paddle.to_tensor(0.0, dtype='float32'), weights)
    # print(f"LY_AAAI: ratio2weight: weights: {weights}")
    
    # ---- CVPR ---- S. Zhang, Z. Li, S. Yan, X. He, and J. Sun, “Distribution alignment: A unified framework for long-tail visual recognition.” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., 2021.
    ratio[ratio == 0] = 1e-6  # 为了避免出现0，将0替换为1e-6
    ratio[ratio == 1] = 0.9999  # 为了避免出现1，将1替换为0.9999
    pos_weights = targets * (paddle.pow(1. / ratio, alpha) / (paddle.pow(1. / ratio, alpha) + paddle.pow(1. / (1. - ratio), alpha)))
    neg_weights = (1. - targets) * (paddle.pow(1. / (1. - ratio), alpha) / (paddle.pow(1. / ratio, alpha) + paddle.pow(1. / (1. - ratio), alpha)))
    weights = pos_weights + neg_weights
    
    return weights


class MultiLabelLoss4AttributeAware(nn.Layer):
    """
    Multi-label loss
    """

    """
    input:
        epsilon：标签平滑因子，用于防止模型过拟合。默认为None。
        size_sum：是否对每个样本的所有类别的损失求和后再求平均值。默认为False。
        weight_ratio：是否使用正负样本比例计算样本权重。默认为False。
    """
    def __init__(self, epsilon=None, size_sum=False, weight_ratio=False, alpha=1):
        super().__init__()
        if epsilon is not None and (epsilon <= 0 or epsilon >= 1):
            epsilon = None
        self.epsilon = epsilon
        self.weight_ratio = weight_ratio
        self.size_sum = size_sum
        self.alpha = alpha

    """
    对标签进行平滑处理
        首先判断输入标签的维度和形状，如果标签的维度为1或者最后一维不等于类别数，则使用F.one_hot将标签转换为one-hot编码形式。
        然后，使用F.label_smooth对one-hot编码的标签进行平滑处理，其中平滑因子为实例变量epsilon。
        最后，将平滑后的标签重塑为形状为[N, C]的张量，并返回结果。
    input:
        target：真实标签，形状为[N, 1]或[N, C]，其中N是批量大小，C是类别数。
        class_num：类别数。输出：平滑后的标签，形状为[N, C]。
    """
    def _labelsmoothing(self, target, class_num):
        if target.ndim == 1 or target.shape[-1] != class_num:
            one_hot_target = F.one_hot(target, class_num)
        else:
            one_hot_target = target
        soft_target = F.label_smooth(one_hot_target, epsilon=self.epsilon)
        soft_target = paddle.reshape(soft_target, shape=[-1, class_num])
        return soft_target

    """
    计算二元交叉熵损失
        首先，如果实例变量weight_ratio为True，则将真实标签分为两部分：标签本身和对应的正负样本比例。
        然后，如果实例变量epsilon不为None，则对真实标签进行平滑处理。
        接下来，使用PaddlePaddle的F.binary_cross_entropy_with_logits函数计算二元交叉熵损失，
            其中预测值为模型的输出预测input，真实值为经过处理的真实标签target，并且设置reduction为'none'，表示不对损失进行归约。
        然后，如果实例变量weight_ratio为True，则根据正负样本比例计算样本权重，并用该权重对损失进行加权。
        最后，根据实例变量size_sum的值决定如何对损失进行归约：如果为True，则先对每个样本的所有类别的损失求和，然后再求平均值；否则，直接对所有损失求平均值。
        返回计算得到的损失值。
    input:
        input：模型输出，形状为[N, C]。
        target：真实标签，形状为[N, 1]或[N, C]，其中N是批量大小，C是类别数。
        class_num：类别数。
    """
    def _binary_crossentropy(self, input, target, class_num):
        if self.weight_ratio:
            target, label_ratio = target[:, 0, :], target[:, 1, :]
        if self.epsilon is not None:
            target = self._labelsmoothing(target, class_num)
        cost = F.binary_cross_entropy_with_logits(
            logit=input, label=target, reduction='none')

        if self.weight_ratio:
            targets_mask = paddle.cast(target > 0.5, 'float32')
            weight = ratio2weight(targets_mask, paddle.to_tensor(label_ratio), alpha=self.alpha)
            weight = weight * (target > -1)
            cost = cost * weight

        if self.size_sum:
            cost = cost.sum(1).mean() if self.size_sum else cost.mean()

        return cost

    """
    首先，方法检查输入参数x是否为字典类型。如果是，则从中取出键为"logits"的值作为模型的输出预测。这一步是为了适应某些模型输出为字典类型的情况。
    然后，获取模型的输出预测x的最后一维的大小，即类别数class_num。
    接下来，调用_binary_crossentropy方法计算二元交叉熵损失值，传入模型的输出预测x、真实标签target和类别数class_num。
    随后，对计算得到的损失值求平均值，得到最终的损失值。
    最后，将最终的损失值以字典形式返回，其中键为"MultiLabelLoss4AttributeAware"。
    """
    def forward(self, x, target):
        if isinstance(x, dict):
            x = x["logits"]
        class_num = x.shape[-1]
        loss = self._binary_crossentropy(x, target, class_num)
        loss = loss.mean()
        # print(f"LY_Paddle: MultiLabelLoss4AttributeAware: loss: {loss}")
        return {"MLL4AA": loss}
