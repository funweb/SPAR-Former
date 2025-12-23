import paddle  
import paddle.nn.functional as F  
  
class MultiClassFocalLoss(paddle.nn.Layer):  
    def __init__(self, alpha=0.25, gamma=2.0, weight_ratio=False, reduction='mean'):  
        """  
        Multi-class Focal Loss  
  
        Args:  
            alpha (Tensor or float, optional): Weighting factor for the loss of each class.  
                Can be used to balance classes. Should be in [0, 1].  
                If None, all classes are supposed to have equal weight (alpha=0.25).  
                Defaults to None.  
            gamma (float, optional): The focusing parameter that adjusts the rate of easy  
                example down-weighting. Increasing gamma puts more focus on hard,  
                misclassified examples. Defaults to 2.0.  
            reduction (str, optional): Specifies the reduction to apply to the output:  
                'none' | 'mean' | 'sum'. 'none': no reduction will be applied,  
                'mean': the sum of the output will be divided by the number of  
                elements in the output, 'sum': the output will be summed.  
                Defaults to 'mean'.  
        """  
        super(MultiClassFocalLoss, self).__init__()  
        self.alpha = alpha
        self.gamma = gamma  
        self.weight_ratio = weight_ratio
        self.reduction = reduction  
  
    def forward(self, inputs, targets):  
        """  
        Forward pass for the focal loss.  
  
        Args:  
            inputs (Tensor): Predictions for logits, shape (N, C), where N is  
                batch size and C is number of classes.  
            targets (Tensor): Ground truth targets, shape (N, C), same as inputs.  
                Values should be 0 (1-hot encoded vectors).  
  
        Returns:  
            Tensor: Loss tensor.  
        """  
        # Ensure the targets are binary and apply sigmoid to the inputs  
        if self.weight_ratio:
            targets, label_ratio = targets[:, 0, :], targets[:, 1, :]
            self.alpha = paddle.to_tensor(label_ratio, dtype='float32') if isinstance(label_ratio, (list, tuple, paddle.Tensor)) else self.alpha
            if self.alpha is not None:  
                self.alpha = paddle.nn.functional.softmax(self.alpha, axis=-1)  
            
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')  
  
        # Compute pt, which is the sigmoid of the logits (probability of being true)  
        pt = paddle.exp(-BCE_loss)  
  
        # Compute focal loss  
        loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss  
  
        # Apply reduction  
        if self.reduction == 'mean':  
            loss = paddle.mean(loss)  
        elif self.reduction == 'sum':  
            loss = paddle.sum(loss)  
        
        return {"MCFL": loss}
  
# Example usage  
if __name__ == "__main__":  
    # Dummy data  
    logits = paddle.randn([10, 5], dtype='float32')  # Batch of 10, 5 classes  
    targets = paddle.randint(0, 2, shape=[10, 5], dtype='float32')  # Binary targets  
    targets = targets.astype('float32')  
    targets = (targets == 1).astype('float32')  # Convert to one-hot (0/1)  
  
    # Instantiate loss function  
    focal_loss = MultiClassFocalLoss(alpha=None, gamma=2.0, reduction='mean')  
  
    # Compute loss  
    loss = focal_loss(logits, targets)  
    print("Focal Loss:", loss.numpy())