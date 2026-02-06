import torch
import torch.nn as nn

class BalancedL1Loss(nn.Module):
    """
    Balanced L1 Loss, proposed in 'Libra R-CNN: Towards Balanced Learning for Object Detection'
    
    Args:
        alpha (float): The parameter to adjust the mean of gradient modulation factor. Default: 0.5
        gamma (float): The parameter to adjust the curvature of gradient modulation factor. Default: 1.5
        beta (float): The threshold to divide the input into intervals. Default: 1.0
        reduction (str): The method to reduce the loss. Options are "none", "mean", "sum". Default: "mean"
    """
    def __init__(self, alpha=0.5, gamma=1.5, beta=1.0, reduction='mean'):
        super(BalancedL1Loss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.beta = beta
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Args:
            pred (torch.Tensor): Predicted tensor
            target (torch.Tensor): Target tensor
            
        Returns:
            torch.Tensor: Calculated loss
        """
        diff = torch.abs(pred - target)
        b = np.exp(gamma / alpha) - 1
        loss = torch.where(
            diff < beta,
            alpha / b * (b * diff + 1) * torch.log(b * diff / beta + 1) - alpha * diff,
            gamma * diff + gamma / b - alpha * beta
        )

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

# Example usage:
def demo_balanced_l1_loss():
    # Create loss function instance
    criterion = BalancedL1Loss(alpha=0.5, gamma=1.5, beta=1.0)
    
    # Create sample prediction and target tensors
    pred = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    target = torch.tensor([0.8, 2.2, 2.9, 4.2])
    
    # Calculate loss
    loss = criterion(pred, target)
    
    # Backward pass
    loss.backward()
    
    return loss.item()

if __name__ == "__main__":
    # 创建损失函数实例
    criterion = BalancedL1Loss(alpha=0.5, gamma=1.5, beta=1.0)

    # 在训练循环中使用
    loss = criterion(predictions, targets)
    loss.backward()
    optimizer.step()