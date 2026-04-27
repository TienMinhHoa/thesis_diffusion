from git import Diff
import torch
import torch.nn as nn
from torchmetrics import CriticalSuccessIndex

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        dice = (2. * intersection + self.eps) / (union + self.eps)
        return 1 - dice


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        pred = torch.sigmoid(logits)
        bce = nn.functional.binary_cross_entropy(pred, targets, reduction='none')
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()
    
    
class FocalDiceLoss(nn.Module):
    def __init__(self, focal_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.focal = FocalLoss()
        self.dice = DiceLoss()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        focal_loss = self.focal(pred, target)
        dice_loss = self.dice(pred, target)
        return self.focal_weight * focal_loss + self.dice_weight * dice_loss
    
    
class DifferentLoss(nn.Module):
    def __init__(self, step_weights=None, learnable_weights=False, num_steps=6):
        super().__init__()
        self.learnable_weights = learnable_weights
        self.num_steps = num_steps
        self.init_step_weights = step_weights
        
        if learnable_weights:
            # Tạo learnable weights (sẽ được softmax để tổng = 1)
            if step_weights is not None:
                # Sử dụng step_weights làm init values
                init_weights = torch.tensor(step_weights, dtype=torch.float32)
            else:
                # Default init: uniform weights
                init_weights = torch.ones(num_steps, dtype=torch.float32)
            
            # Lưu thành nn.Parameter để có thể học
            self.weight_logits = nn.Parameter(init_weights)
        else:
            # Fixed weights
            self.step_weights = step_weights
    
    def reset_weights(self, new_weights=None):
        """
        Khởi tạo lại trọng số về giá trị ban đầu hoặc giá trị mới
        
        Args:
            new_weights: None (reset về init weights) hoặc list/tensor với giá trị mới
        """
        if self.learnable_weights:
            with torch.no_grad():
                if new_weights is not None:
                    # Sử dụng giá trị mới
                    init_weights = torch.tensor(new_weights, dtype=torch.float32)
                elif self.init_step_weights is not None:
                    # Reset về giá trị khởi tạo ban đầu
                    init_weights = torch.tensor(self.init_step_weights, dtype=torch.float32)
                else:
                    # Reset về uniform weights
                    init_weights = torch.ones(self.num_steps, dtype=torch.float32)
                
                # Cập nhật weights
                self.weight_logits.copy_(init_weights.to(self.weight_logits.device))
        else:
            # Đối với fixed weights, chỉ có thể update nếu cung cấp new_weights
            if new_weights is not None:
                self.step_weights = new_weights
    
    def get_current_weights(self):
        """
        Lấy trọng số hiện tại (sau khi softmax nếu là learnable)
        """
        if self.learnable_weights:
            with torch.no_grad():
                return torch.softmax(self.weight_logits, dim=0).cpu().numpy()
        else:
            if self.step_weights is not None:
                weights = torch.tensor(self.step_weights, dtype=torch.float32)
                return (weights / weights.sum()).cpu().numpy()
            else:
                return None
        
    def forward(self, context, pred, target):
        # Tính difference giữa mỗi frame tại t+i với frame gốc t (context cuối)
        context_last = context[:, -1:]  # [B, 1, H, W, C] - reference frame tại t
        
        # Tính differences: mỗi predicted frame so với reference frame
        # pred[:, i] - context_last cho tất cả i = 0, 1, 2, ..., T-1
        pred_all_diff = pred - context_last  # [B, T, H, W, C]
        target_all_diff = target - context_last  # [B, T, H, W, C]
        
        # Tính loss parallel cho tất cả differences
        loss = (pred_all_diff - target_all_diff) ** 2  # [B, T, H, W, C]
        loss = loss.mean(dim=list(range(2, loss.ndim)))  # [B, T]
        
        # Tính weights (tổng = 1)
        num_steps = loss.size(1)
        
        if self.learnable_weights:
            # Learnable weights: sử dụng softmax để tổng = 1
            weight_logits = self.weight_logits
            if len(weight_logits) < num_steps:
                # Extend nếu không đủ
                extra = torch.ones(num_steps - len(weight_logits), device=weight_logits.device)
                weight_logits = torch.cat([weight_logits, extra])
            weight_logits = weight_logits[:num_steps]
            weights = torch.softmax(weight_logits, dim=0)
        else:
            # Fixed weights
            if self.step_weights is not None:
                weights = torch.tensor(self.step_weights, device=loss.device, dtype=loss.dtype)
                if len(weights) < num_steps:
                    # Extend weights nếu không đủ
                    weights = torch.cat([weights, torch.ones(num_steps - len(weights), device=loss.device)])
                weights = weights[:num_steps]
            else:
                # Default: uniform weights (tổng = 1)
                weights = torch.ones(num_steps, device=loss.device, dtype=loss.dtype) / num_steps
            
            # Normalize để tổng = 1
            weights = weights / weights.sum()
        
        # Apply weights parallel
        weighted_loss = loss * weights.unsqueeze(0)  # [B, T]
        total_loss = weighted_loss.sum(dim=1)  # [B] - dùng sum vì weights đã normalize
        
        return total_loss
    
    
if __name__=="__main__":
    # Example usage
    context = torch.rand((2, 4, 256, 256, 1))  # 4 context frames
    pred = torch.rand((2, 6, 256, 256, 1))     # 6 predicted frames
    target = torch.rand((2, 6, 256, 256, 1))   # 6 target frames

    # Test 1: Default (uniform weights, tổng = 1)
    criterion = DifferentLoss(num_steps=6)
    loss = criterion(context, pred, target)
    print("Different Loss (uniform weights):", loss)
    
    # Test 2: Custom fixed weights (sẽ được normalize về tổng = 1)
    custom_weights = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    criterion_weighted = DifferentLoss(step_weights=custom_weights, num_steps=6)
    loss_weighted = criterion_weighted(context, pred, target)
    print("Different Loss (custom fixed weights):", loss_weighted)
    
    # Test 3: Learnable weights (có thể học được qua backprop)
    criterion_learnable = DifferentLoss(learnable_weights=True, num_steps=6)
    loss_learnable = criterion_learnable(context, pred, target)
    print("Different Loss (learnable weights):", loss_learnable)
    print("Current learned weights (after softmax):", torch.softmax(criterion_learnable.weight_logits, dim=0))
    
    # Test 4: Learnable weights với custom init
    criterion_learnable_custom = DifferentLoss(
        step_weights=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        learnable_weights=True,
        num_steps=6
    )
    loss_learnable_custom = criterion_learnable_custom(context, pred, target)
    print("Different Loss (learnable with custom init):", loss_learnable_custom)
    print("Initial learned weights:", torch.softmax(criterion_learnable_custom.weight_logits, dim=0))