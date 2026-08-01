import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_val):
        # 保存lambda值以备反向传播使用
        ctx.lambda_val = lambda_val
        # 前向传播是恒等映射
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 反向传播时，将梯度乘以-lambda
        # grad_output是来自后续层（判别器）的梯度
        # 我们将其反转后传回给前面的层（编码器）
        reversed_grad = grad_output.neg() * ctx.lambda_val
        # 输入有两个（x, lambda_val），所以梯度也需要返回两个
        # lambda_val不需要梯度，所以返回None
        return reversed_grad, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_val=1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_val = lambda_val

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_val)