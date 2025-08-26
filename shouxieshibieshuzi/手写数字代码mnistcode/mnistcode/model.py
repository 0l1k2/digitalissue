import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import torch
from torch import nn

# # 定义神经网络Network 最简单的框架
# class Network(nn.Module):
#     def __init__(self): # init函数说明我们设计网络的结构，我们本次设计的3层网络，有2个线性层
#         super().__init__()
#         # 线性层1，输入层和隐藏层之间的线性层
#         self.layer1 = nn.Linear(784, 256)
#         # 线性层2，隐藏层和输出层之间的线性层
#         self.layer2 = nn.Linear(256, 10)
#     # 在前向传播，forward函数中，输入为图像x；将输入的x进行推理
#     def forward(self, x):
#         x = x.view(-1, 28 * 28)  # 使用view函数，将x展平
#         x = self.layer1(x)  # 将x输入至layer1
#         x = torch.relu(x)  # 使用relu激活
#         return self.layer2(x)  # 输入至layer2计算结果

class Network(nn.Module):
    def __init__(self):  # init函数说明我们设计网络的结构
        super().__init__()
        # 线性层1，输入层和隐藏层之间的线性层
        self.layer1 = nn.Linear(784, 512)  # 隐藏层神经元数量为256
        # 线性层2，隐藏层和输出层之间的线性层
        self.layer2 = nn.Linear(512, 10)    # 输出层

    def forward(self, x):
        x = x.view(-1, 28 * 28)  # 使用view函数，将x展平
        x = self.layer1(x)  # 将x输入至layer1
        x = torch.relu(x)  # 使用relu激活
        return self.layer2(x)  # 输入至layer2计算结果    n=512  第一个问题
#
# #第二个问题 n=256
# class Network(nn.Module):
#     def __init__(self, n=256):  # 添加参数 n 并设置默认值为256
#         super().__init__()
#         # 输入层 → 隐藏层 (784 → n)
#         self.layer1 = nn.Linear(784, n)
#         # 隐藏层 → 输出层 (n → 10)
#         self.layer2 = nn.Linear(n, 10)
#
#     def forward(self, x):
#         x = x.view(-1, 28 * 28)  # 展平为784维向量
#         x = self.layer1(x)
#         x = torch.relu(x)  # 保持原激活函数
#         return self.layer2(x)
#
# class Network4Layer(nn.Module):
#     def __init__(self, n):
#         super(Network4Layer, self).__init__()
#         self.layer1 = nn.Linear(784, n)  # 输入层到第一隐藏层
#         self.layer2 = nn.Linear(n, n)     # 第一隐藏层到第二隐藏层
#         self.layer3 = nn.Linear(n, 10)    # 第二隐藏层到输出层
#
#     def forward(self, x):
#         x = x.view(-1, 28 * 28)  # 将输入展平
#         x = torch.relu(self.layer1(x))  # 第一层
#         x = torch.relu(self.layer2(x))  # 第二层
#         return self.layer3(x)  # 输出层
#
#
# class Network5Layer(nn.Module):
#     def __init__(self, n):
#         super(Network5Layer, self).__init__()
#         self.layer1 = nn.Linear(784, n)  # 输入层到第一隐藏层
#         self.layer2 = nn.Linear(n, n)     # 第一隐藏层到第二隐藏层
#         self.layer3 = nn.Linear(n, n)     # 第二隐藏层到第三隐藏层
#         self.layer4 = nn.Linear(n, 10)    # 第三隐藏层到输出层
#
#     def forward(self, x):
#         x = x.view(-1, 28 * 28)  # 将输入展平
#         x = torch.relu(self.layer1(x))  # 第一层
#         x = torch.relu(self.layer2(x))  # 第二层
#         x = torch.relu(self.layer3(x))  # 第三层
#         return self.layer4(x)  # 输出层
#


# #问题3  n=256 4层神经网络 测试集自定义为test1
# import torch
# from torch import nn
#
# class Network(nn.Module):
#     def __init__(self, n=256):  # 参数化隐藏层大小
#         super().__init__()
#         # 输入层 → 隐藏层1
#         self.layer1 = nn.Linear(784, n)
#         # 隐藏层1 → 隐藏层2
#         self.layer2 = nn.Linear(n, n)
#         # 隐藏层2 → 输出层
#         self.layer3 = nn.Linear(n, 10)
#         self.relu = nn.ReLU()
#
#     def forward(self, x):
#         x = x.view(-1, 784)  # 展平输入
#         x = self.relu(self.layer1(x))
#         x = self.relu(self.layer2(x))  # 新增的隐藏层
#         return self.layer3(x)
#
#
# #手动的遍历模型中的各个结构，并计算可以训练的参数
# def print_parameters(model):
#     cnt = 0
#     for name, layer in model.named_children(): #遍历每一层
#         # 打印层的名称和该层中包含的可训练参数
#         print(f"layer({name}) parameters:")
#         for p in layer.parameters():
#             print(f'\t {p.shape} has {p.numel()} parameters')
#             cnt += p.numel() #将参数数量累加至cnt
#     #最后打印模型总参数数量
#     print('The model has %d trainable parameters\n' % (cnt))
#
#
#
# #打印输入张量x经过每一层时的维度变化情况
# def print_forward(model, x):
#     print(f"x: {x.shape}") # x从一个5*28*28的输入张量
#     x = x.view(-1, 28 * 28) # 经过view函数，变成了一个5*784的张量
#     print(f"after view: {x.shape}")
#
#     x = model.layer1(x) #经过第1个线性层，得到5*256的张量
#     print(f"after layer1: {x.shape}")
#     x = torch.relu(x) #经过relu函数，没有变化
#     print(f"after relu: {x.shape}")
#     x = model.layer2(x) #经过第2个线性层，得到一个5*10的结果
#     print(f"after layer2: {x.shape}")
#
# if __name__ == '__main__':
#     model = Network() #定义一个Network模型
#     print(model) #将其打印，观察打印结果可以了解模型的结构
#     print("")
#
#     print_parameters(model) #将模型的参数打印出来
#     #打印输入张量x经过每一层维度的变化情况
#     # 将x 输入到神经网络 ； x 是 5 个样本输入 神经网络 每个样本的大小是 28*28
#     x = torch.zeros([5, 28, 28])
#     print(x.shape)
#     print_forward(model, x)
