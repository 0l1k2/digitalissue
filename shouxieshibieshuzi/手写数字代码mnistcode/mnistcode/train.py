# import os
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
# import torch
# from torch import nn
# from torch import optim
#
# from model import Network
#
# from torchvision import transforms
# from torchvision import datasets
# from torch.utils.data import DataLoader
#
# if __name__ == '__main__':
#     # 图像的预处理
#     transform = transforms.Compose([
#         transforms.Grayscale(num_output_channels=1),  # 转换为单通道灰度图
#         transforms.ToTensor()  # 转换为张量
#     ])
#
#     # 读入并构造数据集
#     train_dataset = datasets.ImageFolder(root='./mnist_images/train', transform=transform)
#     #第二次/*
#     test_dataset = datasets.ImageFolder(root='./mnist_images/test', transform=transform)
#     test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)  # 新增测试集loader
#     #第二次*/
#     print("train_dataset length: ", len(train_dataset))
#
#
# # 原来的代码
#
#     # 小批量的数据读入
#     train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
#     print("train_loader length: ", len(train_loader))
#
#     model = Network()  # 模型本身，它就是我们设计的神经网络
#     optimizer = optim.Adam(model.parameters())  # 优化模型中的参数
#     criterion = nn.CrossEntropyLoss()  # 分类问题，使用交叉熵损失误差
#
#     # 进入模型的迭代循环
#     for epoch in range(10):  # 外层循环，代表了整个训练数据集的遍历次数
#         # 整个训练集要循环多少轮，是10次、20次或者100次都是可能的，
#
#         # 内存循环使用train_loader，进行小批量的数据读取
#         for batch_idx, (data, label) in enumerate(train_loader):
#             # 内层每循环一次，就会进行一次梯度下降算法
#             # 包括了5个步骤:
#             output = model(data) # 1.计算神经网络的前向传播结果
#             loss = criterion(output, label) # 2.计算output和标签label之间的损失loss
#             loss.backward()  # 3.使用backward计算梯度
#             optimizer.step()  # 4.使用optimizer.step更新参数
#             optimizer.zero_grad()  # 5.将梯度清零
#             # 这5个步骤，是使用pytorch框架训练模型的定式，初学的时候，先记住就可以了
#
#             # 每迭代100个小批量，就打印一次模型的损失，观察训练的过程
#             if batch_idx % 100 == 0:
#                 print(f"Epoch {epoch + 1}/10 "
#                       f"| Batch {batch_idx}/{len(train_loader)} "
#                       f"| Loss: {loss.item():.4f}")
#
#
#     torch.save(model.state_dict(), 'mnist.pth') # 保存模型
#原始数据
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np  # 确保导入 NumPy
from torch import nn
from torch import optim
from model import Network
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader


def calculate_accuracy(model, data_loader):
    """计算模型在数据集上的准确率"""
    model.eval()  # 设置模型为评估模式
    correct = 0
    total = 0
    with torch.no_grad():  # 禁用梯度计算
        for data, labels in data_loader:
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)  # 选择概率最大的类别
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total * 100  # 返回百分比准确率


if __name__ == '__main__':
    # 图像预处理（训练和测试共用）
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])

    # 加载训练集
    train_dataset = datasets.ImageFolder(root='./mnist_images/train', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # 加载测试集（新增部分）
    test_dataset = datasets.ImageFolder(root='./mnist_images/test', transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)  # 测试集不需要打乱数据

    model = Network()
    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()

    # 训练循环
    for epoch in range(10):
        model.train()  # 设置模型为训练模式（启用dropout/batch norm等）
        for batch_idx, (data, label) in enumerate(train_loader):
            output = model(data)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch + 1}/10 "
                      f"| Batch {batch_idx}/{len(train_loader)} "
                      f"| Loss: {loss.item():.4f}")

    # 保存模型
    torch.save(model.state_dict(), '1mnist.pth')

    # 计算并打印测试集准确率（新增关键部分）
    test_accuracy = calculate_accuracy(model, test_loader)
    print(f"\nTest Accuracy: {test_accuracy:.2f}%")

#
# #第二次
# # 修改后的 train.py
# import torch
# from torch import nn, optim
# from torchvision import transforms, datasets
# from torch.utils.data import DataLoader
# from model import Network, Network4Layer, Network5Layer  # 导入所有模型
#
#
# def train_and_test(model, train_loader, test_loader, epochs=10, model_name="Model"):
#     # 初始化优化器和损失函数
#     optimizer = optim.Adam(model.parameters(), lr=0.001)
#     criterion = nn.CrossEntropyLoss()
#
#     # 训练循环
#     for epoch in range(epochs):
#         model.train()
#         for batch_idx, (data, label) in enumerate(train_loader):
#             optimizer.zero_grad()
#             output = model(data)
#             loss = criterion(output, label)
#             loss.backward()
#             optimizer.step()
#
#             if batch_idx % 100 == 0:
#                 print(
#                     f"[{model_name}] Epoch {epoch + 1}/{epochs} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
#
#     # 测试准确率
#     model.eval()
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for data, label in test_loader:
#             outputs = model(data)
#             _, predicted = torch.max(outputs.data, 1)
#             total += label.size(0)
#             correct += (predicted == label).sum().item()
#
#     accuracy = 100 * correct / total
#     print(f"\n[{model_name}] 测试准确率: {accuracy:.2f}%")
#     return accuracy
#
#
# if __name__ == '__main__':
#     # 数据预处理（保持不变）
#     transform = transforms.Compose([
#         transforms.Grayscale(num_output_channels=1),
#         transforms.ToTensor()
#     ])
#
#     # 加载数据集（注意检查路径是否正确）
#     train_dataset = datasets.ImageFolder(root='./mnist_images/train', transform=transform)
#     test_dataset = datasets.ImageFolder(root='./mnist_images/test', transform=transform)
#     train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
#
#     # 定义对比模型（n可自行修改）
#     models = {
#         "3层网络": Network(n=256),
#         "4层网络": Network4Layer(n=256),
#         "5层网络": Network5Layer(n=256)
#     }
#
#     # 训练并对比模型
#     results = {}
#     for name, model in models.items():
#         acc = train_and_test(model, train_loader, test_loader, model_name=name)
#         results[name] = acc
#         torch.save(model.state_dict(), f'{name.replace(" ", "_")}.pth')  # 保存模型
#
#     # 打印对比结果
#     print("\n=== 准确率对比 ===")
#     for name, acc in results.items():
#         print(f"{name}: {acc:.2f}%")
#
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
# import torch
# from torch import nn, optim
# from torchvision import transforms, datasets
# from torch.utils.data import DataLoader
# from model import Network  # 导入修改后的4层网络
#
# if __name__ == '__main__':
#     # 图像预处理
#     transform = transforms.Compose([
#         transforms.Grayscale(num_output_channels=1),
#         transforms.ToTensor()
#     ])
#
#     # 数据集路径（测试集改为test1）
#     train_dataset = datasets.ImageFolder(root='./mnist_images/train', transform=transform)
#     test_dataset = datasets.ImageFolder(root='./mnist_images/test', transform=transform)  # 修改这里
#
#     # 数据加载器
#     train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
#
#     # 模型、优化器和损失函数
#     model = Network(n=256)  # 使用4层网络
#     optimizer = optim.Adam(model.parameters(), lr=0.001)
#     criterion = nn.CrossEntropyLoss()
#
#     # 训练循环
#     for epoch in range(10):
#         model.train()
#         for batch_idx, (data, label) in enumerate(train_loader):
#             optimizer.zero_grad()
#             output = model(data)
#             loss = criterion(output, label)
#             loss.backward()
#             optimizer.step()
#
#             if batch_idx % 100 == 0:
#                 print(f"Epoch {epoch + 1}/10 | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
#
#     # 测试
#     model.eval()
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for data, label in test_loader:
#             outputs = model(data)
#             _, predicted = torch.max(outputs.data, 1)
#             total += label.size(0)
#             correct += (predicted == label).sum().item()
#
#     accuracy = 100 * correct / total
#     print(f"\n测试准确率: {accuracy:.2f}%")
#
#     # 保存模型
#     torch.save(model.state_dict(), '4layer_mnist.pth')