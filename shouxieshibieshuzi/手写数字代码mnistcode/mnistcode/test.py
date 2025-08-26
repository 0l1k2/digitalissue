# #ResNet18模型的样例代码
# #导入torchvision库的models模块
# from torchvision import models
#
# if __name__ == '__main__':
#     #加载models中的resnet预训练模型
#     # model = models.resnet18(pretrained=True)以前
#     model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
#     #now
#     print(model) #将这个模型打印

# test.py
import torch
from torch import nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from model import Network  # 导入模型定义

if __name__ == '__main__':
    # ------------ 配置 ------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = "mnist.pth"  # 指定要测试的权重文件
    test_data_dir = "./mnist_images/test"  # 测试集路径

    # ------------ 数据加载 ------------
    # 预处理必须与训练时一致
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    test_dataset = datasets.ImageFolder(root=test_data_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # ------------ 模型加载 ------------
    model = Network(n=512).to(device)  # 参数需与训练时一致（如 n=256）
    model.load_state_dict(torch.load(weights_path, map_location=device))  # 加载权重
    model.eval()  # 设置为评估模式

    # ------------ 测试 ------------
    correct = 0
    total = 0
    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"模型 {weights_path} 的测试准确率: {accuracy:.2f}%")
