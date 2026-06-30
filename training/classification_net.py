import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import os
import pickle

# 传感器位置坐标 (与之前相同)
sensor_positions = torch.tensor([
    [0.0, 0.0], [0.0, 3.0], [0.0, 6.0],
    [3.0, 0.0], [3.0, 3.0], [3.0, 6.0],
    [6.0, 1.5], [6.0, 1.5]
], dtype=torch.float32)

# 修改后的PressureDataset类
class PressureDataset(Dataset):
    def __init__(self, data_list, label_list, train_mode=True):
        self.data = data_list
        self.labels = label_list
        self.train_mode = train_mode
        
        all_data = torch.cat(data_list, dim=0)
        self.mean = torch.mean(all_data, dim=0)
        self.std = torch.std(all_data, dim=0) + 1e-8

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]  # shape: [time, 8]
        label = self.labels[idx]
        
        x = (x - self.mean) / self.std
        time_steps = x.shape[0]
        positions = sensor_positions.unsqueeze(0).expand(time_steps, -1, -1)
        x = x.unsqueeze(-1)  # (time, 8, 1)
        x_combined = torch.cat([x, positions], dim=-1)  # (time, 8, 3)
        x_combined = x_combined.view(time_steps, -1)
        if self.train_mode:

            # 随机时间偏移
            if time_steps > 1:
                shift = torch.randint(-3, 4, (1,)).item()
                x_combined = torch.roll(x_combined, shifts=shift, dims=0)
            
            # 添加噪声
            x_combined += torch.randn_like(x_combined) * 0.02
            
            # 随机缩放
            scale = torch.FloatTensor(1).uniform_(0.9, 1.1)
            x_combined *= scale
        
        return x_combined, label

def collate_fn(batch):
    inputs, labels = zip(*batch)
    
    # 获取原始长度用于mask
    lengths = torch.tensor([x.size(0) for x in inputs])
    labels = torch.tensor(labels)
    
    # 填充序列
    padded_inputs = pad_sequence(inputs, batch_first=True)
    
    return padded_inputs, labels, lengths

class PressureClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.input_dim = input_dim
        
        # 时序特征提取
        self.conv_block = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # 空间注意力
        self.spatial_att = nn.Sequential(
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 分类
        self.classifier = nn.Sequential(
            nn.Linear(128, 32),  # 64*2 (GAP+GMP)
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x, lengths):
        # 输入形状: (batch, time, features)
        x = x.permute(0, 2, 1)  # -> (batch, features, time)
        
        x = self.conv_block(x)
        att = self.spatial_att(x)
        x = x * att
        
        # max polling
        gap = torch.mean(x, dim=2)
        gmp, _ = torch.max(x, dim=2)
        x = torch.cat([gap, gmp], dim=1)
        
        return self.classifier(x)

# 训练准备
def train_model(train_data, val_data, num_classes):
    # 模型参数
    input_dim = 24  # 直接设置为24 (8*3)

    # 初始化模型
    model = PressureClassifier(input_dim, num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)  # 加入L2正则化
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=15)
    
    # 数据加载
    train_loader = DataLoader(train_data, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=8, collate_fn=collate_fn)
    
    best_acc = 0.0
    best_cm = {'preds': [], 'labels': []}  # 新增：记录最佳结果的混淆矩阵数据
    last_cm = {'preds': [], 'labels': []}  # 新增：记录最后一次的混淆矩阵数据

    for epoch in range(200):
        # 训练阶段
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0

        epoch_preds = []  # 新增：记录本epoch预测结果
        epoch_labels = []  # 新增：记录本epoch真实标签   

        for inputs, labels, lengths in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # 计算训练准确率
            _, predicted = torch.max(outputs.data, 1)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)
        
        train_acc = correct_train / total_train  # 训练集准确率
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            for inputs, labels, lengths in val_loader:
                outputs = model(inputs, lengths)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()

                epoch_preds.extend(predicted.cpu().numpy())  # 修改
                epoch_labels.extend(labels.cpu().numpy())    # 修改

                total += labels.size(0)

        val_acc = correct / total
        scheduler.step(val_loss)

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            best_cm['preds'] = epoch_preds  # 新增
            best_cm['labels'] = epoch_labels  # 新增
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_classes': num_classes,
                'mean': train_data.mean,
                'std': train_data.std
            }, 'Network/exp3/Model/best_model.pth')
        
        # 
        if epoch == 199:  # 新增
            last_cm['preds'] = epoch_preds
            last_cm['labels'] = epoch_labels
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_classes': num_classes,
                'mean': train_data.mean,
                'std': train_data.std
            }, 'Network/exp3/Model/last_model.pth')


        print(f'Epoch {epoch+1}: '
              f'Train Loss: {train_loss/len(train_loader):.4f} | '
              f'Train Acc: {train_acc:.2%} | '  # 输出训练准确率
              f'Val Loss: {val_loss/len(val_loader):.4f} | '
              f'Val Acc: {val_acc:.2%}')
    

    # 训练结束后绘制混淆矩阵
    class_names = [str(i) for i in range(num_classes)]  # 根据实际情况替换为真实类别名称
    
    # 绘制最佳模型的混淆矩阵
    plot_confusion_matrix(
        best_cm['labels'],
        best_cm['preds'],
        classes=class_names,
        title=f'Accuracy: {val_acc:.2%}',
        save_path='Network/exp3/Model/best_cm.png'
    )
    # 绘制最佳模型的混淆矩阵
    plot_confusion_matrix(
        last_cm['labels'],
        last_cm['preds'],
        classes=class_names,
        title=f'Accuracy: {val_acc:.2%}',
        save_path='Network/exp3/Model/last_cm.png'
    )


    print(f'Best Validation Accuracy: {best_acc:.2%}')


# load data
def load_data(root_path, val_samples_per_class=20, random_seed=None):
    """
    加载并筛选触觉数据（支持固定随机种子确保可重复性）
    :param root_path: 数据根目录路径
    :param val_samples_per_class: 每个类别的验证样本数
    :param random_seed: 控制数据划分的随机种子，默认为None(不固定随机性)
    :return: (train_data, train_labels), (val_data, val_labels), label_map
    :isReal : true 意味着是现实数据，要提取['data']部分，不然不用
    """

    label_files = {}  # 记录每个类别下的文件路径
    label_map = {}    # 用于映射类别到整数标签

    # 遍历根目录下的所有子目录
    for idx, label in enumerate(os.listdir(root_path)):
        label_path = os.path.join(root_path, label)
        
        # 确保是目录
        if os.path.isdir(label_path):
            label_files[label] = []
            label_map[label] = idx  # 给每个类别一个整数标签
            
            # 遍历子目录中的所有文件
            for filename in os.listdir(label_path):
                if filename.endswith('.pkl'):
                    file_path = os.path.join(label_path, filename)
                    label_files[label].append(file_path)

    # 打印每个类别下的文件数量
    for label, files in label_files.items():
        print(f"Label '{label}' has {len(files)} files.")

    # 创建独立随机状态对象（不影响全局随机状态）
    rng = np.random.RandomState(random_seed)

    # 读取数据并划分训练集和验证集
    train_data, train_labels = [], []
    val_data, val_labels = [], []

    for label, file_paths in label_files.items():
        # 使用副本避免修改原始列表（保证函数多次调用时原始路径顺序不变）
        shuffled_paths = file_paths.copy()
        rng.shuffle(shuffled_paths)  # 使用随机状态对象控制打乱顺序
        
        val_paths = shuffled_paths[:val_samples_per_class]
        train_paths = shuffled_paths[val_samples_per_class:]

        # 读取训练集     
        for path in train_paths:
            with open(path, 'rb') as f:
                data_dict = pickle.load(f)

                train_data.append(data_dict)
                train_labels.append(label_map[label])

        # 读取验证集
        for path in val_paths:
            with open(path, 'rb') as f:
                data_dict = pickle.load(f)

                val_data.append(data_dict)
                val_labels.append(label_map[label])

    print(f"Training set size: {len(train_data)}")
    print(f"Validation set size: {len(val_data)}")

    return (train_data, train_labels), (val_data, val_labels), label_map

def predict(file_path, model_path):
    # 加载模型配置
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # 初始化模型
    model = PressureClassifier(
        input_dim=24,  # 8个传感器*(1压力值+2位置坐标)=24
        num_classes=checkpoint['num_classes']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 加载预处理参数
    mean = checkpoint['mean']
    std = checkpoint['std']
    
    # 加载数据
    with open(file_path, 'rb') as f:
        data_dict = pickle.load(f)
    raw_data = data_dict['data'][25:]  # 与训练时相同的切片处理
    
    # 数据预处理
    def preprocess_input(data, mean, std):
        # 转换为Tensor
        data_tensor = torch.FloatTensor(data)
        
        # 标准化
        normalized = (data_tensor - mean) / std
        
        # 拼接位置信息
        time_steps = normalized.shape[0]
        positions = sensor_positions.unsqueeze(0).expand(time_steps, -1, -1)
        combined = torch.cat([
            normalized.unsqueeze(-1),  # (time, 8, 1)
            positions                 # (time, 8, 2)
        ], dim=-1)                     # -> (time, 8, 3)
        return combined.view(time_steps, -1)  # (time, 24)
    
    # 处理输入数据
    processed_data = preprocess_input(raw_data, mean, std)
    
    # 创建数据加载器
    class SingleDataset(Dataset):
        def __init__(self, data):
            self.data = [data]
            
        def __len__(self):
            return 1
            
        def __getitem__(self, idx):
            return self.data[0], 0  # 假标签
    
    def predict_collate(batch):
        inputs, _ = zip(*batch)
        lengths = torch.tensor([x.shape[0] for x in inputs])
        padded = pad_sequence(inputs, batch_first=True)
        return padded, torch.zeros(len(inputs)), lengths
    
    dataloader = DataLoader(
        SingleDataset(processed_data),
        batch_size=1,
        collate_fn=predict_collate
    )
    
    # 进行预测
    with torch.no_grad():
        for inputs, _, lengths in dataloader:
            outputs = model(inputs, lengths)
            pred = torch.argmax(outputs, dim=1).item()
    
    return pred

# 混淆矩阵绘制
def plot_confusion_matrix(true_labels, pred_labels, classes, title, save_path):
    """绘制带浅色系的方形紧凑混淆矩阵"""
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    plt.rcParams['axes.linewidth'] = 1.5  # 保留外边框
    
    cm = confusion_matrix(true_labels, pred_labels)

    # 创建正方形画布 (1:1比例)
    plt.figure(figsize=(7, 7))  # 统一尺寸为正方形

    # 创建自定义浅蓝色调色板 (通过light_palette创建)
    custom_cmap = sns.light_palette("#1f77b4", as_cmap=True)  # 调整基础色为浅蓝

    # 生成热力图
    ax = sns.heatmap(
        cm, 
        annot=True,
        fmt='d',
        cmap=custom_cmap,  # 改用自定义浅色系
        annot_kws={
            'size': 20,        # 调整到适合浅色背景的字体颜色
            'weight': 'bold',
            'color': 'black'   # 保持字体颜色为黑色
        },
        linewidths=0,         # 禁用单元格边框线
        cbar=False,
        square=True           # 强制单元格呈现正方形
    )

    # 坐标轴标签设置
    plt.xlabel('Predictions', fontsize=22)
    plt.ylabel('Ground Truth', fontsize=22)
    plt.title(title, fontsize=24, pad=20)  # 添加标题(如果不需要可以删除)

    # 刻度标签调整
    ax.tick_params(axis='both', labelsize=12)
    
    # 显式设置宽高比为1:1 (双保险的方形显示)
    ax.set_aspect('equal', 'box')

    # 外边框设置
    for _, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_linewidth(1.2)  # 降低外边框线宽

    # 布局优化
    plt.gca().xaxis.tick_top()
    plt.gca().xaxis.set_label_position('top')
    
    # 强制紧密布局
    plt.tight_layout(pad=2.0)  # 适当增加内间距
    
    # 保存高分辨率图像
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
from torchviz import make_dot
import random
# 使用示例
if __name__ == "__main__":
    # 请根据你的数据路径修改以下变量
    # Please modify the paths below according to your data location
    REAL_TRAIN_DATA_PATH = 'data/real/exp3'          # 真实训练数据路径
    REAL_VAL_DATA_PATH = 'data/real/MLP'              # 真实验证数据路径
    SIM_TRAIN_DATA_PATH = 'data/sim_pre'              # 仿真预处理数据路径

    # train data
    (real_train, real_train_labels), _, label_map1 = load_data(REAL_TRAIN_DATA_PATH, val_samples_per_class=0)

    # filt real train data
    real_scale = 1.0
    real_train_length = len(real_train)
    random_list = random.sample(range(real_train_length), int(real_scale * real_train_length))
    real_train_arrays = [real_train[idx]['data'] for idx in random_list]
    real_train_labels = [real_train_labels[idx] for idx in random_list]

    # validation data
    _, (real_val, real_val_labels), label_map2 = load_data(REAL_VAL_DATA_PATH)
    real_val_arrays = [data['data'] for data in real_val]

    # sim data
    (sim_train, sim_train_labels), (sim_val, sim_val_labels), label_map3 = load_data(SIM_TRAIN_DATA_PATH)

    # train array
    train_arrays = real_train_arrays + sim_train# real_train_arrays + sim_train
    train_arrays = [torch.FloatTensor(arr) for arr in train_arrays]  # 列表存储不同长度数据
    train_labels = real_train_labels + sim_train_labels# real_train_labels + sim_train_labels
    train_labels = torch.LongTensor(train_labels)

    # val array
    val_arrays = real_val_arrays
    val_arrays = [torch.FloatTensor(arr) for arr in val_arrays]  # 列表存储不同长度数据
    val_labels = real_val_labels
    val_labels = torch.LongTensor(val_labels)

    train_dataset = PressureDataset(train_arrays, train_labels, train_mode=True)
    val_dataset = PressureDataset(val_arrays, val_labels, train_mode=False)
    
    num_classes = len(torch.unique(torch.tensor(train_labels)))
    
    train_model(train_dataset, val_dataset, num_classes)

    print(label_map1, label_map2, label_map3)
    print(f'real sample length {len(train_arrays)}')
    print(f'real val length {len(val_arrays)}')
    # for id in range(9):
    #     path = 'Sample_data/exp3/training/vali/L_vali/L' + str(id) + '.pkl'
    #     predict_class = predict(path, 'best_model.pth')
    #     print(predict_class)
    


    # 生成计算图
    # model = PressureClassifier(input_dim=10, num_classes=7)
    # x = torch.randn(32, 100, 10) # (batch, time, features)
    # lengths = torch.randint(50,100,(32,))
    # graph = make_dot(model(x, lengths), params=dict(model.named_parameters()))
    # graph.render(filename='model_arch', format='png')