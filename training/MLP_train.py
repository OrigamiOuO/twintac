import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# 配置参数
mlp_config = {
    'data_path': 'data/train_data',  # 请替换为你的数据路径
    'val_ratio': 0.06,
    'batch_size': 64,
    'hidden_dim': 128,
    'num_layers': 3,
    'dropout': 0.2,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'patience': 7,
    'min_lr': 1e-6,
    'factor': 0.3,
    'epochs': 200,
    'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
}

# 单帧数据集类
class FrameDataset(Dataset):
    def __init__(self, file_list, augment=False):
        self.samples = []
        self.augment = augment
        
        # 预加载并展开所有时间序列
        for fpath in file_list:
            with open(fpath, 'rb') as f:
                data = pickle.load(f)
            seq_len = data['simulation'].shape[0]
            for t in range(seq_len):
                self.samples.append({
                    'input': data['simulation'][t],
                    'target': data['real'][t],
                    'source_file': fpath  # 保留来源信息用于验证
                })

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        inp = sample['input'].astype(np.float32)
        tgt = sample['target'].astype(np.float32)
        
        # 单帧数据增强
        if self.augment:
            # 高斯噪声
            if np.random.rand() > 0.7:
                inp += np.random.normal(0, 0.05, inp.shape).astype(np.float32)
            
            # 特征随机缩放
            if np.random.rand() > 0.5:
                scale_factors = np.random.uniform(0.9, 1.1, inp.shape)
                inp *= scale_factors.astype(np.float32)
        
        return torch.from_numpy(inp), torch.from_numpy(tgt)

# MLP网络结构
class FrameMLP(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        input_dim = 8
        output_dim = 8
        
        # 动态创建隐藏层
        for _ in range(mlp_config['num_layers']):
            layers.append(nn.Linear(input_dim, mlp_config['hidden_dim']))
            layers.append(nn.BatchNorm1d(mlp_config['hidden_dim']))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(mlp_config['dropout']))
            input_dim = mlp_config['hidden_dim']
        
        self.feature_extractor = nn.Sequential(*layers)
        self.final_layer = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        features = self.feature_extractor(x)
        return self.final_layer(features)

# 在训练完成后保存完整模型（方便调用）
def save_full_model(model, save_path):
    torch.save({
        'model_state': model.state_dict(),
        'config': mlp_config
    }, save_path)

# 训练流程
def train_mlp():
    # 加载文件列表
    all_files = [os.path.join(mlp_config['data_path'], f) 
                for f in os.listdir(mlp_config['data_path']) if f.endswith('.pkl')]
    
    # 按文件划分数据集
    train_files, val_files = train_test_split(all_files, test_size=mlp_config['val_ratio'],
                                            random_state=42)
    
    # 创建数据集
    train_dataset = FrameDataset(train_files, augment=True)
    val_dataset = FrameDataset(val_files)
    
    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=mlp_config['batch_size'],
                             shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=mlp_config['batch_size'],
                           pin_memory=True)
    
    # 初始化模型
    model = FrameMLP().to(mlp_config['device'])
    optimizer = optim.AdamW(model.parameters(), lr=mlp_config['lr'],
                           weight_decay=mlp_config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', factor=mlp_config['factor'],
        patience=mlp_config['patience'], min_lr=mlp_config['min_lr'], verbose=True
    )
    criterion = nn.MSELoss()
    
    best_loss = float('inf')
    for epoch in range(mlp_config['epochs']):
        # 训练阶段
        model.train()
        train_loss = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(mlp_config['device'])
            targets = targets.to(mlp_config['device'])
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        
        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(mlp_config['device'])
                targets = targets.to(mlp_config['device'])
                outputs = model(inputs)
                val_loss += criterion(outputs, targets).item()
        
        # 计算平均损失
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        # 学习率调整
        scheduler.step(val_loss)
        
        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            save_full_model(model, 'Network/MLP/mlp1.pth')  # 使用新函数保存
        
        print(f'Epoch {epoch+1}/{mlp_config["epochs"]} | '
              f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')

def load_mlp_model(model_path, device='auto'):
    """ 模型加载函数 """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载保存的配置
    checkpoint = torch.load(model_path, map_location=device)
    
    # 初始化模型
    model = FrameMLP()
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()
    
    return model

# 增强版预测函数
def enhanced_predict(model_path, data_path):
    # 加载模型
    model = load_mlp_model(model_path)
    
    # 加载数据
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    full_sequence = data['simulation'].astype(np.float32)
    ground_truth = data['real'].astype(np.float32)
    seq_len = full_sequence.shape[0]
    
    # 分帧预测
    predictions = []
    with torch.no_grad():
        for t in range(seq_len):
            frame = torch.from_numpy(full_sequence[t]).to(mlp_config['device'])
            pred = model(frame)
            predictions.append(pred.cpu().numpy())
    
    # 拼接结果
    full_pred = np.concatenate(predictions, axis=0)
    
    # 计算序列损失
    pred_tensor = torch.from_numpy(full_pred).to(mlp_config['device'])
    target_tensor = torch.from_numpy(ground_truth).to(mlp_config['device'])
    lengths = torch.tensor([seq_len])
    sequence_loss = masked_mse_loss(pred_tensor.unsqueeze(0), 
                                  target_tensor.unsqueeze(0), 
                                  lengths).item()
    
    return full_pred, sequence_loss

# 复用之前的masked MSE计算
def masked_mse_loss(preds, targets, lengths):
    loss = 0
    for i in range(len(lengths)):
        length = lengths[i]
        pred = preds[i, :length]
        target = targets[i, :length]
        loss += torch.mean((pred - target)**2)
    return loss / len(lengths)

# === exp3 ===
# 预测一系列连续的数据
def pre_time_sequence(model, input_data):
    full_sequence = np.array([data['tet_stress'][0] for data in input_data]).astype(np.float32)
    # full_sequence = input_data['tet_stress'].astype(np.float32)

    # 所有帧预测
    with torch.no_grad():
        frame = torch.from_numpy(full_sequence).to(mlp_config['device'])
        pred = model(frame).cpu().numpy()
        # predictions.append(pred.cpu().numpy())

    # 拼接结果
    # full_pred = np.concatenate(predictions, axis=0)

    return pred

# 用已有的模型预测所有的数据
def predict_all_exp3Data(model_path, root_path, out_root):

    model = load_mlp_model(model_path)

    # 遍历根目录下的所有子目录,得到所有标签的文件路径
    for idx, label in enumerate(os.listdir(root_path)):
        label_path = os.path.join(root_path, label)
        
        # 单一标签路径下
        if os.path.isdir(label_path):
            save_root = os.path.join(out_root, 'data', label)
            if not os.path.exists(save_root):
                os.makedirs(save_root)
            
            # 遍历并预测所有文件
            for filename in os.listdir(label_path):
                if filename.endswith('.pkl'):
                    file_path = os.path.join(label_path, filename)
                    with open(file_path, 'rb') as f:
                        data = pickle.load(f)
                    pre_data = pre_time_sequence(model, data)

                    save_path = os.path.join(save_root, filename)

                    with open(save_path, 'wb') as f:
                        pickle.dump(pre_data, f)  

# MAIN: 预测一个路径下所有的仿真数据文件
def pre_all_data(model_path, data_root, out_root):

    model = load_mlp_model(model_path)
            
    # 遍历并预测所有文件
    for filename in os.listdir(data_root):
        if filename.endswith('.pkl'):
            file_path = os.path.join(data_root, filename)
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            pre_data = pre_time_sequence(model, data)

            save_path = os.path.join(out_root, filename)

            with open(save_path, 'wb') as f:
                pickle.dump(pre_data, f)   

if __name__ == '__main__':

    # 网络训练代码
    train_mlp()

    # - test -
    # file_path = 'Sample_data/Simulation/Row_data/exp3_test/cylinder/0.pkl'
    # model = load_mlp_model('Network/MLP/best_mlp.pth')
    # with open(file_path, 'rb') as f:
    #     data = pickle.load(f)
    #     pre_data = pre_time_sequence(model=model, input_data=data)
    #     save_path = 'Sample_data/Simulation/Row_data/exp3_test/cylinder/pre0.pkl'
    #     with open(save_path, 'wb') as a:
    #         pickle.dump(pre_data, a)

    # exp3数据处理代码
    # predict_all_exp3Data(model_path='Network/MLP/mlpWITHL.pth', root_path='Sample_data/Simulation/Row_data/exp3/data', out_root='Network/exp3/train_data/sim_pre')

    # # 预测一个路径下所有的仿真原始数据
    # data_root = 'Sample_data/Simulation/Row_data/exp3/data' # Network/MLP/train_data/data
    # out_root = 'Network/exp3/train_data/sim_pre1'
    # for indenter in os.listdir(data_root):
    #     indenter_path = os.path.join(data_root, indenter)
    #     if os.path.isdir(indenter_path):
    #         indenter_out_root = os.path.join(out_root, indenter)
    #         if not os.path.exists(indenter_out_root):
    #             os.makedirs(indenter_out_root)
    #         pre_all_data(model_path='Network/MLP/mlp1.pth', data_root=indenter_path, out_root=indenter_out_root)
