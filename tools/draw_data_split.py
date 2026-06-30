import matplotlib.pyplot as plt
import numpy as np

# 示例数据结构（可替换为你的实际数据）
data = {
    "Cylinder1": {"train": 120, "test": 30},
    "Cylinder2": {"train": 150, "test": 40},
    "cube_cylinder": {"train": 80, "test": 20},
    "triangle": {"train": 60, "test": 15},
    "Bird1": {"train": 80, "test": 20},
    "Fish1": {"train": 60, "test": 15},
    "Bird2": {"train": 80, "test": 20},
    "Fish2": {"train": 60, "test": 15},
}

# 提取数据
categories = list(data.keys())
train_counts = [v["train"] for v in data.values()]
test_counts = [v["test"] for v in data.values()]

# 设置颜色（蓝绿色系暖色调）
colors = {'train': '#6EC3EC', 'test': '#7ACB9E'}  # 浅蓝色和浅绿色
edge_color = '#2D3033'  # 深灰色边框
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except (ValueError, OSError):
    plt.style.use('ggplot')  # 降级默认样式

# 绘图参数
bar_width = 0.35
x_indices = np.arange(len(categories))

# 创建画布
fig, ax = plt.subplots(figsize=(10, 6), dpi=100)

# 绘制柱状图
train_bars = ax.bar(x_indices - bar_width/2, train_counts, bar_width,
                    label='Training Set', color=colors['train'],
                    edgecolor=edge_color, linewidth=1.2)
test_bars = ax.bar(x_indices + bar_width/2, test_counts, bar_width,
                   label='Test Set', color=colors['test'],
                   edgecolor=edge_color, linewidth=1.2)

# 美化设置
ax.set_title('Data Distribution by Category', fontsize=14, pad=20)
ax.set_xlabel('Categories', fontsize=12)
ax.set_ylabel('Counts', fontsize=12)
ax.set_xticks(x_indices)
ax.set_xticklabels(categories, rotation=45, ha='right')
ax.legend(frameon=True, shadow=True)

# 添加数值标签
def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

add_labels(train_bars)
add_labels(test_bars)

# 调整布局
plt.tight_layout()
if __name__ == "__main__":
    plt.show()
else:
    plt.savefig("data_split.png", dpi=150, bbox_inches="tight")
    plt.close()