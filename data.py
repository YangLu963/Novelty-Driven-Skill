import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12

# 数据
tasks = ['Basic Tasks\n(Chain-of-Thought)', 'Zero-shot\nCompositional Tasks']
success_rates = [95, 32]

fig, ax = plt.subplots(figsize=(10, 8))

# 绘制柱状图
colors = ['#2E8B57', '#DC143C']
bars = ax.bar(tasks, success_rates, color=colors, alpha=0.85, 
              edgecolor='black', linewidth=1.5, width=0.7)

# 性能下降箭头
ax.annotate('', xy=(1, 35), xytext=(1, 90),
            arrowprops=dict(arrowstyle='<->', color='red', lw=2.5))
ax.text(1.3, 62, 'Performance Drop: 63%', 
        fontsize=13, fontweight='bold', color='red',
        bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.8))

# 优化数值标注 - 更突出
for i, (bar, rate) in enumerate(zip(bars, success_rates)):
    height = bar.get_height()
    # 在柱子内部上方标注，避免与Y轴刻度重叠
    ax.text(bar.get_x() + bar.get_width()/2, height - 5,
            f'{rate}%', ha='center', va='top', 
            fontsize=16, fontweight='bold', color='white')

# 优化Y轴 - 只保留主要刻度
ax.set_ylabel('Success Rate (%)', fontsize=14, fontweight='bold')
ax.set_ylim(0, 100)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_yticklabels(['0%', '20%', '40%', '60%', '80%', '100%'])

# 网格线
ax.grid(True, axis='y', alpha=0.3, linestyle='--')

# 标题
ax.set_title('The Performance Collapse of LLM Agents:\nFrom Basic Reasoning to Compositional Tasks', 
            fontsize=15, fontweight='bold', pad=20)

# 优化底部文字排版
ax.text(0.5, -0.12, '▪ Basic Tasks: Memorized pattern repetition', 
        transform=ax.transAxes, fontsize=11, ha='center')
ax.text(0.5, -0.18, '▪ Compositional Tasks: Require structured knowledge reuse', 
        transform=ax.transAxes, fontsize=11, ha='center')

plt.tight_layout()
plt.savefig('LLM_Performance_Final.pdf', dpi=300, bbox_inches='tight')
plt.show()