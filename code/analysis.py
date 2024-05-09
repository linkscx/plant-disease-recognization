import re  # re就是正则匹配库
import matplotlib.pyplot as plt
from config import config
import numpy as np

with open(config.out_file, "r", encoding="utf-8") as f:
    content = f.read()
    ex = r'\| ([-+]?\d+\.\d+|\d*\.\d+)\s*([-+]?\d+\.\d+|\d*\.\d+)\s*'
    all = re.findall(ex, content, re.S)  # 把匹配到的va、vl、ta、tl以列表的形式放到all里面

validata = all[0::2]
vl = [float(x[0]) for x in validata]
va = [float(x[1]) / 100.0 for x in validata]
train = all[1::2]
tl = [float(x[0]) for x in train]
ta = [float(x[1]) / 100.0 for x in train]

for i, num in enumerate(vl): #同步输出每个epoch的数值
    print("vl epoch " + str(i) + ": " + str(num))
    print("va epoch " + str(i) + ": " + str(va[i]))
    print("tl epoch " + str(i) + ": " + str(tl[i]))
    print("ta epoch " + str(i) + ": " + str(ta[i]))
    print('----------------------')


epochs = range(len(vl))  # 创建一个与列表长度相同的epoch范围

# 确定每条曲线的最高点、最低点
vl_max_idx = np.argmax(vl)
vl_min_idx = np.argmin(vl)
tl_max_idx = np.argmax(tl)
tl_min_idx = np.argmin(tl)
va_max_idx = np.argmax(va)
va_min_idx = np.argmin(va)
ta_max_idx = np.argmax(ta)
ta_min_idx = np.argmin(ta)


# 创建一个新的图, 绘制损失
plt.figure()
# 绘制验证集loss
plt.plot(epochs, vl, label='Validation Loss', color='blue', linestyle='--')
# 绘制训练集loss
plt.plot(epochs, tl, label='Training Loss', color='red', linestyle='-')
# 标注最大值和最小值
plt.text(epochs[vl_max_idx], vl[vl_max_idx], f'({epochs[vl_max_idx]}, {vl[vl_max_idx]:.5f})', color='blue', va='bottom')
plt.text(epochs[vl_min_idx], vl[vl_min_idx], f'({epochs[vl_min_idx]}, {vl[vl_min_idx]:.5f})', color='blue', va='top')
plt.text(epochs[tl_max_idx], tl[tl_max_idx], f'({epochs[tl_max_idx]}, {tl[tl_max_idx]:.5f})', color='red', va='bottom')
plt.text(epochs[tl_min_idx], tl[tl_min_idx], f'({epochs[tl_min_idx]}, {tl[tl_min_idx]:.5f})', color='red', va='top')
# 添加图例，并指定位置为右下方
plt.legend(loc='upper right')
# 添加标题、x轴和y轴标签
plt.title('Loss of Validation and Training')
plt.xlabel('Epoch')
plt.ylabel('Value')
# 显示图表
plt.show()

# 创建一个新的图，绘制准确率
plt.figure()
# 绘制验证集accuracy
plt.plot(epochs, va, label='Validation Accuracy', color='green', linestyle='-.')
# 绘制训练集accuracy
plt.plot(epochs, ta, label='Training Accuracy', color='black', linestyle=':')
# 标注最大值和最小值
plt.text(epochs[va_max_idx], va[va_max_idx], f'({epochs[va_max_idx]}, {va[va_max_idx]:.5f})', color='green', va='bottom')
plt.text(epochs[va_min_idx], va[va_min_idx], f'({epochs[va_min_idx]}, {va[va_min_idx]:.5f})', color='green', va='top')
plt.text(epochs[ta_max_idx], ta[ta_max_idx], f'({epochs[ta_max_idx]}, {ta[ta_max_idx]:.5f})', color='black', va='bottom')
plt.text(epochs[ta_min_idx], ta[ta_min_idx], f'({epochs[ta_min_idx]}, {ta[ta_min_idx]:.5f})', color='black', va='top')
# 添加图例，并指定位置为右下方
plt.legend(loc='lower right')
# 添加标题、x轴和y轴标签
plt.title('Accuracy of Validation and Training')
plt.xlabel('Epoch')
plt.ylabel('Value')
# 显示图表
plt.show()




