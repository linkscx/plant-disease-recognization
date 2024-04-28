# 训练集划分为训练集、测试集
import shutil
import os
from config import config
from dataset.dataloader import get_files
from sklearn.model_selection import train_test_split
try:
    print(config.test_data)
    if(not os.path.exists(config.test_data)):
        os.mkdir(config.test_data)
    for i in range(0, 59):
        if(not os.path.exists(config.test_data + str(i))):
            os.mkdir(config.test_data + str(i))
except:
    pass

train_ = get_files(config.train_data, "train") #调用get_files函数获取训练数据集的文件列表，并指定数据集为"train"
train_data_list, test_data_list = train_test_split(train_, test_size=0.05, stratify=train_["label"])
imgs = []
for index, row in test_data_list.iterrows():
    filename = row["filename"]
    label = row["label"]
    new_filename = config.test_data + str(label) + os.sep + os.path.basename(filename)
    shutil.move(filename, new_filename)
