from torch.utils.data import Dataset
from torchvision import transforms as T
from ..config import config
from PIL import Image
from itertools import chain
from glob import glob
from tqdm import tqdm
import random
import numpy as np
import pandas as pd
import os
import torch

# 设置随机数种子
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
torch.cuda.manual_seed_all(config.seed)


# 定义Dataset
class MyDataset(Dataset):
    def __init__(self, label_list, transforms=None, train=True, test=False):
        self.test = test
        self.train = train
        imgs = []
        if self.test:
            for index, row in label_list.iterrows():
                imgs.append((row["filename"]))
            self.imgs = imgs
        else:
            for index, row in label_list.iterrows():
                imgs.append((row["filename"], row["label"]))
            self.imgs = imgs
        if transforms is None:
            if self.test or not train:
                self.transforms = T.Compose([
                    T.Resize((config.img_weight, config.img_height)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])])
            else:
                self.transforms = T.Compose([
                    T.Resize((config.img_weight, config.img_height)),
                    T.RandomRotation(30),
                    T.RandomHorizontalFlip(),
                    T.RandomVerticalFlip(),
                    T.RandomAffine(45),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])])
        else:
            self.transforms = transforms

    def __getitem__(self, index):
        if self.test:
            filename = self.imgs[index]
            img = Image.open(filename)
            img = self.transforms(img)
            return img, filename
        else:
            filename, label = self.imgs[index]
            img = Image.open(filename)
            img = self.transforms(img)
            return img, label

    def __len__(self):
        return len(self.imgs)


def collate_fn(batch): #加载数据时, 用于处理不同形状和大小的图像数据, 对它们进行适当的填充、裁剪或调整大小
    imgs = []
    label = []
    for sample in batch:
        imgs.append(sample[0])
        label.append(sample[1])

    return torch.stack(imgs, 0), \
           label


def get_files(root, mode):
    if mode == 'run':
        files = [root]
        files = pd.DataFrame({"filename": files})
        return files
    elif mode == "test":
        image_folders = list(map(lambda x: root + x, os.listdir(root))) #在”x"前面加上root路径拼接
        files = list(map(lambda x: glob(x + "/*"), image_folders)) #查找image_folders目录下的文件列表
        files = list(chain.from_iterable(files)) #将.jpg和.JPG文件路径的列表合并成一个平铺的文件路径列表
        files = pd.DataFrame({"filename": files})
        return files
    elif mode != "test":
        all_data_path, labels = [], []
        image_folders = list(map(lambda x: root + x, os.listdir(root)))
        all_images = list(map(lambda x: glob(x + "/*"), image_folders))  # 查找image_folders目录下的文件列表
        all_images = list(chain.from_iterable(all_images))  # 将.jpg和.JPG文件路径的列表合并成一个平铺的文件路径列表
        all_images = pd.DataFrame({"filename": all_images})
        print("loading train dataset")
        for file in tqdm(all_images):
            all_data_path.append(file)
            labels.append(int(file.split("/")[-1].split("\\")[0])) #用分割获取文件的类别目录名
        all_files = pd.DataFrame({"filename": all_data_path, "label": labels})
        return all_files
    else:
        print("check the mode please!")
