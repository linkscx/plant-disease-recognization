import os
import random
import time
import torch
import torchvision
import numpy as np
import pandas as pd
import warnings
from datetime import datetime
from torch import nn, optim
from config import config
from torch.utils.data import DataLoader
from dataset.dataloader import *
from sklearn.model_selection import train_test_split
from timeit import default_timer as timer
from utils import *


# 设置随机数种子
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
torch.cuda.manual_seed_all(config.seed)

# 设置GPU
os.environ["CUDA_VISIBLE_DEVICES"] = config.gpus
torch.backends.cudnn.benchmark = True
warnings.filterwarnings('ignore')
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def evaluate(val_loader, model, criterion): #验证评估
    # 定义损失、Top-1、Top-2
    losses = AverageMeter()
    top1 = AverageMeter()
    top2 = AverageMeter()
    model.to(device)
    model.eval()

    with torch.no_grad():
        for i, (input, target) in enumerate(val_loader):
            input = input.to(device)
            target = torch.tensor(target, dtype=torch.long).to(device)

            # 前向传播、计算损失
            output = model(input)
            loss = criterion(output, target)

            # 计算准确率
            precision1, precision2 = accuracy(output, target, topk=(1, 2))
            losses.update(loss.item(), input.size(0))
            top1.update(precision1[0], input.size(0))
            top2.update(precision2[0], input.size(0))

    return [losses.avg, top1.avg, top2.avg]

def main(): #主函数
    fold = 0

    if not os.path.exists(config.weights):
        os.mkdir(config.weights)
    if not os.path.exists(config.best_models):
        os.mkdir(config.best_models)
    for i in range(0, 40):
        if not os.path.exists(config.weights + config.model_name + os.sep + str(i) + os.sep):
            os.makedirs(config.weights + config.model_name + os.sep + str(i) + os.sep)
    if not os.path.exists(config.best_models + config.model_name + os.sep + str(fold) + os.sep):
        os.makedirs(config.best_models + config.model_name + os.sep + str(fold) + os.sep)


    # 定义模型、优化器、损失函数
    model = get_net()
    model.to(device)
    # optimizer = optim.SGD(model.parameters(),lr = config.lr,momentum=0.9,weight_decay=config.weight_decay)
    optimizer = optim.Adam(model.parameters(), lr=config.lr, amsgrad=True, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss().to(device)
    # criterion = FocalLoss().to(device) #类别数量不平衡可以用这个

    # 设置轮次、最高准确率、是否从检查点恢复训练
    start_epoch = 0
    best_precision1 = 0
    best_precision_save = 0
    resume = False

    if resume:
        checkpoint = torch.load(config.weights + config.model_name + os.sep + str(start_epoch) + "/_checkpoint.pth.tar", map_location=device)
        start_epoch = checkpoint["epoch"]
        fold = checkpoint["fold"] #从检查点中获取交叉验证的折叠编号
        best_precision1 = checkpoint["best_precision1"]
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"]) #将优化器的状态从检查点加载到当前优化器中

    # 获取Dataset并划分
    train_ = get_files(config.train_data, "train") #调用get_files函数获取训练数据集的文件列表，并指定数据集为"train"
    train_data_list, val_data_list = train_test_split(train_, test_size=0.15/0.95, stratify=train_["label"])
    # 定义Dataloder
    train_dataloader = DataLoader(MyDataset(train_data_list), batch_size=config.batch_size, shuffle=True,
                                  collate_fn=collate_fn, pin_memory=True) #shuffle=True表在每个epoch开始时随机打乱数据，指定函数处理每个批次的数据
    val_dataloader = DataLoader(MyDataset(val_data_list, train=False), batch_size=config.batch_size, shuffle=True,
                                collate_fn=collate_fn, pin_memory=False)

    # 定义学习率调整策略
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,"max",verbose=1,patience=3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1) #StepLR会在每个预设的步长10后按照一个固定的比例0.1减少当前的学习率。

    # 定义指标
    train_losses = AverageMeter()
    train_top1 = AverageMeter() #Top-1, 最高的预测类别是否正确
    train_top2 = AverageMeter() #Top-2, 最高的两个预测类别中是否包含正确答案
    valid_loss = [np.inf, 0, 0] #验证集对应的三个指标，列表的第一个元素设置为无穷大（np.inf）

    print('** start training here! **\n')
    print(
        '                           |--------------- VALID -------------|--------------TRAIN -------------|------Accuracy------|------------|\n')
    print(
        'lr       iter     epoch    |    loss      top-1  top-2            |    loss      top-1  top-2           |    Current Best    | time       |\n')
    print(
        '-------------------------------------------------------------------------------------------------------------------------------\n')

    # 训练
    start = timer()
    for epoch in range(start_epoch, config.epochs):
        for iter, (input, target) in enumerate(train_dataloader): #iter相当于i下标
            model.train()
            input = input.to(device) #将输入数据移动到之前指定的device
            target = torch.tensor(target, dtype=torch.long).to(device)
            # 将目标数据转换为torch.long类型的张量，并移动到device上

            # 如果显存紧张，则可以每个批次释放缓存
            # torch.cuda.empty_cache()

            # 前向传播，在前向传播过程中，网络对输入数据进行变换，并尝试逼近目标函数。这个过程中不涉及任何参数的更新。
            output = model(input)
            # 计算损失、Top-1、Top-2
            loss = criterion(output, target)
            precision1_train, precision2_train = accuracy(output, target, topk=(1, 2))
            train_losses.update(loss.item(), input.size(0))
            train_top1.update(precision1_train[0], input.size(0))
            train_top2.update(precision2_train[0], input.size(0))

            # 反向传播、计算梯度、更新参数
            optimizer.zero_grad() #梯度清零
            loss.backward() #反向传播
            optimizer.step() #更新参数
            lr = get_learning_rate(optimizer) #获取学习率

            print('\r', end='', flush=True)
            print(
                '%0.2e %s     e=%2.1f    | vl=%0.3f  va=%0.3f  %0.3f              | tl=%0.3f  ta=%0.3f  %0.3f         |         %s         | %s' % ( \
                    lr, str(iter) + "/" + str(len(train_dataloader)), epoch, #轮次 - 批次 - 遍历
                    valid_loss[0], valid_loss[1], valid_loss[2],
                    train_losses.avg, train_top1.avg, train_top2.avg, str(best_precision_save),
                    time_to_str((timer() - start), 'min'))
                , end='\n', flush=True)

        # 验证
        lr = get_learning_rate(optimizer) #从优化器optimizer中获取当前的学习率
        valid_loss = evaluate(val_dataloader, model, criterion) #val_dataloader（验证数据加载器）、model（待评估的模型）和criterion（损失函数）。评估过程中，模型会处理验证数据集中的每个样本，并计算预测结果与真实标签之间的损失
        # 更新最高准确率
        is_best = valid_loss[1] > best_precision1 #判断当前验证集上的Top-1准确率是否超过了历史最佳准确率
        best_precision1 = max(valid_loss[1], best_precision1)
        try:
            best_precision_save = best_precision1.cpu().data.numpy()
        except:
            pass
        save_checkpoint({ #保存当前训练状态
            "epoch": epoch + 1,
            "model_name": config.model_name,
            "state_dict": model.state_dict(),
            "best_precision1": best_precision1,
            "optimizer": optimizer.state_dict(),  # 优化器的状态
            "fold": fold,
            "valid_loss": valid_loss,
        }, is_best, fold, epoch) #{}中间是一个字典，是一个参数

        # 调整学习率
        scheduler.step()

        print("\r", end="", flush=True)
        print(
            '%s %2.0f        | %0.3f  %0.3f  %0.3f          | %0.3f  %0.3f  %0.3f         |         %s         | %s\n' % ( \
                "finished epoch:", epoch,
                valid_loss[0], valid_loss[1], valid_loss[2],
                train_losses.avg, train_top1.avg, train_top2.avg, str(best_precision_save),
                time_to_str((timer() - start), 'min'))
        )
        print('\n')
        time.sleep(0.01) #程序挂起0.01秒

if __name__ == "__main__":
    main()
