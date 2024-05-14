import warnings
from collections import OrderedDict
from torch.utils.data import DataLoader
from dataset.dataloader import *
from utils import *

random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
torch.cuda.manual_seed_all(config.seed)
os.environ["CUDA_VISIBLE_DEVICES"] = config.gpus
torch.backends.cudnn.benchmark = True
warnings.filterwarnings('ignore')

# 本地使用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(device)

def predict(test_loader, model, folds):
    csv_map = OrderedDict({"filepath" : [], "filename": [], "probability": []}) #CSV表格
    model.eval()
    for i, (input, filepath) in enumerate(test_loader):#这一行是一个for循环，它遍历了test_loader中的所有数据。
        filename = [os.path.basename(x) for x in filepath]
        with torch.no_grad():
            image_var = input.to(device)
            y_pred = model(image_var)  # 执行前向传播，获取模型输出
            smax = nn.Softmax(1)
            smax_out = smax(y_pred)
        csv_map["filename"].extend(filename)
        csv_map["filepath"].extend(filepath)
        for output in smax_out:
            prob = ";".join([str(i) for i in output.data.tolist()])
            csv_map["probability"].append(prob)
    result = pd.DataFrame(csv_map)
    result["probability"] = result["probability"].map(lambda x: [float(i) for i in x.split(";")])
    for index, row in result.iterrows(): #遍历已经写好结果的csv文件
        # 寻找Top-1
        pred_label = np.argmax(row['probability']) #argmax是返回概率最大值的下标，即预测类别
        pred_acc = row['probability'][pred_label]
        # 寻找Top-2
        row['probability'][pred_label] = 0
        top_2_lebel = np.argmax(row['probability'])
        top_2_acc = row['probability'][top_2_lebel]

        # 真实类别
        label = int(row['filepath'].split("/")[-1].split("\\")[0])

        correct = (label == pred_label)
        if pred_label > 43:
            pred_label = pred_label + 2
        if top_2_lebel > 43:
            top_2_lebel = top_2_lebel + 2
        if correct:
            print("Correct! image_id:" + row['filename'] + ", disease_class:" + config.LABEL_NAMES[pred_label] + ", acc=" + str(
                pred_acc) + "; or disease_class:" + config.LABEL_NAMES[top_2_lebel] + ", acc = " + str(top_2_acc))
        else:
            print("Wrong! image_id:" + row['filename'] + ", disease_class:" + config.LABEL_NAMES[pred_label] + ", acc=" + str(
                pred_acc) + "; or disease_class:" + config.LABEL_NAMES[top_2_lebel] + ", acc = " + str(top_2_acc))

def main():
    fold = 0

    if not os.path.exists(config.weights):
        os.mkdir(config.weights)
    if not os.path.exists(config.best_models):
        os.mkdir(config.best_models)
    if not os.path.exists(config.weights + config.model_name + os.sep + str(fold) + os.sep):
        os.makedirs(config.weights + config.model_name + os.sep + str(fold) + os.sep)
    if not os.path.exists(config.best_models + config.model_name + os.sep + str(fold) + os.sep):
        os.makedirs(config.best_models + config.model_name + os.sep + str(fold) + os.sep)

    model = get_net()
    model.to(device)
    test_files = get_files(config.test_one_data, "test")
    # print(test_files)
    test_dataloader = DataLoader(MyDataset(test_files, test=True), batch_size=1, shuffle=False, pin_memory=False)

    best_model = torch.load(
        config.best_models + os.sep + config.model_name + os.sep + str(fold) + os.sep + 'model_best.pth.tar', map_location=device)
    model.load_state_dict(best_model["state_dict"])
    print("Successfully loaded model!")
    predict(test_dataloader, model, fold)


if __name__ == "__main__":
    main()
