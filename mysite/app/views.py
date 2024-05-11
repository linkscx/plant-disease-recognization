# Create your views here.
from django.shortcuts import render
from django.http import JsonResponse
from django.core.files.storage import FileSystemStorage
from django.conf import settings
from .models import CropDisease              #引入CropDisease
import uuid
import os

import warnings
from torch.utils.data import DataLoader
from collections import OrderedDict
from .code.config import config
from .code.dataset.dataloader import *
from .code.utils import *

def index(request):
    return render(request, 'index.html') #index.html在app的templates目录下


def system(request):
    return render(request, 'system.html')#system.html在app的templates目录下

def upload(request):
    if request.method == 'GET':
        return render(request, 'system.html')
    if request.method == 'POST':
        file = request.FILES['file'] #获取文件
        unique_filename = uuid.uuid4().hex + '.' + file.name.split('.')[-1] #文件随机命名
        fs = FileSystemStorage(location=settings.MEDIA_ROOT)
        filename = fs.save(unique_filename, file) #保存文件
        filepath = str(settings.MEDIA_ROOT) + os.sep + str(filename) #获取文件路径

        result = predict(filepath) #进行预测
        index = int(result['index'])
        info = CropDisease.objects.filter(id=index).values_list('diseaseInfo')#返回的index的diseaseInfo和advice值
        advice = CropDisease.objects.filter(id=index).values_list('advice')
        info = info[0][0] if info else None
        advice = advice[0][0] if advice else None
        return JsonResponse({'code': '0', 'msg': 'OK',
                             'label' : result['label'], 'acc': result['acc'],
                             'label2': result['label2'], 'acc2': result['acc2'],
                             'info': info, 'advice': advice})

def predict(filename): #filename是图片的绝对路径
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpus
    torch.backends.cudnn.benchmark = True
    warnings.filterwarnings('ignore')
    # 本地使用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else
                          "cpu")
    print(device)

    model = get_net()
    model.to(device)
    test_files = get_files(filename, "run")
    test_loader = DataLoader(MyDataset(test_files, test=True), batch_size=1, shuffle=False, pin_memory=False)
    best_model = torch.load(
        settings.STATICFILES_DIRS[0] + '/model/model_best.pth.tar',
        map_location=device)
    model.load_state_dict(best_model["state_dict"])
    print("Successfully loaded model!")

    csv_map = OrderedDict({"filepath": [], "filename": [], "probability": []})  # CSV表格
    model.eval()
    for i, (input, filepath) in enumerate(test_loader):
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
        pred_acc = format(row['probability'][pred_label] * 100, '.2f')
        # 寻找Top-2
        row['probability'][pred_label] = 0
        top_2_lebel = np.argmax(row['probability'])
        top_2_acc = format(row['probability'][top_2_lebel] * 100, '.2f')

        if pred_label > 43:
            pred_label = pred_label + 2
        if top_2_lebel > 43:
            top_2_lebel = top_2_lebel + 2

        return {'label' : config.LABEL_NAMES[pred_label], 'acc' : pred_acc,
                'label2': config.LABEL_NAMES[top_2_lebel], 'acc2': top_2_acc,
                'index': pred_label}