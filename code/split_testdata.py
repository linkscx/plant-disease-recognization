import os
import pandas as pd
import shutil
import re  #re就是正则匹配库
from config import config
from itertools import chain
from glob import glob

old_path = config.train_data
new_path = config.test_data

try:
    if(not os.path.exists(config.test_data)):
        os.mkdir(config.test_data)
    for i in range(0, 59):
        if(not os.path.exists(config.test_data + str(i))):
            os.mkdir(config.test_data + str(i))
except:
    pass

with open("./predict.file", "r", encoding="utf-8") as f:
    content = f.read()
    ex = 'image_id:(.*?),'
    filenames = re.findall(ex, content, re.S) #把匹配到的东西以列表的形式放到filenames里面

for filename in filenames:
    print(filename)
    filepath = glob(config.train_data + '*/' + filename)[0]
    fold = filepath.split("/")[-1].split("\\")[1] #取以/分割的倒数第一个，以\\分割的第二个
    new_filepath = config.test_data + fold + os.sep + filename
    shutil.move(filepath, new_filepath)
