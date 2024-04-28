from django.db import models

# Create your models here.
class CropDisease(models.Model):
    id = models.AutoField(primary_key=True)  # 自增的主键
    cropName = models.CharField(max_length=100)  # 农作物名称，最大长度为100个字符
    diseaseName = models.CharField(max_length=100) # 疾病名称
    diseaseInfo = models.CharField(max_length=200, null=True, blank=True) # 疾病信息, 可以为空
    advice = models.CharField(max_length=200, null=True, blank=True) # 防治建议
    def __str__(self):
        return self.cropName

    class Meta:
        db_table = 'crop_disease'  # 指定数据库中对应的表名
