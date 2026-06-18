import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

#任务1：数据预处理
df=pd.read_csv('ICData.csv')
#读取数据
print("数据集前5行：")
#显示数据集前5行
print(df.head())
#显示数据集基本信息
print("基本信息：")
print(f"行数：{df.shape[0]}")
print(f"列数：{df.shape[1]}")
print(df.dtypes)
#时间解析
df['交易时间']=pd.to_datetime(df['交易时间'])
#提取小时数
df['hour']=df['交易时间'].dt.hour
#构造衍生字段
df['ride_stops']=abs(df['下车站点']-df['上车站点'])
#统计ride_stops为0的行数
zero_ride_stops=(df['ride_stops']==0).sum()
#删除ride_stops为0的行
df.drop(df[df['ride_stops']==0].index,inplace=True)
print(f"构造 ride_stops 后删除异常记录(ride_stops==0/无法计算)行数：{zero_ride_stops}")
#缺失值检查
missing_counts=df.isnull().sum()
print("各列缺失值数量")
if missing_counts.sum()>0:
    before_drop=df.shape[0]
    df.dropna(inplace=True)
    after_drop=df.shape[0]
    print(f"缺失值行数：{before_drop-after_drop}")
else:
    print("无缺失值")