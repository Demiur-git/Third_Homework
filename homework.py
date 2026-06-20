import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

#任务3：线路站点分析定义函数部分
def analyze_route_stops(df,route_col='线路号',stops_col='ride_stops'):
    analyze_df=pd.DataFrame()
    #按线路号分类聚合，计算均值与标准差
    analyze_df=df.groupby(route_col)[stops_col].agg(['mean','std']).reset_index()
    #重命名列
    analyze_df.columns=[route_col,'mean_stops','std_stops']
    #按平均搭乘站点数降序排列
    analyze_df.sort_values(by='mean_stops',ascending=False,inplace=True)
    #重置序列
    analyze_df.reset_index(drop=True,inplace=True)
    return analyze_df

#任务1：数据预处理
df=pd.read_csv('ICData.csv')

#设置显示数据的行数和列数
pd.set_option('display.max_rows',None)
pd.set_option('display.max_columns',None)

#读取数据
print("数据集前5行：")
#显示数据集前5行
print(df.head())
print()
#显示数据集基本信息
print("基本信息：")
print(f"行数：{df.shape[0]}")
print(f"列数：{df.shape[1]}")
print(df.dtypes)
print()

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
print(f"构造 ride_stops 后删除异常记录(ride_stops==0/无法计算)行数：{zero_ride_stops}\n")

#缺失值检查
missing_counts=df.isnull().sum()
print("各列缺失值数量")
print(missing_counts)
if missing_counts.sum()>0:
    before_drop=df.shape[0]
    df.dropna(inplace=True)
    after_drop=df.shape[0]
    print(f"缺失值行数：{before_drop-after_drop}\n")
else:
    print("无缺失值\n")

#任务2：时间分布分析
#早晚时段刷卡量统计
#提取上车刷卡记录的hour列（仅限刷卡类型==0）的numpy数组表示形式
onboard_mask=df['刷卡类型'].values==0
onboard_hours=df.loc[onboard_mask,'hour'].values

#用numpy布尔索引统计各个时段
early_morning_count=np.sum(onboard_hours<7)
late_night_count=np.sum(onboard_hours>=22)
total_onboard=len(onboard_hours)

#计算各时段占比
precent_early_morning=early_morning_count/total_onboard*100
precent_late_night=late_night_count/total_onboard*100

#打印结果
print("早峰前/深夜上车刷卡量：")
print(f'早上7点前公共交通上车刷卡量为：{early_morning_count}次，占全天总数的{precent_early_morning:.2f}%')
print(f'晚上22点后公共交通上车刷卡量为：{late_night_count}次，占全天总数{precent_late_night:.2f}%\n')

#24小时刷卡量分布可视化
#筛选上车刷卡记录（刷卡类型==0）
onboard_df=df[df['刷卡类型']==0]

#统计各个小时刷卡量,并把缺失的小时数补全
hour_counts=onboard_df['hour'].value_counts().sort_index()
all_hours=np.arange(24)
counts=np.array([hour_counts.get(h,0) for h in all_hours])

#定义时段
highlight_mask=(all_hours<7)|(all_hours>=22)
normal_mask=~highlight_mask

#拆分计数数组，对应时段保留原值，其他时段为0
counts_highlight=np.where(highlight_mask,counts,0)
counts_normal=np.where(normal_mask,counts,0)

#绘图设置
highlight_color='orangered'
normal_color='deepskyblue'
plt.figure(figsize=(10,5))
x=np.arange(24)
width=0.8

#绘制两个分段柱状图
plt.bar(x,counts_highlight,width,color=highlight_color,label='Early & Late Highlight')
plt.bar(x,counts_normal,width,color=normal_color,label='Daytime(7:00-21:59)')

#图表其他元素
plt.xlabel('Hour(0-23)')
plt.ylabel('Boarding Count')
plt.title('24-Hour Boarding Count Distribution')
plt.xticks(ticks=np.arange(0,24,2))
plt.yticks(ticks=np.arange(0,16000,2000))
plt.xlim(-2,25)
plt.legend()
plt.grid(axis='y',linestyle='--',alpha=0.5)
plt.grid(axis='x',linestyle='-',alpha=0.5)

#保存图像
plt.tight_layout()
plt.savefig('hour_distribution.png',dpi=150)
plt.close()
print("[任务2（b）]已保存图像：hour_distribution.png\n")

#任务3：线路站点分析
analyze_df=analyze_route_stops(df,route_col='线路号',stops_col='ride_stops')
print("[任务3]每条线路平均搭乘站点数及其标准差（前10行）：")
print(analyze_df.head(10))
print()

#取均值最高的前15条线路，准备进行数据可视化
top15=analyze_df.head(15).sort_values(by='线路号',ascending=True)
plt.figure(figsize=(10,8))

#用seaborn绘制水平条形图(考虑版本兼容性问题，先不显示内置误差棒)
sns.barplot(
    data=top15,
    y=top15['线路号'].astype(str), #显示线路号，并作为类别标签
    x='mean_stops',
    hue=top15['线路号'].astype(str),
    palette='Blues_d',
    orient='h'
)

#手动加入误差棒
plt.errorbar(
    x=top15['mean_stops'],
    y=np.arange(len(top15)),
    xerr=top15['std_stops'],
    fmt='none',
    ecolor='black',
    capsize=3,
    elinewidth=1
)

#图表其他元素
plt.xlabel('Mean Ride Stops')
plt.ylabel('Route ID')
plt.title('Top 15 Routes by Mean Ride Stops (With Std Dev)')
plt.xlim(left=0)
plt.grid(axis='x',linestyle='--',alpha=0.5)
plt.tight_layout()

#保存图像
plt.savefig('route_stops.png',dpi=150)
plt.close()
print("[任务3]已保存图像：route_stops.png\n")

#任务4：高峰小时系数计算
print("[任务4]高峰小时系数PHF计算结果：")
#统计全天各小时刷卡量，找出高峰小时并输出信息
hourly_counts=onboard_df.groupby('hour').size()
peak_hour=hourly_counts.idxmax()
peak_count=hourly_counts.max()
print(f"高峰小时:{peak_hour:02d}:00~{peak_hour+1:02d}:00,刷卡量:{peak_count}次")

#提取高峰小时内的上车记录
peak_df=onboard_df[onboard_df['hour']==peak_hour].copy()
peak_minutes=peak_df['交易时间'].dt.minute

#5分钟粒度统计
bin5=peak_minutes//5
bin5_counts=bin5.value_counts().sort_index()
max5_count=bin5_counts.max()
max5_bin=bin5_counts.idxmax()     #最大刷卡量的5分钟窗口所对应bin编号
start_min_5=max5_bin*5
end_min_5=start_min_5+5
#处理跨小时边界情况
if end_min_5==60:
    start_time_5=f"{peak_hour:02d}:{start_min_5:02d}"
    end_time_5=f"{peak_hour+1:02d}:00"
else:
    start_time_5=f"{peak_hour:02d}:{start_min_5:02d}"
    end_time_5=f"{peak_hour:02d}:{end_min_5:02d}"
time_window_5=f"{start_time_5}~{end_time_5}"

#15分钟粒度统计
bin15=peak_minutes//15
bin15_counts=bin15.value_counts().sort_index()
max15_count=bin15_counts.max()
max15_bin=bin15_counts.idxmax()
start_min_15=max15_bin*15
end_min_15=start_min_15+15
if end_min_15==60:
    start_time_15=f"{peak_hour:02d}:{start_min_15:02d}"
    end_min_15=f"{peak_hour+1:02d}:00"
else:
    start_time_15=f"{peak_hour:02d}:{start_min_15:02d}"
    end_time_15=f"{peak_hour:02d}:{end_min_15:02d}"
time_window_15=f"{start_time_15}~{end_time_15}"

#计算PHF
phf5=peak_count/(12*max5_count)
phf15=peak_count/(4*max15_count)

#按格式输出并保留4位小数
print(f"最大5分钟刷卡量：({time_window_5}):{max5_count}次 PH5 = {peak_count}/(12 × {max5_count}) = {phf5:.4f}")
print(f"最大15分钟刷卡量：({time_window_15}):{max15_count}次 PH15 = {peak_count}/(4 × {max15_count}) = {phf15:.4f}\n")

#任务5：线路驾驶员信息批量导出
#创建文件夹
folder_name='线路驾驶员信息'
os.makedirs(folder_name,exist_ok=True)

#筛选线路号在1101~1120范围内的所有记录
mask=(df['线路号']>=1101)&(df['线路号']<=1120)
subset_df=df.loc[mask]

#逐线路生成文件
print("[任务5]已生成20个文件，路径如下：")
for line_num in range(1101,1121):
    line_data=subset_df[subset_df['线路号']==line_num]

    #提取“车辆编号→驾驶员编号”，并去重
    if not line_data.empty:
        pairs=line_data[['车辆编号','驾驶员编号']].drop_duplicates()
    else:
        pairs=pd.DataFrame(columns=['车辆编号','驾驶员编号']) #空数据

    #将信息写入txt文件中
    file_name=f"{line_num}.txt"
    file_path=os.path.join(folder_name,file_name)
    with open(file_path,'w',encoding='utf-8') as f:
        #写入标题
        f.write(f"线路号：{line_num}\n")
        #写入数据行
        for i,row in pairs.iterrows():
            f.write(f"车辆编号：{row['车辆编号']} 驾驶员编号：{row['驾驶员编号']}\n")

    #打印生成路径
    print(f"{file_path}")
print()

#任务6：服务绩效排名与热力图
#用字典定义四个维度及其列名
dimension={'Driver':'驾驶员编号','Route':'线路号','Boarding Station':'上车站点','Vehicle':'车辆编号'}

#统计各维度Top10及其服务人次
top10_result={}
for dim,col in dimension.items():
    top10=onboard_df[col].value_counts().head(10)
    top10_result[dim]=top10
    print(f"===== {dim} Top 10 =====")
    for rank,(entity,count) in enumerate(top10.items(),start=1):
        print(f"Top{rank}: {entity}  Count={count}")
    print()

#构造热力图矩阵
data_matrix=pd.DataFrame(index=list(dimension.keys()),columns=[f'Top{i}' for i in range(1,11)])

#补齐不足10个的维度，用0填充
for dim,top10 in top10_result.items():
    values=top10.values
    padded=np.zeros(10,dtype=int)
    padded[:len(values)]=values
    data_matrix.loc[dim]=padded

#转化为整数矩阵
data_matrix=data_matrix.astype(int)

#绘制热力图
plt.figure(figsize=(10,4))
ax=sns.heatmap(
    data_matrix,
    annot=True,
    fmt='d',
    cmap='YlOrRd',
    linewidths=0.5,
    linecolor='white',
    cbar_kws={'label':'Served People Number'},
    xticklabels=[f'Top{i}'for i in range(1,11)],
    yticklabels=list(dimension.keys())
)

#设置轴标签旋转
ax.set_xticklabels(ax.get_xticklabels(),rotation=0)

#图表标题与副标题
plt.suptitle('Service Performance Ranking Heatmap',fontsize=14,fontweight='bold',y=0.98)
plt.title('Counts on valid boarding records(card type=0)',fontsize=10,pad=15)

#调整布局并保存
plt.tight_layout()
plt.savefig('performance_heatmap.png',dpi=150,bbox_inches='tight')
plt.close()
print("[任务6]已保存图像：performance_heatmap.png\n")

#结论说明
print('[任务6]结论说明：')
print("从热力图所示信息中我们可以看出，各个维度Top1的服务人次是多于同维度的其他排名的，尤其是Driver和Vehicle维度中的Top1更是一骑绝尘，远远多于其他排名")
print("因此我们可以得出结论是，服务人次在各个维度中并没有平均分配，而在资源有限的情况下，我们应该更多的把资源分配给那些服务频次高的站点、路线、车辆，适当将运力倾斜")
print("同时，对于服务人次高的司机应当适当安排福利，如休假或提高工资，并且可以适当轮换不同线路与车辆的司机来减轻员工疲劳")