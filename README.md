# 孙旭泽-25361141-第三次人工智能编程作业
仓库链接: https://github.com/Demiur-git/Third_Homework
## 1. 任务拆解与 AI 协作策略
先以大作业给出的6个大任务为基础框架，将大任务中的具体要求，依照相关性和连贯性进行组合，然后把这些组合总结出Prompt，用AI生成细节框架，然后人工审查基础框架以及自行调节内部参数与细节，使得代码运行结果更符合作业要求
## 2. 核心 Prompt 迭代记录
初代Prompt:使用 matplotlib 绘制一张 24小时刷卡量分布柱状图，要求： 1.x 轴：小时（0~23），标签为整数，步长为2；y 轴：刷卡量（次） 2.早峰前（< 7）和深夜（≥ 22）的柱体用不同颜色高亮显示（与其余时段颜色区分）
出现的问题:1.AI将早峰前与深夜的柱体颜色设定为不同的颜色，这与题目想要把早峰前与深夜归为一个大类的要求不符合 2.x方向上柱体贴边，不美观 3.没有定义标签以及没有生成图例
优化后的追加Prompt：修改一下代码，要求：1.早峰前和深夜的颜色一致，且两个时段共用同一个图例，名为Early & Late Highlight 2.避免柱体贴边问题 3.用matplotlib.pyplot中的方法定义标签并生成图例
## 3. Debug 记录
报错现象：任务3定义函数后进行调用，但是运行结果与样例结果完全不匹配，并且出现大量空值
解决过程：1.自行检查函数内部是否存在问题，并搜索函数内部所使用的函数，检查用法 2.将定义函数的代码与题目要求提交给AI，让AI检查其中的错误。
解决方法：源代码：```analyze_df[route_col]= df['线路号'].unique()
    #计算各线路乘客平均搭乘站点数
    analyze_df['mean_stops']=df.groupby(route_col)[stops_col].mean()
    #计算各线路乘客搭乘站点数标准差
    analyze_df['std_stops']=df.groupby(route_col)[stops_col].std()
    #按mean_stops降序排序
    analyze_df.sort_values('mean_stops',ascending=False,inplace=True)
    return analyze_df ```
问题出在使用unique()生成的analyze_df中的索引仍然是创建时的默认索引0，1，2，…… 然而groupby().mean()生成的索引是线路号本身，这导致了两者索引不匹配，导致结果错误并出现大量空值。
最后是通过让 groupby 结果自然成为 DataFrame，通过groupby.agg()直接返回序列号为线路好的序列，并使用reset_index()方法将索引转为列，从而解决问题。
## 4. 人工代码审查（逐行中文注释）
```#任务4：高峰小时系数计算
print("[任务4]高峰小时系数PHF计算结果：")
#统计全天各小时刷卡量，找出高峰小时并输出信息
hourly_counts=onboard_df.groupby('hour').size() #通过groupby()方法统计各小时刷卡量，并且使用size()方法计数
peak_hour=hourly_counts.idxmax() #找出最高刷卡量的时间，并返回其索引
peak_count=hourly_counts.max() #找出最高刷卡量的数量
print(f"高峰小时:{peak_hour:02d}:00~{peak_hour+1:02d}:00,刷卡量:{peak_count}次") #输出结果

#提取高峰小时内的上车记录
peak_df=onboard_df[onboard_df['hour']==peak_hour].copy() #将高峰小时内的上车记录浅拷贝，轻度增加空间占用，但是防止改变原数据
peak_minutes=peak_df['交易时间'].dt.minute #提取高峰小时内的交易时间的具体分钟数

#5分钟粒度统计
bin5=peak_minutes//5 #将分钟数整除以5，得到5分钟窗口编号所对应的bin编号
bin5_counts=bin5.value_counts().sort_index() #根据5分钟窗口所对应的bin编号，统计5分钟窗口内刷卡量并排序
max5_count=bin5_counts.max() #最大刷卡量
max5_bin=bin5_counts.idxmax()  #最大刷卡量的5分钟窗口所对应bin编号
start_min_5=max5_bin*5 #最大刷卡量的5分钟窗口所对应的开始分钟数
end_min_5=start_min_5+5  #最大刷卡量的5分钟窗口所对应的结束分钟数
#处理跨小时边界情况
if end_min_5==60: #当结束分钟数等于60，则说明该5分钟窗口跨越了整点，需要处理
    start_time_5=f"{peak_hour:02d}:{start_min_5:02d}" #构建开始时间
    end_time_5=f"{peak_hour+1:02d}:00" #构建结束时间，将结束时间特殊处理
else: #否则，说明该5分钟窗口不跨越整点
    start_time_5=f"{peak_hour:02d}:{start_min_5:02d}" #构建开始时间
    end_time_5=f"{peak_hour:02d}:{end_min_5:02d}" #构建结束时间
time_window_5=f"{start_time_5}~{end_time_5}" #构建时间窗口

#15分钟粒度统计
bin15=peak_minutes//15 #将分钟数整除以15，得到15分钟窗口编号所对应的bin编号
bin15_counts=bin15.value_counts().sort_index() #根据15分钟窗口所对应的bin编号，统计15分钟窗口内刷卡量并排序
max15_count=bin15_counts.max() #最大刷卡量
max15_bin=bin15_counts.idxmax() #最大刷卡量的15分钟窗口所对应bin编号
start_min_15=max15_bin*15 #最大刷卡量的15分钟窗口所对应的开始分钟数
end_min_15=start_min_15+15 #最大刷卡量的15分钟窗口所对应的结束分钟数
if end_min_15==60: #当结束分钟数等于60，则说明该15分钟窗口跨越了整点，需要处理
    start_time_15=f"{peak_hour:02d}:{start_min_15:02d}" #构建开始时间
    end_min_15=f"{peak_hour+1:02d}:00" #构建结束时间，将结束时间特殊处理
else: #否则，说明该15分钟窗口不跨越整点
    start_time_15=f"{peak_hour:02d}:{start_min_15:02d}" #构建开始时间
    end_time_15=f"{peak_hour:02d}:{end_min_15:02d}" #构建结束时间
time_window_15=f"{start_time_15}~{end_time_15}" #构建时间窗口

#计算PHF
phf5=peak_count/(12*max5_count)
phf15=peak_count/(4*max15_count)

#按格式输出并保留四位小数
print(f"最大5分钟刷卡量：({time_window_5}):{max5_count}次 PH5 = {peak_count}/(12 × {max5_count}) = {phf5:.4f}")
print(f"最大15分钟刷卡量：({time_window_15}):{max15_count}次 PH15 = {peak_count}/(4 × {max15_count}) = {phf15:.4f}\n") ```