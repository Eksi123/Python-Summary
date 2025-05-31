# 0 获取去重测试数据集（5000条）
"""
采用自己编的去重算法+人工筛选，按10%的概率随机筛选出5000条测试数据，数据包含
1 工单内容
2 重复工单类别（内容重复的工单归到一类，用同一个序号表示，该序号仅用于区分）
"""
import os
import random
import pandas as pd
from tools import get_keyword, Similarity
root_path = os.path.dirname(__file__)
TEXT, TYPE = [],[]

f_w = open(os.path.join(root_path,'重复工单数据集\\duplicate_2021_5000.txt'), mode='w', encoding='utf-8')

with open(os.path.join(root_path,'现无政策数据2021-2023\\2021.txt'), mode='r', encoding='utf-8') as f_r:
    texts =  f_r.readlines() # 全部文本
    n = len(texts)
    dict_1 = {} # 关键词-文本索引 字典(用不超过三个关键词表示一个文本地址信息)
    dict_2 = {} # 文本索引-重复工单类别 字典(类别号按文本出现顺序逐渐增加)
    type = 1
    for i in range(n):
        if random.uniform(0,1)<=0.1:
            print('第{}条工单'.format(i+1))
            # 提取工单内容地址信息关键词
            text = texts[i].split('\t')[1]
            keyword = get_keyword(text)
            # 看看前面的工单中是否有重复的文本，没有则写入
            flag = True # True表示未重复，False表示重复
            for k in keyword:
                if k in dict_1 and flag: # 如果文本键在字典内存在，且未被判定为重复文本
                    for idx in dict_1[k][::-1]: # 反向检索，便于更快查找
                        text_ = texts[idx].split('\t')[1]
                        if Similarity(text,text_)>0.5: # 先用相似度判别
                            print('相似工单：第{},{}条'.format(i+1, idx))
                            print(text)
                            print(text_)
                            x = input("请输入0不重复/1重复：") # 再用人工筛选
                            if x=='1':
                                flag = False
                                f_w.write(text+'\t'+str(dict_2[idx])+'\n') # 如果最终判定为重复，则当前工单的类别与重复工单的类别一致
                                TEXT.append(text); TYPE.append(dict_2[idx])
                                dict_2[i] = dict_2[idx] # 构建dict_2
                                print(dict_2[idx])
                                break

            if flag:
                f_w.write(text+'\t'+str(type)+'\n')
                TEXT.append(text); TYPE.append(type)
                dict_2[i] = type
                type += 1
            
            # 构建dict_1
            for k in keyword:
                if k in dict_1:
                    dict_1[k].append(i)
                else:
                    dict_1[k] = [i]

# 数据保存为csv
data = pd.DataFrame( 
  {"工单内容":TEXT,
  "重复工单类别":TYPE
  },
  columns=["工单内容","重复工单类别"]
)
data.to_csv(os.path.join(root_path,'重复工单数据集\\duplicate_2021_5000.csv'))