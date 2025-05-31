# 加载python模块
import os
import torch
import jieba
import numpy as np
import pickle
import math

from torch.utils.data import DataLoader
from data_load import TextData,seq_to_bow,collate_fn_bows,collate_fn_seq
from model_val import model_val

path = os.path.dirname(__file__)

"""
计算主题多样性，主题一致性，主题提取质量都要考虑选哪些主题词，本文暂定选每个主题下前50个主题词，分别计算其主题多样性和主题一致性，计算思路参考Jaccard系数
"""
# 0 获取主题词
"""
    input:  model ETM模型
    output: num_words 主题词个数
"""
def get_topic_words(model,topic_words_num):
    topic_words = []
    model.eval()
    with torch.no_grad():  
        Beta = model.beta.numpy()
        num_topics = Beta.shape[0]
        for i in range(num_topics):
            beta = Beta[i]
            tw = [idx for idx in beta.argsort()[::-1]] #对所得到的词排序。
            topic_words.append(tw[:topic_words_num])
    return topic_words


# 1 获取主题多样性，衡量主题之间独立性，越独立越好（内部评价指标）
# 用KL散度？
"""
    input:  topic_words 主题词矩阵(topic_num x vocab_size)
    output: topic_diversity 1 - 两两主题之间的平均jaccaard系数，用于表示所有主题的多样性，数值越接近1越好
"""
def get_topic_diversity(topic_words):
    topic_words = [set(tw) for tw in topic_words]
    length = len(topic_words)
    jaccard,cnt = 0,0
    for i in range(length-1):
        for j in range(i+1,length):
            jaccard += len(topic_words[i] & topic_words[j])/len(topic_words[i] | topic_words[j])
            cnt += 1
    return 1 - round(jaccard/cnt,4)  


# 2 获取主题一致性，衡量主题词之间语义是否一致，即是否共同表达同一个主题（内部评价指标）
# 如果是ETM模型，那不难计算，直接用embedding就可以，但对于LDA和GSM，能实现吗？不能
"""
    input:  topic_words 主题词矩阵(topic_num x vocab_size) ; Tokens 全文档的词序列
    output: topic_coherence 每个主题的主题一致性，输出为一个列表，若计算整体一致性可求平均

    topic_coherence的计算最初基于jaccaard系数设立，但计算结果几乎没啥变化，因此后续改为基于点互信息PMI计算
    同时考虑若干其他方面：（1）是否采用滑窗（2）是否考虑主题词之于主题重要度
"""
def topic_coherence_list(topic_words,Tokens):
    words = [w for t in topic_words for w in t]
    D = dict.fromkeys(words) # 用于存放每个词所在的文档索引集
    TC = [] # 用于存放每个主题的主题一致性
    for index in range(len(Tokens)):
        for token in Tokens[index]:
            if token in D:
                if D[token]!=None:
                    D[token].add(index)
                else:
                    D[token] = {index}
    # 计算主题一致性
    for  topic in topic_words:
        npmi,cnt,length = 0,0,len(topic)
        for i in range(length-1):
            for j in range(i+1,length):
                try:
                    npmi += (math.log(len(Tokens)) + math.log(len(D[topic[i]] & D[topic[j]])+1) - math.log(len(D[topic[i]])*len(D[topic[j]])))\
                    / (math.log(len(Tokens)) - math.log(len(D[topic[i]] & D[topic[j]])+1)) # 越重要的主题词，权重越高
                    cnt += 1
                except:
                    pass
        TC.append(round(npmi/cnt,4))
    return TC

def get_topic_coherence(topic_coherence):
    return round(sum(topic_coherence)/len(topic_coherence),4)


# 3.获取模型文档预测能力（外部评价指标）
# 利用训练好的模型去还原新文本信息，看看损失有多大（检验模型是否过拟合）
def get_predictive_loss(model, vocab_size, input):
    Data = TextData(root_dir=path+'\\other_data',mode='val')
    Loader_bows = DataLoader(dataset=Data, num_workers=0, batch_size=50, shuffle=False, drop_last=False, collate_fn=collate_fn_bows)
    Loader_seq = DataLoader(dataset=Data, num_workers=0, batch_size=50, shuffle=False, drop_last=False, collate_fn=collate_fn_seq)
    Recon_loss = 0; Min_Recon_loss = 0; Max_Recon_loss = 0
    for loader_bows, loader_seq in zip(Loader_bows, Loader_seq):
        Token_bows,Value_bows = loader_bows
        Token_seq,Seq_length = loader_seq
        if input=='bows':
            bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
            x = bows/bows.sum(1).unsqueeze(1)
        # 如果输入数据为seq
        else:
            bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
            x = Token_seq
        recon_loss,theta = model_val(model,bows,x)
        try:
            Recon_loss += recon_loss.item()
        except:
            Recon_loss += recon_loss.mean().item()


        min_preds = torch.log((bows*0)+1e-6)
        min_recon_loss = -torch.sum(min_preds*bows,dim=-1).mean().mean()
        Min_Recon_loss += min_recon_loss

        max_preds = torch.log(x+1e-6)
        max_recon_loss = -torch.sum(max_preds*bows,dim=-1).mean().mean()
        Max_Recon_loss += max_recon_loss

    predictive_power = (Min_Recon_loss-Recon_loss)/(Min_Recon_loss-Max_Recon_loss)
    return torch.round(predictive_power,decimals=4)


# 4.主题重要度，衡量当前文档哪些主题更重要
# 主题重要度：主题一致性*主题平均预测概率
def get_topic_importance(model, vocab_size, input, topic_coherence):
    Data = TextData(root_dir=path+'\\other_data',mode='train')
    Loader_bows = DataLoader(dataset=Data, num_workers=0, batch_size=50, shuffle=False, drop_last=False, collate_fn=collate_fn_bows)
    Loader_seq = DataLoader(dataset=Data, num_workers=0, batch_size=50, shuffle=False, drop_last=False, collate_fn=collate_fn_seq)
    topic_prob = []
    for loader_bows, loader_seq in zip(Loader_bows, Loader_seq):
        Token_bows,Value_bows = loader_bows
        Token_seq,Seq_length = loader_seq
        if input=='bows':
            bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
            x = bows/bows.sum(1).unsqueeze(1)
        # 如果输入数据为seq
        else:
            bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
            x = Token_seq
        recon_loss,theta = model_val(model,bows,x)
        topic_prob.append(theta)
    topic_prob = torch.cat(topic_prob,dim=0)
    ave_topic_prob = torch.mean(topic_prob,dim=0)
    topic_coherence = torch.tensor(topic_coherence)
    return (ave_topic_prob*topic_coherence)/torch.sum(ave_topic_prob*topic_coherence)


# 5.可视化
# 5.1 主题-主题词查看
"""
    model: ETM模型
    num_words:主题词个数
"""
def visual_topic_words(topic_words,id2word):
    print('-------------------主题词查看-------------------')
    for i in range(len(topic_words)):
        print('主题{}: {}'.format(
                    i+1, [id2word[int(idx)] for idx in topic_words[i]]))
    print('------------------------------------------------')

# 5.2 主题代表文档查看
"""
    topic_words: 主题词
    num_docs: 代表性文档展示个数
    Tokens: 文档词序列
    Docs: 原文档

    查看每个主题下的代表性文档，某文档之于某主题k的代表性：某文档中含有多少个主题词（此处并没有根据文档-主题分布theta选择最具有代表性的文档）
"""
def visual_representative_doc(topic_words, word2id, num_docs, Docs):   
    print('-------------------代表性文档查看-------------------')
    for i in range(len(topic_words)):
        tw = topic_words[i] # 第i+1个主题的token
        Re = {} # 保存每篇文档之于主题i+1的代表性
        for index in range(len(Docs)):
            text = jieba.lcut(Docs[index], cut_all=False, use_paddle=True, HMM=True) 
            tokens = set([word2id[w] for w in text if w in word2id]) # 文档token
            Re[index] = len(set(tw) & set(tokens))
        Re_sorted = [index for index,value in sorted(Re.items(), key=lambda x:x[1], reverse=True)] # 按代表性从前往后存放文档索引
        print('主题{}'.format(i+1))
        for k in range(num_docs):
            print('代表性文档{}：{}'.format(k+1, Docs[Re_sorted[k]]))       
    print('------------------------------------------------')