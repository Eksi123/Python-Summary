import os
import jieba
from jieba import analyse
import math
import numpy as np
from collections import Counter

root_path = os.getcwd()

# 0 用什么关键词表示文本工单呢？地点信息！但是有一些干扰信息需要剔除
def get_keyword(text):
    W = ['南关区','宽城区','朝阳区','二道区','绿园区','双阳区','九台区','开发区','经济开发区','汽开区','净月开发区','净月','新区','长春市','农安县','榆树市','德惠市','公主岭市',
         '读网工单：','网站工单：','微信工单：','网站：','微信：','市民咨询：','[事发详细地址：','交办即答：','省转办：','市民反映：','省长公开电话：','邮箱工单：','供热问题：',
        '村民','居民','市民','业主','社区','小区','单元','交会','交汇','大街','司机','群众','反映','咨询',
        '1','2','3','4','5','6','7','8','9','0','ldquo','rdquo'] # 待剔除干扰信息
    for w in W:
        text = text.replace(w,"")

    if "新冠肺炎" in text: # 待剔除干扰信息（新冠疫情系列）
        del_message = text.split("：")[0]
        text = text.replace(del_message+'：',"")

    # 提取地址文段(不能保证一定包含地址信息)   
    if '：' in text:
        address = text.split('：')[0]
    else:
        address = text.split('，')[0]

    # 提取地址关键词
    keyword = analyse.extract_tags(address,topK=3)

    # 返回文本地址键值
    return keyword



# 1计算两工单的相似度
def Similarity(str1, str2):
    # 计算两工单编辑距离：即一条工单变成另一条工单所做增加词、减少词、替换词的次数
    m,n = len(str1),len(str2)
    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(1,m+1):
        dp[i][0] = dp[i-1][0]+1
    for j in range(1,n+1):
        dp[0][j] = dp[0][j-1]+1

    for i in range(1,m+1):
        for j in range(1,n+1):
            if str1[i-1]==str2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(dp[i-1][j],dp[i][j-1],dp[i-1][j-1])+1

    edit_distance1 = dp[-1][-1]
    edit_distance2 = dp[min(m,n)][min(m,n)]

    # 计算相似度
    return min((1-(edit_distance1/max(m,n))), (1-(edit_distance2/min(m,n))))


# 2返回分词后工单
def text_tokenize(doc_path, idx):
    # 读取停用词表
    stopwords1 = open(os.path.join(root_path,'stopwords\\stopwords_public.txt'),'r',encoding='utf-8').read()
    stopwords2 = open(os.path.join(root_path,'stopwords\\stopwords_supplement.txt'),'r',encoding='utf-8').read()
    stopwords = stopwords1+stopwords2+' '
    # 分词-去停用词
    docs = []; DOCS = []
    with open(doc_path,'r',encoding='utf-8') as f_r:
        while True:
            text = f_r.readline().strip()
            if not text:
                break
            doc = text.split('\t')[idx] # idx=1表示对工单内容分析，idx=2表示对反馈内容分析
            DOCS.append('【工单内容】'+text.split('\t')[1]+'【反馈内容】'+text.split('\t')[2]) # 保存原文
            doc = jieba.lcut(doc, cut_all=False, use_paddle=True, HMM=True) # 分词
            doc = [word for word in doc if word not in stopwords] # 去除停用词
            docs.append(doc)
    return docs,DOCS


# 3类别提取情况保存
def topic_save(lda,corpus,DOCS,id2word,topic_num,save_path):
    # 主题平均预测概率
    p_topic = [0]*topic_num # 主题-工单数
    for token_value in corpus:
        p_doc_topic = lda.get_document_topics(token_value, minimum_probability=0) # 工单-主题概率
        # p_doc_topic = sorted(p_doc_topic, key=lambda x:x[1], reverse=True)
        for i in range(topic_num):
            p_topic[i] += p_doc_topic[i][1]
    p_topic = np.array([p/len(corpus) for p in p_topic])
    # 主题词
    p_topic_word = lda.get_topics() # 主题-主题词概率矩阵
    topic_words = [] # 主题词
    for i in range(topic_num):
        tw = [id for id in p_topic_word[i].argsort()[::-1]]
        topic_words.append(tw[:20])
    # 主题代表性文档
    representative_doc = []  # 主题代表性文档
    for i in range(topic_num):
        tw = topic_words[i] # 第个主题的token
        Re = {} # 保存每篇文档之于主题的代表性
        for j in range(len(corpus)): 
            token = [t[0] for t in corpus[j]] # 文档token
            Re[j] = len(set(tw) & set(token))
        Re_sorted = [index for index,value in sorted(Re.items(), key=lambda x:x[1], reverse=True)] # 按代表性从前往后存放文档索引
        representative_doc.append([DOCS[Re_sorted[k]] for k in range(5)])
    # 主题一致性
    Tokens = [[t[0] for t in p] for p in corpus]
    words = [w for t in topic_words for w in t]
    D = dict.fromkeys(words) # 用于存放每个词所在的文档索引集
    Topic_Coherence = [] # 用于存放每个主题的主题一致性
    for index in range(len(Tokens)):
        for token in Tokens[index]:
            if token in D:
                if D[token]!=None:
                    D[token].add(index)
                else:
                    D[token] = {index}
    for  topic in topic_words: # 计算主题一致性
        npmi,cnt,length = 0,0,len(topic)
        for i in range(length-1):
            for j in range(i+1,length):
                try:
                    npmi += (math.log(len(Tokens)) + math.log(len(D[topic[i]] & D[topic[j]])+1) - math.log(len(D[topic[i]])*len(D[topic[j]])))\
                    / (math.log(len(Tokens)) - math.log(len(D[topic[i]] & D[topic[j]])+1)) # 越重要的主题词，权重越高
                    cnt += 1
                except:
                    pass
        Topic_Coherence.append(npmi/cnt)
    # 主题重要度
    Topic_importance = (p_topic*Topic_Coherence)/np.sum((p_topic*Topic_Coherence))
    # 工单类别信息保存
    with open(save_path,'w',encoding='utf-8') as f_r:
        for i in range(topic_num):
            f_r.write('第{}个主题：重要度{}'.format(i+1, Topic_importance[i])+'\n')
            tw = topic_words[i]
            for j in range(20):
                f_r.write(id2word[tw[j]]+'\t')
            f_r.write('\n')
            for k in range(5):
                f_r.write('代表性文档{}: '.format(k+1)+representative_doc[i][k]+'\n')
            f_r.write('\n')  


# 4投诉/反馈内容关键词提取函数（输入分词后投诉反馈工单）
def Keywords(docs_t, docs_f): 
    # 投诉内容关键词（前10个）
    N = 0 # 工单总数
    W = {} # 某单词的词频、文档数
    tf_idf_t = {} # 投诉内容词语tf-idf值
    for doc in docs_t:
        N += 1
        word_list = Counter(doc) # 统计词频
        for word in word_list:
            if word in W:
                W[word][0] = W[word][0] + word_list[word] 
                W[word][1] = W[word][1] + 1
            else:
                W[word] = [word_list[word],1]
    for word in W:
        tf = W[word][0]/N
        idf = math.log(N/(W[word][1]+1))
        tf_idf_t[word] = tf*idf
    tf_idf_t = dict(sorted(tf_idf_t.items(), key=lambda item: item[1], reverse=True)[:20])

    # 反馈内容关键词（前10个）
    N = 0 # 工单总数
    W = {} # 某单词的词频、文档数
    tf_idf_f = {} # 投诉内容词语tf-idf值
    for doc in docs_f:
        N += 1
        word_list = Counter(doc) # 统计词频
        for word in word_list:
            if word in W:
                W[word][0] = W[word][0] + word_list[word] 
                W[word][1] = W[word][1] + 1
            else:
                W[word] = [word_list[word],1]
    for word in W:
        tf = W[word][0]/N
        idf = math.log(N/(W[word][1]+1))
        tf_idf_f[word] = tf*idf
    tf_idf_f = dict(sorted(tf_idf_f.items(), key=lambda item: item[1], reverse=True)[:20])

    # 投诉/反馈关键词筛选（如有重复只保存一个）
    keywords = {'t':[], 'f':[]}
    for word in tf_idf_t:
        if (word in tf_idf_f) and (tf_idf_t[word] < tf_idf_f[word]):
            continue
        else:
            keywords['t'].append(word)
    for word in tf_idf_f:
        if (word in tf_idf_t) and (tf_idf_f[word] < tf_idf_t[word]):
            continue
        else:
            keywords['f'].append(word)
    
    return keywords

    


    