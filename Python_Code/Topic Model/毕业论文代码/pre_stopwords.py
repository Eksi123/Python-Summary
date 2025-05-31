# 把单字词，词频低于5的词
from collections import Counter
import jieba
import math
import os
path = os.path.dirname(__file__)
# 返回所有文档内全部词汇的词性，词频

def isAllChinese(s):
    for c in s:
        if not('\u4e00' <= c <= '\u9fa5'):
            return False
    return True

def pre_stopwords():
    stopwords = set() # 停用词
    Word_Num = {} # 词-词数-文档数
    for doc_name in os.listdir(path+'\\doc_data'):
        if doc_name[-3:]=='txt':
            for text in open(os.path.join(path+'\\doc_data',doc_name),'r',encoding='utf-8'):
                text = jieba.lcut(text.rstrip(), cut_all=False, use_paddle=True, HMM=True)
                word_num = Counter(text)
                for w in word_num:
                    if w not in Word_Num:
                        Word_Num[w]=word_num[w]
                    else:
                        Word_Num[w] += word_num[w]

    for w in Word_Num:
        if Word_Num[w]<=5 or len(w)==1 or not isAllChinese(w): # 将词频数小于5的词、单字词、非中文词列为停用词
            stopwords.add(w)

    with open(path+'\\stopwords\\stopwords.txt','w',encoding='utf-8') as f:
        for word in stopwords:
            f.write(word+'\n')