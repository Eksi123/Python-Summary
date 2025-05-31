# 加载预训练词向量
import os
import pickle
import jieba
import string
from gensim.models import KeyedVectors, Word2Vec
path = os.path.dirname(__file__)

# 如果mode为baidu，则采用网上现成的300维百度中文词向量；若为gensim，则采用市话数据训练的词向量，维数可自定义
def pre_embedding(mode,embedding_size):
    if mode=='baidu': 
        # 当前加载的词向量是基于Skip-Gram模型和百度中文语料库所训练的300维词向量（包含单字和词组）
        model = KeyedVectors.load_word2vec_format(path+'\\百度中文词向量\\sgns.target.word-character.char1-2.dynwin5.thr10.neg5.dim300.iter5.bz2',
            binary=False, encoding="utf-8",  unicode_errors='ignore')
        with open(path+'\\other_data\\embedding_baidu.pkl', 'wb') as f:
            pickle.dump(model, f)
    else:
        # 利用gensim训练自己的词向量（以这个为主）
        sentence = []
        # stopwords1 = open(path+'\\stopwords\\stopwords.txt','r',encoding='utf-8').read()
        for doc_name in os.listdir(path+'\\doc_data'):
            for text in open(os.path.join(path+'\\doc_data',doc_name),'r',encoding='utf-8'):
                text = jieba.lcut(text.strip(), cut_all=False, use_paddle=True, HMM=True)
                text = [word for word in text if word not in string.punctuation+' ']
                sentence.append(text)
            # 参数： size词向量维数，windows窗宽，min_count某个词最少出现次数，workers可调用的cpu核数？
            # 注意，用gensim直接训练词向量会报warning而且无法执行，需要按教程安装C扩展
        model = Word2Vec(sentences=sentence, size=embedding_size, window=5, min_count=1) 
        # print(model['交通'])
        # print('交通' in model)
        with open(path+'\\other_data\\embedding_gensim.pkl', 'wb') as f:
            pickle.dump(model, f)