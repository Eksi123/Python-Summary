# 加载python模块
import os
import jieba  # 分词模块
from gensim.corpora import Dictionary # 词典生成
import numpy as np
import pickle
import random
path = os.path.dirname(__file__)

# 初始化文本数据为词序列,词汇表
def seq_init(fname, stopwords_load, wordcut_dict_load, mode1, split_rate):
    # 加载停用词
    stopwords = " "
    if stopwords_load:
        stopwords += open(path+'\\stopwords\\stopwords.txt','r',encoding='utf-8').read()
        stopwords += open(path+'\\stopwords\\stopwords_supplement.txt','r',encoding='utf-8').read()
        stopwords += open(path+'\\stopwords\\stopwords_public.txt','r',encoding='utf-8').read()

    # 加载分词词典
    if wordcut_dict_load:
        jieba.load_userdict('Thesis\\ETM-市长电话文本数据\\word_dict\\CK_DanZi.txt') 
        jieba.load_userdict('Thesis\\ETM-市长电话文本数据\\word_dict\\CK_DM_changchun.txt')
        jieba.load_userdict('Thesis\\ETM-市长电话文本数据\\word_dict\\CK_JiChu.txt')
        jieba.load_userdict('Thesis\\ETM-市长电话文本数据\\word_dict\\CK_xingshi.txt')

    # 加载给定年份/地区文本工单txt数据
    docs = [] # 文档列表
    with open(os.path.join(path+'\\doc_data',fname),'r',encoding='utf-8') as f:
        while True:
            text = f.readline().strip()
            if not text:
                break
            text = jieba.lcut(text, cut_all=False, use_paddle=True, HMM=True) # 分词（lcut返回列表而cut返回迭代器）
            doc = [word for word in text if word not in stopwords] # 去除停用词
            docs.append(doc)

    # 构建双向词典,添加未知词汇标记符unk，并交换至0号位，最后更新dictionary
    dictionary = Dictionary(docs)
    dictionary.patch_with_special_tokens({'unk':0})
    word2id = dictionary.token2id
    id2word = {v:k for k,v in word2id.items()}

    # 把词典、词序列写入文件并保存
    # 词典
    with open(path+'\\other_data\\word2id.pkl', 'wb') as f:
        pickle.dump(word2id, f)
    with open(path+'\\other_data\\id2word.pkl', 'wb') as f:
        pickle.dump(id2word, f)

    if mode1=='train':
        # 词序列（分为token/单词，value/单词计数两部分）
        Seq_Token,Seq_Value,Token_Value = [],[],[]
        for doc in docs:
            token_value = dictionary.doc2bow(doc)
            if token_value:
                Seq_Token.append([p[0] for p in token_value])
                Seq_Value.append([p[1] for p in token_value])
                Token_Value.append(token_value)

        with open(path+'\\other_data\\seq_token.pkl', 'wb') as f:
            pickle.dump(Seq_Token, f)
        with open(path+'\\other_data\\seq_value.pkl', 'wb') as f:
            pickle.dump(Seq_Value, f)
        with open(path+'\\other_data\\token_value.pkl', 'wb') as f:
            pickle.dump(Token_Value, f)
    else:
        Seq_Token, Seq_Value, Seq_Token_val, Seq_Value_val, Token_Value, Token_Value_val = [],[],[],[],[],[]
        for doc in docs:
            token_value = dictionary.doc2bow(doc)        
            if token_value:
                if random.random()<split_rate:
                    Seq_Token.append([p[0] for p in token_value])
                    Seq_Value.append([p[1] for p in token_value])
                    Token_Value.append(token_value)
                else:
                    Seq_Token_val.append([p[0] for p in token_value])
                    Seq_Value_val.append([p[1] for p in token_value])
                    Token_Value_val.append(token_value)

        with open(path+'\\other_data\\seq_token.pkl', 'wb') as f:
            pickle.dump(Seq_Token, f)
        with open(path+'\\other_data\\seq_value.pkl', 'wb') as f:
            pickle.dump(Seq_Value, f)
        with open(path+'\\other_data\\seq_token_val.pkl', 'wb') as f:
            pickle.dump(Seq_Token_val, f)
        with open(path+'\\other_data\\seq_value_val.pkl', 'wb') as f:
            pickle.dump(Seq_Value_val, f)
        with open(path+'\\other_data\\token_value.pkl', 'wb') as f:
            pickle.dump(Token_Value, f)
        with open(path+'\\other_data\\token_value_val.pkl', 'wb') as f:
            pickle.dump(Token_Value_val, f)
    del Seq_Token
    del Seq_Value
    del Token_Value


# 把预训练词向量与本地词典做比较，若本地检索不到则随机赋值，将比对后的预训练词向量保存
def pre_embedding_init(word2id,emb_name):
    with open(os.path.join(path+'\\other_data',emb_name), 'rb') as f:
        pre_embedding = pickle.load(f)
    vocab = [word for word in word2id]
    embedding = np.zeros((len(vocab),300))
    for i,word in enumerate(vocab):
        if word in pre_embedding.wv.index2word:
            embedding[i] = pre_embedding[word]
        elif word=='unk':
            embedding[i] = np.zeros(300)
        else:
            embedding[i] = np.random.uniform(-0.1, 0.1, 300)

    with open(path+'\\other_data\\pretrained_embeddings.pkl', 'wb') as f:
        pickle.dump(embedding,f)