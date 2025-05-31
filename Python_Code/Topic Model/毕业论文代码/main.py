"""
项目框架：
【0】预计增加停用词的筛除策略
【1】pre_embeddings.py：执行该文件来获取预训练词向量（这个后期在去除停用词后，应该还要再训练一次）
【2】data_extract.py：用于从原始市话数据中提取出不同年份/地区文本工单数据，涉及参数如一级行业，二级行业，三级行业，四级行业，五级行业
【3】data_init.py：文本数据初始化，生成词典和词序列，此外基于词典初始化预训练词向量，涉及参数如文本数据名（如2006.txt)，是否加载停用词，是否加载分词词典,词汇表等
【4】data_load.py：用于将词序列转化为文本词袋向量（按照loader迭代器加载），以及加载预训练词向量
【5】model_etm.py：模型架构核心，加载词袋向量，输入网络，生成文档-主题-词向量矩阵，并返回损失-ELBO，涉及参数如主题个数，词典长度，词向量维数，是否调用预训练词向量
                    以及一众模型参数（如激活函数，dropout概率，全连接层数等等）
【6】model_train.py：模型训练核心，用来训练模型，保存模型，以及模型可视化，涉及参数如优化器参数（学习率等），训练轮数，训练策略参数，可视化参数
【7】model_evaluate.py：用于评估模型效果，以及模型可视化（主题词可视化，代表性文档可视化）
【8】model_inference.py：用于对原文档，以及新文档的主题进行预测（需考虑OOV问题），涉及参数如。。。

注意：本项目不涉及文件地址参数，实际调用时可回溯文件并修改
"""
# ----------------------------- module -------------------------------- # 
# 加载python模块
import os
import argparse
import pickle
import torch
import time
from datetime import datetime
path = os.path.dirname(__file__)

# 加载自定义文件
from data_extract import data_extract_by_time
from pre_embedding import pre_embedding
from pre_gmm import pre_gmm
from pre_stopwords import pre_stopwords
from data_init import seq_init, pre_embedding_init
from model_attention_GTM import Model
from model_train import model_train
from model_evaluate import get_topic_words, topic_coherence_list, get_topic_diversity, get_topic_coherence, \
get_predictive_loss, get_topic_importance, visual_topic_words, visual_representative_doc


# ----------------------------- parameter -------------------------------- # 
parser = argparse.ArgumentParser(description='Embedded Topic Model')
# 1 数据参数
parser.add_argument('--h1', type=list, default=['行政服务'], help='筛选:[一级行业] -- data_extract')
parser.add_argument('--h2', type=list, default=['服务态度与质量'], help='筛选:[二级行业] -- data_extract')
parser.add_argument('--h3', type=list, default=[], help='筛选:[三级行业] -- data_extract')
parser.add_argument('--h4', type=list, default=[], help='筛选:[四级行业] -- data_extract')
parser.add_argument('--h5', type=list, default=[], help='筛选:[五级行业] -- data_extract')
parser.add_argument('--mode', type=str, default='gensim', help='词向量来源baidu或gensim -- pre_embedding')
parser.add_argument('--fname', type=str, default='2005.txt', help='某年份/地区的工单文件名 -- data_init')
parser.add_argument('--emb_name', type=str, default='embedding_gensim.pkl', help='预训练词向量文件名 -- data_init')
parser.add_argument('--stopwords_load', type=bool, default=True, help='是否加载停用词 -- data_init')
parser.add_argument('--wordcut_dict_load', type=bool, default=False, help='是否加载分词词典 -- data_init')
parser.add_argument('--mode1', type=str, default='train_val', help='不划分测试集train 划分测试集train_val-- data_init')
parser.add_argument('--split_rate', type=str, default=0.8, help='训练集划分比例 -- data_init')
# 注意：选用train模式则不用计算模型预测损失predictive_loss

# 2 模型参数
parser.add_argument('--vocab_size', type=int, default=0, help='当前工单文档词典长度 -- model_etm/data_load/model_train')
parser.add_argument('--embedding_size', type=int, default=300, help='词向量维数 -- model_etm/embedding_size')
parser.add_argument('--topic_num', type=int, default=8, help='主题个数 -- model_etm')
parser.add_argument('--theta_act', type=str, default='relu', help='激活函数 -- model_etm')
parser.add_argument('--enc_drop', type=float, default=0, help='dropout概率 -- model_etm')
parser.add_argument('--embedding_load', type=bool, default=True, help='是否加载预训练词向量 -- model_etm')

# 3 训练参数
parser.add_argument('--batch_size', type=int, default=50, help='批量数据大小 -- model_train')
parser.add_argument('--optimizer', type=str, default='adam', help='模型优化器 -- model_train')
parser.add_argument('--learning_rate', type=float, default=0.003, help='学习率 -- model_train')
parser.add_argument('--epochs', type=int, default=50, help='最大训练轮数（采取早停策略） -- model_train')
parser.add_argument('--input', type=str, default='bows', help='输入数据类型:词向量bows 词序列seq -- model_train')
# 注意，etm1模型输入为bows，etm2模型输入为seq，etm3模型输入为seq

# 4 指标参数
parser.add_argument('--topic_words_num', type=int, default=20, help='主题词个数 -- model_evaluate')
parser.add_argument('--topic_diversity', type=float, default=0, help='主题多样性 -- model_evaluate')
parser.add_argument('--topic_coherence', type=float, default=0, help='主题一致性 -- model_evaluate')
parser.add_argument('--predictive_loss', type=float, default=0, help='模型预测能力 -- model_evaluate')

# 5 日志参数（部分）
parser.add_argument('--version', type=str, default='attention-GTM', help='ETM版本：具体结构见model_etm1，其余版本类似')
parser.add_argument('--doc_size', type=int, default=0, help='当前工单文档数量')
parser.add_argument('--neg_elbo', type=float, default=0, help='模型损失-ELBO')
parser.add_argument('--recon_loss', type=float, default=0, help='模型损失recon_loss')
parser.add_argument('--kld_loss', type=float, default=0, help='模型损失kld_loss')
parser.add_argument('--log_time', type=float, default=0, help='记录时间（结束训练时间）')
parser.add_argument('--run_time', type=float, default=0, help='模型训练时长')
# 注意，每次跑模型前，注意模型版本是否修改！！！

args = parser.parse_args() 

def get_args():
    return parser.parse_args()

# ----------------------------- main -------------------------------- # 
# 如果需要更改日志内容，请注意调整代码

if __name__ == '__main__':
    # 1 提取工单数据及训练词向量--确定研究对象后执行一次即可（切换至虚拟环境Word2vec后运行--已修复）
    # data_extract_by_time(h1=args.h1, h2=args.h2, h3=args.h3, h4=args.h4, h5=args.h5)
    # pre_embedding(mode=args.mode, embedding_size=args.embedding_size)
    pre_stopwords()

    # 2 词序列,词典初始化（通常来讲执行一次即可）
    seq_init(fname=args.fname, stopwords_load=args.stopwords_load, wordcut_dict_load=args.wordcut_dict_load, mode1=args.mode1, split_rate=args.split_rate)

    # 加载初始化后的双向词典,词序列,原文档
    with open(path+'\\other_data\\word2id.pkl' ,'rb') as f:
        word2id = pickle.load(f)
    with open(path+'\\other_data\\id2word.pkl' ,'rb') as f:
        id2word = pickle.load(f)
    with open(path+'\\other_data\\seq_token.pkl' ,'rb') as f:
        seq_token = pickle.load(f)
    with open(path+'\\doc_data\\'+args.fname ,'r',encoding='utf-8') as f:
        Docs = f.readlines()
    args.vocab_size = len(word2id) # 更新参数vocab_size
    args.doc_size = len(seq_token) # 更新参数doc_size
    print('词汇表大小：'+str(args.vocab_size))
    print('文本数量：'+str(args.doc_size))

    # 3 预训练词向量初始化
    pre_embedding_init(word2id=word2id,emb_name=args.emb_name)

    # * 获取P(z,k)初始化参数{pi_kc, mu_kc, sigma_kc | k,c = 1,2 …… K},执行一次即可
    pre_gmm(topic_num=args.topic_num, vocab_size=args.vocab_size, embedding_size=args.embedding_size, \
            theta_act=args.theta_act, embedding_load=args.embedding_load, enc_drop=args.enc_drop, \
            batch_size=args.batch_size, optimizer=args.optimizer, learning_rate=args.learning_rate, epochs=args.epochs)

    # 4 模型加载
    model = Model(topic_num=args.topic_num, vocab_size=args.vocab_size, embedding_size=args.embedding_size,\
            theta_act=args.theta_act,  embedding_load=args.embedding_load, enc_drop=args.enc_drop)

    # 5 模型训练（记录训练时长）
    start_time = time.time()

    args.recon_loss, args.kld_loss, args.neg_elbo = model_train(model=model, batch_size=args.batch_size, optimizer=args.optimizer,\
        learning_rate=args.learning_rate, epochs=args.epochs, vocab_size=args.vocab_size, input=args.input)

    end_time = time.time()
    args.run_time = round((end_time - start_time)/3600,4) # 更新参数run_time 
    args.log_time = datetime.now().strftime('%Y-%m-%d  %H:%M:%S') # 更新参数log_time

    # 6 模型评估
    topic_words = get_topic_words(model=model, topic_words_num=args.topic_words_num) # 获取主题词
    topic_coherence = topic_coherence_list(topic_words=topic_words, Tokens=seq_token) # 获取各主题一致性
    args.topic_diversity = get_topic_diversity(topic_words=topic_words) # 评估：主题多样性
    args.topic_coherence = get_topic_coherence(topic_coherence=topic_coherence) # 评估：主题一致性
    args.predictive_loss = get_predictive_loss(model=model,vocab_size=args.vocab_size, input=args.input) # 评估：模型预测能力
    visual_topic_words(topic_words=topic_words, id2word=id2word) # 可视化：主题词
    visual_representative_doc(topic_words=topic_words, num_docs=3, word2id=word2id, Docs=Docs) # 可视化：代表性文档
    print(get_topic_importance(model=model, vocab_size=args.vocab_size, input=args.input, topic_coherence=topic_coherence))

    # 7 模型日志
    with open(path+'\\logs\\'+args.fname,'a',encoding='utf-8') as f:
        f.write('模型版本：{}'.format(args.version)+'\n')
        f.write('记录时间：{}'.format(args.log_time)+'\n')
        f.write('数据来源：h1:{} h2:{} h3:{} h4:{} h5:{} fname:{}'.format(args.h1, args.h2, args.h3, args.h4, args.h5, args.fname)+"\n")
        f.write('数据参数：stopwords_load:{} wordcut_dict_load:{} 文档数量:{}  词典长度:{}'.format(args.stopwords_load, args.wordcut_dict_load, args.doc_size, args.vocab_size )+'\n')
        f.write('模型训练时长：{}h'.format(args.run_time)+'\n')
        f.write('模型参数：embedding_size:{} topic_num:{} theta_act:{} embedding_load:{}'.format(args.embedding_size, args.topic_num, args.theta_act, args.embedding_load)+'\n')
        f.write('训练参数：batch_size:{} epochs:{} optimizer:{} learning_rate:{}'.format(args.batch_size, args.epochs, args.optimizer, args.learning_rate)+'\n')
        f.write('模型训练结果：neg_elbo:{} recon_loss:{} kld_loss:{}'.format(args.neg_elbo, args.recon_loss, args.kld_loss)+'\n')
        f.write('模型评估参数：topic_words_num:{}'.format(args.topic_words_num)+'\n')
        f.write('模型评估结果：topic_diversity:{} topic_coherence:{} predictive_power:{}'.format(args.topic_diversity, args.topic_coherence, args.predictive_loss)+'\n')
        f.write('--------------------------------------------------------------------------------------------'+'\n\n')

    # 8 保存模型
    # 模型具体信息可对照文件名和最新的日志信息查看
    torch.save(model.state_dict(), r'.\\model_save\\model.pth')
