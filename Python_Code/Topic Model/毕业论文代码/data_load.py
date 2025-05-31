# 加载python模块
import pickle
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence # 针对nlp中非定长词序列的填充模块

path = os.path.dirname(__file__)

# 1 按照batch加载词袋向量数据
"""
考虑到后续训练词向量，可能采用nn.linear或nn.embedding模块，因此在数据输入时可选择加载文档词袋向量
"""
# TextData数据模块（本质上就是把数据包装为一个迭代器，送入DataLoader中）
class TextData(Dataset):
    def __init__(self, root_dir, mode='train'):
        self.root_dir = root_dir
        if mode=='train':
            self.path_token = os.path.join(root_dir,'seq_token.pkl')
            self.path_value = os.path.join(root_dir,'seq_value.pkl')
        else:
            self.path_token = os.path.join(root_dir,'seq_token_val.pkl')
            self.path_value = os.path.join(root_dir,'seq_value_val.pkl')
        with open(self.path_token, 'rb') as f:
            self.Token = pickle.load(f)
        with open(self.path_value, 'rb') as f:
            self.Value = pickle.load(f)
    
    def __len__(self):
        return len(self.Token)
    
    def __getitem__(self,index):
        Token = self.Token[index]
        Value = self.Value[index]
        return Token,Value

# 改写Dataloader中默认的collate_fn函数，将不定长的词序列按照batch最长长度补齐
# -1补齐，适用于bows输入
def collate_fn_bows(batch):
    length = max([len(b[0]) for b in batch])
    Token = torch.full((len(batch), length),0)
    Value = torch.full((len(batch), length),0)
    for i in range(len(batch)):
        token,value = batch[i][0],batch[i][1]
        for j in range(len(token)):
            Token[i][j],Value[i][j] = token[j],value[j]
        for k in range(len(token),length):
            Token[i][k],Value[i][k] = -1,-1
    return(Token,Value)

# 0补齐，适用于seq输入
"""
由于tensor是定长的，因此无法将非定长的词序列转为tensor以及进行后续的dataloader操作，所以此处需要对每个batch下的数据进行补齐，以输入至embedding层获得词向量。
然而，补齐的0是没有任何意义的，因此后续在输入lstm中，又需要根据原seq_length进行压缩操作，最后对输出的结果再一次进行补齐并整理
"""
def collate_fn_seq(batch):
    Token = []
    for i in range(len(batch)):
        Token.append(torch.Tensor(batch[i][0]))
    Token.sort(key=lambda token:len(token), reverse=True)
    seq_length = [len(seq) for seq in Token]
    Token = pad_sequence(Token, batch_first=True, padding_value=0) # pad_sequence输入输出为[tensor]
    return Token.long(), seq_length 

# 把Dataloader中加载的batch词序列转化为bows
def seq_to_bow(Token,Value,vocab_size):
    bow = torch.full((len(Token), vocab_size),0,dtype=torch.float)
    for i in range(len(Token)):
        token = Token[i]
        value = Value[i]
        for j, word in enumerate(token):
            if word!=-1:
                bow[i, word] = value[j]
            else:
                break
    return bow

# 2 加载预训练的中文词向量
# 直接加载处理后的预训练词向量，速度更快
def get_embeddings_weight():
    with open(path+'\\other_data\\pretrained_embeddings.pkl', 'rb') as f:
        pretrained_embeddings = pickle.load(f)
    return pretrained_embeddings

# 3 加载GMM预训练的分布参数
def get_gmm_weight():
    with open(path+'\\other_data\\pi_k.pkl', 'rb') as f:
        pi_k = pickle.load(f)
    with open(path+'\\other_data\\mu_k.pkl', 'rb') as f:
        mu_k = pickle.load(f)
    with open(path+'\\other_data\\log_sigma_k.pkl', 'rb') as f:
        log_sigma_k = pickle.load(f)
    return pi_k, mu_k, log_sigma_k