# bows+2*fc -> bows + self-attention + fc + reparameterize + gmm + attention 
# 该模型假设Z的先验分布及q(z,k|x)为高斯混合分布，q(z|x)为高斯分布，p(z,k)的参数通过一次性的预训练得到，后续可更新，也可不更新
# 加载python模块
import numpy as np
import torch
import torch.nn as nn
from data_load import get_embeddings_weight, get_gmm_weight 

class Model(nn.Module):
    """
    topic_num: 主题个数
    vocab_size: 词典长度
    embedding_size: 词向量维度
    theta_act: 变分参数推断网络中的激活函数
    embedding_load: 是否载入预训练词向量
    enc_drop: dropout几率，通常用于使全连接层后的部分神经元失活，防止过拟合
    """
    def __init__(self, topic_num, vocab_size, embedding_size, theta_act, embedding_load, enc_drop):
        super(Model, self).__init__()
    
        self.topic_num = topic_num
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.t_drop = nn.Dropout(enc_drop)
        self.theta = None
        self.beta = None
        self.recon_loss = None

        # 激活函数
        def get_activation(act):
            if act == 'tanh':
                act = nn.Tanh()
            elif act == 'relu':
                act = nn.ReLU()
            elif act == 'softplus':
                act = nn.Softplus()
            elif act == 'rrelu':
                act = nn.RReLU()
            elif act == 'leakyrelu':
                act = nn.LeakyReLU()
            elif act == 'elu':
                act = nn.ELU()
            elif act == 'selu':
                act = nn.SELU()
            elif act == 'glu':
                act = nn.GLU()
            else:
                print('Defaulting to tanh activations...')
                act = nn.Tanh()
            return act
        self.theta_act = get_activation(theta_act)

        # 主题先验分布参数{pi_k, mu_kc, sigma_kc | k,c = 1,2 …… K}
        pi_k, mu_k, log_sigma_k = get_gmm_weight()
        self.pi_k = nn.Parameter(torch.ones(topic_num, dtype=torch.float32)/topic_num, requires_grad=False)
        self.pi_k.data = pi_k
        self.mu_k = nn.Parameter(torch.zeros(topic_num, topic_num, dtype=torch.float32), requires_grad=False)
        self.mu_k.data = mu_k
        self.logvar_k = nn.Parameter(torch.zeros(self.topic_num, self.topic_num, dtype=torch.float32), requires_grad=False)
        self.logvar_k.data = log_sigma_k

        """
        本文规定主题和词位于同一语义空间，但两者之间只参与注意力权重（相似度）的计算
        """
        # 词向量（不更新）与主题向量
        self.word_embedding = torch.from_numpy(get_embeddings_weight()).to(torch.float32) # 预训练word embedding不更新
        self.topic_embedding = nn.Linear(self.embedding_size, self.topic_num, bias=False).weight # 初始化topic embedding

        # Encode层
        self.q_theta = nn.Sequential( # encode部分
                nn.Linear(self.vocab_size, 500), 
                self.t_drop,
                self.theta_act,
                nn.Linear(500, 500),
                self.t_drop,
                self.theta_act
            )
        self.mu_q_theta = nn.Linear(500, self.topic_num, bias=True)  # mu_fc层
        self.logvar_q_theta = nn.Linear(500, self.topic_num, bias=True)  # sigma_fc层

    # 注意力机制，分别置于编码器与解码器，参与bows空间->attention_bows空间的转换，以及word embedding与topic embedding空间注意力的计算
    def attention(self, query, key, value, mode):
        # 为避免内存占用太多，采用边计算weigth*value边存储的方式
        if mode=='encode':
            num_chunk = self.vocab_size//200 # 把word embedding按200个词为一块进行分割（不足200的也保留）
            if self.vocab_size%50==0:
                chunks_query = torch.chunk(query, num_chunk, dim=0)
            else:
                chunks_query = torch.chunk(query, num_chunk+1, dim=0)
            res = []
            for chunk_query in chunks_query:
                attention_weight = torch.softmax(torch.mm(key,chunk_query.transpose(1,0)),dim=1)
                res.append(torch.mm(value,attention_weight))
            return torch.cat(res,dim=1)
        elif mode=='decode':
            attention_weight = torch.softmax(torch.mm(key,query.transpose(1,0)),dim=1)
            return torch.mm(value,attention_weight)

    # encode编码
    def encode(self, x):
        x = self.attention(query=self.word_embedding, key=self.word_embedding, value=x, mode='encode')
        q_theta = self.q_theta(x)
        mu_theta = self.mu_q_theta(q_theta)
        logvar_theta = self.logvar_q_theta(q_theta)
        return mu_theta, logvar_theta

    # 重参数技巧辅助采样
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar) 
        eps = torch.randn_like(std)
        return mu + eps*std

    # 计算kld_loss（采用近似计算的方法）
    def get_kld_loss(self, mu, logvar):
        A = -0.5*torch.sum(torch.log(2*torch.tensor(np.pi))+logvar+1,dim=1).mean()
        B = -torch.sum(torch.log(self.pi_k),dim=0)
        C = 0.5*torch.sum( torch.sum( torch.log(2*torch.tensor(np.pi)) + self.logvar_k.unsqueeze(0) + \
                ((mu.unsqueeze(2) - self.mu_k.unsqueeze(0)).pow(2) + torch.exp(logvar.unsqueeze(2)))/torch.exp(self.logvar_k.unsqueeze(0)), dim=2), dim=1).mean()

        return A+C

    # decode解码
    def decode(self, theta):
        res = self.attention(query=self.word_embedding, key=self.topic_embedding, value=theta, mode='decode')
        preds = torch.log(res+1e-6)
        return preds

    # 网络前向传播（最后求的是-ELBO 神经变分推断-梯度下降方法）
    def forward(self, bows, x):
        # encode
        mu,logvar = self.encode(x)
        # reparamaterize
        z = self.reparameterize(mu, logvar) 
        # kld_loss
        kld_loss = self.get_kld_loss(mu,logvar)
        # doc_topic_prob
        self.theta = torch.softmax(z*2, dim=-1) # 文档-主题分布theta # 加入了均值为0的噪声项eps*sigma
        # topic_word_prob 
        self.beta = torch.softmax(torch.mm(self.topic_embedding, self.word_embedding.transpose(1,0)),dim=1)
        # decode
        preds = self.decode(self.theta)
        # recon_loss
        self.recon_loss = -torch.sum(preds*bows,dim=-1).mean()
        recon_loss = self.recon_loss.mean()

        return recon_loss,kld_loss*0.2
