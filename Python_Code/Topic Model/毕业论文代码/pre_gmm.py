# 利用不含kld_loss项的ETM（基于AE）模型训练得到潜在主题变量z，然后将z扔到GMM模型中得到初始p(z,k)
import os
import torch
import pickle
import numpy as np
from sklearn.mixture import GaussianMixture
from torch.utils.data import DataLoader
from tqdm.contrib import tzip

from model_ETM import Model
from model_train import model_train
from data_load import TextData,seq_to_bow,collate_fn_bows

path = os.path.dirname(__file__)

def pre_gmm(topic_num, vocab_size, embedding_size, theta_act, embedding_load, enc_drop, batch_size, optimizer, learning_rate, epochs):
    # 模型定义
    class ETM_(Model):
        def __init__(self, topic_num, vocab_size, embedding_size, theta_act, embedding_load, enc_drop):
            super(ETM_, self).__init__(topic_num, vocab_size, embedding_size, theta_act, embedding_load, enc_drop) 
            self.z = None

        def forward(self,bows,normalized_bows):
            mu,logsigma,kld_loss = self.encode(normalized_bows)
            self.z = self.reparameterize(mu, logsigma)
            self.theta = torch.softmax(self.z, dim=1)
            preds = self.decode(self.theta)
            self.recon_loss = -torch.sum(preds*bows,dim=1)
            recon_loss = self.recon_loss.mean()
            return recon_loss,kld_loss
    model = ETM_(topic_num=topic_num, vocab_size=vocab_size, embedding_size=embedding_size,\
            theta_act=theta_act,  embedding_load=embedding_load, enc_drop=enc_drop)

    # 模型训练
    def model_train(model,batch_size,optimizer,learning_rate,epochs):
        # 优化器选择
        if optimizer=='sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        elif optimizer=='adagrad':
            optimizer = torch.optim.Adagrad(model.parameters(), lr=learning_rate)
        elif optimizer=='rmsprop':
            optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
        elif optimizer=='adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        for epoch in range(1,epochs+1):
            Data = TextData(root_dir=path+'\\other_data',mode='train')
            Loader_bows = DataLoader(dataset=Data, num_workers=0, batch_size=batch_size, shuffle=True, drop_last=False, collate_fn=collate_fn_bows)
            model.train()
            for loader_bows in Loader_bows:
                Token_bows,Value_bows = loader_bows
                optimizer.zero_grad()
                # 如果输入数据为bows
                bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
                x = bows
                recon_loss,kld_loss = model(bows,x)
                neg_elbo = recon_loss
                neg_elbo.backward() 
                optimizer.step()
    model_train(model=model,batch_size=batch_size,optimizer=optimizer,learning_rate=learning_rate,epochs=epochs)

    # 模型预测，获取z
    def get_z(model):
        Z = np.full((1,topic_num),1)
        Data = TextData(root_dir=path+'\\other_data',mode='train')
        Loader_bows = DataLoader(dataset=Data, num_workers=0, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_fn_bows)
        model.eval()
        for loader_bows in Loader_bows:
            Token_bows,Value_bows = loader_bows
            bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
            x = bows
            model(bows,x)
            Z = np.append(Z,model.z.detach().numpy(),axis=0)
        return Z[1:]
    Z = get_z(model)

    # GMM模型预训练得P(z,k)初始化参数 {pi_kc, mu_kc, sigma_kc | k,c = 1,2 …… K}
    gmm = GaussianMixture(n_components=topic_num, covariance_type='diag')
    pre = gmm.fit_predict(Z)

    pi_k = torch.from_numpy(gmm.weights_)
    mu_k = torch.from_numpy(gmm.means_)
    log_sigma2_k = torch.log(torch.from_numpy(gmm.covariances_))


    with open(path+'\\other_data\\pi_k.pkl', 'wb') as f:
        pickle.dump(pi_k, f)
    with open(path+'\\other_data\\mu_k.pkl', 'wb') as f:
        pickle.dump(mu_k, f)
    with open(path+'\\other_data\\log_sigma_k.pkl', 'wb') as f:
        pickle.dump(log_sigma2_k, f)