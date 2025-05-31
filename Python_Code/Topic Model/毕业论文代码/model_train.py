# 加载python模块
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm.contrib import tzip
from data_load import TextData,seq_to_bow,collate_fn_bows,collate_fn_seq
from model_evaluate import get_topic_words, topic_coherence_list, get_topic_diversity, get_topic_coherence, get_predictive_loss

path = os.path.dirname(__file__)

# 模型训练
def model_train(model,batch_size,optimizer,learning_rate,epochs,vocab_size,input):
    # 优化器选择
    if optimizer=='sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    elif optimizer=='adagrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=learning_rate)
    elif optimizer=='rmsprop':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
    elif optimizer=='adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    recon_loss,kld_loss,neg_elbo = 0,0,0
    # 模型训练
    for epoch in range(1,epochs+1):
        Data = TextData(root_dir=path+'\\other_data',mode='train')
        # 数据补齐及加载，Loader_bows采用-1补齐，后续扩张为bows向量；Loader_seq采用0补齐，后续扩展为词序列embedding向量
        Loader_bows = DataLoader(dataset=Data, num_workers=0, batch_size=batch_size, shuffle=True, drop_last=False, collate_fn=collate_fn_bows)
        Loader_seq = DataLoader(dataset=Data, num_workers=0, batch_size=batch_size, shuffle=True, drop_last=False, collate_fn=collate_fn_seq)
        neg_ELBO = 0; Recon_loss = 0; Kld_loss = 0; cnt = 0
        model.train()
        for loader_bows, loader_seq in tzip(Loader_bows, Loader_seq, desc='epoch [{}/{}]'.format(epoch, epochs)):
            Token_bows,Value_bows = loader_bows
            Token_seq,Seq_length = loader_seq
            optimizer.zero_grad()
            # 如果输入数据为bows
            if input=='bows':
                bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
                x = bows/bows.sum(1).unsqueeze(1)
            # 如果输入数据为seq
            else:
                bows = seq_to_bow(Token_bows,Value_bows,vocab_size)
                x = Token_seq
            recon_loss,kld_loss = model(bows,x)
            neg_elbo = recon_loss+kld_loss
            neg_elbo.backward() 
            optimizer.step()
            neg_ELBO += neg_elbo.item()
            Recon_loss += recon_loss.item()
            Kld_loss += kld_loss.item()
            cnt += 1
        neg_ELBO = round(neg_ELBO/cnt,2)
        Recon_loss = round(Recon_loss/cnt,2)
        Kld_loss = round(Kld_loss/cnt,2)
        if epoch%5==0:
            print("recon_loss:{:.4f} kld_loss:{:.4f} neg_elbo:{:.4f}".format(Recon_loss, Kld_loss, neg_ELBO))

    return Recon_loss,Kld_loss,neg_ELBO