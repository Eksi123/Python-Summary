# 项目框架及执行顺序 #

项目框架

(1) data系列-负责数据初始化及加载工作

data_extract.py：从原始工单中提取文本数据：按行业来提取，只保留工单文本内容

data_init.py：获取词典，文档词序列以及当前词典下的预训练词向量

data_load.py：词袋向量初始化，加载词袋向量以及预训练词向量


(2) pre系列-负责获取模型训练前所需数据

pre_stopwords.py: 从所有的原始文档中筛出停用词，用于后续文档词序列初始化

pre_embedding.py: 用Word2vec获得预训练词向量

pre_gmm.py: 获取主题分布先验参数pi, mu, sigma


(3) model系列-负责模型架构，训练，预测及评估

model_ETM.py: 构建ETM模型（decode层引入词向量及主题向量）

model_attention_NTM.py: 构建attention_NTM模型（在encode和decode层引入注意力机制，decode层实现效果等同于ETM模型）

model_attention_GTM.py: 构建attention_GTM模型（在attention_NTM基础上，将主题先验分布由高斯分布改为高斯混合分布）

model_train.py：模型训练及训练结果保存

model_val.py: 模型预测，返回recon_loss及theta（文档-主题概率矩阵）

model_evaluate.py：模型评估与可视化


(4) 其他

model_compare.ipynb: 多个模型评估比较

model_inference.ipynb: 实现文档->主题的预测

model_D_attention_GTM.ipynb: 结合时间因素的attention_GTM模型（用于观察主题随年份的演变情况）

visualize.ipynb: 论文数据可视化


attention_GTM模型执行顺序

data_extract - > pre_embedding / pre_stopwords -> data_init -> pre_gmm -> model_attention_GTM -> model_train(data_load) -> model_evaluate(model_val)



# 函数介绍 # 