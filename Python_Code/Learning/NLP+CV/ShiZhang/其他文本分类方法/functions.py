from scipy.stats import chi2_contingency
import numpy as np

# 加权卡方值函数
def KaFang(Count_word, Count_label_word):
    """
    input:
    Count_word: word计数表 {word1:count1, word2:count2}
    Count_label_word: label_word计数表 {label1:{word1:count1, word2:count2} ……}

    output:
    kafang: 词的加权卡方值表 {word1:kafang1, word2:kafang2}
    """
    kafang = {} 

    # 词频表
    vocab = [] # 词汇表
    vocab_freq = [] # 词频表
    for word in Count_word:
        vocab.append(word)
        vocab_freq.append(1/Count_word[word])

    # 列联计数表
    vocab_label_count = [] # 列联计数表
    for label in Count_label_word:
        vocab_label_count.append([])
        for word in vocab:
            vocab_label_count[len(vocab_label_count)-1].append(Count_label_word[label].get(word,0))
    
    # 加权卡方值
    for j in range(len(vocab)):
        kf_list = []
        for i in range(len(vocab_label_count)):
            kf_list.append([vocab_label_count[i][j], sum(vocab_label_count[i])-vocab_label_count[i][j]])
        kf_list = np.array(kf_list).T
        print(j,len(vocab))
        kafang[vocab[j]] = chi2_contingency(kf_list)[0]*vocab_freq[j]

    return kafang

    
