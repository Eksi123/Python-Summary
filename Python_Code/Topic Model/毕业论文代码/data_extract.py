import os
path = os.path.dirname(__file__)

def data_extract_by_time(h1,h2,h3,h4,h5):
    file_path = os.listdir(os.path.join(path,'原始市话数据'))
    for year in range(2005,2024):
        if os.path.exists(path+"\\doc_data\\"+str(year)+'.txt'):
            os.remove(path+"\\doc_data\\"+str(year)+'.txt')
        f = open(path+"\\doc_data\\"+str(year)+'.txt', 'a', encoding='utf-8')
        for i in range(len(file_path)):
            year_ = file_path[i][-11:-7]
            if year_==str(year):
                with open(path+'\\原始市话数据\\'+file_path[i], 'r', encoding='utf-8') as file: 
                    title = file.readline()
                    while True:
                        line = file.readline().rstrip()
                        if not line:
                            break
                        line = line.split('\t')
                        try:
                            if line[0][:4]==str(year) and line[11]\
                                and ((line[3] in h1) or (not h1))\
                                and ((line[4] in h2) or (not h2))\
                                and ((line[5] in h3) or (not h3))\
                                and ((line[6] in h4) or (not h4))\
                                and ((line[7] in h5) or (not h5)):
                                f.write(line[11]+'\t'+"\n")                          
                        except:
                            pass
        f.close()