import random

# 随机取一个1-100的整数
X = random.randint(1,100)

print("欢迎来到猜数小游戏！"+"\n"+"游戏规则：程序会自动生成一个1到100的整数，你的任务就是在提示下，去猜中这个数！")
print("-------------------------------")

while True:
    print("请输入1-100以内的整数")
    Y = int(input())
    if Y not in list(range(1,101)):
        print("输入数据不符合要求哦")
    else:
        if Y==X:
            print("你猜对啦，真棒！")
            break
        elif Y>X:
            print("猜高啦！")
        else:
            print("猜低啦！")
    print("-------------------------------")
print("游戏结束")