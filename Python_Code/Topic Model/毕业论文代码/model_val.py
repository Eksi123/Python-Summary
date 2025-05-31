# 加载Python模块
import torch

# 预测新文档的主题，需要解决OOV问题
def model_val(model, bows, x):
    model.eval()
    with torch.no_grad():
        model(bows,x)
    return(model.recon_loss, model.theta)