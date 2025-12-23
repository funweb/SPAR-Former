import paddle  
import paddle.nn as nn  
  
class TransformerEncoder(nn.Layer):  
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, max_len):  
        super(TransformerEncoder, self).__init__()  
        self.transformer_layers = nn.LayerList()  
        for _ in range(num_layers):  
            layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward)  
            self.transformer_layers.append(layer)  
        self.max_len = max_len  
  
    def forward(self, src):  
        src = paddle.Tensor(src)  
        src_mask = paddle.triu(paddle.ones((self.max_len, self.max_len)), diagonal=1).unsqueeze(0).unsqueeze(0)  
        # src = src.masked_fill(src_mask == 0, 0)  
        for layer in self.transformer_layers:  
            src = layer(src, src_mask)  
        return src  
  
# 实例化模型  
# model = TransformerEncoder(d_model=512, nhead=8, num_layers=6, dim_feedforward=2048, max_len=100)
model = TransformerEncoder(d_model=128, nhead=8, num_layers=4, dim_feedforward=512, max_len=100)
# model = TransformerEncoder(d_model=128, nhead=10, num_layers=6, dim_feedforward=512, max_len=100)
print(model)  

# 创建输入数据  
src = paddle.randn([1, 100, 128])  # 假设输入的批量大小为1，序列长度为100，嵌入维度为512  (B,L,D) --> (BS, L, d_model)
  
# 运行模型  
output = model(src)  
print(output.shape)  # 输出张量的形状应为[1, 100, 512]