import torch
import torch.nn as nn 
import math 

#positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, embed_size,max_len=100):
        super(PositionalEncoding,self).__init__()
        pe = torch.zeros(max_len,embed_size)
        position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_size, 2).float() * (-math.log(10000.0) / embed_size))
        pe[:,0::2] = torch.sin(position * div_term)
        pe[:,1::2] = torch.cos(position * div_term)
        self.register_buffer('pe',pe.unsqueeze(0))


    def forward(self,x):
        return x + self.pe[:,:x.size(1), :]
    
# --- Multi Head Self Attention

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(MultiHeadAttention,self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size //heads
        assert self.head_dim* heads == embed_size, "Embedding size must be divisible by heads"

        self.query = nn.Linear(embed_size,embed_size)
        self.key = nn.Linear(embed_size,embed_size)
        self.value = nn.Linear(embed_size,embed_size)
        self.fc_out = nn.Linear(embed_size,embed_size)


    def forward (self,values , keys,query):
        N = query.shape[0]
        Q = self.query(query)
        K = self.key(keys)
        V = self.value(values)

        # split into heads
        Q = Q.view(N,-1, self.heads, self.head_dim).transpose(1,2)
        K = K.view(N,-1, self.heads, self.head_dim).transpose(1,2)
        V = V.view(N,-1, self.heads, self.head_dim).transpose(1,2)

        energy = torch.matmul(Q,K.transpose(-2,-1))/ math.sqrt(self.head_dim)
        attention = torch.softmax(energy,dim =-1)
        out = torch.matmul(attention,V)
        out = out.transpose(1,2).contiguous().view(N,-1,self.embed_size)
        return self.fc_out(out)

    # ------ Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self,embed_size,heads,dropout =0.1,forward_expansion =4):
        super(TransformerBlock,self).__init__()
        self.attention = MultiHeadAttention(embed_size,heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size,forward_expansion* embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion* embed_size,embed_size)
        ) 
        self.dropout = nn.Dropout(dropout)

    def forward(self,value,key,query):
        attention = self.attention(value,key,query)
        x = self.dropout(self.norm1(attention+ query))
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward+x))
        return out
    