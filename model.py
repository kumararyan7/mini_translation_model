import torch
import torch.nn as nn
from transformer_blocks import PositionalEncoding,TransformerBlock,MultiHeadAttention

#----- Encoder
class Encoder (nn.Module):
    def __init__(self,vocab_size,embed_size,heads,num_layers,forward_expansion,dropout,max_len):
        super(Encoder,self).__init__()
        self.embed = nn.Embedding(vocab_size,embed_size)
        self.pos_encoding = PositionalEncoding(embed_size,max_len)
        self.layers = nn.ModuleList([
            TransformerBlock(embed_size,heads,dropout,forward_expansion)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
    
    def forward (self,x):
        out = self.dropout(self.pos_encoding(self.embed(x)))
        for layer in self.layers:
            out = layer(out , out ,out)
        return out

#Decoder Block 
class DecoderBlock(nn.Module):
    def __init__(self,embed_size,heads,forward_expansion,dropout):
        super(DecoderBlock,self).__init__()
        self.self_attention = MultiHeadAttention(embed_size,heads)
        self.norm = nn.LayerNorm(embed_size)
        self.transformer_block = TransformerBlock(embed_size,heads,dropout,forward_expansion)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x, enc_out):
        attn = self.self_attention(x,x,x)
        x = self.dropout(self.norm(attn +x))
        out = self.transformer_block(enc_out,enc_out,x)
        return out


#---- Decoder
class Decoder(nn.Module):
    def __init__(self,vocab_size,embed_size,heads,num_layers,forward_expansion,dropout,max_len):
        super(Decoder,self).__init__()
        self.embed = nn.Embedding(vocab_size,embed_size)
        self.pos_encoding = PositionalEncoding(embed_size,max_len)
        self.layers = nn.ModuleList([
            DecoderBlock(embed_size,heads,forward_expansion,dropout)
            for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(embed_size,vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward (self,x,enc_out):
        x = self.dropout(self.pos_encoding(self.embed(x)))
        for layers in self.layers:
            x = layers(x,enc_out)
        return self.fc_out(x)
    
    #----- Full Transformer

class Transformer(nn.Module):
    def __init__(self, src_vocab_size,tgt_vocab_size,embed_size= 64,heads =4, num_layers =2,forward_expansion=4,dropout =0.1,max_len=10):
        super(Transformer , self).__init__()
        self.encoder = Encoder(src_vocab_size, embed_size, heads, num_layers, forward_expansion, dropout, max_len)
        self.decoder = Decoder(tgt_vocab_size, embed_size, heads, num_layers, forward_expansion, dropout, max_len)

    def forward (self,src,tgt):
        enc_out = self.encoder(src)
        out = self.decoder(tgt,enc_out)
        return out
    