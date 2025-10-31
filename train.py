import torch 
import torch.nn as nn
from data_utils import data ,encode, src_vocab,tgt_vocab
from model import Transformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

src_vocab_size = len(src_vocab)
tgt_vocab_size = len(tgt_vocab)

model = Transformer(src_vocab_size,tgt_vocab_size,).to(device)
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab["<pad>"])

#------ Training Loop
for epoch in range(300):
    total_loss = 0
    for en, fr in data:
        src = torch.tensor([encode(en,src_vocab)],device=device)
        tgt = torch.tensor([encode(fr,tgt_vocab)],device=device)
        
        optimizer.zero_grad()
        output = model(src,tgt[:,:-1])
        loss = criterion(output.reshape(-1,output.shape[2]),tgt[:,1:].reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if epoch % 50 ==0:
        print(f"Epoch [{epoch}/300] | Loss :{total_loss:.4f}")

# ------ Simple Inference-----

def translate(sentence):
    model.eval()
    src = torch.tensor([encode(sentence,src_vocab)],device=device)
    tgt = torch.tensor([[tgt_vocab["<sos>"]]],device=device)

    for _ in range(8):
        output= model (src,tgt)
        next_token = output.argmax(2)[:,-1:]
        tgt = torch.cat((tgt,next_token),dim=1)
        if next_token.item() == tgt_vocab["<eos>"]:
            break
    words =[list(tgt_vocab.keys())[list(tgt_vocab.values()).index(idx.item())] for idx in tgt[0]]
    return "".join(words)
print("\n Translation Test:")
print(translate("good night"))