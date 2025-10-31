import torch
from collections import defaultdict

# sample parallel dataset
data = [
    ("hello","bonjour"),
    ("thank you","merci"),
    ("how are you","comment allez-vous"),
    ("good morning", "bonjour"),
    ("good night", "bonne nuit"),
    ("see you later", "à plus tard"),
    ("i love you", "je t'aime"),
    ("what is your name", "comment tu t'appelles"),
    ("where are you", "où es-tu"),
    ("i am fine", "je vais bien")
]

# Build Vocabulary
def build_vocab(sentences):
    vocab = { "<pad>":0,"<sos>":1,"<eos>":2,"<unk>":3 }
    idx = 4
    for sent in sentences:
        for word in sent.split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1
    return vocab

src_vocab = build_vocab([en for en, _ in data])
tgt_vocab = build_vocab([fr for _,fr in data])

#Tokenize and encode sentence
def encode(sentence,vocab, max_len =10):
    tokens = [vocab.get(w, vocab["<unk>"]) for w in sentence.split()]
    tokens = [vocab["<sos>"]] + tokens + [vocab["<eos>"]]
    tokens += [vocab["<pad>"]] * (max_len - len(tokens))
    return tokens[:max_len]
