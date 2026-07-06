import torch

vocab_size = 10000
embedding_dim = 100

batch_size = 128
seq_len = 200

W_embed = torch.randn(vocab_size, embedding_dim)
x = torch.randint(low=0, high=vocab_size, size=(batch_size, seq_len))

def embedding():
    # embeddings = torch.zeros(batch_size, seq_len, embedding_dim)

    # for i in range(batch_size):
    #     for j in range(seq_len):
    #         embeddings[i, j] = W_embed[x[i, j]]

    # return embeddings

    return W_embed[x]

embed = embedding()
print(embed.shape)