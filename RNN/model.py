import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomRNNCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # nn.Parameter로 감싸주어 가중치로 등록합니다. 
        # 초기 스케일 조정을 위해 0.01을 곱해줍니다.
        self.W_xh = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.01)
        self.W_hh = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.01)
        self.bias = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x_t, h_prev):
        h_next = torch.tanh(x_t@self.W_xh + h_prev @ self.W_hh + self.bias)
        return h_next


class RNN(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.rnn_cell = CustomRNNCell(input_dim, hidden_dim)
    
    def forward(self, x):
        batch_size, seq_len, embedding_dim = x.shape
        h_0 = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        h = list()
        for t in range(seq_len):
            x_t = x[:, t, :]
            if t == 0:
                h.append(self.rnn_cell(x_t, h_0))
            else:
                h.append(self.rnn_cell(x_t,h[-1]))
        output = torch.stack(h, dim=1)
        return output, h[-1]

class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = RNN(embedding_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        batch_size, seq_len = x.shape

        inputs = self.embedding(x)
        outputs, h_last = self.rnn(inputs)
        logits = self.fc(outputs)
        
        return logits
            
if __name__ == "__main__":
    input_dim = 1000
    hidden_dim = 500
    batch_size = 100
    seq_len = 200
    embedding_dim = 1000
    vocab_size = 2048

    model = RNNLanguageModel(input_dim, vocab_size, embedding_dim, hidden_dim)
    # input_tensor = torch.randn(batch_size, seq_len, embedding_dim)
    input_tensor = torch.randint(low=0, high=vocab_size, size=(batch_size, seq_len))
    # outputs, last_hidden = model(input_tensor)
    logits = model(input_tensor)
    # print(outputs.shape)
    # print(last_hidden.shape)
    print(logits.shape)