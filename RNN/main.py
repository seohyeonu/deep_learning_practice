from model import RNNLanguageModel
import torch
import torch.nn as nn


def train():
    pass

if __name__ == "__main__":
    input_text = "hello world, hello rnn language model!"
    vocab = sorted(list(set(input_text)))
    char_to_idx = {char: idx for idx, char in enumerate(vocab)}
    idx_to_char = {idx: char for idx, char in enumerate(vocab)}

    encoded = [char_to_idx[char] for char in input_text]
    x = encoded[:-1]
    y = encoded[1:]

    x = torch.tensor(x, dtype=torch.long).unsqueeze(0)
    y = torch.tensor(y, dtype=torch.long).unsqueeze(0)
    print(x.shape)
    print(y.shape)

    vocab_size = len(vocab)
    embedding_dim = 16
    hidden_dim = 32

    model = RNNLanguageModel(vocab_size=vocab_size, embedding_dim=embedding_dim, hidden_dim=hidden_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    epochs = 100
    
    for epoch in range(epochs):
        logits = model(x)
        loss = criterion(logits.view(-1, vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

    model.eval()

    with torch.no_grad():
        seed_char = "h"
        generated_text = seed_char

        for _ in range(50):
            split_input_text = [char for char in generated_text]
            encoded = [char_to_idx[char] for char in split_input_text]

            inputs = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)
            logits = model(inputs)

            logits = logits[0, -1, :]
            output_idx = torch.argmax(logits).item()
            generated_token = idx_to_char[output_idx]
            generated_text = generated_text + generated_token
    print("생성된 문장:", generated_text)
