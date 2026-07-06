import torch

x = [10, 20, 30, 40, 50]
tensor = torch.tensor(x, dtype=torch.float32)
print(tensor.shape)

random_tensor = torch.randn((3,4)).view(12)
print(random_tensor.shape)

x1 = torch.arange(5)
print(x1.unsqueeze(0).shape)
print(x1.unsqueeze(1).shape)

x2 = torch.randn((2,3)).tolist()
print(x2)

A = torch.randn(2, 4, 3)
print(A.shape)
a = A[:, :2, -1]
print(a.shape)

T = torch.randn(3, 5, 5)
print("단일 선택 T[:, 2, 1:4] 크기:", T[:, 2, 1:4].shape)
print("범위 선택 T[:, 2:3, 1:4] 크기:", T[:, 2:3, 1:4].shape)