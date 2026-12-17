import torch
import torch.nn as nn

torch.manual_seed(42)

class MLP(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=32, output_dim=4, dropout_p=0.2):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = MLP(input_dim=16, hidden_dim=32, output_dim=4, dropout_p=0.2)
print("Model Summary:")
print(model)

total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal Parameters: {total_params}")

embedding = nn.Embedding(10, 4)
indices = torch.tensor([0, 2, 5, 9]) # 1D tensor of 4 indices (values between 0 and 9)
embedded_output = embedding(indices)
print(f"\nEmbedding Input Shape: {indices.shape}")
print(f"Embedding Output Shape: {embedded_output.shape}")

bn = nn.BatchNorm1d(num_features=16)
batch_input = torch.randn(8, 16) * 5 + 10 
bn_output = bn(batch_input)

print(f"\nBatchNorm1d Input Shape: {batch_input.shape}")
print(f"BatchNorm1d Output Shape: {bn_output.shape}")

feature_means = bn_output.mean(dim=0)
feature_stds = bn_output.std(dim=0, unbiased=False)

print("\nMean per feature (after BatchNorm1d):")
print(torch.round(feature_means, decimals=4))

print("\nStd per feature (after BatchNorm1d):")
print(torch.round(feature_stds, decimals=4))