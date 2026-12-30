#!/usr/bin/env python
"""
DNA Deep Learning Model Architecture.
Combines 1D CNN with Residual Connections (motif extraction), 
Bidirectional LSTM (sequential context),
Attention Mechanism (weighting important positions),
and Explicit Mutation-Site Nucleotide Concatenation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    """
    Self-Attention layer to pool sequence features by learning relative importance of each position.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.w = nn.Linear(hidden_dim, hidden_dim)
        # Learnable context query vector
        self.query = nn.Parameter(torch.randn(hidden_dim, 1))

    def forward(self, x: torch.Tensor):
        # Input x: (batch_size, seq_len, hidden_dim)
        # Linear projection + tanh activation
        projection = torch.tanh(self.w(x))  # (batch_size, seq_len, hidden_dim)
        
        # Calculate alignment scores
        scores = torch.matmul(projection, self.query)  # (batch_size, seq_len, 1)
        
        # Attention weights over sequence dimension
        attn_weights = torch.softmax(scores, dim=1)  # (batch_size, seq_len, 1)
        
        # Weighted sum to get context vector
        context = torch.sum(x * attn_weights, dim=1)  # (batch_size, hidden_dim)
        return context, attn_weights

class ResidualBlock1D(nn.Module):
    """
    Residual Block for 1D CNN to enable deeper learning without vanishing gradients.
    """
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(channels)
        
    def forward(self, x: torch.Tensor):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)

class DNAModel(nn.Module):
    """
    Deeper Hybrid ResNet-CNN-BiLSTM-Attention model for DNA sequence regression.
    Input shape: (batch_size, 4, seq_len) - One-hot encoded DNA sequences
    """
    def __init__(self, seq_len: int = 101, num_classes: int = 1, 
                 conv_channels: int = 128, conv_kernel: int = 9, 
                 lstm_hidden: int = 64, dropout: float = 0.3,
                 in_channels: int = 8, scale_output: float = 2.0):
        super().__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.scale_output = scale_output
        
        # 1. First Convolutional Layer
        self.conv = nn.Conv1d(
            in_channels=in_channels, 
            out_channels=conv_channels, 
            kernel_size=conv_kernel, 
            padding=conv_kernel // 2
        )
        self.conv_bn = nn.BatchNorm1d(conv_channels)
        
        # 2. Residual Blocks for deeper motif extraction
        self.res1 = ResidualBlock1D(conv_channels, kernel_size=5)
        self.res2 = ResidualBlock1D(conv_channels, kernel_size=5)
        
        # Pooling layer to reduce seq length
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        # 3. Bidirectional LSTM for sequential context
        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            bidirectional=True,
            batch_first=True
        )
        
        # 4. Attention pooling layer
        self.attention = Attention(hidden_dim=lstm_hidden * 2)
        
        # 5. Dense (Fully Connected) head with mutation-site concatenation (in_channels one-hot channels)
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2 + in_channels, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor):
        # x: (batch_size, in_channels, seq_len)
        
        # Extract mutation nucleotide (at center index of 101bp sequence: 50)
        center_idx = x.shape[-1] // 2
        center_nuc = x[:, :, center_idx]  # shape: (batch_size, in_channels)
        
        # 1. Conv + ResNet
        out = self.conv(x)
        out = self.conv_bn(out)
        out = F.relu(out)
        
        out = self.res1(out)
        out = self.res2(out)
        
        out = self.pool(out)  # (batch_size, conv_channels, pooled_len)
        
        # 2. Reshape for LSTM
        out = out.transpose(1, 2)  # (batch_size, pooled_len, conv_channels)
        
        # 3. LSTM
        out, _ = self.lstm(out)  # (batch_size, pooled_len, lstm_hidden * 2)
        
        # 4. Attention
        context, attn_weights = self.attention(out)  # context: (batch_size, lstm_hidden * 2)
        
        # 5. FC Head (Concatenating the mutation nucleotide)
        combined = torch.cat([context, center_nuc], dim=1)  # (batch_size, lstm_hidden * 2 + in_channels)
        prediction = self.fc(combined) * self.scale_output  # (batch_size, num_classes)
        
        return prediction, attn_weights

if __name__ == "__main__":
    print("Testing DNA Deep Learning Model Architecture with Residual Blocks...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = DNAModel(seq_len=101, num_classes=1).to(device)
    print(model)
    
    dummy_input = torch.randn(8, 8, 101).to(device)
    output, attn = model(dummy_input)
    print("\nForward pass test:")
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape} (expected: [8, 1])")
    print(f"Attn shape:   {attn.shape}")
    print("Model architecture verification: SUCCESS!")
