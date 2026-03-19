import torch
import torch.nn as nn
import torch.nn.functional as F

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class ConvolutionModule(nn.Module):
    """Conformer Convolution Module"""
    def __init__(self, in_channels, kernel_size=31, dropout=0.1):
        super(ConvolutionModule, self).__init__()
        assert (kernel_size - 1) % 2 == 0, "kernel_size must be an odd number"
        padding = (kernel_size - 1) // 2

        self.pointwise_conv1 = nn.Conv1d(in_channels, 2 * in_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(in_channels, in_channels, kernel_size, stride=1, padding=padding, groups=in_channels, bias=True)
        self.batch_norm = nn.BatchNorm1d(in_channels)
        self.activation = Swish()
        self.pointwise_conv2 = nn.Conv1d(in_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, time, in_channels)
        x = x.transpose(1, 2) # (batch, in_channels, time)
        
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        
        x = x.transpose(1, 2) # (batch, time, in_channels)
        return x

class FeedForwardModule(nn.Module):
    """Position-wise Feed Forward Module"""
    def __init__(self, d_model, expansion_factor=4, dropout=0.1):
        super(FeedForwardModule, self).__init__()
        self.linear1 = nn.Linear(d_model, d_model * expansion_factor)
        self.activation = Swish()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * expansion_factor, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x

class ConformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, conv_kernel_size=31, ffn_expansion_factor=4, dropout=0.1):
        super(ConformerBlock, self).__init__()
        
        self.ffn1 = FeedForwardModule(d_model, ffn_expansion_factor, dropout)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.conv_module = ConvolutionModule(d_model, kernel_size=conv_kernel_size, dropout=dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_expansion_factor, dropout)
        
        self.norm_ffn1 = nn.LayerNorm(d_model)
        self.norm_mha = nn.LayerNorm(d_model)
        self.norm_conv = nn.LayerNorm(d_model)
        self.norm_ffn2 = nn.LayerNorm(d_model)
        self.norm_final = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # 1. First Feed Forward Network
        x = x + 0.5 * self.ffn1(self.norm_ffn1(x))
        
        # 2. Multi-Head Self Attention
        x_mha = self.norm_mha(x)
        attn_out, _ = self.self_attn(x_mha, x_mha, x_mha, key_padding_mask=mask)
        x = x + attn_out
        
        # 3. Convolution Module
        x = x + self.conv_module(self.norm_conv(x))
        
        # 4. Second Feed Forward Network
        x = x + 0.5 * self.ffn2(self.norm_ffn2(x))
        
        x = self.norm_final(x)
        return x

class ConformerEncoder(nn.Module):
    def __init__(self, input_dim=80, d_model=256, num_blocks=12, num_heads=4, conv_kernel_size=31, dropout=0.1):
        super(ConformerEncoder, self).__init__()
        
        # Linear projection to handle input mel filterbanks
        self.linear_input = nn.Linear(input_dim, d_model)
        
        # Conformer blocks
        self.blocks = nn.ModuleList([
            ConformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout
            ) for _ in range(num_blocks)
        ])

    def forward(self, x, lengths=None):
        """
        x: (batch, time, input_dim) log_mel features
        lengths: (batch) valid lengths
        """
        x = self.linear_input(x)
        
        mask = None
        if lengths is not None:
            max_len = x.size(1)
            # True for padding values in PyTorch MHSA
            mask = torch.arange(max_len, device=x.device)[None, :] >= lengths[:, None]
            
        for block in self.blocks:
            x = block(x, mask=mask)
            
        return x
