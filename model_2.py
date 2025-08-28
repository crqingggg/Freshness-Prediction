import torch
import torch.nn as nn
import torch.nn.functional as F

class InputAttention(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(InputAttention, self).__init__()
        self.W1 = nn.Linear(input_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, input_size)

    def forward(self, x, h):
        """
        x: (batch, input_size)
        h: (batch, hidden_size)
        return: (batch, input_size) attention weights
        """
        h_expand = h.unsqueeze(1).repeat(1, x.size(1), 1)
        x_proj = self.W1(x)
        h_proj = self.W2(h_expand)
        scores = self.v(torch.tanh(x_proj + h_proj))
        weights = torch.softmax(scores, dim=-1)
        return weights.mean(dim=1)


class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.U = nn.Linear(hidden_size, hidden_size)
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1)

    def forward(self, encoder_outputs, h):
        """
        encoder_outputs: (batch, seq_len, hidden_size)
        h: (batch, hidden_size)
        return: (batch, seq_len, 1) attention weights
        """
        h_expand = h.unsqueeze(1).repeat(1, encoder_outputs.size(1), 1)
        e = torch.tanh(self.U(encoder_outputs) + self.W(h_expand))
        scores = self.v(e)
        weights = torch.softmax(scores, dim=1)
        return weights


class GatedFusion(nn.Module):
    """门控融合机制 - 类似GRU的gate，但更轻量"""
    def __init__(self, hidden_size):
        super().__init__()
        self.W_g = nn.Linear(hidden_size * 2, hidden_size)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, current, previous):
        """
        current: 当前状态
        previous: 之前的状态（用于skip connection）
        """
        gate = self.sigmoid(self.W_g(torch.cat([current, previous], dim=-1)))
        return gate * current + (1 - gate) * previous


class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size, use_skip=True):
        super(Encoder, self).__init__()
        self.input_attention = InputAttention(input_size, hidden_size)
        self.lstm_cell = nn.LSTMCell(input_size, hidden_size)
        
        # Skip connection相关
        self.use_skip = use_skip
        self.input_proj = nn.Linear(input_size, hidden_size)
        
        # 门控机制（轻量级的残差替代）
        self.gate_fusion = GatedFusion(hidden_size)
        
        # Layer Normalization (比BatchNorm更适合RNN)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        """
        x: (batch, seq_len, input_size)
        returns: (batch, seq_len, hidden_size)
        """
        B, T, D = x.size()
        h = torch.zeros(B, self.lstm_cell.hidden_size, device=x.device)
        c = torch.zeros(B, self.lstm_cell.hidden_size, device=x.device)

        outputs = []
        skip_connection = None
        
        for t in range(T):
            input_t = x[:, t, :]  # (B, D)
            attn_weights = self.input_attention(input_t.unsqueeze(1), h)  # (B, D)
            weighted_input = input_t * attn_weights  # (B, D)
            
            # LSTM forward
            h_new, c = self.lstm_cell(weighted_input, (h, c))
            
            # Skip connection - 每隔几个时间步连接
            if self.use_skip:
                if t == 0:
                    # 第一个时间步，创建skip connection的起点
                    skip_connection = self.input_proj(input_t)
                elif t % 3 == 0:  # 每3个时间步做一次skip
                    # 使用门控融合当前输出和skip connection
                    h_new = self.gate_fusion(h_new, skip_connection)
                    skip_connection = h_new  # 更新skip connection
            
            # Layer normalization
            h = self.layer_norm(h_new)
            outputs.append(h.unsqueeze(1))
            
        return torch.cat(outputs, dim=1)  # (B, T, H)


class Decoder(nn.Module):
    def __init__(self, hidden_size, output_len, use_highway=True):
        super(Decoder, self).__init__()
        self.temporal_attention = TemporalAttention(hidden_size)
        self.lstm_cell = nn.LSTMCell(hidden_size, hidden_size)
        
        # Highway connection - 信息高速通道
        self.use_highway = use_highway
        if use_highway:
            self.highway_gate = nn.Linear(hidden_size, hidden_size)
            self.highway_linear = nn.Linear(hidden_size, hidden_size)
        
        self.fc = nn.Linear(hidden_size, 1)
        self.output_len = output_len
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, encoder_outputs):
        B, T, H = encoder_outputs.size()
        h = torch.zeros(B, H, device=encoder_outputs.device)
        c = torch.zeros(B, H, device=encoder_outputs.device)
        
        # 保存encoder的最后状态作为全局信息
        global_context = encoder_outputs.mean(dim=1)  # (B, H)

        outputs = []
        for i in range(self.output_len):
            weights = self.temporal_attention(encoder_outputs, h)  # (B, T, 1)
            context = torch.sum(weights * encoder_outputs, dim=1)  # (B, H)
            
            # LSTM forward
            h_new, c = self.lstm_cell(context, (h, c))
            
            # Highway connection - 让全局信息直接流过
            if self.use_highway:
                gate = torch.sigmoid(self.highway_gate(h_new))
                highway = torch.relu(self.highway_linear(global_context))
                h_new = gate * h_new + (1 - gate) * highway
            
            h = self.layer_norm(h_new)
            out = self.fc(h)  # (B, 1)
            outputs.append(out)
            
        return torch.cat(outputs, dim=1)  # (B, output_len)


class DA_RNN(nn.Module):
    def __init__(self, feature, hidden, step, use_skip=True, use_highway=True, num_layers=2):
        super(DA_RNN, self).__init__()
        self.encoder = Encoder(feature, hidden, use_skip=use_skip)
        self.decoder = Decoder(hidden, step, use_highway=use_highway)
        
        # 输出平滑 - 减少预测抖动
        self.output_smooth = nn.Conv1d(1, 1, kernel_size=3, padding=1)
        
        # 初始化
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # 使用较小的初始化范围，适合简单数据
            nn.init.uniform_(module.weight, -0.1, 0.1)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTMCell):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.uniform_(param, -0.1, 0.1)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)

    def forward(self, x):
        """
        x: (batch, seq_len, input_size)
        returns: (batch, output_len)
        """
        enc_outputs = self.encoder(x)
        dec_outputs = self.decoder(enc_outputs)
        
        # 输出平滑（可选）
        dec_outputs = self.output_smooth(dec_outputs.unsqueeze(1)).squeeze(1)
        
        return dec_outputs


