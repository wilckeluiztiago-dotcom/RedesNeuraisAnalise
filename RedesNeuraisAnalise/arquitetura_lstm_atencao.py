#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arquitetura LSTM Bidirecional com Atenção
-----------------------------------------
Modelo especializado para processamento de séries temporais de transações financeiras.
Utiliza LSTM bidirecional para capturar padrões temporais de longo prazo e um
mecanismo de atenção para focar nas transações mais relevantes (ex: grandes valores
recentes ou padrões de fraude).

Arquitetura:
Input -> Bi-LSTM -> Attention Layer -> Context Vector -> Dense -> Output

Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger("AnaliseCreditoSul.LSTM")

class AtencaoBahdanau(nn.Module):
    """
    Implementa o mecanismo de Atenção (Additive Attention).
    Calcula pesos de importância para cada timestep da LSTM.
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        # Como a LSTM é bidirecional, hidden_size real é 2 * hidden_units
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)
        
    def forward(self, encoder_outputs: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            encoder_outputs: [Batch, Seq_Len, Hidden_Size]
            mask: [Batch, Seq_Len] (0 para padding, 1 para real)
            
        Returns:
            context_vector: [Batch, Hidden_Size] (Soma ponderada)
            attention_weights: [Batch, Seq_Len]
        """
        # Score = v * tanh(W * h)
        # [Batch, Seq, Hidden]
        energy = torch.tanh(self.W(encoder_outputs))
        
        # [Batch, Seq, 1]
        attention_scores = self.v(energy).squeeze(-1)
        
        # Mascarar padding (definir score muito baixo)
        if mask is not None:
             # Onde a mask é 0, colocamos -inf
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
            
        # Softmax nas dimensão do tempo
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Context Vector: Média ponderada dos outputs
        # [Batch, 1, Seq] x [Batch, Seq, Hidden] = [Batch, 1, Hidden]
        context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        context_vector = context_vector.squeeze(1)
        
        return context_vector, attention_weights

class LSTMSulAttention(nn.Module):
    """
    Modelo Wrapper: Bi-LSTM + Attention.
    """
    def __init__(
        self,
        input_size: int, # Quantidade de features por transação (valor, cat_encoded, etc)
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        output_dim: int = 32 # Dimensão de saída do vetor de encoding desse módulo
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirecional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dimensão dobrada por ser bidirecional
        self.hidden_dim_total = hidden_size * 2
        
        self.attention = AtencaoBahdanau(self.hidden_dim_total)
        
        # Projeção final para um tamanho fixo (embedding do histórico)
        self.fc = nn.Linear(self.hidden_dim_total, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.activation = nn.SiLU()
        
        logger.info(f"LSTM-Attention inicializada. Input: {input_size}, Hidden: {hidden_size}")

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [Batch, Seq, Input_Size]
            mask: [Batch, Seq]
            
        Returns:
            embedding: [Batch, Output_Dim] - Representação latente do histórico
        """
        # LSTM
        # outputs: [Batch, Seq, Hidden * 2]
        # (h_n, c_n) ignorados
        outputs, _ = self.lstm(x)
        
        # Attention Pooling
        context_vector, attn_weights = self.attention(outputs, mask)
        
        # Projeção Final
        out = self.fc(context_vector)
        out = self.norm(out)
        out = self.activation(out)
        
        return out

if __name__ == "__main__":
    print("--- Teste LSTM Attention ---")
    
    B, T, D = 32, 10, 5 # Batch 32, 10 steps, 5 features
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T) # Tudo válido
    
    # Simular padding nos ultimos 2 timesteps do primeiro exemplo
    mask[0, -2:] = 0
    
    model = LSTMSulAttention(input_size=D, hidden_size=16, output_dim=10)
    
    emb = model(x, mask)
    
    print("Input Shape:", x.shape)
    print("Output Embedding Shape:", emb.shape)
    print("Valores exemplo 1 (primeiros 5):", emb[0, :5].detach().numpy())
    
    # Verificar se parametros estao ok
    try:
        model_scripted = torch.jit.script(model) # Tentar scriptar para validar
        print("Modelo compatível com TorchScript (Deploy Otimizado)!")
    except Exception as e:
        print("Aviso: Modelo não puramente scriptável:", e)
