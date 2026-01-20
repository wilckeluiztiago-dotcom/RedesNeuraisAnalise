#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Camadas Neurais Customizadas (PyTorch)
--------------------------------------
Implementa blocos construtivos avançados não disponíveis no PyTorch padrão.
Focado em extração de interação entre features e funções de ativação modernas.

Layers:
- Swish (SiLU) / Mish (Ativações SOTA).
- FeatureInteractionLayer (Produto escalar entre features).
- GhostBatchNorm (Melhora generalização em batches grandes).
- SqueezeExcitation (Atenção por canal para dados tabulares).

Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Mish(nn.Module):
    """
    Função de ativação Mish: x * tanh(softplus(x)).
    Geralmente superior a ReLU/Swish em redes profundas.
    """
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

class Swish(nn.Module):
    """
    Função Swish: x * sigmoid(x).
    """
    def forward(self, x):
        return x * torch.sigmoid(x)

class FeatureInteractionLayer(nn.Module):
    """
    Calcula interações de segunda ordem (produto par-a-par) entre features embeddings.
    Inspirado no DeepFM/NFM.
    
    Input: [Batch, Num_Features, Embed_Dim]
    Output: [Batch, Embed_Dim] (Soma dos produtos cruzados)
            OU [Batch, Num_Interactions, Embed_Dim]
    """
    def __init__(self, mode: str = 'sum'):
        super().__init__()
        self.mode = mode
        
    def forward(self, x):
        # x shape: [B, N, K]
        # Interação: 0.5 * ((sum(vectors))^2 - sum(vectors^2))
        
        sum_of_vectors = torch.sum(x, dim=1) # [B, K]
        sum_squared = torch.square(sum_of_vectors) # [B, K]
        
        squared_vectors = torch.square(x) # [B, N, K]
        sum_of_squared = torch.sum(squared_vectors, dim=1) # [B, K]
        
        res = 0.5 * (sum_squared - sum_of_squared)
        
        return res

class SqueezeExcitation(nn.Module):
    """
    Adaptado de CNNs para Tabular. Aprende a reponderar a importância
    de cada dimensão do embedding globalmente.
    """
    def __init__(self, input_dim: int, reduction_ratio: int = 4):
        super().__init__()
        reduced_dim = max(input_dim // reduction_ratio, 1)
        self.fc1 = nn.Linear(input_dim, reduced_dim, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(reduced_dim, input_dim, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # x: [Batch, Input_Dim]
        y = self.fc1(x)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y

class GhostBatchNorm(nn.Module):
    """
    Batch Norm que divide o batch em 'virtual batches' menores para cálculo
    das estatísticas. Reduz o 'Generalization Gap' em Large Batch Training.
    """
    def __init__(self, num_features: int, virtual_batch_size: int = 32, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.virtual_batch_size = virtual_batch_size
        self.bn = nn.BatchNorm1d(num_features, momentum=momentum)
        
    def forward(self, x):
        chunk_size = self.virtual_batch_size
        if x.size(0) <= chunk_size:
            return self.bn(x)
            
        # Dividir em chunks (ghost batches)
        # O padrao BatchNorm faz estatisticas no batch todo.
        # Aqui queremos estatisticas em sub-batches, mas aplicar parametros treinaveis globais.
        
        # Dividir
        chunks = x.chunk(int(math.ceil(x.size(0) / chunk_size)), 0)
        res = [self.bn(c) for c in chunks]
        
        return torch.cat(res, 0)

class SkipConnection(nn.Module):
    """
    Bloco residual simples: x + f(x)
    """
    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer
        
    def forward(self, x):
        return x + self.layer(x)

if __name__ == "__main__":
    print("--- Teste Camadas Customizadas ---")
    
    # Teste Feature Interaction
    B, N, K = 4, 3, 5 # Batch 4, 3 Features, Embedding 5
    x = torch.randn(B, N, K)
    fi = FeatureInteractionLayer()
    out = fi(x)
    print(f"FI Input: {x.shape} -> Output: {out.shape}")
    
    # Teste GhostBN
    gbm = GhostBatchNorm(10, virtual_batch_size=2)
    x_bn = torch.randn(8, 10)
    out_bn = gbm(x_bn)
    print(f"GhostBN Input: {x_bn.shape} -> Output: {out_bn.shape}")
    
    # Teste Mish
    mish = Mish()
    print(f"Mish(-1.0) = {mish(torch.tensor(-1.0)).item()}")
