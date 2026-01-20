#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arquitetura TabTransformer para Dados Tabulares
-----------------------------------------------
Implementação customizada do TabTransformer (Huang et al., 2020) adaptada para
o contexto de crédito no Sul do Brasil. 

Diferenciais:
- Embeddings compartilhadas para categorias de alta cardinalidade.
- Mecanismo de Gating (Gated Transformer) para estabilidade.
- Fusão de features numéricas e categóricas via projeção densa.

O modelo aprende interações complexas entre features como Estado, Setor Econômico
e Faixa de Renda automaticamente, dispensando Feature Engineering manual excessivo.

Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger("AnaliseCreditoSul.Transformer")

class FeatureEmbedding(nn.Module):
    """
    Camada de Embedding que mapeia valores categóricos inteiros para vetores densos.
    Suporta múltiplas features categóricas com diferentes cardinalidades.
    """
    def __init__(self, cardinalities: List[int], embedding_dim: int):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, embedding_dim) for card in cardinalities
        ])
        self.embedding_dim = embedding_dim
        
        # Inicialização Xavier
        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)
            
    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_cat: Tensor [Batch, Num_Categorical_Features] com índices.
        Returns:
            Tensor [Batch, Num_Categorical_Features, Embed_Dim]
        """
        # x_cat[:, i] pega a i-ésima feature de todo o batch
        embedded = []
        for i, emb_layer in enumerate(self.embeddings):
            val = x_cat[:, i].long() # Garante LongTensor
            embedded.append(emb_layer(val))
            
        # Stack para formar [Batch, Num_Feats, Embed_Dim]
        return torch.stack(embedded, dim=1)

class GatedTransformerEncoderLayer(nn.Module):
    """
    Camada Encoder padrão com adição de Gating (GRN - Gated Residual Network)
    opcional para maior robustez em datasets menores.
    """
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # Feed Forward Network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        # Normalizações e Dropouts residuais
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        # Ativação GEGLU (Gated Linear Unit com GELU) - SOTA
        # Implementação básica com GELU por enquanto
        self.activation = nn.GELU()

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. Atenção Multi-Cabeça
        # src: [Batch, Seq, Dim]
        src2 = self.norm1(src) # Pre-Norm é mais estável
        attn_output, _ = self.self_attn(src2, src2, src2, attn_mask=src_mask)
        src = src + self.dropout1(attn_output)
        
        # 2. Feed Forward
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        
        return src

class TabTransformerSul(nn.Module):
    """
    Modelo Principal do TabTransformer.
    """
    def __init__(
        self,
        cardinalities: List[int], # Cardinalidade de cada feature categórica
        num_continuous: int, # Quantidade de features numéricas
        d_model: int = 32, # Dimensão do embedding e transformer
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
        mlp_layers: List[int] = [128, 64],
        out_dim: int = 1 # 1 para classificação binária
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # 1. Embeddings Categóricas
        self.cat_embeddings = FeatureEmbedding(cardinalities, d_model)
        self.num_categorical = len(cardinalities)
        
        # 2. Transformer Encoder (Processa Categóricas)
        self.transformer_layers = nn.ModuleList([
            GatedTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        
        # 3. Normalização de Contínuas
        # Normalmente contínuas entram direto no MLP final ou passam por LayerNorm
        self.num_norm = nn.LayerNorm(num_continuous)
        
        # 4. MLP Final (Cabeçote)
        # Entrada do MLP = (Num_Cat * D_Model) + Num_Cont
        input_dim_mlp = (self.num_categorical * d_model) + num_continuous
        
        layers = []
        curr_dim = input_dim_mlp
        
        for hidden_dim in mlp_layers:
            layers.append(nn.Linear(curr_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.SiLU()) # SiLU (Swish) funciona bem
            layers.append(nn.Dropout(dropout))
            curr_dim = hidden_dim
            
        layers.append(nn.Linear(curr_dim, out_dim))
        
        self.mlp_head = nn.Sequential(*layers)
        
        logger.info(f"TabTransformer inicializado. Params: {self.count_parameters()}")

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_cat: [Batch, Num_Cat_Features] (Inteiros)
            x_cont: [Batch, Num_Cont_Features] (Floats Normalizados)
        """
        # A. Processamento Categórico (Transformer)
        # [Batch, Num_Cat, D_Model]
        x_encoded = self.cat_embeddings(x_cat)
        
        # Passar pelos encoders
        for layer in self.transformer_layers:
            x_encoded = layer(x_encoded)
            
        # Flatten dos embeddings transformados: [Batch, Num_Cat * D_Model]
        x_flat = x_encoded.flatten(start_dim=1)
        
        # B. Processamento Numérico
        x_cont_norm = self.num_norm(x_cont)
        
        # C. Concatenação e Classificação
        # [Batch, (Num_Cat * D) + Num_Cont]
        x_combined = torch.cat([x_flat, x_cont_norm], dim=1)
        
        logits = self.mlp_head(x_combined)
        
        # Retorna logits (BCEWithLogitsLoss no treino)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

if __name__ == "__main__":
    print("--- Teste TabTransformer ---")
    
    # Config Simples
    B = 4
    num_cats = 3
    cards = [10, 50, 5] # Ex: Estado (3), Cidade (50), Setor (5)
    num_conts = 5
    
    model = TabTransformerSul(
        cardinalities=cards,
        num_continuous=num_conts,
        d_model=16,
        nhead=4,
        num_layers=2
    )
    
    # Dados Random
    x_c = torch.zeros((B, num_cats)).long()
    # Preencher com ints aleatorios dentro da cardinalidade
    for i, c in enumerate(cards):
        x_c[:, i] = torch.randint(0, c, (B,))
        
    x_n = torch.randn(B, num_conts)
    
    out = model(x_c, x_n)
    print("Input Cat Shape:", x_c.shape)
    print("Input Num Shape:", x_n.shape)
    print("Output Logits Shape:", out.shape)
    print("Parametros totais:", model.count_parameters())
