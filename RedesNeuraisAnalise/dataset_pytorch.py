#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Dataset e Dataloader PyTorch - Alta Performance
---------------------------------------------------------
Implementa classes `Dataset` customizadas otimizadas para treinamento
de redes neurais com dados tabulares e sequenciais (crédito).

Funcionalidades:
- Carregamento de dados tabulares (features estáticas).
- Carregamento de sequências temporais (histórico transacional) para LSTM/Transformers.
- Padding dinâmico de sequências.
- Suporte a dados massivos via carregamento sob demanda (lazy loading).

Autor: Luiz Tiago Wilcke
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger("AnaliseCreditoSul.Dataset")

class DatasetCreditoSul(Dataset):
    """
    Dataset PyTorch Híbrido: Tabular + Sequencial.
    """
    
    def __init__(self, 
                 X_tabular: np.ndarray, 
                 y: np.ndarray, 
                 sequencias_transacoes: Optional[Dict[int, np.ndarray]] = None,
                 max_seq_len: int = 24):
        """
        Args:
            X_tabular: Array numpy normalizado das features estáticas.
            y: Array numpy dos targets (0 ou 1).
            sequencias_transacoes: Dict ou Lista mapeando índice da amostra -> array de transações.
                                   Se None, o modelo não usará parte sequencial.
            max_seq_len: Tamanho máximo da sequência para padding/truncamento.
        """
        self.X_tabular = torch.tensor(X_tabular, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1) # [N, 1]
        self.sequencias = sequencias_transacoes
        self.max_seq_len = max_seq_len
        
        # Validação
        if len(self.X_tabular) != len(self.y):
            raise ValueError(f"Tamanho incompatível: X={len(self.X_tabular)}, y={len(self.y)}")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        """
        Retorna uma tupla: (features_tabular, features_sequencial, target)
        """
        # 1. Dados Tabulares
        x_tab = self.X_tabular[idx]
        
        # 2. Dados Sequenciais (Se houver)
        x_seq = torch.zeros(1) # Placeholder
        mask_seq = torch.zeros(1)
        
        if self.sequencias is not None:
            # Obter sequencia bruta do cliente idx
            # Assume que sequencias é uma lista alinhada
            seq_raw = self.sequencias[idx] 
            
            if seq_raw is not None and len(seq_raw) > 0:
                # Prepara tensor
                tensor_seq = torch.tensor(seq_raw, dtype=torch.float32)
                seq_len = tensor_seq.size(0)
                n_feats = tensor_seq.size(1)
                
                # Truncamento (pega os mais recentes)
                if seq_len > self.max_seq_len:
                    tensor_seq = tensor_seq[-self.max_seq_len:]
                    seq_len = self.max_seq_len
                
                # Padding (Preenchimento com zeros à esquerda ou direita? Pytorch RNN usa pack_padded_sequence geralmente)
                # Vamos fazer padding com zeros à direita (padrão transformer) e criar máscara
                padded = torch.zeros((self.max_seq_len, n_feats), dtype=torch.float32)
                padded[:seq_len, :] = tensor_seq
                
                # Mask: 1 para dados reais, 0 para padding
                mask = torch.zeros(self.max_seq_len, dtype=torch.float32)
                mask[:seq_len] = 1.0
                
                x_seq = padded
                mask_seq = mask
            else:
                # Caso sem transações (padding total)
                # Assumindo dimensao 5 features por transacao (exemplo)
                x_seq = torch.zeros((self.max_seq_len, 5), dtype=torch.float32)
                mask_seq = torch.zeros(self.max_seq_len, dtype=torch.float32)

        target = self.y[idx]
        
        return {
            'x_tabular': x_tab,
            'x_seq': x_seq,
            'mask_seq': mask_seq,
            'target': target
        }

def criar_dataloaders(
    X_treino: np.ndarray, y_treino: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    batch_size: int = 64,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    Função utilitária para criar DataLoaders prontos para treinamento.
    """
    
    # Criar Datasets
    ds_treino = DatasetCreditoSul(X_treino, y_treino)
    ds_val = DatasetCreditoSul(X_val, y_val)
    
    # Criar Loaders
    ld_treino = DataLoader(
        ds_treino,
        batch_size=batch_size,
        shuffle=True, # Importante embaralhar treino
        num_workers=num_workers,
        pin_memory=True # Acelera transferência RAM -> VRAM
    )
    
    ld_val = DataLoader(
        ds_val,
        batch_size=batch_size * 2, # Validação pode ser batch maior (sem backprop)
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    logger.info(f"DataLoaders criados. Batches Treino: {len(ld_treino)}, Val: {len(ld_val)}")
    
    return ld_treino, ld_val

if __name__ == "__main__":
    print("--- Teste Dataset PyTorch ---")
    
    # Mock Data
    N = 100
    X_dim = 20
    X = np.random.randn(N, X_dim)
    y = np.random.randint(0, 2, N)
    
    ds = DatasetCreditoSul(X, y)
    item = ds[0]
    
    print("Item 0 keys:", item.keys())
    print("X shape:", item['x_tabular'].shape)
    print("y shape:", item['target'].shape)
    
    loader, _ = criar_dataloaders(X, y, X, y, batch_size=10, num_workers=0)
    
    for batch in loader:
        print("Batch X shape:", batch['x_tabular'].shape)
        break
