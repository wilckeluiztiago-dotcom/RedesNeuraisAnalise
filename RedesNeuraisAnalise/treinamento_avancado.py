#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Treinamento Avançado
------------------------------
Implementa o loop de treinamento profissional para PyTorch, com suporte a:
- Checkpointing (Salvar melhor modelo).
- Early Stopping (Para evitar overfitting).
- Mixed Precision (AMP) para aceleração em GPUs novas.
- Gradient Clipping (Estabilidade).
- Logging detalhado de métricas.

Autor: Luiz Tiago Wilcke
"""

import os
import time
import logging
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, List, Optional, Tuple, Callable
from pathlib import Path

# Config Logger
logger = logging.getLogger("AnaliseCreditoSul.Treino")

class EarlyStopping:
    """Para o treinamento se a métrica de validação não melhorar após 'patience' épocas."""
    def __init__(self, patience: int = 7, verbose: bool = False, delta: float = 0, path: str = 'checkpoint.pt', mode: str = 'min'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')
        self.delta = delta
        self.path = path
        self.mode = mode # 'min' para loss, 'max' para AUC/Acc
        
        if mode == 'max':
            self.val_loss_min = -float('inf')

    def __call__(self, val_metric: float, model: nn.Module):
        score = -val_metric if self.mode == 'min' else val_metric

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_metric, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                logger.debug(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_metric, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """Saves model when validation loss decrease."""
        if self.verbose:
            logger.info(f'Melhora detectada ({self.val_loss_min:.6f} --> {val_loss:.6f}). Salvando modelo...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

class Treinador:
    """
    Classe orquestradora do treinamento.
    """
    def __init__(
        self,
        modelo: nn.Module,
        otimizador: torch.optim.Optimizer,
        funcao_perda: nn.Module,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: torch.device = torch.device('cpu'),
        use_amp: bool = False
    ):
        self.model = modelo.to(device)
        self.optimizer = otimizador
        self.criterion = funcao_perda
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp
        self.scaler = GradScaler() if use_amp else None
        
        # Histórico
        self.history = {'train_loss': [], 'val_loss': []}

    def treinar_epoca(self, dataloader: torch.utils.data.DataLoader) -> float:
        """Roda uma época de treinamento."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        
        for batch in dataloader:
            # Mover batch para device
            x_tab = batch['x_tabular'].to(self.device)
            # Para simplificar aqui, assumimos arquitetura hibrida ou tabular direta
            # Se o modelo só aceita (cat, cont), precisaríamos separar x_tabular em x_cat e x_cont
            # Vamos assumir que o modelo sabe lidar com o input ou faremos a adaptação aqui.
            # ADAPTAÇÃO: Nosso TabTransformer espera (x_cat, x_cont).
            # O DatasetCreditoSul retorna x_tabular (tudo float).
            # Precisamos saber quais colunas são int (categóricas).
            # Por simplicidade neste módulo genérico, assumimos que o modelo tem um método `predict_batch` 
            # ou que o forward aceita o dicionário.
            # Vamos tentar passar o dicionário de inputs para flexibilidade.
            
            targets = batch['target'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward Pass com Mixed Precision
            with autocast(enabled=self.use_amp):
                # Tentativa genérica de chamar o forward
                # Assumindo que o dataset já entrega separado se o modelo precisar
                # Para fins deste código robusto, vamos assumir que o model wrapper resolve ou 
                # que passamos x_tab. 
                # Se for TabTransformer, ele vai quebrar se não dermos split.
                # VAMOS ASSUMIR que x_tab contem cat nas primeiras colunas e cont nas demais.
                # Isso deve ser configurado no Dataset.
                
                # Hack para compatibilidade:
                if hasattr(self.model, 'num_categorical'):
                    n_cat = self.model.num_categorical
                    x_c = x_tab[:, :n_cat].long()
                    x_n = x_tab[:, n_cat:]
                    outputs = self.model(x_c, x_n)
                elif hasattr(self.model, 'lstm'): # Modelo LSTM puro
                    x_seq = batch['x_seq'].to(self.device)
                    mask = batch['mask_seq'].to(self.device)
                    outputs = self.model(x_seq, mask)
                else:
                    # MLP simples
                    outputs = self.model(x_tab)
                
                loss = self.criterion(outputs, targets)
            
            # Backward
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
            total_loss += loss.item()
            n_batches += 1
            
        return total_loss / n_batches

    def validar(self, dataloader: torch.utils.data.DataLoader) -> float:
        """Roda validação."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                x_tab = batch['x_tabular'].to(self.device)
                targets = batch['target'].to(self.device)
                
                if hasattr(self.model, 'num_categorical'):
                    n_cat = self.model.num_categorical
                    x_c = x_tab[:, :n_cat].long()
                    x_n = x_tab[:, n_cat:]
                    outputs = self.model(x_c, x_n)
                elif hasattr(self.model, 'lstm'):
                    x_seq = batch['x_seq'].to(self.device)
                    mask = batch['mask_seq'].to(self.device)
                    outputs = self.model(x_seq, mask)
                else:
                    outputs = self.model(x_tab)
                    
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
                n_batches += 1
                
        return total_loss / n_batches

    def fit(self, train_loader, val_loader, epochs: int, save_path: str = 'best_model.pt'):
        """Loop principal."""
        logger.info(f"Iniciando treinamento por {epochs} épocas. AMP={self.use_amp}")
        
        early_stopping = EarlyStopping(patience=10, verbose=True, path=save_path)
        
        for epoch in range(epochs):
            start_time = time.time()
            
            t_loss = self.treinar_epoca(train_loader)
            v_loss = self.validar(val_loader)
            
            self.history['train_loss'].append(t_loss)
            self.history['val_loss'].append(v_loss)
            
            # Scheduler Step
            if self.scheduler:
                # Se for ReduceLROnPlateau, precisa da métrica
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(v_loss)
                else:
                    self.scheduler.step()
            
            tempo = time.time() - start_time
            logger.info(f"Epoca {epoch+1}/{epochs} | T.Loss: {t_loss:.4f} | V.Loss: {v_loss:.4f} | Tempo: {tempo:.1f}s")
            
            # Early Stopping Check
            early_stopping(v_loss, self.model)
            
            if early_stopping.early_stop:
                logger.info("Early Stopping ativado.")
                break
                
        # Carregar melhor modelo ao final
        self.model.load_state_dict(torch.load(save_path))
        logger.info(f"Treinamento finalizado. Melhor modelo carregado de {save_path}")

# ==============================================================================
# MAIN TEST
# ==============================================================================
if __name__ == "__main__":
    print("--- Teste Loop Treinamento ---")
    # Mock Simples
    model_mock = nn.Sequential(nn.Linear(10, 1))
    optim = torch.optim.Adam(model_mock.parameters(), lr=0.01)
    crit = nn.BCEWithLogitsLoss()
    
    # Fake Dataset
    X = torch.randn(20, 10)
    y = torch.randint(0, 2, (20, 1)).float()
    
    from torch.utils.data import TensorDataset, DataLoader
    ds = TensorDataset(X, y)
    
    # Adapter para o Treinador (que espera dict keys)
    class AdapterDS(torch.utils.data.Dataset):
        def __len__(self): return 20
        def __getitem__(self, i): return {'x_tabular': X[i], 'target': y[i]}
        
    dl = DataLoader(AdapterDS(), batch_size=5)
    
    treinador = Treinador(model_mock, optim, crit, device=torch.device('cpu'))
    treinador.fit(dl, dl, epochs=2, save_path='/tmp/test_model.pt')
