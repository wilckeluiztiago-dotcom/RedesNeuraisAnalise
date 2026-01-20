#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validação Cruzada Temporal (Time Series Split)
----------------------------------------------
Em finanças, não podemos usar K-Fold tradicional, pois misturaria passado e futuro
(Look-ahead bias). Este módulo implementa estratégias de validação que respeitam
a linha do tempo.

Estratégias:
- Sliding Window (Janela deslizante).
- Expanding Window (Janela em expansão).
- Blocked Cross Validation.

Autor: Luiz Tiago Wilcke
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Tuple, Generator
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger("AnaliseCreditoSul.Validacao")

class ValidacaoTemporalAvancada:
    """
    Gerenciador de splits de validação para dados ordenados no tempo.
    """
    
    def __init__(self, coluna_data: str = 'data_referencia'):
        self.coluna_data = coluna_data
        
    def split_expanding_window(
        self, 
        df: pd.DataFrame, 
        n_splits: int = 5, 
        gap: int = 0
    ) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
        """
        Janela em Expansão:
        Fold 1: Treino [Jan], Teste [Fev]
        Fold 2: Treino [Jan, Fev], Teste [Mar]
        ...
        Garante que sempre treinamos com tudo disponível até o momento.
        """
        if self.coluna_data not in df.columns:
            raise ValueError(f"Coluna de data {self.coluna_data} não encontrada.")
            
        # Ordenar por data obrigatoriamente
        df_sorted = df.sort_values(by=self.coluna_data).reset_index(drop=True)
        
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(df_sorted)):
            logger.info(f"Gerando Fold Temporais {fold+1}/{n_splits}...")
            
            train_fold = df_sorted.iloc[train_idx]
            test_fold = df_sorted.iloc[test_idx]
            
            # Logs de datas para conferência
            min_train, max_train = train_fold[self.coluna_data].min(), train_fold[self.coluna_data].max()
            min_test, max_test = test_fold[self.coluna_data].min(), test_fold[self.coluna_data].max()
            
            logger.info(f"  Treino: {min_train} -> {max_train} ({len(train_fold)} registros)")
            logger.info(f"  Teste : {min_test}  -> {max_test}  ({len(test_fold)} registros)")
            
            yield train_fold, test_fold

    def split_sliding_window(
        self,
        df: pd.DataFrame,
        window_size_months: int = 12,
        test_size_months: int = 3,
        step_months: int = 3
    ) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
        """
        Janela Deslizante de Tamanho Fixo.
        Útil para detectar 'Content Drift' (mudança de comportamento do mercado).
        Treina sempre nos últimos X meses.
        """
        # Converter para datetime se não for
        if not pd.api.types.is_datetime64_any_dtype(df[self.coluna_data]):
             df[self.coluna_data] = pd.to_datetime(df[self.coluna_data])
             
        df_sorted = df.sort_values(by=self.coluna_data)
        min_date = df_sorted[self.coluna_data].min()
        max_date = df_sorted[self.coluna_data].max()
        
        current_start = min_date
        
        fold = 1
        while True:
            train_end = current_start + pd.DateOffset(months=window_size_months)
            test_start = train_end # Gap zero
            test_end = test_start + pd.DateOffset(months=test_size_months)
            
            if test_end > max_date:
                break
                
            mask_train = (df_sorted[self.coluna_data] >= current_start) & (df_sorted[self.coluna_data] < train_end)
            mask_test  = (df_sorted[self.coluna_data] >= test_start) & (df_sorted[self.coluna_data] < test_end)
            
            train_fold = df_sorted[mask_train]
            test_fold = df_sorted[mask_test]
            
            if len(train_fold) > 0 and len(test_fold) > 0:
                logger.info(f"Fold Deslizante {fold}: Treino [{current_start.date()} -> {train_end.date()}] | Teste [{test_start.date()} -> {test_end.date()}]")
                yield train_fold, test_fold
                fold += 1
            
            # Avança a janela
            current_start = current_start + pd.DateOffset(months=step_months)

if __name__ == "__main__":
    print("--- Teste Validação Temporal ---")
    
    # Criar DF dummy com datas
    dates = pd.date_range(start='2024-01-01', periods=20, freq='M')
    df = pd.DataFrame({'data_referencia': dates, 'valor': range(20)})
    
    validador = ValidacaoTemporalAvancada()
    
    print("\nExpanding Window:")
    for tr, te in validador.split_expanding_window(df, n_splits=3):
        print(f"TR Len: {len(tr)} | TE Len: {len(te)}")
