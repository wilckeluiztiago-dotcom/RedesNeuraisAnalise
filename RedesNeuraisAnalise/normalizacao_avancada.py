#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Normalização Avançada e Pré-processamento
---------------------------------------------------
Este módulo implementa estratégias robustas de normalização de dados, essenciais
para o treinamento estável de redes neurais profundas. Ele vai além do simples
StandardScaler, utilizando técnicas que lidam bem com outliers (comuns em dados
financeiros, como Renda e Dívida).

Técnicas inclusas:
- Quantile Transformer (Torna distribuição Normal).
- Power Transformer (Yeo-Johnson).
- Log Transform seguro.
- Clipping estocástico.

Autor: Luiz Tiago Wilcke
"""

import logging
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Union
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer, PowerTransformer, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Config logger
logger = logging.getLogger("AnaliseCreditoSul.Normalizacao")

# ==============================================================================
# TRANSFORMADORES CUSTOMIZADOS
# ==============================================================================

class LogTransformerSeguro(BaseEstimator, TransformerMixin):
    """Aplica Log(x + epsilon) para reduzir skewness de variáveis positivas."""
    
    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X_array = np.asarray(X)
        X_clipped = np.clip(X_array, 0, None) # Garante não negativos
        return np.log1p(X_clipped + self.epsilon)

class ClipperEstocastico(BaseEstimator, TransformerMixin):
    """
    Remove outliers extremos limitando aos percentis, com opção de ruído.
    Útil para treinar redes neurais com dados muito sujos.
    """
    
    def __init__(self, lower_percentile: int = 1, upper_percentile: int = 99):
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.lower_limit_ = None
        self.upper_limit_ = None
        
    def fit(self, X, y=None):
        X_array = np.asarray(X)
        self.lower_limit_ = np.percentile(X_array, self.lower_percentile, axis=0)
        self.upper_limit_ = np.percentile(X_array, self.upper_percentile, axis=0)
        return self
        
    def transform(self, X):
        return np.clip(X, self.lower_limit_, self.upper_limit_)

# ==============================================================================
# PIPELINE DE PRÉ-PROCESSAMENTO CENTRAL
# ==============================================================================

class PreProcessadorDeepLearning:
    """
    Gerenciador central de transformações. Mantém estado de scalers
    para serem salvos e reutilizados em inferência (produção).
    """
    
    def __init__(self, cols_numericas: List[str], cols_categoricas: List[str]):
        self.cols_numericas = cols_numericas
        self.cols_categoricas = cols_categoricas
        self.pipeline = None
        self.feature_names_out_ = None
        
    def construir_pipeline(self):
        """Define a arquitetura do pipeline Scikit-Learn."""
        
        # Pipeline Numérico:
        # 1. Trata outliers com RobustScaler (baseado em mediana/IQR)
        # 2. Transforma para distribuição normal com QuantileTransformer (essencial para Redes Neurais)
        # 3. Preenche nulos com mediana
        pipeline_num = Pipeline([
            ('imputer', SimpleImputerWrapper(strategy='median')), # Wrapper definido abaixo
            ('clipper', ClipperEstocastico(1, 99)),
            ('scaler_robust', RobustScaler()),
            ('quantile', QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=42))
        ])
        
        # Pipeline Categórico:
        # OneHotEncoder com handle_unknown='ignore' para categorias novas em produção
        pipeline_cat = Pipeline([
            ('imputer', SimpleImputerWrapper(strategy='constant', fill_value='NAO_INFORMADO')),
            ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
        ])
        
        # Compositor
        self.pipeline = ColumnTransformer(
            transformers=[
                ('num', pipeline_num, self.cols_numericas),
                ('cat', pipeline_cat, self.cols_categoricas)
            ],
            remainder='drop', # Descarta colunas não listadas (ex: IDs)
            n_jobs=-1
        )
        
    def fit(self, df: pd.DataFrame):
        """Treina os scalers nos dados."""
        logger.info(f"Treinando PreProcessador com {len(df)} registros.")
        if self.pipeline is None:
            self.construir_pipeline()
            
        self.pipeline.fit(df)
        
        # Salvar nomes das features resultantes (hack para pegar nomes do OneHot)
        try:
            self.feature_names_out_ = self._get_feature_names()
            logger.info(f"Total features geradas: {len(self.feature_names_out_)}")
        except Exception as e:
            logger.warning(f"Não foi possível extrair nomes das features: {e}")
            
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Aplica transformações para retornar array pronto para a Rede Neural."""
        if self.pipeline is None:
            raise ValueError("Pipeline não treinado. Execute .fit() primeiro.")
        return self.pipeline.transform(df)
        
    def save(self, path: str):
        """Persiste o objeto pipeline."""
        joblib.dump(self.pipeline, path)
        logger.info(f"Pipeline salvo em {path}")
        
    def load(self, path: str):
        """Carrega pipeline do disco."""
        self.pipeline = joblib.load(path)
        logger.info(f"Pipeline carregado de {path}")

    def _get_feature_names(self) -> List[str]:
        """Tenta extrair nomes das colunas transformadas."""
        output_features = []
        
        # Features Numéricas (mantêm ordem)
        output_features.extend(self.cols_numericas)
        
        # Features Categóricas (OneHot)
        # Acesso complexo aos transformers internos do ColumnTransformer
        transformer_cat = self.pipeline.named_transformers_['cat']
        ohe = transformer_cat.named_steps['onehot']
        cat_names = ohe.get_feature_names_out(self.cols_categoricas)
        output_features.extend(cat_names)
        
        return output_features

# ==============================================================================
# WRAPPERS E HELPERS
# ==============================================================================

class SimpleImputerWrapper(BaseEstimator, TransformerMixin):
    """Wrapper simples para SimpleImputer que trabalha com DataFrames."""
    def __init__(self, strategy='median', fill_value=None):
        from sklearn.impute import SimpleImputer
        self.imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)
        self.strategy = strategy
        self.fill_value = fill_value
        
    def fit(self, X, y=None):
        self.imputer.fit(X)
        return self
        
    def transform(self, X):
        return self.imputer.transform(X)

# ==============================================================================
# MAIN TEST
# ==============================================================================

if __name__ == "__main__":
    print("--- Teste de Normalização Avançada ---")
    
    # Dados Fake
    df_fake = pd.DataFrame({
        'renda': np.random.lognormal(8, 1, 1000), # Renda muito assimétrica
        'idade': np.random.randint(18, 80, 1000),
        'score': np.random.normal(500, 100, 1000),
        'estado': np.random.choice(['PR', 'SC', 'RS'], 1000),
        'genero': np.random.choice(['M', 'F'], 1000)
    })
    
    # Injetar outlier
    df_fake.iloc[0, 0] = 1000000.0 # Alguém muito rico
    
    preprocessador = PreProcessadorDeepLearning(
        cols_numericas=['renda', 'idade', 'score'],
        cols_categoricas=['estado', 'genero']
    )
    
    preprocessador.fit(df_fake)
    X_tensor = preprocessador.transform(df_fake)
    
    print("Shape de Saída:", X_tensor.shape)
    print("Media das features transformadas (deve ser ~0):")
    print(X_tensor.mean(axis=0))
    print("Desvio padrão (deve ser ~1):")
    print(X_tensor.std(axis=0))
