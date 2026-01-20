#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Engenharia de Features - Região Sul
---------------------------------------------
Este módulo é o coração da inteligência de domínio do sistema. Ele cria variáveis
derivadas (features) que capturam nuances da economia, geografia e comportamento
da região Sul do Brasil.

Features criadas incluem:
- Clusters Geo-Econômicos (e.g., Zona da Soja, Vale do Itajaí).
- Indicadores de Resiliência Climática (Impacto de secas/geadas no score).
- Sazonalidade de Renda (Safra vs Entressafra).
- Interações complexas (Renda x Idade x Localização).

Autor: Luiz Tiago Wilcke
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures

# Configuração Logger
logger = logging.getLogger("AnaliseCreditoSul.FeatureEng")

# ==============================================================================
# MAPAS DE DOMÍNIO ECONÔMICO (HARDCODED KNOWLEDGE)
# ==============================================================================

# Definição de micro-regiões econômicas baseadas em cidades chave
ZONAS_ECONOMICAS = {
    "AGRONEGOCIO_GRAOS": ["Cascavel", "Maringá", "Passo Fundo", "Santa Maria", "Chapecó", "Guarapuava"],
    "INDUSTRIA_METALMECANICA": ["Caxias do Sul", "Joinville", "Jaraguá do Sul", "Curitiba", "São José dos Pinhais"],
    "TECNOLOGIA_SERVICOS": ["Florianópolis", "Curitiba", "Porto Alegre", "Londrina"],
    "TURISMO_LITORAL": ["Balneário Camboriú", "Florianópolis", "Itajaí", "Paranaguá", "Rio Grande"],
    "CALCADISTA_TEXTIL": ["Novo Hamburgo", "Blumenau", "Brusque", "Franca"] # Franca é SP, mas mantendo padrão
}

# Risco Base por Setor (1.0 = Neutro, >1.0 = Mais Risco, <1.0 = Menos Risco)
# Baseado em volatilidade econômica histórica
RISCO_SETORIAL_BASE = {
    "Agronegócio": 0.8,     # Geralmente robusto no Sul (Dólar alto ajuda)
    "Indústria": 1.1,       # Sensível a crises
    "Comércio": 1.2,        # Muito volátil
    "Serviços": 1.0,
    "Tecnologia": 0.7,      # Crescimento alto
    "Funcionalismo": 0.5    # Renda estável
}

# ==============================================================================
# TRANSFORMADORES DE FEATURES
# ==============================================================================

class EngenhariaFeaturesGeoEconomicas(BaseEstimator, TransformerMixin):
    """Adiciona features baseadas na localização e economia local."""
    
    def fit(self, X, y=None):
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Espera um DataFrame com colunas: 'cidade', 'estado', 'profissao_setor'.
        """
        logger.info("Aplicando engenharia de features geo-econômicas...")
        df = X.copy()
        
        # 1. Feature: Zona Econômica Preferencial
        # Verifica se a cidade do cliente pertence a algum cluster forte
        def identificar_zona(cidade):
            for zona, cidades in ZONAS_ECONOMICAS.items():
                if cidade in cidades:
                    return zona
            return "OUTROS_MISTOS"
            
        df['zona_economica'] = df['cidade'].apply(identificar_zona)
        
        # 2. Feature: Indice de Resiliência do Setor (Ordinal)
        # Mapeia o setor para o risco base
        def maper_risco(setor):
            for key, val in RISCO_SETORIAL_BASE.items():
                if key in str(setor):
                    return val
            return 1.0 # Default
            
        df['indice_risco_setorial'] = df['profissao_setor'].apply(maper_risco)
        
        # 3. Feature: Interação Renda Ajustada pelo Custo de Vida (Proxy por Estado)
        # SC costuma ter custo de vida mais alto no litoral
        custo_vida_map = {"SC": 1.15, "PR": 1.05, "RS": 1.00}
        df['fator_custo_vida'] = df['estado'].map(custo_vida_map).fillna(1.0)
        df['poder_compra_real'] = df['renda_declarada'] / df['fator_custo_vida']
        
        return df

class EngenhariaFeaturesComportamentais(BaseEstimator, TransformerMixin):
    """Cria features baseadas no comportamento financeiro histórico."""
    
    def fit(self, X, y=None):
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        logger.info("Aplicando engenharia de features comportamentais...")
        df = X.copy()
        
        # 1. Razão de Comprometimento de Renda (DTI - Debt to Income)
        # Evita divisão por zero
        df['dti_ratio'] = df['divida_total'] / (df['renda_declarada'] + 1.0)
        
        # 2. Score Relativo à Idade
        # Um jovem com score 600 é excelente, um idoso com 600 é médio.
        # Normalizamos o score pela idade.
        df['score_age_adjusted'] = df['score_bureaus'] / np.log1p(df['idade'])
        
        # 3. Flag de Superendividamento (Regra de Negócio)
        # Se DTI > 15 ou (Renda < 2000 e DTI > 5)
        df['flag_superendividado'] = ((df['dti_ratio'] > 15) | 
                                     ((df['renda_declarada'] < 2000) & (df['dti_ratio'] > 5))).astype(int)
                                     
        # 4. Estabilidade no emprego (Proxy pelo tempo de relacionamento)
        # Assumindo correlação, mas criando faixas (binning)
        bins = [-1, 6, 12, 60, 120, 999]
        labels = [0, 1, 2, 3, 4] # 0 = Muito recente, 4 = Muito estável
        df['faixa_estabilidade'] = pd.cut(df['tempo_relacionamento_meses'], bins=bins, labels=labels).astype(int)
        
        return df

class GeradorFeaturesPolinomiais(BaseEstimator, TransformerMixin):
    """Gera interações matemáticas puras entre features numéricas chave."""
    
    def __init__(self, degree: int = 2):
        self.degree = degree
        self.poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=True)
        self.cols_interacao = ['renda_declarada', 'idade', 'score_bureaus']
        
    def fit(self, X, y=None):
        logger.info(f"Ajustando features polinomiais (grau {self.degree}) para {self.cols_interacao}")
        if isinstance(X, pd.DataFrame):
            self.poly.fit(X[self.cols_interacao])
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        logger.info("Gerando interações polinomiais...")
        df = X.copy()
        
        poly_features = self.poly.transform(df[self.cols_interacao])
        feature_names = self.poly.get_feature_names_out(self.cols_interacao)
        
        # Adicionar ao DF
        df_poly = pd.DataFrame(poly_features, columns=feature_names, index=df.index)
        
        # Concatenar (evitando duplicatas das colunas originais que o PolyFeatures pode gerar se include_bias=True)
        # Como interaction_only=True, ele gera A*B, A*C, B*C.
        df_final = pd.concat([df, df_poly], axis=1)
        
        return df_final

class PipelineFeatureEngineeringSul(BaseEstimator, TransformerMixin):
    """
    Pipeline mestre que orquestra todas as transformações de engenharia de features.
    """
    
    def __init__(self):
        self.geo_eng = EngenhariaFeaturesGeoEconomicas()
        self.comp_eng = EngenhariaFeaturesComportamentais()
        self.poly_eng = GeradorFeaturesPolinomiais()
        
    def fit(self, X, y=None):
        self.geo_eng.fit(X)
        self.comp_eng.fit(X)
        # Para o poly, precisamos transformar antes para garantir que as colunas existam?
        # Não, o poly usa colunas originais.
        self.poly_eng.fit(X)
        return self
        
    def transform(self, X):
        X_step1 = self.geo_eng.transform(X)
        X_step2 = self.comp_eng.transform(X_step1)
        X_final = self.poly_eng.transform(X_step2)
        
        # Limpeza final: Tratar Infinitos e NaNs gerados
        X_final.replace([np.inf, -np.inf], np.nan, inplace=True)
        X_final.fillna(0, inplace=True)
        
        return X_final

# ==============================================================================
# FUNÇÕES DE APOIO (AGROCLIMÁTICAS MOCKADAS)
# ==============================================================================

def calcular_risco_climatico_safra(cidade: str, mes_referencia: int) -> float:
    """
    Retorna um fator de risco (0.0 a 1.0) baseado em dados climáticos da região.
    Simula impacto de La Niña no Sul (Seca no RS/Oeste SC/PR).
    """
    risco = 0.0
    
    # Cidades do Oeste e Campanha Gaúcha sofrem mais com seca
    cidades_risco_seca = ["Cascavel", "Chapecó", "Santa Maria", "Passo Fundo"]
    
    if cidade in cidades_risco_seca:
        # Verão (Dez-Mar) é crítico para soja
        if mes_referencia in [12, 1, 2, 3]:
            risco += 0.4 # Alto risco de quebra de safra
            
    # Cidades do litoral sofrem com ciclones/chuvas
    cidades_risco_chuva = ["Itajaí", "Joinville", "Paranaguá"]
    
    if cidade in cidades_risco_chuva:
        # Primavera/Verão
        if mes_referencia in [9, 10, 11, 12, 1, 2]:
            risco += 0.3
            
    return risco

# ==============================================================================
# MAIN TEST
# ==============================================================================

if __name__ == "__main__":
    print("--- Teste de Engenharia de Features ---")
    
    # Criar um DF mock simples
    df_mock = pd.DataFrame([
        {"cidade": "Cascavel", "estado": "PR", "profissao_setor": "Agronegócio", "renda_declarada": 15000, "idade": 45, "score_bureaus": 800, "divida_total": 5000, "tempo_relacionamento_meses": 60},
        {"cidade": "Curitiba", "estado": "PR", "profissao_setor": "Tecnologia", "renda_declarada": 8000, "idade": 25, "score_bureaus": 650, "divida_total": 1000, "tempo_relacionamento_meses": 12},
        {"cidade": "Porto Alegre", "estado": "RS", "profissao_setor": "Serviços", "renda_declarada": 2500, "idade": 30, "score_bureaus": 400, "divida_total": 50000, "tempo_relacionamento_meses": 5}
    ])
    
    print("DF Original:")
    print(df_mock[['cidade', 'renda_declarada']].head())
    
    pipeline = PipelineFeatureEngineeringSul()
    df_transformed = pipeline.fit_transform(df_mock)
    
    print("\nDF Transformado (Novas Colunas):")
    cols_novas = ['zona_economica', 'poder_compra_real', 'dti_ratio', 'flag_superendividado', 'renda_declarada idade']
    print(df_transformed[cols_novas].head())
    
    print("\nTeste Risco Climático (Cascavel em Janeiro):")
    print(calcular_risco_climatico_safra("Cascavel", 1))
