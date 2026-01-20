#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Métricas de Negócio e Risco
-------------------------------------
Calcula métricas padronizadas do mercado financeiro para avaliação de modelos de crédito.
Não se limita a Acurácia/AUC, mas foca em separar bons de maus pagadores e estimar
o impacto financeiro.

Métricas:
- Kolmogorov-Smirnov (KS): Máxima separação entre cumulativas de Bons e Maus.
- Coeficiente de Gini: Normalização do AUC (2*AUC - 1).
- Matriz de Confusão Financeira: Convertendo erros em Reais (R$).
- Expectativa de Perda (Expected Loss).

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Union
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from scipy.stats import ks_2samp

class CalculadoraMetricasCredito:
    """
    Classe utilitária para cálculo de métricas de risco.
    """
    
    @staticmethod
    def calcular_ks(y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """
        Calcula a estatística KS (Kolmogorov-Smirnov).
        KS = max(|CDF_bons - CDF_maus|)
        Um KS > 40 é considerado excelente para crédito.
        """
        # Separar scores de bons (0) e maus (1)
        # Assumindo y_true 0=Bom, 1=Mau (ou vice versa, KS é simétrico)
        scores_bons = y_proba[y_true == 0]
        scores_maus = y_proba[y_true == 1]
        
        if len(scores_bons) == 0 or len(scores_maus) == 0:
            return 0.0
            
        ks_statistic, _ = ks_2samp(scores_bons, scores_maus)
        return ks_statistic * 100.0 # Retorna em escala 0-100

    @staticmethod
    def calcular_gini(y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """
        Calcula o Coeficiente de Gini.
        Gini = 2 * AUC - 1
        """
        try:
            auc = roc_auc_score(y_true, y_proba)
            gini = (2 * auc) - 1
            return gini * 100.0 # Escala 0-100
        except ValueError:
            return 0.0

    @staticmethod
    def tabela_eficiencia_corte(y_true: np.ndarray, y_proba: np.ndarray, bins: int = 10) -> pd.DataFrame:
        """
        Gera uma tabela de eficiência por faixa de score (decis).
        Mostra taxa de maus (Bad Rate) por faixa.
        """
        df = pd.DataFrame({'target': y_true, 'score': y_proba})
        
        # Criar faixas (qcut tenta tamanhos iguais)
        df['faixa'] = pd.qcut(df['score'], q=bins, duplicates='drop')
        
        # Agrupar
        agg = df.groupby('faixa').agg({
            'target': ['count', 'sum', 'mean'],
            'score': ['min', 'max']
        })
        
        # Flatten MultiIndex
        agg.columns = ['Qtd_Clientes', 'Qtd_Maus', 'Bad_Rate', 'Score_Min', 'Score_Max']
        agg['Qtd_Bons'] = agg['Qtd_Clientes'] - agg['Qtd_Maus']
        
        # Ordenar (maior score -> menor risco geralmente, depende da orientação)
        # Aqui, assumindo score = probabilidade de default (quanto maior, pior)
        # Então a maior Bad Rate deve estar no topo.
        agg = agg.sort_index(ascending=False)
        
        # Cumulativos para KS manual
        agg['Cum_Bons'] = agg['Qtd_Bons'].cumsum() / agg['Qtd_Bons'].sum()
        agg['Cum_Maus'] = agg['Qtd_Maus'].cumsum() / agg['Qtd_Maus'].sum()
        agg['KS_Faixa'] = (agg['Cum_Maus'] - agg['Cum_Bons']).abs() * 100
        
        return agg

    @staticmethod
    def calcular_roi_estimado(
        y_true: np.ndarray, 
        y_proba: np.ndarray, 
        limiar_corte: float,
        ticket_medio: float = 5000.0,
        taxa_juros: float = 0.05, # 5% ao mês/período
        perda_inadimplencia: float = 0.70 # Recupera 30%
    ) -> Dict[str, float]:
        """
        Simula o resultado financeiro de uma política de corte.
        
        Se prob_default < limiar -> APROVA.
        """
        # Decisão
        # Se proba é propensão a default, aprovamos quem tem proba < limiar
        aprovados_mask = y_proba < limiar_corte
        
        n_aprovados = np.sum(aprovados_mask)
        if n_aprovados == 0:
            return {"ROI": 0.0, "Lucro": 0.0}
            
        # Desses aprovados, quem pagou e quem não pagou?
        # y_true = 1 (Mau/Inadimplente), 0 (Bom/Pagador)
        aprovados_maus = y_true[aprovados_mask] == 1
        n_maus_aprovados = np.sum(aprovados_maus)
        n_bons_aprovados = n_aprovados - n_maus_aprovados
        
        # Cálculo Financeiro
        # Bons pagam juros sobre o principal
        receita_juros = n_bons_aprovados * ticket_medio * taxa_juros
        
        # Maus dão prejuízo de (1 - recuperação) * principal
        perda_principal = n_maus_aprovados * ticket_medio * perda_inadimplencia
        
        lucro_liquido = receita_juros - perda_principal
        investimento_total = n_aprovados * ticket_medio 
        
        roi = (lucro_liquido / investimento_total) * 100.0
        
        return {
            "Lucro_Total": lucro_liquido,
            "ROI_Percent": roi,
            "Vol_Aprovado": n_aprovados,
            "Taxa_Aprovacao": (n_aprovados / len(y_true)) * 100,
            "Bad_Rate_Portfolio": (n_maus_aprovados / n_aprovados) * 100
        }

    @staticmethod
    def relatorio_completo(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        """Retorna um dicionário com todas as métricas principais."""
        if len(np.unique(y_true)) < 2:
            return {"Erro": "Apenas uma classe presente nos dados"}
            
        ks = CalculadoraMetricasCredito.calcular_ks(y_true, y_proba)
        gini = CalculadoraMetricasCredito.calcular_gini(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        return {
            "AUC": auc,
            "Gini": gini,
            "KS": ks
        }

if __name__ == "__main__":
    print("--- Teste Métricas de Negócio ---")
    
    # Simulação Perfeita vs Aleatória
    N = 1000
    y_real = np.random.randint(0, 2, N)
    
    # Modelo Aleatório
    y_rand = np.random.rand(N)
    res_rand = CalculadoraMetricasCredito.relatorio_completo(y_real, y_rand)
    print("Aleatório:", res_rand)
    
    # Modelo Bom (Adiciona ruído ao target)
    y_bom = y_real * 0.8 + np.random.rand(N) * 0.2
    # Normalizar para 0-1
    y_bom = (y_bom - y_bom.min()) / (y_bom.max() - y_bom.min())
    
    res_bom = CalculadoraMetricasCredito.relatorio_completo(y_real, y_bom)
    print("Bom Modelo:", res_bom)
    
    # Teste ROI
    roi = CalculadoraMetricasCredito.calcular_roi_estimado(y_real, y_bom, limiar_corte=0.5)
    print("ROI Estimado:", roi)
