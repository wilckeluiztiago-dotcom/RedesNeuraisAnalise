#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Visualização Gráfica Avançada
---------------------------------------
Este módulo é responsável por gerar todas as visualizações estáticas e interativas
do sistema de análise de crédito. Ele implementa uma arquitetura orientada a objetos
para plotagem, garantindo consistência visual (identidade visual) e flexibilidade.

Abrange:
1. Análise Exploratória de Dados (EDA): Histogramas, Boxplots, Correlações.
2. Avaliação de Modelos Classificadores: Curvas ROC, PR, KS, Ganho Cumulativo.
3. Análise de Estabilidade (PSI - Population Stability Index).
4. Interpretabilidade: SHAP Summary plots, Feature Importance.
5. Calibração de Probabilidades.
6. Análise de Séries Temporais Financeiras.

Inclui suporte a anotações automáticas, salvamento em alta resolução (DPI 300+)
e layouts complexos (grids).

Autor: Luiz Tiago Wilcke
"""

import os
import math
import logging
import itertools
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, brier_score_loss
)
from sklearn.calibration import calibration_curve

# Configuração de Logger
logger = logging.getLogger("AnaliseCreditoSul.Visualizacao")

# ==============================================================================
# CONFIGURAÇÃO DE ESTILO E TEMA
# ==============================================================================

class GerenciadorEstilo:
    """
    Gerencia o tema visual global dos gráficos (Cores, Fontes, Tamanhos).
    """
    CORES_SUL = {
        "azul_profundo": "#003366", # Cor principal (Profissionalismo)
        "verde_agro": "#006633",    # Referência ao Agro
        "vermelho_risco": "#CC0000",# Risco/Inadimplência
        "cinza_neutro": "#666666",
        "amarelo_alerta": "#FFCC00",
        "branco_fundo": "#FFFFFF",
        "preto_texto": "#333333"
    }

    @staticmethod
    def aplicar_tema_profissional():
        """Aplica configurações globais ao Matplotlib."""
        plt.style.use('seaborn-v0_8-whitegrid')
        
        # Fontes
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
        plt.rcParams['font.size'] = 11
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        
        # Cores e Linhas
        plt.rcParams['axes.prop_cycle'] = plt.cycler(
            color=[
                GerenciadorEstilo.CORES_SUL["azul_profundo"],
                GerenciadorEstilo.CORES_SUL["verde_agro"],
                GerenciadorEstilo.CORES_SUL["vermelho_risco"],
                GerenciadorEstilo.CORES_SUL["amarelo_alerta"]
            ]
        )
        plt.rcParams['lines.linewidth'] = 2.0
        plt.rcParams['axes.linewidth'] = 0.8
        plt.rcParams['grid.alpha'] = 0.6
        plt.rcParams['grid.linestyle'] = '--'
        
        # Figura
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['figure.dpi'] = 150
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['savefig.bbox'] = 'tight'
        
        logger.debug("Tema visual profissional aplicado.")

    @staticmethod
    def get_cmap_risco():
        """Retorna colormap divergente para mapas de calor de risco (Verde -> Vermelho)."""
        return sns.diverging_palette(145, 10, s=90, l=50, as_cmap=True)

# ==============================================================================
# CLASSE BASE DE PLOTAGEM
# ==============================================================================

class PlotadorBase:
    """Classe abstrata para padronizar plotadores específicos."""
    
    def __init__(self, output_dir: str = "graficos"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        self.estilo = GerenciadorEstilo()
        self.estilo.aplicar_tema_profissional()

    def salvar_figura(self, fig: plt.Figure, nome_arquivo: str):
        """Salva a figura em disco com tratamento de erros."""
        caminho_completo = os.path.join(self.output_dir, nome_arquivo)
        try:
            fig.savefig(caminho_completo, dpi=300)
            logger.info(f"Gráfico salvo: {caminho_completo}")
            plt.close(fig) # Liberar memória
        except Exception as e:
            logger.error(f"Erro ao salvar gráfico {nome_arquivo}: {e}")

    def criar_canvas(self, w: int = 10, h: int = 6) -> Tuple[plt.Figure, plt.Axes]:
        """Cria figura e eixos limpos."""
        return plt.subplots(figsize=(w, h))

# ==============================================================================
# PLOTADORES ESPECIALIZADOS
# ==============================================================================

class PlotadorAvaliacaoModelo(PlotadorBase):
    """Gera curvas clássicas de avaliação de classificadores binários."""
    
    def plotar_curva_roc(self, y_true: np.ndarray, y_proba: np.ndarray, nome_modelo: str = "Modelo"):
        """Plot da Curva ROC com cálculo de AUC."""
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = self.criar_canvas()
        
        ax.plot(fpr, tpr, label=f'{nome_modelo} (AUC = {roc_auc:.4f})', color=self.estilo.CORES_SUL["azul_profundo"])
        ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Aleatório')
        
        # Decoração
        ax.set_title('Curva ROC (Receiver Operating Characteristic)')
        ax.set_xlabel('Taxa de Falsos Positivos (FPR)')
        ax.set_ylabel('Taxa de Verdadeiros Positivos (TPR)')
        ax.legend(loc="lower right")
        ax.set_xlim([-0.01, 1.01])
        ax.set_ylim([-0.01, 1.01])
        ax.fill_between(fpr, tpr, alpha=0.1, color=self.estilo.CORES_SUL["azul_profundo"])
        
        self.salvar_figura(fig, f"roc_curve_{nome_modelo.lower().replace(' ', '_')}.png")

    def plotar_curva_ks(self, y_true: np.ndarray, y_proba: np.ndarray):
        """
        Plot do Kolmogorov-Smirnov.
        Mostra as cumulativas de Bons e Maus e o ponto de de máxima separação.
        """
        data = pd.DataFrame({'target': y_true, 'score': y_proba})
        
        # Separar distribuições
        bons = data[data['target'] == 0]['score']
        maus = data[data['target'] == 1]['score']
        
        # Calcular CDFs empíricas
        # Usando histograma cumulativo normalize=True
        bins = np.linspace(0, 1, 101)
        
        # Histograms
        hist_bons, _ = np.histogram(bons, bins=bins, density=False)
        hist_maus, _ = np.histogram(maus, bins=bins, density=False)
        
        cdf_bons = np.cumsum(hist_bons) / len(bons)
        cdf_maus = np.cumsum(hist_maus) / len(maus)
        
        # Ponto KS
        diferencas = np.abs(cdf_bons - cdf_maus)
        ks_idx = np.argmax(diferencas)
        ks_value = diferencas[ks_idx]
        ks_score_cut = bins[ks_idx]
        
        fig, ax = self.criar_canvas()
        
        # Plot Linhas
        # Ajuste de eixo X (pontos médios dos bins)
        x_axis = bins[1:] 
        
        ax.plot(x_axis, cdf_bons, label='Bons (Não-Default)', color=self.estilo.CORES_SUL["verde_agro"], linewidth=2)
        ax.plot(x_axis, cdf_maus, label='Maus (Default)', color=self.estilo.CORES_SUL["vermelho_risco"], linewidth=2)
        
        # Linha vertical do KS
        ax.vlines(ks_score_cut, cdf_bons[ks_idx], cdf_maus[ks_idx], 
                 colors='black', linestyles='--', label=f'KS = {ks_value*100:.1f}')
                 
        ax.set_title(f'Curva KS (Separação: {ks_value*100:.1f}%)')
        ax.set_xlabel('Probabilidade de Default (Score do Modelo)')
        ax.set_ylabel('Frequência Acumulada')
        ax.legend(loc='lower right')
        
        # Anotação
        ax.annotate(f'Maior Separação\nem score={ks_score_cut:.2f}', 
                   xy=(ks_score_cut, (cdf_bons[ks_idx] + cdf_maus[ks_idx])/2),
                   xytext=(ks_score_cut + 0.2, 0.5),
                   arrowprops=dict(facecolor='black', shrink=0.05))
                   
        self.salvar_figura(fig, "ks_curve.png")

    def plotar_matriz_confusao(self, y_true: np.ndarray, y_pred_class: np.ndarray, normalize: bool = True):
        """Matriz de Confusão com anotações de percentual e quantidade."""
        cm = confusion_matrix(y_true, y_pred_class)
        if normalize:
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.1%'
        else:
            cm_norm = cm
            fmt = 'd'
            
        fig, ax = self.criar_canvas(8, 7)
        sns.heatmap(cm_norm, annot=True, fmt=fmt, cmap='Blues', ax=ax, 
                   xticklabels=['Bom', 'Mau'], yticklabels=['Bom', 'Mau'],
                   annot_kws={"size": 14, "weight": "bold"})
                   
        ax.set_title('Matriz de Confusão')
        ax.set_xlabel('Predito')
        ax.set_ylabel('Real')
        
        self.salvar_figura(fig, "confusion_matrix.png")

    def plotar_densidade_scores(self, y_true: np.ndarray, y_proba: np.ndarray):
        """
        Histograma/KDE comparativo das distribuições de score para classes 0 e 1.
        Permite visualizar a sobreposição (zona cinzenta) das classes.
        """
        fig, ax = self.criar_canvas()
        
        sns.kdeplot(y_proba[y_true == 0], shade=True, color=self.estilo.CORES_SUL["verde_agro"], label='Bons', ax=ax)
        sns.kdeplot(y_proba[y_true == 1], shade=True, color=self.estilo.CORES_SUL["vermelho_risco"], label='Maus', ax=ax)
        
        ax.set_title('Distribuição de Densidade dos Scores')
        ax.set_xlabel('Probabilidade de Default')
        ax.set_ylabel('Densidade')
        ax.legend()
        
        # Marcar thresholds
        ax.axvline(0.5, color='gray', linestyle=':', alpha=0.5)
        
        self.salvar_figura(fig, "score_distribution_kde.png")

    def plotar_curva_calibracao(self, y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10):
        """
        Reliability Curve (Curva de Calibração).
        Compara a probabilidade média predita vs a fração real de positivos em cada bin.
        Idealmente deve seguir a diagonal y=x.
        """
        frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)
        brier = brier_score_loss(y_true, y_proba)
        
        fig, ax = self.criar_canvas()
        ax.plot([0, 1], [0, 1], "k:", label="Perfeitamente Calibrado")
        ax.plot(mean_pred, frac_pos, "s-", label=f"Modelo (Brier={brier:.4f})", color=self.estilo.CORES_SUL["azul_profundo"])
        
        ax.set_ylabel("Fração de Positivos (Real)")
        ax.set_xlabel("Média da Probabilidade Predita")
        ax.set_title("Curva de Calibração (Reliability Curve)")
        ax.legend(loc="lower right")
        
        self.salvar_figura(fig, "calibracao_curve.png")

class PlotadorAnaliseExploratoria(PlotadorBase):
    """Focado em entender os dados brutos e features."""
    
    def plotar_correlacao(self, df: pd.DataFrame, colunas: List[str] = None):
        """Heatmap de correlação (Pearson)."""
        if colunas:
            df_plot = df[colunas]
        else:
            df_plot = df.select_dtypes(include=[np.number])
            
        corr = df_plot.corr()
        
        # Mascara para o triangulo superior (redundante)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        fig, ax = self.criar_canvas(12, 10)
        sns.heatmap(corr, mask=mask, cmap=self.estilo.get_cmap_risco(), vmax=.3, center=0,
                    square=True, linewidths=.5, cbar_kws={"shrink": .5}, annot=True, fmt=".2f", ax=ax,
                    annot_kws={"size": 8})
                    
        ax.set_title('Matriz de Correlação de Features')
        self.salvar_figura(fig, "feature_correlation.png")

    def plotar_distribuicao_feature_por_target(self, df: pd.DataFrame, feature: str, target: str):
        """
        Boxplot ou Violinplot de uma variável numérica quebrada pelo target.
        Útil para ver poder discriminante visualmente.
        """
        fig, ax = self.criar_canvas()
        
        sns.boxplot(x=target, y=feature, data=df, palette=[self.estilo.CORES_SUL["verde_agro"], self.estilo.CORES_SUL["vermelho_risco"]], ax=ax)
        
        ax.set_title(f'Distribuição de {feature} por Classe')
        self.salvar_figura(fig, f"boxplot_{feature}.png")

    def plotar_analise_bivariada_categorica(self, df: pd.DataFrame, feature: str, target: str):
        """
        Gráfico de barras empilhado normalizado (100%) para ver Bad Rate por categoria.
        """
        crosstab = pd.crosstab(df[feature], df[target], normalize='index')
        
        fig, ax = self.criar_canvas()
        
        crosstab.plot(kind='bar', stacked=True, color=[self.estilo.CORES_SUL["verde_agro"], self.estilo.CORES_SUL["vermelho_risco"]], ax=ax)
        
        ax.set_title(f'Bad Rate por Categoria: {feature}')
        ax.set_ylabel('Proporção')
        ax.legend(title='Inadimplente', loc='upper right')
        
        # Ajustar labels X
        plt.xticks(rotation=45, ha='right')
        
        self.salvar_figura(fig, f"bivariada_{feature}.png")

class PlotadorEstabilidade(PlotadorBase):
    """
    Monitoramento de Data Drift e Estabilidade do Modelo.
    PSI (Population Stability Index).
    """
    
    def calcular_psi(self, expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> Tuple[float, pd.DataFrame]:
        """Calcula o PSI entre duas distribuições (Treino vs Produção)."""
        
        # Definir breakpoints baseados no expected
        breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
        # Ajustar extremos para incluir min/max
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        
        # Contagem
        exp_counts, _ = np.histogram(expected, bins=breakpoints)
        act_counts, _ = np.histogram(actual, bins=breakpoints)
        
        # Proporções (evitar div por zero)
        def scale(arr):
            s = sum(arr)
            return np.array([(x + 0.001) / s for x in arr]) # Add smoothing epsilon
            
        exp_percents = scale(exp_counts)
        act_percents = scale(act_counts)
        
        # PSI por bucket
        psi_bucket = (act_percents - exp_percents) * np.log(act_percents / exp_percents)
        psi_total = np.sum(psi_bucket)
        
        # DF detalhado
        df_psi = pd.DataFrame({
            'Bucket_Min': breakpoints[:-1],
            'Bucket_Max': breakpoints[1:],
            'Esperado_Pct': exp_percents,
            'Atual_Pct': act_percents,
            'PSI_Parcial': psi_bucket
        })
        
        return psi_total, df_psi

    def plotar_psi_grafico(self, expected: np.ndarray, actual: np.ndarray, nome_feature: str):
        """Visualização de Barras comparando as distribuições."""
        psi_val, df_psi = self.calcular_psi(expected, actual)
        
        fig, ax = self.criar_canvas()
        
        indices = np.arange(len(df_psi))
        width = 0.35
        
        # Barras duplas
        ax.bar(indices - width/2, df_psi['Esperado_Pct'], width, label='Referência (Treino)', color='lightgray')
        ax.bar(indices + width/2, df_psi['Atual_Pct'], width, label='Atual (Prod)', color=self.estilo.CORES_SUL["azul_profundo"])
        
        ax.set_title(f'Estabilidade (PSI) - {nome_feature}\nPSI Total = {psi_val:.4f}')
        ax.set_xlabel('Faixas de Valor')
        ax.set_ylabel('Percentual da População')
        ax.legend()
        
        # Categorizar o PSI
        status = "ESTÁVEL"
        cor_status = "green"
        if psi_val > 0.1: 
            status = "ATENÇÃO"
            cor_status = "orange"
        if psi_val > 0.25: 
            status = "INSTÁVEL (DRIFT)"
            cor_status = "red"
            
        ax.text(0.5, 0.9, f"Status: {status}", transform=ax.transAxes, 
                ha='center', fontsize=12, fontweight='bold', color=cor_status,
                bbox=dict(facecolor='white', alpha=0.8))
        
        self.salvar_figura(fig, f"psi_{nome_feature}.png")

class PlotadorSerieTemporalFinanceira(PlotadorBase):
    """Visualizações para dados temporais (Inadimplência ao longo do tempo)."""
    
    def plotar_safra_inadimplencia(self, df: pd.DataFrame, col_data: str, col_target: str):
        """
        Gráfico de linha mostrando a taxa de inadimplência (Bad Rate) por mês de safra.
        """
        df[col_data] = pd.to_datetime(df[col_data])
        df['safra_mes'] = df[col_data].dt.to_period('M')
        
        agg = df.groupby('safra_mes')[col_target].mean()
        
        fig, ax = self.criar_canvas(12, 6)
        
        # Plot
        x_vals = agg.index.astype(str)
        y_vals = agg.values * 100
        
        ax.plot(x_vals, y_vals, marker='o', linestyle='-', color=self.estilo.CORES_SUL["vermelho_risco"])
        
        ax.set_title('Evolução da Inadimplência por Safra')
        ax.set_ylabel('Bad Rate (%)')
        ax.set_xlabel('Mês de Referência')
        
        # Formatar X axis para nao ficar poluido
        if len(x_vals) > 10:
            plt.xticks(rotation=45)
            # Mostrar apenas cada N labels
            for i, label in enumerate(ax.xaxis.get_ticklabels()):
                if i % 2 != 0:
                    label.set_visible(False)
        
        self.salvar_figura(fig, "safra_bad_rate.png")

# ==============================================================================
# MAIN TEST
# ==============================================================================

if __name__ == "__main__":
    print("--- Teste Módulo de Visualização ---")
    
    # Gerar dados falsos
    np.random.seed(42)
    N = 2000
    y_true = np.random.randint(0, 2, N)
    # Modelo razoavel: Probabilidade correlacionada com target + ruido
    y_proba = np.clip(y_true * 0.6 + np.random.beta(2, 2, N) * 0.4, 0, 1)
    
    # Dados Tabulares Falsos
    df = pd.DataFrame({
        'target': y_true,
        'score': y_proba,
        'renda': np.random.lognormal(8, 0.5, N),
        'idade': np.random.randint(18, 70, N),
        'estado': np.random.choice(['PR', 'SC', 'RS'], N),
        'data_ref': pd.date_range(start='2024-01-01', periods=N, freq='H') # Bagunça temporal
    })
    
    # Instanciar Plotadores
    plot_eval = PlotadorAvaliacaoModelo("graficos_teste")
    plot_eda = PlotadorAnaliseExploratoria("graficos_teste")
    plot_stab = PlotadorEstabilidade("graficos_teste")
    plot_ts = PlotadorSerieTemporalFinanceira("graficos_teste")
    
    # 1. Avaliação
    print("Gerando Curva ROC...")
    plot_eval.plotar_curva_roc(y_true, y_proba)
    print("Gerando KS...")
    plot_eval.plotar_curva_ks(y_true, y_proba)
    print("Gerando Densidades...")
    plot_eval.plotar_densidade_scores(y_true, y_proba)
    print("Gerando Calibração...")
    plot_eval.plotar_curva_calibracao(y_true, y_proba)
    print("Gerando Matriz Confusão...")
    plot_eval.plotar_matriz_confusao(y_true, (y_proba > 0.5).astype(int))
    
    # 2. EDA
    print("Gerando EDA Renda...")
    plot_eda.plotar_distribuicao_feature_por_target(df, 'renda', 'target')
    print("Gerando EDA Estado...")
    plot_eda.plotar_analise_bivariada_categorica(df, 'estado', 'target')
    print("Gerando Correlação...")
    plot_eda.plotar_correlacao(df)
    
    # 3. Estabilidade (Simulando Drift)
    print("Gerando PSI...")
    # "Prod" tem scores levemente maiores
    y_proba_prod = np.clip(y_proba + 0.1, 0, 1) 
    plot_stab.plotar_psi_grafico(y_proba, y_proba_prod, "Score Modelo")
    
    # 4. Temporal
    print("Gerando Plot Temporal...")
    plot_ts.plotar_safra_inadimplencia(df, 'data_ref', 'target')
    
    print("Todos os testes concluídos.")
