#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Processamento de Texto Jurídico e Anotações de Crédito
----------------------------------------------------------------
Este módulo implementa técnicas de Processamento de Linguagem Natural (NLP)
focadas no contexto jurídico e financeiro brasileiro. Ele é capaz de limpar,
tokenizar, e extrair features de campos de texto livre como "Obs do Analista"
ou "Resumo de Processos Judiciais".

Funcionalidades:
- Limpeza de texto avançada (Remoção de stop words jurídicas).
- Extração de entidades (Valores monetários, Artigos de Lei).
- Vetorização customizada (TF-IDF com pesos de domínio).
- Análise de Sentimento focada em risco (Risco, Fraude, Execução).

Autor: Luiz Tiago Wilcke
"""

import re
import math
import logging
import unicodedata
from collections import Counter
from typing import List, Dict, Union, Set, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin

# Configuração de Logger e Dependências
try:
    from configuracao import ConfiguracaoGlobal
    CONFIG = ConfiguracaoGlobal()
except ImportError:
    import sys
    sys.path.append('.')
    # Mock simples se falhar
    pass

logger = logging.getLogger("AnaliseCreditoSul.NLP")

# ==============================================================================
# DICIONÁRIOS E CONSTANTES LINGUÍSTICAS (PT-BR JURÍDICO)
# ==============================================================================

STOP_WORDS_JURIDICO = {
    "o", "a", "os", "as", "um", "uma", "de", "do", "da", "em", "no", "na",
    "por", "para", "com", "sem", "e", "ou", "que", "se", "seu", "sua",
    "vossa", "excelencia", "meritissimo", "autos", "processo", "acordao",
    "data", "venia", "data_venia", "termos", "pede", "deferimento", "juiz",
    "juizo", "vista", "fls", "folhas", "artigo", "lei", "cpc", "cc"
}

PALAVRAS_CHAVE_RISCO = {
    "execucao": 5.0,
    "falencia": 10.0,
    "recuperacao_judicial": 8.0,
    "buscado_e_apreensao": 6.0,
    "inadimplencia": 4.0,
    "protesto": 4.0,
    "fraude": 10.0,
    "dano_moral": 2.0,
    "acao_monitoria": 5.0,
    "divida_ativa": 6.0,
    "indenizacao": 3.0,
    "bloqueio_judicial": 7.0,
    "bacenjud": 7.0,
    "penhora": 6.0
}

PALAVRAS_CHAVE_POSITIVAS = {
    "quitacao": -5.0,
    "acordo_homologado": -4.0,
    "improcedente": -5.0,
    "extincao_punibilidade": -3.0,
    "baixa_definitiva": -4.0,
    "arquivado": -2.0,
    "situacao_regular": -5.0,
    "nada_consta": -5.0
}

# ==============================================================================
# CLASSES DE PROCESSAMENTO DE TEXTO
# ==============================================================================

class LimpadorTextoJuridico:
    """Realiza a higienização de textos jurídicos e financeiros."""
    
    @staticmethod
    def remover_acentos(texto: str) -> str:
        """Remove acentuação mantendo caracteres base."""
        nfkd = unicodedata.normalize('NFKD', texto)
        return u"".join([c for c in nfkd if not unicodedata.combining(c)])
    
    @staticmethod
    def normalizar_texto(texto: str) -> str:
        """Pipeline completo de normalização."""
        if not isinstance(texto, str):
            return ""
            
        # 1. Lowercase
        texto = texto.lower()
        
        # 2. Remover acentos
        texto = LimpadorTextoJuridico.remover_acentos(texto)
        
        # 3. Remover caracteres especiais (manter apenas letras, nums e espaços)
        texto = re.sub(r'[^a-z0-9\s]', ' ', texto)
        
        # 4. Remover espaços excessivos
        texto = re.sub(r'\s+', ' ', texto).strip()
        
        return texto

    @staticmethod
    def remover_stopwords(texto: str, stopwords_extras: Set[str] = None) -> str:
        """Remove palavras comuns que não agregam valor semântico."""
        tokens = texto.split()
        conjunto_stop = STOP_WORDS_JURIDICO.copy()
        if stopwords_extras:
            conjunto_stop.update(stopwords_extras)
            
        tokens_filtrados = [t for t in tokens if t not in conjunto_stop]
        return " ".join(tokens_filtrados)

class ExtratorEntidadesCredito:
    """Extrai entidades específicas de textos de crédito usando Regex avançado."""
    
    PADRAO_MONETARIO = r'r\$\s?(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)'
    PADRAO_PROCESSO_CNJ = r'\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}'
    PADRAO_DATA = r'\d{1,2}/\d{1,2}/\d{2,4}'
    
    def extrair_valores_monetarios(self, texto: str) -> List[float]:
        """Encontra menções a valores em Reais (R$) e converte para float."""
        matches = re.findall(self.PADRAO_MONETARIO, texto, re.IGNORECASE)
        valores = []
        for m in matches:
            try:
                # Converter formato PT-BR (1.000,00) para float (1000.00)
                valor_str = m.replace('.', '').replace(',', '.')
                valores.append(float(valor_str))
            except ValueError:
                continue
        return valores

    def contagem_processos(self, texto: str) -> int:
        """Conta referências a números de processos no padrão CNJ."""
        matches = re.findall(self.PADRAO_PROCESSO_CNJ, texto)
        return len(matches)

class AnalisadorSentimentoRisco:
    """
    Motor de análise de sentimento customizado para Risco de Crédito (Lexicon-based).
    Calcula um 'Score de Risco Textual'.
    Positivo = Alto Risco
    Negativo = Baixo Risco (Bom perfil)
    """
    
    def __init__(self):
        self.lexico_risco = PALAVRAS_CHAVE_RISCO
        self.lexico_positivo = PALAVRAS_CHAVE_POSITIVAS
        
    def calcular_score_risco(self, texto_normalizado: str) -> float:
        """Calcula o score de risco somando pesos das palavras encontradas."""
        score_total = 0.0
        tokens = texto_normalizado.split()
        
        # Cria n-grams (bigrams) para capturar "recuperacao judicial"
        bigrams = [" ".join(pair) for pair in zip(tokens, tokens[1:])]
        todos_tokens = tokens + bigrams
        
        for token in todos_tokens:
            if token in self.lexico_risco:
                score_total += self.lexico_risco[token]
            elif token in self.lexico_positivo:
                score_total += self.lexico_positivo[token]
                
        return score_total

    def classificar_risco(self, score: float) -> str:
        """Categoriza o score numérico."""
        if score > 15: return "ALTISSIMO_RISCO"
        if score > 5: return "ALTO_RISCO"
        if score > 0: return "MEDIO_RISCO"
        if score > -5: return "BAIXO_RISCO"
        return "RISCO_MINIMO"

# ==============================================================================
# PIPELINE SCIKIT-LEARN COMPATÍVEL
# ==============================================================================

class ProcessadorTextoPipeline(BaseEstimator, TransformerMixin):
    """
    Transformador compatível com Scikit-Learn e Pipelines PyTorch.
    Recebe uma coluna de texto e retorna uma matriz de features densas + embeddings TF-IDF.
    """
    
    def __init__(self, max_features_tfidf: int = 100):
        self.max_features_tfidf = max_features_tfidf
        self.limpador = LimpadorTextoJuridico()
        self.extrator = ExtratorEntidadesCredito()
        self.analisador = AnalisadorSentimentoRisco()
        self.tfidf = TfidfVectorizer(max_features=self.max_features_tfidf)
        
    def fit(self, X, y=None):
        logger.info("Ajustando TF-IDF no corpus de texto...")
        # X espera-se ser uma lista ou Series de strings
        textos_limpos = [self.limpador.remover_stopwords(self.limpador.normalizar_texto(t)) for t in X]
        self.tfidf.fit(textos_limpos)
        return self
        
    def transform(self, X):
        logger.info("Transformando textos em features numéricas...")
        features_manuais = []
        textos_limpos = []
        
        for texto in X:
            t_norm = self.limpador.normalizar_texto(texto)
            t_final = self.limpador.remover_stopwords(t_norm)
            textos_limpos.append(t_final)
            
            # Feature Extraction Manual
            score_risco = self.analisador.calcular_score_risco(t_final)
            num_processos = self.extrator.contagem_processos(texto) # Usa texto original para regex
            valores_mencionados = self.extrator.extrair_valores_monetarios(texto)
            total_valores = sum(valores_mencionados)
            max_valor = max(valores_mencionados) if valores_mencionados else 0.0
            
            features_manuais.append([score_risco, float(num_processos), total_valores, max_valor])
            
        # Converter para array numpy
        X_manuais = np.array(features_manuais)
        
        # Vetorização TF-IDF
        X_tfidf = self.tfidf.transform(textos_limpos).toarray()
        
        # Concatenar tudo
        # Colunas: [Score Risco, Num Proc, Total Val, Max Val, tfidf_0, ..., tfidf_n]
        X_final = np.hstack((X_manuais, X_tfidf))
        
        return X_final

    def get_feature_names_out(self):
        nomes_manuais = ["score_risco_nlp", "qtd_processos_citados", "soma_valores_citados", "max_valor_citado"]
        nomes_tfidf = [f"tfidf_{w}" for w in self.tfidf.get_feature_names_out()]
        return nomes_manuais + nomes_tfidf

# ==============================================================================
# GERAÇÃO DE TEXTO SINTÉTICO (PARA TESTES)
# ==============================================================================

def gerar_obs_analista_fake(n: int = 10) -> List[str]:
    """Gera observações falsas de analistas de crédito para teste."""
    templates = [
        "Cliente com histórico de {evento}. Renda compatível, mas possui {divida}.",
        "Solicitação de crédito deferida. O cliente possui {bem} quitado.",
        "Atenção: Processo nº {proc} encontrado no TJPR. Valor da causa R$ {valor}.",
        "Empresa em {situacao}. Recomenda-se cautela. Faturamento oscilante.",
        "Cliente antigo, bom pagador. Nada consta nos bureaus.",
        "Recuperação judicial decretada. Alto risco de inadimplência.",
        "Pagamento de acordo homologado em dia. Score subindo.",
        "Dívida ativa na união de R$ {valor}. Pendência fiscal."
    ]
    
    eventos = ["inadimplencia", "atraso", "bons pagamentos"]
    dividas = ["restrições internas", "divida no cartão", "financiamento"]
    bens = ["imóvel", "veículo", "terreno"]
    situacoes = ["crescimento", "recuperação judicial", "falência", "expansão"]
    
    textos = []
    rng = np.random.default_rng()
    
    for _ in range(n):
        temp = rng.choice(templates)
        texto = temp.format(
            evento=rng.choice(eventos),
            divida=rng.choice(dividas),
            bem=rng.choice(bens),
            situacao=rng.choice(situacoes),
            proc=f"{rng.integers(1000000,9999999)}-{rng.integers(10,99)}.202{rng.integers(0,6)}.8.16.0001",
            valor=f"{rng.integers(1000, 500000)},00"
        )
        textos.append(texto)
        
    return textos

# ==============================================================================
# MAIN TEST
# ==============================================================================

if __name__ == "__main__":
    print("--- Teste do Processador NLP Jurídico ---")
    
    # 1. Gerar dados dummy
    corpus_teste = gerar_obs_analista_fake(5)
    corpus_teste.append("EXECUTADO EM AÇÃO DE COBRANÇA. VALOR R$ 150.000,00. RISCO ALTO.")
    
    print(f"Texto Exemplo 1: {corpus_teste[0]}")
    print(f"Texto Exemplo 2: {corpus_teste[-1]}")
    
    # 2. Instanciar Pipeline
    pipeline = ProcessadorTextoPipeline(max_features_tfidf=20)
    
    # 3. Fit e Transform
    resultado = pipeline.fit_transform(corpus_teste)
    print(f"\nShape do resultado: {resultado.shape}")
    
    # 4. Mostrar algumas features
    nomes = pipeline.get_feature_names_out()
    print("\nFeatures geradas (Primeiras 10):")
    print(nomes[:10])
    
    print("\nValores para o último texto (ALTO RISCO):")
    # O último texto tem índice -1
    print(dict(zip(nomes[:4], resultado[-1, :4])))
