#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Leitura de Dados Reais - Região Sul
---------------------------------------------
Este módulo é responsável pela ingestão rigorosa de dados reais 
para o pipeline de crédito do SAC-Sul.


Funcionalidades:
- Leitura otimizada de Parquet/CSV.
- Validação de Schema (Colunas obrigatórias).
- Verificação de integridade dos dados.

Autor: Luiz Tiago Wilcke
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path

# Configuração de Logging
logger = logging.getLogger("AnaliseCreditoSul.LeitorDados")

class LeitorDadosPipeline:
    """
    Gerencia o pipeline de leitura de dados REAIS.
    """
    
    # Colunas obrigatórias para o modelo funcionar
    COLUNAS_OBRIGATORIAS_CLIENTES = [
        "id_cliente", "renda_declarada", "idade", "score_bureaus", 
        "estado", "cidade"
    ]
    
    COLUNAS_OBRIGATORIAS_TRANSACOES = [
        "id_cliente", "data_transacao", "valor_transacao"
    ]

    def __init__(self, caminho_clientes: str = None, caminho_transacoes: str = None):
        """
        Inicializa o leitor. Se os caminhos não forem passados, 
        tenta ler da configuração global ou defaults seguros.
        """
        self.caminho_clientes = Path(caminho_clientes) if caminho_clientes else None
        self.caminho_transacoes = Path(caminho_transacoes) if caminho_transacoes else None
        
        # Tentar inferir da config se não passado
        if not self.caminho_clientes:
            try:
                from configuracao import ConfiguracaoGlobal
                config = ConfiguracaoGlobal()
                self.caminho_clientes = Path(config.dados.caminho_arquivo_bruto)
                # Assume transacoes no mesmo dir por padrão
                self.caminho_transacoes = self.caminho_clientes.parent / "transacoes_historicas_sul.parquet"
            except ImportError:
                pass

    def _validar_schema(self, df: pd.DataFrame, colunas_esperadas: List[str], nome_dataset: str):
        """Verifica se as colunas essenciais existem."""
        missing = [col for col in colunas_esperadas if col not in df.columns]
        if missing:
            raise ValueError(f"CRÍTICO: O dataset '{nome_dataset}' está faltando as colunas: {missing}")
        logger.info(f"Schema do dataset '{nome_dataset}' validado com sucesso.")

    def carregar_dados_treino(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Carrega dados tabulares e transacionais REAIS do disco.
        
        Raises:
            FileNotFoundError: Se os arquivos não existirem.
            ValueError: Se o schema estiver incorreto.
        """
        if not self.caminho_clientes or not self.caminho_clientes.exists():
            erro_msg = (
                f"Arquivo de clientes não encontrado em: {self.caminho_clientes}\n"
                "Por favor, forneça um arquivo CSV ou Parquet válido com dados reais."
            )
            logger.error(erro_msg)
            raise FileNotFoundError(erro_msg)

        logger.info(f"Carregando dados de clientes de: {self.caminho_clientes}")
        
        # Leitura Clientes
        if str(self.caminho_clientes).endswith('.parquet'):
            df_clientes = pd.read_parquet(self.caminho_clientes)
        else:
            df_clientes = pd.read_csv(self.caminho_clientes)
            
        self._validar_schema(df_clientes, self.COLUNAS_OBRIGATORIAS_CLIENTES, "Clientes")

        # Leitura Transações (Opcional, mas avisar se faltar)
        df_transacoes = pd.DataFrame()
        if self.caminho_transacoes and self.caminho_transacoes.exists():
            logger.info(f"Carregando histórico transacional de: {self.caminho_transacoes}")
            if str(self.caminho_transacoes).endswith('.parquet'):
                df_transacoes = pd.read_parquet(self.caminho_transacoes)
            else:
                df_transacoes = pd.read_csv(self.caminho_transacoes)
            
            self._validar_schema(df_transacoes, self.COLUNAS_OBRIGATORIAS_TRANSACOES, "Transações")
        else:
            logger.warning(f"Arquivo de transações não encontrado em {self.caminho_transacoes}. O modelo LSTM não será treinado.")

        self._imprimir_estatisticas(df_clientes)
        
        return df_clientes, df_transacoes
        
    def _imprimir_estatisticas(self, df: pd.DataFrame):
        """Imprime um resumo estatístico dos dados carregados."""
        logger.info("--- Estatísticas dos Dados Reais ---")
        logger.info(f"Total Registros: {len(df)}")
        
        if 'inadimplencia_90d' in df.columns:
            taxa = df['inadimplencia_90d'].mean() * 100
            logger.info(f"Taxa de Inadimplência no Dataset: {taxa:.2f}%")
        
        if 'renda_declarada' in df.columns:
            logger.info(f"Renda Média: R$ {df['renda_declarada'].mean():.2f}")

if __name__ == "__main__":
    # Teste de validação (espera erro se não tiver arquivo)
    logging.basicConfig(level=logging.INFO)
    try:
        leitor = LeitorDadosPipeline()
        leitor.carregar_dados_treino()
    except Exception as e:
        print(f"\n[ERRO ESPERADO NO TESTE]: {e}")

