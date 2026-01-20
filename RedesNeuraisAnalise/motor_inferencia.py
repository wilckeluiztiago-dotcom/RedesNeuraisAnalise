#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Motor de Inferência em Tempo Real - Produção
--------------------------------------------
Este módulo fornece a API de scoring do modelo.
ATENÇÃO: Requer modelos treinados (modelos_salvos/best_model.pt).
Não utiliza mocks ou dados sintéticos.

Autor: Luiz Tiago Wilcke
"""

import os
import torch
import joblib
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any

# Imports locais
try:
    from configuracao import ConfiguracaoGlobal
    from arquitetura_transformer import TabTransformerSul
except ImportError:
    pass

logger = logging.getLogger("AnaliseCreditoSul.Inferencia")

class MotorInferenciaCredito:
    """
    Controlador principal de Scoring.
    Singleton para evitar recarga de modelo a cada request.
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(MotorInferenciaCredito, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path: str = "modelos_salvos/best_model.pt", pipeline_path: str = "modelos_salvos/pipeline.joblib"):
        if self._initialized:
            return
            
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = ConfiguracaoGlobal()
        
        self.model_path = model_path
        self.pipeline_path = pipeline_path
        
        self.model = None
        self.preprocessor = None
        self._initialized = True
        
        # Tenta carregar no init
        self.carregar_artefatos()

    def carregar_artefatos(self):
        """Carrega modelo e pipelines para memória."""
        logger.info("Carregando motor de inferência...")
        
        if not os.path.exists(self.model_path):
            logger.error(f"FATAL: Modelo não encontrado em {self.model_path}. Treine o modelo antes de inferir.")
            return

        if not os.path.exists(self.pipeline_path):
            logger.error(f"FATAL: Pipeline não encontrado em {self.pipeline_path}.")
            return

        # 1. Pipeline Scikit-Learn
        try:
            self.preprocessor = joblib.load(self.pipeline_path)
            logger.info("Pipeline de preprocessamento carregado.")
        except Exception as e:
            logger.error(f"Erro ao carregar pipeline: {e}")

        # 2. Modelo PyTorch
        try:
            # Reinstanciar arquitetura (deve bater com config de treino)
            self.model = TabTransformerSul(
                cardinalities=self.config.modelo.cardinalidades_estimadas,
                num_continuous=len(self.config.dados.features_continuas),
                d_model=self.config.modelo.dim_model,
                nhead=self.config.modelo.n_heads,
                num_layers=self.config.modelo.n_camadas,
                dim_feedforward=self.config.modelo.dim_ff
            )
            
            state_dict = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Modelo Neural carregado com sucesso.")
        except Exception as e:
            logger.error(f"Erro ao carregar modelo neural: {e}")

    def pontuar_cliente_individual(self, dados_cliente: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recebe um dict de cliente e retorna o score.
        """
        if not self.model or not self.preprocessor:
            return {"erro": "Modelo ou Pipeline não carregados. Serviço indisponível.", "status": 503}

        try:
            # 1. Pipeline
            df_input = pd.DataFrame([dados_cliente])
            x_processed = self.preprocessor.transform(df_input)
            
            # 2. Inferência
            with torch.no_grad():
                x_tensor = torch.tensor(x_processed, dtype=torch.float32).to(self.device)
                
                # Assumindo x_cat nas primeiras colunas (ajustar conforme arquitetura real)
                n_cat = len(self.config.modelo.cardinalidades_estimadas)
                x_cat = x_tensor[:, :n_cat].long()
                x_cont = x_tensor[:, n_cat:]
                
                logit = self.model(x_cat, x_cont)
                prob = torch.sigmoid(logit).item()
                
            score = int((1 - prob) * 1000)
            decisao = "APROVADO" if prob < 0.15 else "NEGADO"
            
            return {
                "probabilidade_default": prob,
                "score": score,
                "decisao": decisao
            }
            
        except Exception as e:
            logger.exception("Erro na inferência individual")
            return {"erro": str(e)}

if __name__ == "__main__":
    print("--- Teste Motor de Inferência (Real) ---")
    motor = MotorInferenciaCredito()
    if motor.model is None:
        print("[SUCESSO] Motor iniciou sem modelo (correto, pois não treinamos ainda).")
    else:
        print("[ALERTA] Modelo encontrado e carregado.")
