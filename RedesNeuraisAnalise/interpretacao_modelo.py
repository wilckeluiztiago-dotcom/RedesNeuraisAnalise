#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Interpretabilidade e Explicabilidade (XAI)
----------------------------------------------------
Implementa métodos para abrir a "caixa preta" das redes neurais.
Essencial para compliance regulatório (BACEN) e para explicar recusas de crédito.

Métodos:
- SHAP (SHapley Additive exPlanations): Contribuição marginal de cada feature (Agnóstico).
- Integrated Gradients: Atribuição baseada em gradiente (Específico para PyTorch).
- Feature Importance por Permutação.

Autor: Luiz Tiago Wilcke
"""

import logging
import numpy as np
import pandas as pd
import torch
import shap # Requer biblioteca shap
from typing import List, Dict, Optional, Any

logger = logging.getLogger("AnaliseCreditoSul.XAI")

class InterpretadorModelo:
    """Class wrapper para métodos de interpretação."""
    
    def __init__(self, modelo_pytorch: torch.nn.Module, device: str = 'cpu'):
        self.model = modelo_pytorch
        self.model.eval()
        self.device = device
        self.model.to(device)

    def calcular_shap_values(self, X_background: np.ndarray, X_test: np.ndarray, n_samples: int = 100) -> Any:
        """
        Calcula valores SHAP usando DeepExplainer ou KernelExplainer.
        DeepExplainer é preferível para PyTorch.
        
        Args:
            X_background: Amostra de dados de "fundo" para referência (baseline).
            X_test: Dados que queremos explicar.
        """
        logger.info("Iniciando cálculo de SHAP Values...")
        
        # Converter para Tensores
        t_bg = torch.tensor(X_background, dtype=torch.float32).to(self.device)
        t_test = torch.tensor(X_test, dtype=torch.float32).to(self.device)
        
        # DeepExplainer requer que o modelo retorne logits diretos
        try:
            explainer = shap.DeepExplainer(self.model, t_bg)
            shap_values = explainer.shap_values(t_test)
            return shap_values, explainer.expected_value
        except Exception as e:
            logger.warning(f"DeepExplainer falhou ({e}). Tentando KernelExplainer (lento)...")
            
            # Wrapper para numpy -> tensor -> numpy
            def predict_fn(data_np):
                t_data = torch.tensor(data_np, dtype=torch.float32).to(self.device)
                with torch.no_grad():
                    out = self.model(t_data)
                    if isinstance(out, tuple): out = out[0] # Se retornar mais coisas
                return out.cpu().numpy()
                
            explainer = shap.KernelExplainer(predict_fn, X_background[:50]) # Reduzido bg para kernel
            shap_values = explainer.shap_values(X_test, nsamples=n_samples)
            return shap_values, explainer.expected_value

    def integrated_gradients(self, input_tensor: torch.Tensor, baseline: torch.Tensor = None, steps: int = 50):
        """
        Implementação manual de Integrated Gradients.
        IG(x) = (x - x') * Integral(Gradientes)
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
            
        input_tensor.requires_grad = True
        scaled_inputs = [baseline + (float(i) / steps) * (input_tensor - baseline) for i in range(0, steps + 1)]
        
        grads = []
        for scaled_input in scaled_inputs:
            output = self.model(scaled_input)
            self.model.zero_grad()
            # Assumindo output escalar (1 dim) ou pegando o logit da classe 1
            if output.dim() > 1 and output.shape[1] > 1:
                target = output[:, 1].sum() # Binário index 1
            else:
                target = output.sum()
                
            target.backward()
            grads.append(input_tensor.grad.detach().clone())
            input_tensor.grad.zero_()
            
        # Trapézio rule approximation
        grads = torch.stack(grads)
        avg_grads = torch.mean(grads[:-1] + grads[1:], dim=0) / 2.0
        
        integrated_grad = (input_tensor - baseline) * avg_grads
        return integrated_grad

    def permutacao_importancia(self, dataloader, metric_fn, feature_names: List[str] = None):
        """
        Calcula importância embaralhando uma coluna por vez e vendo a queda na métrica.
        """
        base_score = self._avaliar_metrica(dataloader, metric_fn)
        logger.info(f"Baseline Score: {base_score:.4f}")
        
        importancias = {}
        # Precisamos de acesso aos dados brutos para permutar
        # Isso é complexo com DataLoader streamado. 
        # Idealmente passar um dataset numpy. Implementação simplificada:
        logger.warning("Permutação via DataLoader não implementada completamente. Requer dataset em memória.")
        return {}
        
    def _avaliar_metrica(self, dataloader, metric_fn):
        """Helper para calcular métrica no dataset todo."""
        y_true = []
        y_pred = []
        with torch.no_grad():
            for batch in dataloader:
                x = batch['x_tabular'].to(self.device)
                y = batch['target'].cpu().numpy()
                out = self.model(x).cpu().numpy()
                y_true.extend(y)
                y_pred.extend(out)
        return metric_fn(np.array(y_true), np.array(y_pred))

def gerar_texto_explicativo(shap_vals_local, feature_names, top_n=3):
    """Gera um texto justificativa para o cliente (Ex: Recusa por falta de dados)."""
    # shap_vals_local é um array 1D
    indices = np.argsort(np.abs(shap_vals_local))[::-1] # Maiores magnitudes
    
    texto = "Fatores principais da decisão:\n"
    for i in range(top_n):
        idx = indices[i]
        val = shap_vals_local[idx]
        feat = feature_names[idx]
        
        impacto = "positivo" if val > 0 else "negativo" # Depende do sinal do logit
        # Assumindo logit positivo = Maior risco (Inadimplencia)
        sentido = "aumentou o risco" if val > 0 else "melhorou o perfil"
        
        texto += f"- {feat}: {sentido} ({val:.2f})\n"
        
    return texto

if __name__ == "__main__":
    print("--- Teste XAI ---")
    
    # Mock Model
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 10),
        torch.nn.ReLU(),
        torch.nn.Linear(10, 1)
    )
    
    interp = InterpretadorModelo(model)
    
    X_bg = np.random.randn(10, 10).astype(np.float32)
    X_test = np.random.randn(5, 10).astype(np.float32)
    
    # Teste SHAP (Usando Kernel como fallback provavel no mock)
    try:
        shaps, base = interp.calcular_shap_values(X_bg, X_test)
        print("SHAP values shape:", np.array(shaps).shape)
        
        nomes = [f"feat_{i}" for i in range(10)]
        print(gerar_texto_explicativo(shaps[0], nomes))
    except Exception as e:
        print(f"Erro no teste SHAP (esperado se lib não instalada): {e}")

    # Teste Integrated Gradients
    input_t = torch.randn(1, 10)
    ig = interp.integrated_gradients(input_t)
    print("IG shape:", ig.shape)
