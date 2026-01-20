#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arquitetura Variational Autoencoder (VAE) para Detecção de Anomalias
--------------------------------------------------------------------
Este módulo implementa um Autoencoder Variacional customizado para detectar
padrões de fraude sem supervisão (não-supervisionado). O modelo aprende a 
distribuição latente dos dados "normais" e flags de desvio são levantadas
baseadas na "Reconstruction Loss" ou na "KL Divergence".

Aplicações:
- Detecção de Fraudes Discreta.
- Detecção de Erros de Input.
- Geração de dados sintéticos para balanceamento (Oversampling).

Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import List, Tuple

logger = logging.getLogger("AnaliseCreditoSul.VAE")

class Encoder(nn.Module):
    """
    Encoder probabilístico que mapeia input X -> mu, log_var
    """
    def __init__(self, input_dim: int, hidden_dims: List[int], latent_dim: int):
        super().__init__()
        
        layers = []
        in_dim = input_dim
        
        # Sequência Densa de Compressão
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.1))
            in_dim = h_dim
            
        self.encoder_body = nn.Sequential(*layers)
        
        # Cabeçotes para média e variância
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder_body(x)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var

class Decoder(nn.Module):
    """
    Decoder que reconstrói X a partir do espaço latente z.
    """
    def __init__(self, latent_dim: int, hidden_dims: List[int], output_dim: int):
        super().__init__()
        
        layers = []
        # Caminho inverso nas dimensões escondidas
        hidden_dims_rev = hidden_dims[::-1]
        
        in_dim = latent_dim
        
        for h_dim in hidden_dims_rev:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.1))
            in_dim = h_dim
            
        self.decoder_body = nn.Sequential(*layers)
        
        # Camada final
        self.final_layer = nn.Linear(in_dim, output_dim)
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder_body(z)
        # Sem ativação final (linear) pois os dados input já são normalizados (e.g. QuantileTransform)
        # O loss será MSE
        reconstruction = self.final_layer(h)
        return reconstruction

class CreditVAE(nn.Module):
    """
    Modelo Completo VAE para Crédito.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [128, 64, 32],
        latent_dim: int = 16
    ):
        super().__init__()
        self.latent_dim = latent_dim
        
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dims, input_dim)
        
        logger.info(f"VAE Inicializado. Input: {input_dim} -> Latent: {latent_dim}")

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Truque da reparametrização: z = mu + std * epsilon
        Permite backpropagation através de um nó estocástico.
        """
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # Em inferência, retorna a média (determinístico)
            return mu

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        reconstruction = self.decoder(z)
        return reconstruction, mu, log_var

    def loss_function(self, recon_x, x, mu, log_var, beta: float = 1.0):
        """
        Calcula a loss combinada: Reconstruction Loss (MSE) + KL Divergence.
        Args:
            beta: Peso para o termo KL (Beta-VAE) para controlar disentanglement.
        """
        MSE = F.mse_loss(recon_x, x, reduction='sum')
        
        # KLD = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        # Analytical KL divergence between N(mu, I*sigma^2) and N(0, I)
        KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        
        return MSE + beta * KLD, MSE, KLD

    def get_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calcula o score de anomalia (Erro de Reconstrução).
        Quanto maior, mais anômalo (possível fraude).
        """
        self.eval()
        with torch.no_grad():
            recon, _, _ = self(x)
            # MSE por amostra (reduce='none' depois sum no dim 1)
            loss_per_sample = F.mse_loss(recon, x, reduction='none')
            score = torch.sum(loss_per_sample, dim=1)
        return score

if __name__ == "__main__":
    print("--- Teste Variational Autoencoder ---")
    
    B, D = 64, 50 # Batch 64, 50 features
    x = torch.randn(B, D)
    
    vae = CreditVAE(input_dim=D, hidden_dims=[32, 16], latent_dim=8)
    
    recon_x, mu, log_var = vae(x)
    total_loss, mse, kld = vae.loss_function(recon_x, x, mu, log_var)
    
    print("Input Shape:", x.shape)
    print("Reconstruction Shape:", recon_x.shape)
    print("Loss Total:", total_loss.item())
    
    # Teste de anomalia
    # Inserir um outlier absurdo
    x_anomalia = x.clone()
    x_anomalia[0, :] = 100.0 
    
    scores = vae.get_anomaly_score(x_anomalia)
    print(f"Score Normal (Média): {scores[1:].mean():.4f}")
    print(f"Score Anomalia: {scores[0].item():.4f}")
    
    if scores[0] > scores[1:].mean() * 10:
        print("Sucesso: Anomalia detectada com alto score.")
