#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Funções de Perda Financeira Customizadas
----------------------------------------
Neste módulo implementamos funções de Loss (Perda) que vão além da entropia cruzada padrão.
No contexto de crédito, errar um "Mau Pagador" (Falso Negativo) custa muito mais caro
do que negar crédito a um "Bom Pagador" (Falso Positivo).

Losses Implementadas:
- Focal Loss: Foca o treinamento em exemplos difíceis.
- WeightedBCELoss: Perda com pesos customizados para classes desbalanceadas.
- FinancialProfitLoss: Tenta maximizar o lucro esperado diretamente.

Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Implementação da Focal Loss (Lin et al., 2017).
    FL(pt) = -alpha * (1 - pt)^gamma * log(pt)
    
    Reduz o peso de easy negatives (classe majoritária fácil) e foca nos hard positives.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits do modelo (sem Sigmoid aplicado).
            targets: Labels (0 ou 1).
        """
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss) # Se loss for baixa, pt é alto (easy sample)
        
        # Fator focal
        focal_loss = self.alpha * (1 - pt)**self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class WeightedBCELoss(nn.Module):
    """
    Binary Cross Entropy com peso explícito para a classe positiva (Inadimplente).
    Útil quando queremos punir severamente os Falsos Negativos.
    """
    def __init__(self, pos_weight: float = 5.0):
        super().__init__()
        # Registra como buffer para não ser parâmetro treinável, mas salvar no state_dict
        self.register_buffer('pos_weight', torch.tensor(pos_weight))
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            inputs, 
            targets, 
            pos_weight=self.pos_weight
        )

class FinancialProfitLoss(nn.Module):
    """
    Loss experimental orientada ao lucro.
    Assume que o output do modelo é p (probabilidade de default).
    
    Lucro Esp = (1-p)*Juros - p*Divída
    
    Esta loss tenta minimizar o "Prejuízo Esperado".
    Requer que o batch inclua features de valor da dívida/juros, o que complica a assinatura padrão.
    Aqui faremos uma versão simplificada que penaliza erros proporcionalmente a um "custo médio".
    """
    def __init__(self, custo_fn: float = 10.0, custo_fp: float = 1.0):
        super().__init__()
        self.custo_fn = custo_fn # Custo do Default não detectado (Prejuízo alto)
        self.custo_fp = custo_fp # Custo de oportunidade (Lucro perdido)
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Minimizar Custo = FN * Custo_FN + FP * Custo_FP
        Usamos prob suave (sigmoid) para diferenciar.
        """
        probs = torch.sigmoid(inputs)
        
        # Aproximação suave para contagem de TF/FP
        # Target = 1 (Mau), Prob ~ 0 -> Erro FN
        # Target = 0 (Bom), Prob ~ 1 -> Erro FP
        
        loss_fn = targets * (1 - probs) * self.custo_fn
        loss_fp = (1 - targets) * probs * self.custo_fp
        
        return (loss_fn + loss_fp).mean()

class ComboLoss(nn.Module):
    """
    Combina BCE Loss (estabilidade) com Focal Loss (foco em difíceis).
    """
    def __init__(self, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss()
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.bce(inputs, targets) + (1 - self.alpha) * self.focal(inputs, targets)

# Fábrica de Losses
def get_loss_function(nome: str = "FocalLoss", **kwargs) -> nn.Module:
    """Retorna a instância da loss baseada na string de configuração."""
    if nome == "FocalLoss":
        return FocalLoss(**kwargs)
    elif nome == "WeightedBCE":
        return WeightedBCELoss(**kwargs)
    elif nome == "FinancialProfit":
        return FinancialProfitLoss(**kwargs)
    elif nome == "Combo":
        return ComboLoss(**kwargs)
    else:
        # Padrão PyTorch balanceado pode ser invocado via kwargs se necessário
        return nn.BCEWithLogitsLoss()

if __name__ == "__main__":
    print("--- Teste Funções de Perda ---")
    
    # Batch simulado: 5 exemplos
    # logits positivos indicam prob > 0.5
    logits = torch.tensor([2.0, -1.0, 3.0, -5.0, 0.0], requires_grad=True) 
    # Targets: 1, 0, 1, 0, 1
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    
    # 1. Focal Loss
    fl = FocalLoss()
    loss_val = fl(logits, targets)
    print(f"Focal Loss: {loss_val.item():.4f}")
    
    loss_val.backward()
    print("Focal Loss Gradiente:", logits.grad)
    logits.grad.zero_()
    
    # 2. Financial Loss
    fin_loss = FinancialProfitLoss(custo_fn=100.0, custo_fp=5.0) # Errar um calote é 20x pior
    l_fin = fin_loss(logits, targets)
    print(f"Financial Loss: {l_fin.item():.4f}")
