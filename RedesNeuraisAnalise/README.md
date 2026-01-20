# Sistema de Análise de Crédito Neural Avançado - Região Sul (SAC-Sul)

**Autor**: Luiz Tiago Wilcke  
**Stack**: PyTorch, Scikit-Learn, Pandas, Seaborn  

---

## 1. Visão Geral

O **SAC-Sul** é um sistema de inteligência artificial de ponta desenvolvido especificamente para modelagem de risco de crédito nos estados do Paraná, Santa Catarina e Rio Grande do Sul. O sistema foi arquitetado para **processar dados reais** de bureaus de crédito, históricos transacionais bancários e variáveis macroeconômicas regionais (como safra agrícola e indicadores industriais).

Diferente de soluções convencionais, o SAC-Sul utiliza uma abordagem híbrida de Deep Learning para capturar padrões complexos e não-lineares de inadimplência, integrando dados tabulares cadastrais com séries temporais de comportamento financeiro.

---

## 2. Fundamentação Matemática e Arquitetura

O coração do sistema é uma arquitetura híbrida de alto desempenho que processa dados reais tabulares e sequenciais simultaneamente.

### 2.1 TabTransformer com Gating
Para o processamento de dados cadastrais reais (Renda, Idade, Score Bureau, Dados Regionais), utilizamos um **TabTransformer** (Huang et al., 2020) modificado com Gated Linear Units (GLU). A projeção dos embeddings categóricos é dada por:

$$
\mathbf{E}_{\text{cat}} = [\mathbf{e}_1, \mathbf{e}_2, ..., \mathbf{e}_m] \in \mathbb{R}^{m \times d}
$$

Onde cada feature categórica $x_i$ (ex: Cidade, Profissão) é mapeada para um vetor denso $\mathbf{e}_i$. A atenção multi-cabeça (Self-Attention) aprende as interações globais entre as variáveis.

### 2.2 LSTM Bidirecional com Atenção de Bahdanau
Para o histórico transacional real (extratos, pagamentos, movimentações), aplicamos uma rede recorrente LSTM Bidirecional. O estado oculto final é computado através de um mecanismo de atenção que pondera os meses mais relevantes para o risco de crédito:

$$
\alpha_t = \frac{\exp(e_t)}{\sum_{k=1}^T \exp(e_k)}, \quad \text{onde } e_t = \mathbf{v}^T \tanh(\mathbf{W} \mathbf{h}_t)
$$

### 2.3 Função de Perda Financeira (Financial Profit Loss)
O modelo é otimizado para minimizar o prejuízo financeiro esperado, e não apenas o erro estatístico. A função de perda penaliza severamente os Falsos Negativos (Inadimplência não detectada) ponderados pelo valor da exposição:

$$
\mathcal{L}_{\text{Profit}} = \frac{1}{N} \sum_{i=1}^N \left[ y_i (1 - p_i) \cdot \text{Exposição}_i \cdot \lambda_{FN} + (1 - y_i) p_i \cdot \text{Custo Operacional} \right]
$$

---

## 3. Estrutura de Módulos

O projeto segue uma arquitetura modular profissional para ingestão e processamento de dados reais:

### Camada de Dados (Real Data Ingestion)
- `leitor_dados_sul.py`: Interface de conexão com bases de dados (CSV/SQL/Parquet). Responsável pela ingestão de dados demográficos e financeiros reais.
- `engenharia_features_sul.py`: Transformação de variáveis brutas em features preditivas (ex: Risco Safra, Cluster Industrial).
- `normalizacao_avancada.py`: Pipelines robustos de normalização (QuantileTransformer) para lidar com outliers reais.
- `dataset_pytorch.py`: Dataloaders otimizados para alta performance em GPU.

### Camada de Modelagem (PyTorch)
- `arquitetura_transformer.py`: Implementação do TabTransformer para dados tabulares.
- `arquitetura_lstm_atencao.py`: Implementação de Bi-LSTM + Attention para séries temporais.
- `arquitetura_autoencoder.py`: VAE para detecção de anomalias e fraude.

### Camada de Treinamento e Otimização
- `funcoes_perda_financeira.py`: Implementação de funções de custo customizadas orientadas a negócio.
- `otimizacao_bayesiana.py`: Tunagem automática de hiperparâmetros.
- `treinamento_avancado.py`: Loop de treino com suporte a Mixed Precision (AMP).

### Camada de Operação e Analytics
- `motor_inferencia.py`: Motor de scoring para produção, capaz de processar solicitações em tempo real.
- `interpretacao_modelo.py`: Explicabilidade do modelo (XAI) usando SHAP values.
- `visualizacao_grafica.py`: Geração de dashboards e gráficos de performance.
- `main_orquestrador.py`: CLI central para orquestração de pipelines de treino e inferência.

---

## 4. Guia de Uso

### Instalação
```bash
pip install -r requirements.txt
```

### Treinamento com Dados Reais
Para iniciar o treinamento, forneça o caminho para os arquivos de dados reais (CSV ou Parquet):

```bash
python main_orquestrador.py --modo treino --input dados/base_clientes_real.csv --epocas 50 --gpu
```

### Inferência em Produção (Lote)
Para processar uma lista de novos clientes:

```bash
python main_orquestrador.py --modo inferencia --input dados/novas_solicitacoes.csv --output resultados/score_final.csv
```

---

## 5. Resultados e Métricas

O sistema avalia a performance utilizando métricas de mercado financeiro:
- **KS (Kolmogorov-Smirnov)**: Medida de separação entre bons e maus pagadores.
- **Gini**: Coeficiente de discriminação do modelo.
- **Matriz de Confusão Financeira**: Impacto monetário das decisões do modelo.

Os relatórios detalhados são gerados automaticamente na pasta `relatorios/`.

---

**Luiz Tiago Wilcke**  
*Desenvolvedor e Pesquisador Chefe*
