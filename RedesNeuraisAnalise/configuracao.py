#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Configuração Centralizada
-----------------------------------
Este módulo gerencia todas as configurações do sistema de análise de crédito
para a região Sul do Brasil. Ele implementa padrões de projeto Singleton,
validação de esquemas, carregamento dinâmico de variáveis de ambiente e
configuração robusta de hardware (CPU/GPU/TPU).

Autor: Luiz Tiago Wilcke
"""

import os
import sys
import json
import logging
import platform
import warnings
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Union, Tuple
from enum import Enum, auto
from pathlib import Path
import torch
import numpy as np
import yaml  # Requer PyYAML
from datetime import datetime

# ==============================================================================
# ENUMERAÇÕES E CONSTANTES GLOBAIS
# ==============================================================================

class AmbienteExecucao(Enum):
    """Define o ambiente de execução do sistema."""
    DESENVOLVIMENTO = auto()
    PRODUCAO = auto()
    TESTE = auto()
    HOMOLOGACAO = auto()

class NivelLog(Enum):
    """Define os níveis de log permitidos."""
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL

class EstadoRegiao(Enum):
    """Estados da região Sul do Brasil."""
    PARANA = "PR"
    SANTA_CATARINA = "SC"
    RIO_GRANDE_DO_SUL = "RS"
    TODOS = "SUL"

# Constantes de Caminhos Padrão
CAMINHO_BASE = Path(__file__).resolve().parent
CAMINHO_DADOS = CAMINHO_BASE / "dados"
CAMINHO_LOGS = CAMINHO_BASE / "logs"
CAMINHO_MODELOS = CAMINHO_BASE / "modelos_salvos"
CAMINHO_RELATORIOS = CAMINHO_BASE / "relatorios"

# Garantir existência de diretórios
for caminho in [CAMINHO_DADOS, CAMINHO_LOGS, CAMINHO_MODELOS, CAMINHO_RELATORIOS]:
    if not caminho.exists():
        caminho.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# CLASSES DE CONFIGURAÇÃO ESPECÍFICAS
# ==============================================================================

@dataclass
class ConfigHardware:
    """Configurações relacionadas ao hardware (GPU, CPU, TPU)."""
    usar_gpu: bool = True
    id_gpu: int = 0
    threads_cpu: int = 8
    precisao_float: str = "float32" # float16, float32, float64
    usar_cudnn_benchmark: bool = True
    pin_memory: bool = True
    non_blocking: bool = True
    
    def __post_init__(self):
        """Valida e ajusta configurações de hardware pós-inicialização."""
        if self.usar_gpu and not torch.cuda.is_available():
            warnings.warn("GPU solicitada mas não disponível. Revertendo para CPU.")
            self.usar_gpu = False
        
        if self.usar_gpu:
            device_count = torch.cuda.device_count()
            if self.id_gpu >= device_count:
                warnings.warn(f"GPU ID {self.id_gpu} inválido. Usando GPU 0.")
                self.id_gpu = 0
            
            # Otimizações de CUDNN
            torch.backends.cudnn.benchmark = self.usar_cudnn_benchmark
            torch.backends.cudnn.deterministic = not self.usar_cudnn_benchmark
            
            self.dispositivo = torch.device(f"cuda:{self.id_gpu}")
            print(f"Hardware configurado: GPU {torch.cuda.get_device_name(self.id_gpu)}")
        else:
            self.dispositivo = torch.device("cpu")
            print("Hardware configurado: CPU")
            
        torch.set_num_threads(self.threads_cpu)

    def obter_memoria_gpu(self) -> str:
        """Retorna informações formatadas sobre a memória da GPU."""
        if self.usar_gpu:
            free, total = torch.cuda.mem_get_info(self.id_gpu)
            return f"Livre: {free/1024**3:.2f}GB / Total: {total/1024**3:.2f}GB"
        return "N/A (CPU)"

@dataclass
class ConfigDados:
    """Configurações para carregamento e processamento de dados."""
    caminho_arquivo_bruto: str = str(CAMINHO_DADOS / "base_sul_consolidada.csv")
    tamanho_batch: int = 1024
    proporcao_treino: float = 0.70
    proporcao_validacao: float = 0.15
    proporcao_teste: float = 0.15
    seed_aleatoria: int = 42
    colunas_categoricas: List[str] = field(default_factory=lambda: [
        "estado", "cidade", "setor_economico", "tipo_residencia", "nivel_escolaridade"
    ])
    colunas_numericas: List[str] = field(default_factory=lambda: [
        "renda_declarada", "idade", "score_bureaus", "tempo_relacionamento", "divida_total"
    ])
    target_col: str = "inadimplencia_90d"
    embaralhar_dados: bool = True
    num_workers_dataloader: int = 4
    prefettch_factor: int = 2
    
    def validar_proporcoes(self):
        """Verifica se as proporções de split somam 1.0."""
        soma = self.proporcao_treino + self.proporcao_validacao + self.proporcao_teste
        if not abs(soma - 1.0) < 1e-5:
            raise ValueError(f"Proporções de dados devem somar 1.0. Soma atual: {soma}")

@dataclass
class ConfigModelo:
    """Hiperparâmetros e configurações da arquitetura da Rede Neural."""
    nome_arquitetura: str = "TabTransformerSul"
    dimensao_embedding: int = 128
    num_camadas_transformer: int = 6
    num_cabecas_atencao: int = 8
    dimensao_feedforward: int = 512
    dropout_rate: float = 0.1
    ativacao: str = "gelu" # relu, gelu, swish
    camadas_mlp_final: List[int] = field(default_factory=lambda: [256, 128, 64])
    fator_escala_atencao: float = 1.0
    usar_batch_norm: bool = True
    usar_layer_norm: bool = True
    
    # Configurações LSTM (caso use arquitetura híbrida)
    usar_lstm_historico: bool = True
    dimensao_hidden_lstm: int = 256
    num_camadas_lstm: int = 2
    bidirecional: bool = True

@dataclass
class ConfigTreinamento:
    """Configurações do loop de treinamento e otimização."""
    max_epocas: int = 100
    learning_rate_inicial: float = 1e-4
    weight_decay: float = 1e-5
    paciencia_early_stopping: int = 10
    gradiente_clip_val: float = 1.0
    scheduler_tipo: str = "CosineAnnealingWarmRestarts"
    otimizador_tipo: str = "AdamW" # Adam, AdamW, SGD, RMSprop
    funcao_perda: str = "FocalLoss" # BCE, FocalLoss
    monitorar_metrica: str = "val_auc"
    modo_monitoramento: str = "max"
    salvar_top_k: int = 3
    usar_mixed_precision: bool = True # AMP
    
    def obter_otimizador(self, params) -> torch.optim.Optimizer:
        """Fábrica de otimizadores."""
        if self.otimizador_tipo == "AdamW":
            return torch.optim.AdamW(params, lr=self.learning_rate_inicial, weight_decay=self.weight_decay)
        elif self.otimizador_tipo == "Adam":
            return torch.optim.Adam(params, lr=self.learning_rate_inicial, weight_decay=self.weight_decay)
        elif self.otimizador_tipo == "SGD":
            return torch.optim.SGD(params, lr=self.learning_rate_inicial, momentum=0.9)
        else:
            raise ValueError(f"Otimizador {self.otimizador_tipo} não suportado.")

@dataclass
class ConfigRelatorios:
    """Configurações para geração de relatórios e visualizações."""
    gerar_pdf: bool = True
    gerar_csv_metricas: bool = True
    dpi_graficos: int = 300
    formato_graficos: str = "png"
    tema_visualizacao: str = "seaborn-darkgrid"
    paleta_cores: str = "viridis"
    incluir_shap_values: bool = True
    top_n_features_importantes: int = 20
    titulo_relatorio: str = "Relatório de Risco de Crédito - Região Sul v2026"
    autor_relatorio: str = "Luiz Tiago Wilcke"

# ==============================================================================
# CLASSE PRINCIPAL DE GERENCIAMENTO (SINGLETON)
# ==============================================================================

class ConfiguracaoGlobal:
    """
    Gerenciador Central de Configurações (Singleton).
    Responsável por inicializar e prover acesso a todas as configs do sistema.
    """
    
    _instancia = None
    
    def __new__(cls, *args, **kwargs):
        if not cls._instancia:
            cls._instancia = super(ConfiguracaoGlobal, cls).__new__(cls)
            cls._instancia._inicializado = False
        return cls._instancia
    
    def __init__(self, ambiente: AmbienteExecucao = AmbienteExecucao.DESENVOLVIMENTO):
        if self._inicializado:
            return
            
        self.ambiente = ambiente
        self.data_inicio = datetime.now()
        
        # Inicialização dos sub-módulos de configuração
        self.hardware = ConfigHardware()
        self.dados = ConfigDados()
        self.modelo = ConfigModelo()
        self.treino = ConfigTreinamento()
        self.relatorios = ConfigRelatorios()
        
        # Configuração do Logger
        self._configurar_logger()
        
        self.logger.info("="*80)
        self.logger.info(f"INICIANDO SISTEMA - AMBIENTE: {self.ambiente.name}")
        self.logger.info(f"Data/Hora: {self.data_inicio}")
        self.logger.info(f"Sistema Operacional: {platform.system()} {platform.release()}")
        self.logger.info(f"Python Versão: {sys.version}")
        self.logger.info(f"PyTorch Versão: {torch.__version__}")
        self.logger.info("="*80)
        
        # Validar configurações iniciais
        self._validar_tudo()
        
        self._inicializado = True

    def _configurar_logger(self):
        """Configura o sistema de logging rotativo e output para console."""
        nome_arquivo_log = f"sistema_credito_{self.data_inicio.strftime('%Y%m%d_%H%M%S')}.log"
        caminho_completo_log = CAMINHO_LOGS / nome_arquivo_log
        
        formato = logging.Formatter(
            '%(asctime)s - %(name)s - [%(levelname)s] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Handler Arquivo
        file_handler = logging.FileHandler(caminho_completo_log, encoding='utf-8')
        file_handler.setFormatter(formato)
        file_handler.setLevel(logging.DEBUG)
        
        # Handler Console
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formato)
        console_handler.setLevel(logging.INFO)
        
        self.logger = logging.getLogger("AnaliseCreditoSul")
        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.logger.info(f"Logs sendo salvos em: {caminho_completo_log}")

    def _validar_tudo(self):
        """Executa todas as validações de configuração."""
        try:
            self.dados.validar_proporcoes()
            
            # Validações de Hardware vs Treino
            if self.treino.usar_mixed_precision and str(self.hardware.dispositivo) == "cpu":
                self.logger.warning("Mixed Precision (AMP) ativado mas rodando em CPU. Isso pode ser lento ou instável.")
            
            # Validações de Modelo
            if self.modelo.dimensao_embedding % self.modelo.num_cabecas_atencao != 0:
                raise ValueError("Dimensão do embedding deve ser divisível pelo número de cabeças de atenção.")
                
            self.logger.info("Todas as configurações foram validadas com sucesso.")
            
        except Exception as e:
            self.logger.critical(f"Erro na validação das configurações: {str(e)}")
            raise e

    def exportar_configuracao(self, caminho_arquivo: Optional[Union[str, Path]] = None):
        """Exporta a configuração atual para um arquivo JSON ou YAML."""
        config_dict = {
            "Geral": {
                "Ambiente": self.ambiente.name,
                "DataInicio": str(self.data_inicio)
            },
            "Hardware": asdict(self.hardware),
            "Dados": asdict(self.dados),
            "Modelo": asdict(self.modelo),
            "Treino": asdict(self.treino),
            "Relatorios": asdict(self.relatorios)
        }
        
        # Remover objetos não serializáveis do dict de Hardware (como device)
        if "dispositivo" in config_dict["Hardware"]:
            config_dict["Hardware"]["dispositivo"] = str(config_dict["Hardware"]["dispositivo"])
            
        if caminho_arquivo is None:
            caminho_arquivo = CAMINHO_LOGS / f"config_dump_{self.data_inicio.strftime('%Y%m%d_%H%M%S')}.json"
        
        caminho_arquivo = Path(caminho_arquivo)
        
        with open(caminho_arquivo, 'w', encoding='utf-8') as f:
            if caminho_arquivo.suffix == '.yaml' or caminho_arquivo.suffix == '.yml':
                yaml.dump(config_dict, f, default_flow_style=False)
            else:
                json.dump(config_dict, f, indent=4, ensure_ascii=False)
                
        self.logger.info(f"Configuração exportada para: {caminho_arquivo}")

    def carregar_configuracao(self, caminho_arquivo: Union[str, Path]):
        """Carrega configurações de um arquivo JSON/YAML e sobrescreve as atuais."""
        caminho_arquivo = Path(caminho_arquivo)
        if not caminho_arquivo.exists():
            self.logger.error(f"Arquivo de configuração não encontrado: {caminho_arquivo}")
            return
            
        try:
            with open(caminho_arquivo, 'r', encoding='utf-8') as f:
                if caminho_arquivo.suffix in ['.yaml', '.yml']:
                    dados_carregados = yaml.safe_load(f)
                else:
                    dados_carregados = json.load(f)
            
            # Atualização recursiva (simplificada aqui para demonstração)
            # Idealmente usaria uma biblioteca como 'pydantic' ou 'hydra'
            if "Dados" in dados_carregados:
                for k, v in dados_carregados["Dados"].items():
                    if hasattr(self.dados, k):
                        setattr(self.dados, k, v)
                        
            if "Modelo" in dados_carregados:
                for k, v in dados_carregados["Modelo"].items():
                    if hasattr(self.modelo, k):
                        setattr(self.modelo, k, v)
            
            if "Treino" in dados_carregados:
                for k, v in dados_carregados["Treino"].items():
                    if hasattr(self.treino, k):
                        setattr(self.treino, k, v)
            
            self.logger.info(f"Configuração atualizada a partir de {caminho_arquivo}")
            self._validar_tudo() # Revalidar após carga
            
        except Exception as e:
            self.logger.error(f"Falha ao carregar configuração: {str(e)}")

    def __repr__(self):
        return f"<ConfiguracaoGlobal: {self.ambiente.name} | GPU: {self.hardware.usar_gpu}>"

# ==============================================================================
# FUNÇÕES UTILITÁRIAS DE CONFIGURAÇÃO
# ==============================================================================

def definidor_sementes(seed: int = 42):
    """
    Define as sementes aleatórias para garantir reprodutibilidade total.
    Afeta: Python random, NumPy, PyTorch (CPU e GPU).
    """
    import random
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Garantir deterministicismo em operações de convolução (pode reduzir performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    logging.info(f"Sementes aleatórias fixadas em: {seed}")

def verificar_dependencias():
    """Verifica se as bibliotecas críticas estão instaladas e em versões compatíveis."""
    bibliotecas = {
        "torch": "2.0.0",
        "numpy": "1.21.0",
        "pandas": "1.3.0",
        "sklearn": "1.0.0",
        "matplotlib": "3.4.0",
        "seaborn": "0.11.0"
    }
    
    status = True
    for lib, versao_minima in bibliotecas.items():
        try:
            modulo = __import__(lib)
            versao_atual = getattr(modulo, "__version__")
            if versao_atual < versao_minima:
                logging.warning(f"Biblioteca {lib} está desatualizada. Atual: {versao_atual}, Mínima: {versao_minima}")
            else:
                logging.debug(f"Biblioteca {lib} OK ({versao_atual})")
        except ImportError:
            logging.critical(f"Biblioteca FALTANTE: {lib}. O sistema pode não funcionar corretamente.")
            status = False
            
    return status

# ==============================================================================
# MAIN TEST (EXECUÇÃO DIRETA)
# ==============================================================================

if __name__ == "__main__":
    # Teste rápido das funcionalidades do módulo
    print("--- Teste do Módulo de Configuração ---")
    
    # Inicializar configuração
    config = ConfiguracaoGlobal(AmbienteExecucao.DESENVOLVIMENTO)
    
    # Fixar sementes
    definidor_sementes(config.dados.seed_aleatoria)
    
    # Verificar hardware
    print(f"Info GPU: {config.hardware.obter_memoria_gpu()}")
    
    # Simular acesso a parâmetros
    print(f"Taxa de aprendizado: {config.treino.learning_rate_inicial}")
    print(f"Diretório de dados: {CAMINHO_DADOS}")
    
    # Exportar configuração
    config.exportar_configuracao()
    
    # Verificar dependências
    if verificar_dependencias():
        print("Dependências verificadas com sucesso.")
    else:
        print("Erros encontrados nas dependências.")
        
    print("--- Fim do Teste ---")
