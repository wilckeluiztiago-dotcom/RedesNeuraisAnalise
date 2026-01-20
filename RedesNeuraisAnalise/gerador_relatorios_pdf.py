#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gerador de Relatórios PDF
-------------------------
Gera relatórios técnicos e executivos em PDF com os resultados da modelagem.
Utiliza a biblioteca FPDF para montar o layout programaticamente, incluindo
gráficos, tabelas de métricas e texto explicativo.

Seções do Relatório:
1. Resumo Executivo (KPIs, Aprovação/Reprovação).
2. Detalhes Técnicos (Arquitetura, AUC, KS).
3. Interpretabilidade (SHAP, Features Importantes).
4. Monitoramento de Bias (Diferença de score por região).

Autor: Luiz Tiago Wilcke
"""

import os
from fpdf import FPDF
from datetime import datetime
import pandas as pd
import logging

logger = logging.getLogger("AnaliseCreditoSul.Relatorios")

class RelatorioCreditoPDF(FPDF):
    def header(self):
        # Logo (se tivesse)
        # self.image('logo.png', 10, 8, 33)
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Relatório de Risco de Crédito - Região Sul', 0, 1, 'C')
        self.set_font('Arial', 'I', 10)
        self.cell(0, 5, f'Gerado em: {datetime.now().strftime("%d/%m/%Y %H:%M")}', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Página {self.page_no()}/{{nb}} - Confidencial', 0, 0, 'C')

    def chapter_title(self, label):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 6, f'  {label}', 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, texto):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 5, texto)
        self.ln()

    def add_table_metrics(self, metrics_dict):
        self.set_font('Arial', 'B', 11)
        self.cell(0, 6, "Principais Indicadores (KPIs):", 0, 1)
        self.set_font('Courier', '', 10)
        
        for k, v in metrics_dict.items():
            valor_fmt = f"{v:.4f}" if isinstance(v, float) else str(v)
            self.cell(50, 6, f"{k}:", 1)
            self.cell(40, 6, valor_fmt, 1)
            self.ln()
        self.ln(5)

class GeradorPDF:
    """Orquestrador da geração."""
    
    def __init__(self, output_dir="relatorios"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def gerar_relatorio_modelo(
        self, 
        metricas: dict, 
        caminhos_graficos: list, 
        comentarios: str = ""
    ):
        pdf = RelatorioCreditoPDF()
        pdf.alias_nb_pages()
        pdf.add_page()
        
        # Seção 1: Resumo
        pdf.chapter_title("1. Resumo da Performance")
        texto_resumo = (
            "Este modelo foi treinado com dados da região Sul (PR, SC, RS) focando "
            "na redução de inadimplência (Falsos Negativos) enquanto mantem alta taxa de aprovação. "
            f"O KS atingido de {metricas.get('KS', 0):.1f} indica {self._avaliar_ks(metricas.get('KS', 0))} capacidade de separação."
        )
        pdf.chapter_body(texto_resumo)
        
        # Tabela Metricas
        pdf.add_table_metrics(metricas)
        
        # Seção 2: Gráficos
        pdf.chapter_title("2. Visualizações Técnicas")
        
        y_pos = pdf.get_y()
        for img_path in caminhos_graficos:
            if os.path.exists(img_path):
                # Verificar espaço na pagina
                if y_pos > 200:
                    pdf.add_page()
                    y_pos = 20
                    
                pdf.image(img_path, x=10, y=y_pos, w=180)
                y_pos += 100 # Altura estimada da imagem
            else:
                pdf.chapter_body(f"[Imagem não encontrada: {img_path}]")
                
        # Seção 3: Conclusão
        pdf.add_page()
        pdf.chapter_title("3. Conclusões e Recomendações")
        
        if not comentarios:
            comentarios = "O modelo apresenta estabilidade estatística e está apto para operação assistida (Shadow Mode)."
            
        pdf.chapter_body(comentarios)
        
        # Assinatura
        pdf.ln(20)
        pdf.cell(0, 5, "_______________________________", 0, 1, 'R')
        pdf.cell(0, 5, "Luiz Tiago Wilcke", 0, 1, 'R')
        pdf.cell(0, 5, "Cientista de Dados Responsável", 0, 1, 'R')

        filename = f"{self.output_dir}/Relatorio_Analise_Credito_{datetime.now().strftime('%Y%m%d')}.pdf"
        pdf.output(filename)
        logger.info(f"Relatório PDF gerado em {filename}")
        return filename

    def _avaliar_ks(self, ks):
        if ks > 50: return "EXCEPCIONAL"
        if ks > 40: return "OTIMA"
        if ks > 30: return "BOA"
        return "REGULAR"

if __name__ == "__main__":
    # Teste
    gen = GeradorPDF()
    dummy_metrics = {"AUC": 0.85, "Gini": 0.70, "KS": 45.2, "Aprovacao": "32%"}
    gen.gerar_relatorio_modelo(dummy_metrics, [])
