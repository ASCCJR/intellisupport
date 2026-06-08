"""Gera o corpus sintetico do IntelliSupport (manutencao industrial) em PDF + SLA em JSON.

Dados 100% sinteticos (sem confidencialidade). Saida:
  data/corpus/*.pdf   -> base de conhecimento tecnica (RAG)
  data/sla_data.json  -> tabela de SLA por cliente (tool lookup_sla)

Uso: python gerar_corpus.py
"""

from __future__ import annotations

import json
from pathlib import Path

from fpdf import FPDF

CORPUS_DIR = Path("data/corpus")
DATA_DIR = Path("data")


def _s(txt: str) -> str:
    """Sanitiza p/ latin-1 (fontes core do fpdf nao aceitam alguns unicode)."""
    repl = {"—": "-", "–": "-", "•": "-", "…": "...",
            "→": "->", "“": '"', "”": '"', "‘": "'",
            "’": "'", "×": "x", "≥": ">=", "≤": "<=",
            "±": "+/-"}
    for a, b in repl.items():
        txt = txt.replace(a, b)
    return txt


def gerar_pdf(nome: str, titulo: str, secoes: list[tuple[str, list[str]]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 9, _s(titulo))
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, _s("IntelliSupport - Base de Conhecimento Tecnica (documento sintetico para fins de demonstracao)"))
    pdf.ln(3)
    for heading, paras in secoes:
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, _s(heading))
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 10)
        for p in paras:
            pdf.multi_cell(0, 5.5, _s(p))
            pdf.ln(0.5)
        pdf.ln(2)
    out = CORPUS_DIR / nome
    pdf.output(str(out))
    print(f"  gerado: {out}  ({pdf.page_no()} pag.)")


# ===================================================================== DOC 1
MOTOR = ("manual-motor-eletrico-trifasico.pdf", "Manual Tecnico - Motor Eletrico Trifasico de Inducao", [
    ("1. Especificacoes Gerais", [
        "Modelo de referencia: motor de inducao trifasico, gaiola de esquilo, 4 polos, classe de isolamento F.",
        "Tensao nominal: 220/380 V. Frequencia: 60 Hz. Fator de servico: 1.15.",
        "Faixa de potencia coberta neste manual: 1 cv a 50 cv (0.75 kW a 37 kW).",
    ]),
    ("2. Parametros de Operacao Normal", [
        "Corrente: deve permanecer dentro da corrente nominal de placa (In). Picos acima de 1.15 x In de forma continua indicam sobrecarga.",
        "Temperatura da carcaca: ate 80 C em regime. Acima de 90 C investigar ventilacao e carga.",
        "Vibracao: ate 2.8 mm/s RMS (ISO 10816, classe media). Acima disso, investigar alinhamento e rolamento.",
        "Ruido: zumbido eletrico uniforme e esperado. Ruido metalico, batida ou assobio indicam falha mecanica.",
    ]),
    ("3. Manutencao Preventiva", [
        "Mensal: inspecao visual, limpeza das aletas de ventilacao, verificacao de aperto dos bornes.",
        "Trimestral: medicao de corrente nas 3 fases (desbalanceamento aceitavel <= 5%), medicao de temperatura.",
        "Semestral: lubrificacao de rolamentos com graxa de poliureia (nao misturar tipos de graxa).",
        "Anual: teste de resistencia de isolamento (megger). Valor minimo recomendado: 1 Mohm + (1 Mohm por kV).",
    ]),
    ("4. Falhas Comuns - Diagnostico", [
        "SUPERAQUECIMENTO: causas mais provaveis - (a) sobrecarga mecanica, (b) ventilacao obstruida, (c) desbalanceamento de fases > 5%, (d) tensao de alimentacao fora de faixa, (e) rolamento travando. Acao: medir corrente nas 3 fases, conferir carga e limpeza das aletas.",
        "VIBRACAO EXCESSIVA: causas - desalinhamento eixo/carga, desbalanceamento do rotor, rolamento gasto, base/fixacao solta. Acao: medir vibracao, verificar alinhamento a laser, inspecionar rolamento (ruido/temperatura).",
        "MOTOR NAO PARTE: causas - falta de uma fase, protecao termica atuada, capacitor (se monofasico), rotor travado, contator com defeito. Acao: verificar tensao nas 3 fases na chegada do motor, testar contator.",
        "DISJUNTOR DESARMA NA PARTIDA: causas - corrente de partida elevada por carga alta, ajuste do rele muito baixo, curto entre espiras. Acao: conferir ajuste do rele termico (1.0 a 1.15 x In) e medir isolamento.",
        "RUIDO METALICO/ASSOBIO: tipicamente rolamento no fim de vida ou falta de lubrificacao. Acao: lubrificar ou substituir rolamento; medir temperatura do mancal.",
    ]),
    ("5. Tabela Sintoma -> Causa Provavel -> Acao", [
        "Carcaca muito quente + corrente alta -> sobrecarga -> reduzir carga / verificar acoplamento.",
        "Carcaca quente + corrente normal -> ventilacao obstruida -> limpar aletas e ventoinha.",
        "Vibra e esquenta o mancal -> rolamento -> substituir rolamento.",
        "Nao parte e nao faz ruido -> falta de fase / contator -> medir tensao, testar contator.",
        "Nao parte e zumbe -> rotor travado / falta de fase -> destravar carga, medir fases.",
    ]),
])

# ===================================================================== DOC 2
COMPRESSOR = ("manual-compressor-parafuso.pdf", "Manual Tecnico - Compressor de Ar de Parafuso Rotativo", [
    ("1. Especificacoes Gerais", [
        "Compressor de parafuso rotativo lubrificado a oleo, acionamento por motor eletrico trifasico.",
        "Pressao de trabalho tipica: 7 a 10 bar. Temperatura do oleo em regime: 75 a 95 C.",
        "Reservatorio separador de oleo com valvula de pressao minima e valvula termostatica.",
    ]),
    ("2. Manutencao Preventiva", [
        "A cada 500 h: inspecao de vazamentos, dreno de condensado, verificacao do filtro de ar.",
        "A cada 2000 h: troca de oleo, troca do filtro de oleo e do filtro de ar.",
        "A cada 4000 h ou 1 ano: troca do elemento separador de oleo (causa comum de consumo alto de oleo).",
        "Verificar tensao das correias (quando aplicavel) e estado do acoplamento.",
    ]),
    ("3. Falhas Comuns - Diagnostico", [
        "PRESSAO BAIXA / NAO ATINGE PRESSAO: causas - vazamento na rede, filtro de ar saturado, valvula de admissao nao abre totalmente, demanda maior que a capacidade. Acao: teste de estanqueidade da rede, trocar filtro de ar, inspecionar valvula de admissao.",
        "SUPERAQUECIMENTO / ALARME DE ALTA TEMPERATURA: causas - nivel de oleo baixo, radiador/trocador sujo, valvula termostatica travada, ventilacao do ambiente insuficiente. Acao: conferir nivel de oleo, limpar trocador, testar termostato.",
        "CONSUMO ALTO DE OLEO / OLEO NA LINHA: causa principal - elemento separador saturado ou rompido; tambem retorno de oleo (scavenge) entupido. Acao: substituir separador, limpar linha de retorno.",
        "COMPRESSOR NAO PARTE: causas - rele termico atuado, falta de fase, pressostato/controlador, porta de manutencao aberta (intertravamento). Acao: verificar tensao trifasica, rearmar protecoes, conferir intertravamentos.",
        "RUIDO/VIBRACAO ANORMAL: causas - rolamento do bloco de parafuso, acoplamento, fixacao. Acao: medir vibracao, inspecionar acoplamento.",
    ]),
    ("4. Severidade Tipica", [
        "Critica: superaquecimento com parada (risco de dano ao bloco) ou oleo contaminando a rede.",
        "Alta: nao atinge pressao em linha de producao parada.",
        "Media: consumo de oleo elevado sem parada.",
        "Baixa: ajuste de pressostato, duvida de operacao.",
    ]),
])

# ===================================================================== DOC 3
BOMBA = ("manual-bomba-centrifuga.pdf", "Manual Tecnico - Bomba Centrifuga", [
    ("1. Especificacoes Gerais", [
        "Bomba centrifuga horizontal, acionada por motor eletrico, com selo mecanico.",
        "Parametros de projeto definidos pela curva da bomba (vazao x altura manometrica). Operar proximo ao ponto de melhor eficiencia (BEP).",
    ]),
    ("2. Cavitacao", [
        "Sintomas: ruido de 'pedras passando', vibracao, queda de vazao/pressao, erosao do rotor.",
        "Causas: NPSH disponivel menor que o requerido, sucao obstruida ou filtro sujo, altura de sucao excessiva, temperatura do fluido alta, recirculacao em vazao muito baixa.",
        "Acao: abrir/limpar a sucao, reduzir altura de sucao, garantir submergencia, operar mais proximo do BEP.",
    ]),
    ("3. Selo Mecanico e Vazamentos", [
        "Gotejamento continuo pelo selo indica selo gasto ou faces danificadas (operacao a seco, particulado).",
        "Acao: substituir o selo mecanico; verificar se houve operacao a seco; instalar protecao contra marcha em seco.",
    ]),
    ("4. Vibracao e Desalinhamento", [
        "Causas: desalinhamento entre motor e bomba, desbalanceamento do rotor, rolamento gasto, base solta, cavitacao.",
        "Acao: alinhamento a laser, balanceamento, inspecao de rolamento e fixacao.",
    ]),
    ("5. Tabela Sintoma -> Causa -> Acao", [
        "Ruido de cascalho + perda de vazao -> cavitacao -> liberar sucao / corrigir NPSH.",
        "Goteja pelo eixo -> selo mecanico gasto -> substituir selo.",
        "Vibra muito -> desalinhamento / rolamento -> alinhar / trocar rolamento.",
        "Nao recalca apesar de girar -> falta de escorva (prime) / rotor obstruido -> escorvar / desobstruir.",
    ]),
])

# ===================================================================== DOC 4
INVERSOR = ("manual-inversor-frequencia.pdf", "Manual Tecnico - Inversor de Frequencia (VFD)", [
    ("1. Visao Geral", [
        "Inversor de frequencia (variador de velocidade) controla a rotacao do motor variando frequencia e tensao.",
        "Parametros tipicos: P001 frequencia minima, P002 frequencia maxima, P003 tempo de aceleracao, P004 tempo de desaceleracao, P005 corrente nominal do motor.",
    ]),
    ("2. Codigos de Falha (alarmes)", [
        "F001 SOBRECORRENTE: corrente de saida acima do limite. Causas: aceleracao rapida demais, curto na saida, motor travado, carga excessiva. Acao: aumentar tempo de aceleracao (P003), verificar cabos e motor.",
        "F002 SOBRETENSAO DC: tensao do barramento CC alta. Causas: desaceleracao rapida (energia regenerativa), tensao de rede alta. Acao: aumentar tempo de desaceleracao (P004) ou instalar resistor de frenagem.",
        "F003 SUBTENSAO: tensao de entrada baixa ou queda de fase de alimentacao. Acao: medir tensao de rede, verificar contatos de entrada.",
        "F004 SOBRETEMPERATURA: dissipador do inversor quente. Causas: ventilador do inversor parado, dissipador sujo, ambiente quente. Acao: limpar dissipador, trocar ventilador, melhorar ventilacao do painel.",
        "F005 SOBRECARGA: I x t excedido (carga alta por tempo prolongado). Acao: conferir carga mecanica e parametro P005.",
        "F006 FALHA DE FASE DE SAIDA: cabo ou conexao de saida interrompida. Acao: verificar cabos motor-inversor.",
        "F007 CURTO-CIRCUITO DE SAIDA: curto entre fases ou fase-terra. Acao: NAO religar; medir isolamento do motor e cabos antes de rearmar.",
    ]),
    ("3. Procedimento de Reset", [
        "1. Anotar o codigo de falha exibido. 2. Remover a causa raiz. 3. Pressionar RESET ou desligar/religar a alimentacao apos 30 s. 4. Se a falha repetir imediatamente, NAO insistir - escalar para tecnico (risco de dano de potencia).",
    ]),
    ("4. Diagnostico Rapido por Codigo", [
        "Falha so na aceleracao -> F001 -> aumentar P003.",
        "Falha so na parada/desaceleracao -> F002 -> aumentar P004 ou resistor de frenagem.",
        "Falha aleatoria + painel quente -> F004 -> ventilador/limpeza.",
        "Falha imediata ao dar partida -> F007/curto -> medir isolamento, nao religar.",
    ]),
])

# ===================================================================== DOC 5
DIAGNOSTICO = ("procedimentos-diagnostico.pdf", "Procedimentos de Diagnostico e Triagem de Chamados", [
    ("1. Fluxo de Atendimento", [
        "1. Identificar o equipamento (motor, compressor, bomba, inversor). 2. Coletar sintoma e codigo/alarme se houver. 3. Classificar severidade e prioridade. 4. Consultar a base de conhecimento. 5. Aplicar acao corretiva ou escalar.",
    ]),
    ("2. Classificacao de Severidade", [
        "CRITICA: parada de producao, risco de seguranca, ou risco de dano maior ao equipamento (ex: superaquecimento com fumaca, curto de saida em inversor).",
        "ALTA: equipamento parado sem risco imediato, mas afetando a operacao (ex: bomba nao recalca).",
        "MEDIA: degradacao de desempenho sem parada (ex: consumo de oleo alto, vibracao moderada).",
        "BAIXA: duvida de operacao, ajuste de parametro, pedido de informacao.",
    ]),
    ("3. Definicao de Prioridade", [
        "Prioridade = funcao da severidade + criticidade do ativo + SLA do cliente.",
        "P1 (imediata): severidade critica OU cliente com SLA premium parado.",
        "P2 (alta): severidade alta em ativo importante.",
        "P3 (normal): severidade media.",
        "P4 (baixa): severidade baixa / informativo.",
    ]),
    ("4. Quando Escalar para Tecnico Especializado", [
        "Falha eletrica de potencia que repete apos reset (ex: F007 curto de saida).",
        "Necessidade de intervencao mecanica (troca de rolamento, selo, alinhamento a laser).",
        "Risco de seguranca ou suspeita de dano estrutural.",
        "Sintoma nao coberto pela base de conhecimento.",
    ]),
])

# ===================================================================== DOC 6
HISTORICO = ("historico-solucoes.pdf", "Historico de Solucoes - Chamados Resolvidos (Known Issues)", [
    ("Registros de chamados encerrados", [
        "TKT-1001 | Motor | Sintoma: carcaca muito quente e disjuntor desarmando. Causa raiz: aletas de ventilacao obstruidas por poeira. Solucao: limpeza das aletas e ventoinha. Tempo: 1h. Severidade: media.",
        "TKT-1002 | Inversor | Sintoma: alarme F002 ao parar a esteira. Causa raiz: tempo de desaceleracao curto gerando sobretensao. Solucao: P004 aumentado de 3s para 8s. Tempo: 30min. Severidade: media.",
        "TKT-1003 | Bomba | Sintoma: ruido de cascalho e perda de vazao. Causa raiz: filtro de sucao saturado (cavitacao). Solucao: limpeza do filtro de sucao. Tempo: 45min. Severidade: alta.",
        "TKT-1004 | Compressor | Sintoma: oleo aparecendo na linha de ar. Causa raiz: elemento separador de oleo rompido. Solucao: troca do separador. Tempo: 2h. Severidade: alta.",
        "TKT-1005 | Inversor | Sintoma: F001 toda vez que da partida na bomba. Causa raiz: tempo de aceleracao curto para a inercia da carga. Solucao: P003 ajustado de 2s para 6s. Tempo: 20min. Severidade: media.",
        "TKT-1006 | Motor | Sintoma: vibracao e ruido metalico no lado acoplado. Causa raiz: rolamento no fim de vida. Solucao: substituicao do rolamento. Tempo: 3h. Severidade: alta.",
        "TKT-1007 | Compressor | Sintoma: nao atinge 7 bar. Causa raiz: vazamento em engate rapido na rede. Solucao: troca do engate. Tempo: 1h. Severidade: media.",
        "TKT-1008 | Inversor | Sintoma: F004 intermitente a tarde. Causa raiz: ventilador interno do inversor parado + painel quente. Solucao: troca do ventilador e limpeza do dissipador. Tempo: 1h30. Severidade: media.",
        "TKT-1009 | Bomba | Sintoma: gotejamento continuo pelo eixo. Causa raiz: selo mecanico gasto apos marcha em seco. Solucao: troca do selo + protecao contra marcha em seco. Tempo: 2h30. Severidade: alta.",
        "TKT-1010 | Motor | Sintoma: motor nao parte e nao faz ruido. Causa raiz: falta de uma fase por contato queimado no contator. Solucao: troca do contator. Tempo: 1h. Severidade: critica (linha parada).",
        "TKT-1011 | Inversor | Sintoma: F007 ao energizar, religando em curto. Causa raiz: cabo de saida com isolamento comprometido (curto fase-terra). Solucao: troca do cabo; escalado para eletricista. Tempo: 4h. Severidade: critica.",
        "TKT-1012 | Compressor | Sintoma: alarme de alta temperatura do oleo. Causa raiz: valvula termostatica travada fechada. Solucao: troca da termostatica. Tempo: 1h30. Severidade: alta.",
        "TKT-1013 | Motor | Sintoma: corrente desbalanceada entre as 3 fases (>10%). Causa raiz: conexao frouxa em um borne. Solucao: reaperto e limpeza dos bornes. Tempo: 40min. Severidade: media.",
        "TKT-1014 | Bomba | Sintoma: bomba gira mas nao recalca. Causa raiz: perda de escorva (entrada de ar na sucao). Solucao: reescorva e vedacao da sucao. Tempo: 1h. Severidade: alta.",
        "TKT-1015 | Inversor | Sintoma: F003 subtensao toda manha. Causa raiz: queda de tensao na rede no horario de pico de partida da planta. Solucao: realocacao de cargas + ajuste de tolerancia. Tempo: escalado a eletricista. Severidade: media.",
        "TKT-1016 | Compressor | Sintoma: nao parte apos manutencao. Causa raiz: porta de manutencao aberta acionando intertravamento de seguranca. Solucao: fechamento correto da porta. Tempo: 10min. Severidade: baixa.",
        "TKT-1017 | Motor | Sintoma: assobio agudo e mancal quente. Causa raiz: falta de lubrificacao do rolamento. Solucao: lubrificacao com graxa de poliureia. Tempo: 30min. Severidade: media.",
        "TKT-1018 | Inversor | Sintoma: motor nao atinge a rotacao configurada. Causa raiz: parametro de frequencia maxima (P002) limitado. Solucao: ajuste de P002. Tempo: 20min. Severidade: baixa.",
        "TKT-1019 | Bomba | Sintoma: vibracao alta logo apos troca de rolamento. Causa raiz: desalinhamento motor-bomba. Solucao: alinhamento a laser. Tempo: 2h. Severidade: media.",
        "TKT-1020 | Compressor | Sintoma: consumo de energia subiu sem mudanca de carga. Causa raiz: filtro de ar saturado aumentando o trabalho. Solucao: troca do filtro de ar. Tempo: 30min. Severidade: media.",
        "TKT-1021 | Inversor | Sintoma: F005 sobrecarga apos aumento de producao. Causa raiz: carga mecanica acima do dimensionamento do motor. Solucao: revisao de processo + ajuste de P005. Tempo: escalado a engenharia. Severidade: media.",
        "TKT-1022 | Motor | Sintoma: cheiro de queimado e parada. Causa raiz: queima de enrolamento por curto entre espiras. Solucao: rebobinamento do motor. Tempo: motor enviado a oficina. Severidade: critica.",
        "TKT-1023 | Bomba | Sintoma: erosao visivel no rotor. Causa raiz: cavitacao prolongada nao tratada. Solucao: troca do rotor + correcao de NPSH. Tempo: 4h. Severidade: alta.",
        "TKT-1024 | Compressor | Sintoma: agua no ar comprimido. Causa raiz: dreno automatico de condensado entupido. Solucao: limpeza do dreno. Tempo: 30min. Severidade: media.",
        "TKT-1025 | Inversor | Sintoma: painel desliga sozinho em dias quentes. Causa raiz: F004 por ventilacao insuficiente do painel. Solucao: instalacao de exaustor no painel. Tempo: 3h. Severidade: media.",
        "TKT-1026 | Motor | Sintoma: rele termico desarma apos 10 min de operacao. Causa raiz: ajuste do rele abaixo da corrente nominal. Solucao: reajuste do rele para 1.1 x In. Tempo: 15min. Severidade: baixa.",
        "TKT-1027 | Bomba | Sintoma: vibracao apenas em vazao baixa. Causa raiz: recirculacao interna (operacao longe do BEP). Solucao: ajuste do ponto de operacao. Tempo: 1h. Severidade: baixa.",
        "TKT-1028 | Compressor | Sintoma: partida frequente e curta (ciclo curto). Causa raiz: vazamento na rede e ajuste de pressostato estreito. Solucao: vedacao + ajuste de banda do pressostato. Tempo: 1h30. Severidade: media.",
        "TKT-1029 | Inversor | Sintoma: ruido de motor estranho com inversor. Causa raiz: frequencia de chaveamento (PWM) baixa. Solucao: ajuste da frequencia de chaveamento. Tempo: 20min. Severidade: baixa.",
        "TKT-1030 | Motor | Sintoma: aquecimento so em uma fase do cabo. Causa raiz: conexao de alta resistencia (borne oxidado). Solucao: limpeza e reaperto. Tempo: 30min. Severidade: media.",
    ]),
])

# ===================================================================== DOC 7
SEGURANCA = ("procedimentos-seguranca-loto.pdf", "Procedimentos de Seguranca - Bloqueio e Etiquetagem (LOTO)", [
    ("1. Conceito de LOTO (Lockout/Tagout)", [
        "LOTO e o procedimento de bloqueio e etiquetagem de fontes de energia antes de qualquer manutencao.",
        "Objetivo: garantir que o equipamento nao possa ser energizado ou acionado acidentalmente durante a intervencao.",
        "Regra de ouro: nenhuma manutencao mecanica ou eletrica sem bloqueio efetivo das energias perigosas.",
    ]),
    ("2. Energias Perigosas a Controlar", [
        "Eletrica: desligar e bloquear o disjuntor/seccionadora; confirmar ausencia de tensao com detector.",
        "Mecanica: travar partes moveis (rotor, eixo) e bloquear contra movimento gravitacional.",
        "Pneumatica: aliviar a pressao do reservatorio e da rede; bloquear a valvula de admissao do compressor.",
        "Hidraulica: aliviar pressao do sistema; bloquear a bomba.",
        "Termica: aguardar resfriamento de superficies quentes (motor, oleo do compressor) antes do contato.",
    ]),
    ("3. Sequencia de Bloqueio (6 passos)", [
        "1. Notificar os envolvidos sobre a parada. 2. Desligar o equipamento pelo comando normal. 3. Isolar a fonte de energia (seccionadora/valvula). 4. Aplicar cadeado e etiqueta individual. 5. Dissipar energia residual (capacitores do inversor, pressao, energia mecanica). 6. Testar (tentar partir pelo comando) para confirmar bloqueio.",
        "Atencao especial ao inversor de frequencia: o barramento CC retem tensao por varios minutos apos o desligamento. Aguardar o tempo indicado e medir antes de tocar.",
    ]),
    ("4. EPIs por Tipo de Servico", [
        "Eletrico: luva isolante classe adequada, calcado de seguranca, vestimenta antichama quando aplicavel.",
        "Mecanico: luva de protecao mecanica, oculos, protetor auricular em areas ruidosas.",
        "Trabalho com oleo/fluidos: luva quimica, oculos, contencao de derramamento.",
    ]),
    ("5. Quando Parar e Escalar (Seguranca)", [
        "Sinais de fumaca, cheiro de queimado ou faiscamento -> desenergizar e escalar; nao religar.",
        "Suspeita de curto fase-terra (ex: F007 no inversor) -> nao rearmar; chamar eletricista.",
        "Vazamento de fluido sob pressao -> isolar a area, bloquear a fonte.",
    ]),
])

# ===================================================================== DOC 8
FAQ = ("faq-operadores.pdf", "FAQ - Perguntas Frequentes de Operadores", [
    ("Operacao geral", [
        "P: O motor esta quente ao toque, e normal? R: Carcaca ate cerca de 80 C e normal em regime. Se estiver quente demais para encostar a mao por 3 segundos, abrir chamado - pode ser ventilacao obstruida ou sobrecarga.",
        "P: Posso religar o equipamento depois que a protecao desarmou? R: Sim, uma vez, apos verificar a causa aparente. Se desarmar de novo, NAO insistir - abrir chamado.",
        "P: Com que frequencia devo drenar o condensado do compressor? R: Diariamente, ou conforme o dreno automatico. Acumulo de agua reduz a qualidade do ar e corroi a rede.",
    ]),
    ("Inversor de frequencia", [
        "P: Como faco para resetar o inversor? R: Anote o codigo de falha, remova a causa, pressione RESET ou desligue/religue apos 30 segundos. Se a falha voltar na hora, escale.",
        "P: O que significa o codigo F002? R: Sobretensao no barramento CC, geralmente por desaceleracao rapida. Aumentar o tempo de desaceleracao (P004) costuma resolver.",
        "P: O que significa o codigo F004? R: Sobretemperatura do inversor. Verificar ventilador interno e limpeza do dissipador/painel.",
        "P: Apareceu F007, posso so resetar? R: Nao. F007 e curto na saida - religar pode danificar o inversor. Abrir chamado para eletricista.",
    ]),
    ("Bomba e compressor", [
        "P: A bomba esta fazendo barulho de cascalho, o que e? R: Sinal classico de cavitacao. Verificar filtro/valvula de sucao entupidos. Abrir chamado se persistir.",
        "P: O compressor nao atinge a pressao de sempre. O que verificar antes de abrir chamado? R: Filtro de ar saturado e vazamentos visiveis na rede (engates, mangueiras).",
        "P: Estou vendo oleo na linha de ar, e grave? R: Sim, indica separador de oleo comprometido. Abrir chamado de severidade alta.",
    ]),
    ("Chamados e SLA", [
        "P: Qual o tempo de resposta do meu chamado? R: Depende do plano de SLA do seu contrato (Premium, Standard ou Basico). O atendente consulta o SLA do cliente ao abrir o chamado.",
        "P: O que define a prioridade do meu chamado? R: A combinacao de severidade do problema, criticidade do equipamento e o SLA do cliente.",
    ]),
])

# ===================================================================== DOC 9
CRONOGRAMA = ("cronograma-manutencao-preventiva.pdf", "Cronograma de Manutencao Preventiva por Equipamento", [
    ("1. Motor Eletrico Trifasico", [
        "Diario: ouvir ruido anormal, sentir vibracao na carcaca, observar disjuntor.",
        "Mensal: limpeza das aletas e ventoinha, reaperto de bornes, inspecao visual de cabos.",
        "Trimestral: medir corrente nas 3 fases (desbalanceamento <= 5%), medir temperatura da carcaca.",
        "Semestral: lubrificar rolamentos com graxa de poliureia (quantidade conforme tamanho do mancal).",
        "Anual: teste de isolamento (megger), inspecao do acoplamento, verificacao de alinhamento.",
    ]),
    ("2. Compressor de Parafuso", [
        "Diario: drenar condensado, verificar nivel de oleo, observar pressao e temperatura.",
        "500 h: inspecao de vazamentos, limpeza externa do trocador, verificar filtro de ar.",
        "2000 h: troca de oleo, troca do filtro de oleo e do filtro de ar.",
        "4000 h ou anual: troca do elemento separador de oleo, inspecao de correias e acoplamento.",
    ]),
    ("3. Bomba Centrifuga", [
        "Diario: observar vazamento pelo selo, ruido de cavitacao, vibracao.",
        "Mensal: verificar alinhamento aparente, estado da base e chumbadores.",
        "Trimestral: inspecao do selo mecanico, medicao de vibracao.",
        "Anual: inspecao de rolamentos, verificacao do rotor (desgaste/erosao), alinhamento a laser.",
    ]),
    ("4. Inversor de Frequencia", [
        "Mensal: limpeza do dissipador e do painel, verificar funcionamento do ventilador interno.",
        "Trimestral: reaperto de conexoes de potencia, conferir temperatura do painel.",
        "Semestral: backup dos parametros, inspecao de capacitores (sinais de inchaco/vazamento).",
        "Anual: medicao de tensao de barramento, revisao geral do painel eletrico.",
    ]),
    ("5. Boas Praticas Gerais", [
        "Registrar toda intervencao no historico (equipamento, sintoma, causa raiz, solucao, tempo).",
        "Nunca pular o procedimento de bloqueio LOTO antes de manutencao.",
        "Manter pecas de desgaste em estoque minimo: rolamentos, selos, filtros, correias, ventiladores.",
    ]),
])

# ===================================================================== DOC 10
PARAMETROS = ("parametros-referencia.pdf", "Parametros de Referencia e Limites de Operacao", [
    ("1. Motor Eletrico Trifasico", [
        "Corrente: dentro da corrente nominal de placa (In). Limite continuo: 1.15 x In (fator de servico).",
        "Temperatura da carcaca: normal ate 80 C; investigar acima de 90 C.",
        "Desbalanceamento de corrente entre fases: aceitavel <= 5%.",
        "Vibracao (ISO 10816): bom <= 1.8 mm/s; aceitavel <= 2.8 mm/s; alarme acima de 4.5 mm/s.",
        "Isolamento minimo: 1 Mohm + 1 Mohm por kV de tensao nominal.",
    ]),
    ("2. Compressor de Parafuso", [
        "Pressao de trabalho: 7 a 10 bar conforme aplicacao.",
        "Temperatura do oleo em regime: 75 a 95 C; alarme tipico em 105-110 C.",
        "Nivel de oleo: dentro da faixa do visor; repor com o mesmo tipo especificado.",
        "Intervalo de troca de oleo: 2000 h (ou conforme analise de oleo).",
    ]),
    ("3. Bomba Centrifuga", [
        "Operar proximo ao ponto de melhor eficiencia (BEP) da curva.",
        "NPSH disponivel deve ser maior que o NPSH requerido (margem >= 0.5 m).",
        "Vibracao: aceitavel <= 2.8 mm/s; investigar acima.",
        "Temperatura do mancal: ate cerca de 70 C.",
    ]),
    ("4. Inversor de Frequencia - Parametros", [
        "P001 frequencia minima: tipico 0 a 10 Hz conforme aplicacao.",
        "P002 frequencia maxima: tipico 60 Hz (nao exceder a nominal do motor sem analise).",
        "P003 tempo de aceleracao: aumentar se ocorrer F001 na partida (cargas de alta inercia).",
        "P004 tempo de desaceleracao: aumentar se ocorrer F002 na parada.",
        "P005 corrente nominal do motor: ajustar conforme a placa do motor (protecao termica).",
    ]),
    ("5. Limites que Disparam Alarme no Inversor", [
        "F001 sobrecorrente; F002 sobretensao CC; F003 subtensao; F004 sobretemperatura; F005 sobrecarga (I x t); F006 falha de fase de saida; F007 curto de saida.",
    ]),
])

DOCS = [MOTOR, COMPRESSOR, BOMBA, INVERSOR, DIAGNOSTICO, HISTORICO, SEGURANCA, FAQ, CRONOGRAMA, PARAMETROS]

# ===================================================================== SLA
SLA = {
    "MetalForja Industria": {"plano": "Premium", "tempo_resposta_h": 2, "cobertura": "24x7", "prioridade_base": "P1"},
    "PetroSul Refino": {"plano": "Premium", "tempo_resposta_h": 2, "cobertura": "24x7", "prioridade_base": "P1"},
    "AlimentosBoaVista": {"plano": "Standard", "tempo_resposta_h": 8, "cobertura": "8x5", "prioridade_base": "P2"},
    "TexBrasil Tecelagem": {"plano": "Standard", "tempo_resposta_h": 8, "cobertura": "8x5", "prioridade_base": "P3"},
    "CimentoSerra": {"plano": "Premium", "tempo_resposta_h": 4, "cobertura": "12x6", "prioridade_base": "P2"},
    "PlasticosNorte": {"plano": "Basico", "tempo_resposta_h": 24, "cobertura": "8x5", "prioridade_base": "P3"},
    "Aguasdo Vale Saneamento": {"plano": "Standard", "tempo_resposta_h": 8, "cobertura": "12x6", "prioridade_base": "P2"},
}


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    print("Gerando PDFs do corpus:")
    for nome, titulo, secoes in DOCS:
        gerar_pdf(nome, titulo, secoes)
    (DATA_DIR / "sla_data.json").write_text(json.dumps(SLA, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSLA: {len(SLA)} clientes -> {DATA_DIR / 'sla_data.json'}")
    print("Concluido.")


if __name__ == "__main__":
    main()
