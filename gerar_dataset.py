"""
IntelliSupport — Gerador de Dataset Sintético de Chamados Industriais
=====================================================================
Autor: Antonio
Versão: 1.0
Dependências: pip install faker pandas google-generativeai

Este script gera um dataset de chamados técnicos industriais simulados,
combinando dados estruturados (Faker) com textos naturais (Gemini API).

Uso:
    1. Configure sua GEMINI_API_KEY como variável de ambiente
    2. Execute: python gerar_dataset.py
    3. O CSV será salvo em data/chamados_sinteticos.csv
"""

import os
import json
import time
import random
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from faker import Faker

# ============================================================
# CONFIGURAÇÃO
# ============================================================

TOTAL_CHAMADOS = 600  # mais dado p/ classificador credivel (8b, ~115k tokens)
OUTPUT_DIR = Path("data")
OUTPUT_FILE = OUTPUT_DIR / "chamados_sinteticos.csv"
BATCH_SIZE = 15  # chamados por chamada de API (otimiza custo)
SEED = 42

random.seed(SEED)
fake = Faker("pt_BR")
Faker.seed(SEED)

# ============================================================
# DOMÍNIO: DADOS INDUSTRIAIS
# ============================================================

SEGMENTOS = {
    "metalurgia": 0.25,
    "alimentos_bebidas": 0.20,
    "petroquimica": 0.15,
    "automotivo": 0.20,
    "farmaceutico": 0.10,
    "papel_celulose": 0.10,
}

EQUIPAMENTOS = {
    "metalurgia": [
        ("Compressor de Ar Industrial", ["Schulz SRP-3050", "Atlas Copco GA-37", "Ingersoll Rand R55"]),
        ("Ponte Rolante", ["Demag EKKE", "Konecranes CXT", "GH Cranes GHB"]),
        ("Forno Industrial", ["Combustol FI-800", "Seco Warwick VT-500", "Ipsen TQ-700"]),
        ("Esteira Transportadora", ["Continental CBS-200", "Rulmeca TM-350", "Interroll MCP"]),
    ],
    "alimentos_bebidas": [
        ("Esteira Transportadora", ["Intralox S400", "Habasit M5060", "Rexnord FGS"]),
        ("Trocador de Calor", ["Alfa Laval M10", "GEA NT100", "APV ParaFlow R5"]),
        ("Bomba Centrífuga", ["KSB Etanorm", "Grundfos NK 50", "Xylem e-SV 10"]),
        ("CLP / Controlador", ["Siemens S7-1200", "Allen-Bradley CompactLogix", "Schneider M340"]),
    ],
    "petroquimica": [
        ("Bomba Centrífuga", ["KSB MegaCPK", "Sulzer CPE", "Flowserve INNOMAG"]),
        ("Válvula de Controle", ["Fisher Emerson DVC6200", "Metso Neles NDX", "Samson 3271"]),
        ("Compressor de Gás", ["Dresser-Rand DATUM", "MAN Turbo RG", "Siemens STC-SV"]),
        ("Instrumento de Medição", ["Endress+Hauser Promag", "Yokogawa EJA530", "ABB 266HSH"]),
    ],
    "automotivo": [
        ("Robô Industrial", ["FANUC R-2000iC", "ABB IRB 6700", "KUKA KR QUANTEC"]),
        ("Prensa Hidráulica", ["Schuler TwinServo", "AIDA NC1-2000", "Komatsu H2F-300"]),
        ("CLP / Controlador", ["Siemens S7-1500", "Rockwell ControlLogix", "Omron NX102"]),
        ("Sistema de Pintura", ["Dürr EcoRP", "ABB IRB 5500", "Fanuc P-250iB"]),
    ],
    "farmaceutico": [
        ("Sistema HVAC", ["Carrier 30XA", "Trane RTWD", "Johnson Controls YK"]),
        ("Bomba Dosadora", ["Prominent Sigma X", "Grundfos DME", "Milton Roy mROY"]),
        ("Autoclave", ["Steris Amsco Century", "Getinge GE-600", "Tuttnauer 5075ELV"]),
        ("CLP / Controlador", ["Siemens S7-1200", "Schneider M580", "Allen-Bradley MicroLogix"]),
    ],
    "papel_celulose": [
        ("Caldeira Industrial", ["Valmet Recovery Boiler", "Andritz PowerFluid", "B&W Stirling"]),
        ("Esteira Transportadora", ["Voith TissueFlex", "Valmet OptiRun", "Metso Conveyor"]),
        ("Bomba de Polpa", ["Sulzer AHLSTAR", "Andritz ACP", "Metso HM"]),
        ("Instrumento de Medição", ["Valmet Pulp Analyzer", "ABB Keit FTIR", "Yokogawa EJX"]),
    ],
}

CATEGORIAS = {
    "eletrica": 0.25,
    "mecanica": 0.30,
    "hidraulica": 0.15,
    "automacao": 0.20,
    "instrumentacao": 0.10,
}

# Disciplina (categoria) correlaciona com o EQUIPAMENTO, como na manutencao real.
# Distribuicao RUIDOSA (nao deterministica): o mesmo equipamento pode ter falhas de
# disciplinas diferentes -> o classificador precisa usar tambem o sintoma do texto.
DISCIPLINA_POR_EQUIPAMENTO = {
    "Compressor de Ar Industrial": {"mecanica": 0.50, "eletrica": 0.25, "instrumentacao": 0.15, "automacao": 0.10},
    "Compressor de Gás": {"mecanica": 0.45, "eletrica": 0.25, "instrumentacao": 0.20, "automacao": 0.10},
    "Ponte Rolante": {"mecanica": 0.45, "eletrica": 0.40, "automacao": 0.15},
    "Forno Industrial": {"eletrica": 0.40, "instrumentacao": 0.30, "mecanica": 0.30},
    "Esteira Transportadora": {"mecanica": 0.55, "automacao": 0.30, "eletrica": 0.15},
    "Trocador de Calor": {"mecanica": 0.45, "hidraulica": 0.45, "instrumentacao": 0.10},
    "Bomba Centrífuga": {"mecanica": 0.45, "hidraulica": 0.45, "eletrica": 0.10},
    "Bomba Dosadora": {"hidraulica": 0.40, "mecanica": 0.30, "instrumentacao": 0.20, "automacao": 0.10},
    "Bomba de Polpa": {"mecanica": 0.50, "hidraulica": 0.40, "eletrica": 0.10},
    "CLP / Controlador": {"automacao": 0.60, "eletrica": 0.30, "instrumentacao": 0.10},
    "Válvula de Controle": {"instrumentacao": 0.40, "automacao": 0.30, "hidraulica": 0.30},
    "Instrumento de Medição": {"instrumentacao": 0.70, "eletrica": 0.30},
    "Robô Industrial": {"automacao": 0.55, "eletrica": 0.30, "mecanica": 0.15},
    "Prensa Hidráulica": {"hidraulica": 0.55, "mecanica": 0.35, "eletrica": 0.10},
    "Sistema de Pintura": {"automacao": 0.40, "mecanica": 0.30, "hidraulica": 0.20, "eletrica": 0.10},
    "Sistema HVAC": {"mecanica": 0.40, "eletrica": 0.30, "instrumentacao": 0.20, "hidraulica": 0.10},
    "Autoclave": {"instrumentacao": 0.35, "mecanica": 0.30, "eletrica": 0.20, "hidraulica": 0.15},
    "Caldeira Industrial": {"mecanica": 0.35, "instrumentacao": 0.30, "hidraulica": 0.20, "eletrica": 0.15},
}

SEVERIDADES = {
    "critico": 0.10,
    "alto": 0.20,
    "medio": 0.40,
    "baixo": 0.30,
}

TIPOS_CONTRATO = {
    "premium": {"peso": 0.25, "sla_horas": 4},
    "standard": {"peso": 0.50, "sla_horas": 8},
    "sob_demanda": {"peso": 0.25, "sla_horas": 24},
}

CANAIS = {
    "email": 0.40,
    "whatsapp": 0.35,
    "portal": 0.25,
}

# Pool de empresas fictícias
EMPRESAS = [
    ("Aço Forte Metalúrgica Ltda", "metalurgia"),
    ("MetalSul Indústria e Comércio", "metalurgia"),
    ("Siderúrgica Vale do Aço S.A.", "metalurgia"),
    ("Fundição Ipanema", "metalurgia"),
    ("Metalpack Embalagens Metálicas", "metalurgia"),
    ("Aços Especiais do Nordeste", "metalurgia"),
    ("Nutrivida Alimentos S.A.", "alimentos_bebidas"),
    ("BebMais Indústria de Bebidas", "alimentos_bebidas"),
    ("Frigorífico Serra Grande", "alimentos_bebidas"),
    ("Laticínios Campestre Ltda", "alimentos_bebidas"),
    ("Moageira São José", "alimentos_bebidas"),
    ("Grãos do Cerrado Processamento", "alimentos_bebidas"),
    ("PetroBahia Química S.A.", "petroquimica"),
    ("Resinas do Sul Ltda", "petroquimica"),
    ("PlastChem Polímeros", "petroquimica"),
    ("QuimNorte Especialidades", "petroquimica"),
    ("Refinaria Atlântico", "petroquimica"),
    ("AutoParts Brasil S.A.", "automotivo"),
    ("Montadora Iguaçu", "automotivo"),
    ("Estamparia Progresso Ltda", "automotivo"),
    ("FreioTech Componentes", "automotivo"),
    ("Suspensão Nacional S.A.", "automotivo"),
    ("Transmissões Delta", "automotivo"),
    ("Vidros Automotivos Centro-Oeste", "automotivo"),
    ("FarmaVita Laboratórios", "farmaceutico"),
    ("BioSaúde Indústria Farmacêutica", "farmaceutico"),
    ("GenMed Genéricos", "farmaceutico"),
    ("Laboratório Vida Nova", "farmaceutico"),
    ("CeluBrasil Papel e Celulose S.A.", "papel_celulose"),
    ("Papéis do Paraná Ltda", "papel_celulose"),
    ("Florestal Embalagens", "papel_celulose"),
    ("Cartões Nordeste S.A.", "papel_celulose"),
    ("EcoFibra Reciclados", "papel_celulose"),
    ("TechStamp Metalurgia de Precisão", "metalurgia"),
    ("Agrosucos Processamento", "alimentos_bebidas"),
    ("PetroSynth Catalisadores", "petroquimica"),
    ("MotorBras Componentes", "automotivo"),
    ("PharmaPure Biotecnologia", "farmaceutico"),
    ("Papéis Amazônia S.A.", "papel_celulose"),
    ("SteelMaster Estruturas", "metalurgia"),
    ("NutriFresh Congelados", "alimentos_bebidas"),
    ("PoliBrasil Resinas", "petroquimica"),
    ("ChassiBras Montagens", "automotivo"),
    ("MedLab Diagnósticos", "farmaceutico"),
    ("Celulose Tocantins", "papel_celulose"),
    ("Fundição Atlântica", "metalurgia"),
    ("Cervejaria Três Rios", "alimentos_bebidas"),
    ("GasProc Engenharia", "petroquimica"),
    ("Rodas Brasil Premium", "automotivo"),
    ("VitaPharm Insumos", "farmaceutico"),
]


# ============================================================
# FUNÇÕES DE GERAÇÃO: DADOS ESTRUTURADOS
# ============================================================

def weighted_choice(options_dict):
    """Escolhe uma opção com base nos pesos definidos."""
    items = list(options_dict.keys())
    weights = list(options_dict.values())
    if isinstance(weights[0], dict):
        weights = [v["peso"] for v in options_dict.values()]
    return random.choices(items, weights=weights, k=1)[0]


def gerar_data_abertura(index, total):
    """
    Gera timestamps com distribuição realista:
    - Mais chamados em dias úteis
    - Mais chamados no horário comercial (7h-18h)
    - Picos sazonais (março, junho, setembro, novembro)
    - Abrange ~18 meses de histórico
    """
    data_inicio = datetime(2024, 7, 1)
    data_fim = datetime(2025, 12, 31)
    delta_total = (data_fim - data_inicio).days

    # Distribuição com sazonalidade
    meses_pico = {3, 6, 9, 11}
    while True:
        dia = data_inicio + timedelta(days=random.randint(0, delta_total))
        # Mais chamados em dias úteis (80% chance)
        if dia.weekday() >= 5 and random.random() > 0.20:
            continue
        # Mais chamados em meses de pico
        if dia.month in meses_pico:
            break
        elif random.random() < 0.70:
            break

    # Horário: maioria comercial, alguns emergenciais
    if random.random() < 0.85:
        hora = random.randint(7, 17)
        minuto = random.randint(0, 59)
    else:
        hora = random.choice([*range(0, 7), *range(18, 24)])
        minuto = random.randint(0, 59)

    return dia.replace(hour=hora, minute=minuto, second=random.randint(0, 59))


def gerar_tempo_resolucao(severidade, categoria):
    """Gera tempo de resolução em minutos baseado na severidade."""
    base = {
        "critico": (30, 240),
        "alto": (60, 480),
        "medio": (120, 1440),
        "baixo": (60, 720),
    }
    min_t, max_t = base[severidade]
    # Distribuição log-normal para tempos mais realistas
    media = (min_t + max_t) / 2
    tempo = int(random.lognormvariate(4.5, 0.8))
    return max(min_t, min(max_t, tempo))


def gerar_satisfacao(severidade, sla_cumprido):
    """Gera nota CSAT 1-5 baseada na severidade e cumprimento de SLA."""
    if sla_cumprido:
        pesos = {
            "critico": [0.02, 0.05, 0.15, 0.40, 0.38],
            "alto": [0.02, 0.05, 0.15, 0.45, 0.33],
            "medio": [0.01, 0.03, 0.10, 0.40, 0.46],
            "baixo": [0.01, 0.02, 0.08, 0.35, 0.54],
        }
    else:
        pesos = {
            "critico": [0.20, 0.30, 0.30, 0.15, 0.05],
            "alto": [0.15, 0.25, 0.35, 0.20, 0.05],
            "medio": [0.10, 0.20, 0.35, 0.25, 0.10],
            "baixo": [0.05, 0.15, 0.30, 0.35, 0.15],
        }
    return random.choices([1, 2, 3, 4, 5], weights=pesos[severidade], k=1)[0]


def gerar_chamado_estruturado(index):
    """Gera todos os campos estruturados de um chamado."""
    empresa, segmento = random.choice(EMPRESAS)
    equipamentos_seg = EQUIPAMENTOS[segmento]
    tipo_equip, modelos = random.choice(equipamentos_seg)
    modelo = random.choice(modelos)

    tipo_contrato = weighted_choice(TIPOS_CONTRATO)
    sla_horas = TIPOS_CONTRATO[tipo_contrato]["sla_horas"]
    canal = weighted_choice(CANAIS)
    categoria = weighted_choice(DISCIPLINA_POR_EQUIPAMENTO.get(tipo_equip, CATEGORIAS))
    severidade = weighted_choice(SEVERIDADES)

    data_abertura = gerar_data_abertura(index, TOTAL_CHAMADOS)
    tempo_resolucao = gerar_tempo_resolucao(severidade, categoria)

    # Verificar cumprimento de SLA
    sla_minutos = sla_horas * 60
    sla_cumprido = tempo_resolucao <= sla_minutos
    satisfacao = gerar_satisfacao(severidade, sla_cumprido)

    # ~8% dos chamados são reabertos
    reaberto = random.random() < 0.08

    # Complexidade (derivada)
    complexidade = "baixa" if severidade in ("baixo", "medio") and random.random() < 0.70 else "media" if random.random() < 0.60 else "alta"

    return {
        "id": f"CH-{index:05d}",
        "data_abertura": data_abertura.strftime("%Y-%m-%d %H:%M:%S"),
        "canal": canal,
        "cliente": empresa,
        "segmento": segmento,
        "equipamento_tipo": tipo_equip,
        "equipamento_modelo": modelo,
        "tipo_contrato": tipo_contrato,
        "sla_horas": sla_horas,
        "categoria": categoria,
        "severidade": severidade,
        "complexidade": complexidade,
        "tempo_resolucao_min": tempo_resolucao,
        "sla_cumprido": sla_cumprido,
        "satisfacao_csat": satisfacao,
        "reaberto": reaberto,
    }


# ============================================================
# GERAÇÃO DOS DADOS ESTRUTURADOS (sem API)
# ============================================================

def gerar_todos_estruturados():
    """Gera todos os chamados com campos estruturados."""
    print(f"Gerando {TOTAL_CHAMADOS} chamados estruturados...")
    chamados = []
    for i in range(1, TOTAL_CHAMADOS + 1):
        chamado = gerar_chamado_estruturado(i)
        chamados.append(chamado)
        if i % 1000 == 0:
            print(f"  {i}/{TOTAL_CHAMADOS} gerados")

    df = pd.DataFrame(chamados)
    df = df.sort_values("data_abertura").reset_index(drop=True)
    print(f"Concluído! {len(df)} chamados gerados.")
    return df


# ============================================================
# PROMPT TEMPLATE PARA GERAÇÃO DE TEXTOS (GEMINI API)
# ============================================================

SYSTEM_PROMPT = """Você é um gerador de dados sintéticos para um sistema de chamados de suporte técnico industrial.

Sua tarefa é gerar textos realistas de chamados técnicos escritos por operadores, técnicos e gestores de fábricas brasileiras. Os textos devem parecer REAIS — com variações naturais de linguagem, incluindo:

- Diferentes níveis de formalidade (de muito formal a bem informal)
- Erros de digitação ocasionais (~10% dos chamados)
- Abreviações comuns (qdo, pq, tb, eq., mnt, temp.)
- Urgência no tom quando a severidade é alta/crítica
- Referências a turnos de trabalho, paradas de linha, produção
- Linguagem técnica industrial brasileira autêntica

Para cada chamado, gere DOIS textos:
1. "texto_chamado": A descrição que o solicitante enviou (1-4 frases)
2. "resolucao": A solução aplicada pelo técnico (1-3 frases)

IMPORTANTE: Varie bastante o estilo entre chamados. Nem todos precisam ser perfeitamente escritos.
"""


def montar_prompt_batch(chamados_batch):
    """
    Monta o prompt para gerar textos de um lote de chamados.
    Recebe uma lista de dicts com os campos estruturados.
    """
    chamados_resumo = []
    for c in chamados_batch:
        chamados_resumo.append({
            "id": c["id"],
            "canal": c["canal"],
            "equipamento": f'{c["equipamento_tipo"]} {c["equipamento_modelo"]}',
            "categoria": c["categoria"],
            "severidade": c["severidade"],
            "complexidade": c["complexidade"],
            "segmento": c["segmento"],
        })

    user_prompt = f"""Gere os textos para os seguintes {len(chamados_batch)} chamados técnicos industriais.

CHAMADOS:
{json.dumps(chamados_resumo, ensure_ascii=False, indent=2)}

REGRAS:
- "texto_chamado": O que o cliente/operador escreveu ao abrir o chamado. Varie o tom conforme o canal (whatsapp=informal, email=mais formal, portal=intermediário). Severidade crítica = tom urgente.
- "resolucao": O que o técnico registrou como solução. Tom sempre profissional e objetivo.
- Para chamados de complexidade "baixa", a resolução deve ser algo simples (reiniciar, ajustar parâmetro, trocar peça comum, orientação operacional).
- Para complexidade "alta", a resolução envolve diagnóstico mais elaborado.
- Inclua referências específicas ao equipamento mencionado.
- O "texto_chamado" deve deixar EVIDENTE a natureza da falha, coerente com a "categoria":
  eletrica = sem tensao/disjuntor/curto/fase/queimou; mecanica = ruido/vibracao/rolamento/folga/desgaste;
  hidraulica = vazamento/pressao/bomba/fluido; automacao = CLP/programa/sensor/sinal/sequencia;
  instrumentacao = leitura/calibracao/medicao/transmissor/sinal de medicao.
- O "texto_chamado" deve sinalizar a SEVERIDADE pelo IMPACTO descrito:
  critico = parada total da producao / risco de seguranca / urgencia explicita (ex: "linha parada", "perigo");
  alto = equipamento parado afetando a operacao (ex: "maquina fora", "atrasando a producao");
  medio = funciona mas com degradacao ou intermitencia, sem parar (ex: "as vezes falha", "rendimento caiu");
  baixo = duvida, orientacao ou ajuste simples, tom tranquilo (ex: "quando puder", "so uma duvida").

Responda APENAS com um JSON array, sem markdown, sem explicação. Formato:
[
  {{"id": "CH-00001", "texto_chamado": "...", "resolucao": "..."}},
  ...
]"""

    return user_prompt


# ============================================================
# INTEGRAÇÃO COM GEMINI API
# ============================================================

def gerar_textos_groq(df):
    """Gera textos livres dos chamados via Groq (OpenAI-compatible, llama-3.3-70b).

    Substitui a versao original que usava Gemini. Mesma logica, SDK diferente.
    Requer: GROQ_API_KEY no .env
    """
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERRO: Configure GROQ_API_KEY no .env")
        return df

    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    MODEL = "llama-3.1-8b-instant"  # cota 500k/dia; suficiente p/ chamado sintetico

    textos_map = {}
    total_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"\nGerando textos via Groq/{MODEL} ({total_batches} lotes de {BATCH_SIZE})...")

    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(df))
        batch = df.iloc[start:end].to_dict("records")
        prompt = montar_prompt_batch(batch)

        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.9,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or "[]"
            # O Groq com json_object retorna objeto; o prompt pede array dentro de "chamados"
            parsed = json.loads(raw)
            textos = parsed if isinstance(parsed, list) else parsed.get("chamados", list(parsed.values())[0] if parsed else [])

            for t in textos:
                textos_map[t["id"]] = {
                    "texto_chamado": t.get("texto_chamado", ""),
                    "resolucao": t.get("resolucao", ""),
                }
            print(f"  Lote {batch_idx + 1}/{total_batches} OK ({len(textos)} textos)")

        except Exception as e:
            print(f"  Lote {batch_idx + 1}/{total_batches} ERRO: {e} — usando fallback")
            for c in batch:
                textos_map[c["id"]] = {
                    "texto_chamado": f"Problema com {c['equipamento_tipo']} - {c['categoria']}",
                    "resolucao": f"Realizada manutencao {c['categoria']} no {c['equipamento_tipo']}.",
                }

        if batch_idx < total_batches - 1:
            time.sleep(2)  # respeita rate limit do Groq free

    df["texto_chamado"] = df["id"].map(lambda x: textos_map.get(x, {}).get("texto_chamado", ""))
    df["resolucao"] = df["id"].map(lambda x: textos_map.get(x, {}).get("resolucao", ""))
    print(f"\nTextos gerados: {df['texto_chamado'].ne('').sum()}/{len(df)}")
    return df


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Etapa 1: Gerar dados estruturados (offline, sem API)
    df = gerar_todos_estruturados()

    # Salvar versão sem textos (backup / debug)
    df.to_csv(OUTPUT_DIR / "chamados_estruturados.csv", index=False)
    print(f"Backup salvo em {OUTPUT_DIR / 'chamados_estruturados.csv'}")

    # Etapa 2: Gerar textos via Groq (substitui Gemini original)
    print("\n" + "=" * 60)
    print("ETAPA 2: Geracao de textos via Groq (llama-3.3-70b)")
    print("=" * 60)
    df = gerar_textos_groq(df)

    # Reordenar colunas para o CSV final
    colunas_finais = [
        "id", "data_abertura", "canal", "cliente", "segmento",
        "equipamento_tipo", "equipamento_modelo", "tipo_contrato", "sla_horas",
        "texto_chamado", "categoria", "severidade", "complexidade",
        "resolucao", "tempo_resolucao_min", "sla_cumprido",
        "satisfacao_csat", "reaberto",
    ]
    df = df[colunas_finais]

    # Salvar CSV final
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nDataset salvo em {OUTPUT_FILE}")

    # Estatísticas
    print("\n" + "=" * 60)
    print("ESTATÍSTICAS DO DATASET")
    print("=" * 60)
    print(f"Total de chamados: {len(df)}")
    print(f"\nPor canal:\n{df['canal'].value_counts().to_string()}")
    print(f"\nPor segmento:\n{df['segmento'].value_counts().to_string()}")
    print(f"\nPor categoria:\n{df['categoria'].value_counts().to_string()}")
    print(f"\nPor severidade:\n{df['severidade'].value_counts().to_string()}")
    print(f"\nPor tipo de contrato:\n{df['tipo_contrato'].value_counts().to_string()}")
    print(f"\nSLA cumprido: {df['sla_cumprido'].mean():.1%}")
    print(f"CSAT médio: {df['satisfacao_csat'].mean():.2f}")
    print(f"Chamados reabertos: {df['reaberto'].mean():.1%}")
    print(f"Tempo médio de resolução: {df['tempo_resolucao_min'].mean():.0f} min")


if __name__ == "__main__":
    main()
