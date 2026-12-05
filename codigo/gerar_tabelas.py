"""Gera as tabelas do capítulo de Resultados a partir dos CSVs de ``resultados/``.

Cada tabela é escrita em ``escrita/06_capitulo/tabelas/<nome>.tex`` contendo
apenas o ambiente ``tabular``; legenda, rótulo e posição ficam no
``resultados.tex``, que inclui cada arquivo com ``\\input``. Assim nenhum número
das tabelas é digitado à mão, e rodar o script de novo reproduz todas elas.

    python gerar_tabelas.py

Convenções (ver Seção 4.1.3 da monografia):
- energia sempre relativa ao modelo denso da mesma série, medido na mesma
  sessão (``esparsidade_alvo == 0``), nunca em valor absoluto;
- resumo por varredura: média geométrica da perplexity e média aritmética
  de ΔE nas taxas de 10% a 50% (``FAIXA_RESUMO``); η é calculado a partir dessas
  duas médias;
- ponto de eficiência S*_E: maior taxa com perplexity até 5% acima da do
  modelo de referência no mesmo regime (``LIMIAR_SE``). Desde 04/12/2026, fica
  fora da tabela de trade-off (vazia em 12 das 16 linhas) e é citado só no texto
  da Seção 6.5; o script o imprime para conferência.

Só usa a biblioteca padrão: roda sem PyTorch.
"""

import csv
import math
from pathlib import Path
from statistics import mean

RAIZ = Path(__file__).resolve().parent
CSV = RAIZ / "resultados"
SAIDA = RAIZ.parent / "escrita" / "06_capitulo" / "tabelas"

TAXAS = list(range(0, 100, 10))   # em %
FAIXA_RESUMO = range(10, 60, 10)  # 10% a 50%: sem camada no teto (Seção 6.1)
LIMIAR_SE = 0.05


def ler(nome):
    with open(CSV / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def serie(linhas, **filtro):
    """Linhas de uma configuração, indexadas pela taxa de poda em %."""
    out = {round(float(r["esparsidade_alvo"]) * 100): r for r in linhas
           if all(r[k] == v for k, v in filtro.items())}
    assert sorted(out) == TAXAS, filtro
    return out


def br(x, casas=2):
    """Número no padrão do texto: ponto de milhar e vírgula decimal."""
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x):
    return f"{x}\\%"


def escrever(nome, linhas):
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / f"{nome}.tex").write_text(
        f"% Gerado por codigo/gerar_tabelas.py a partir de codigo/resultados/. Não editar.\n"
        + "\n".join(linhas) + "\n", encoding="utf-8")


mag, est, sen = ler("magnitude.csv"), ler("estruturada.csv"), ler("sensibilidade.csv")
ft = ler("finetune.csv")
perfil50 = ler("sensibilidade_perfil.csv")  # o perfil de 30% (sensibilidade_perfil_sonda03.csv) só vai ao texto

CONFIGS = {  # (estratégia, alocação) -> série
    ("mag", "global"): serie(mag, escopo="global"),
    ("mag", "uniforme"): serie(mag, escopo="uniforme"),
    ("mag", "b1"): serie(sen, estrategia="magnitude", beta="1.0"),
    ("mag", "b05"): serie(sen, estrategia="magnitude", beta="0.5"),
    ("est", "global"): serie(est, escopo="global", alvo="ambos"),
    ("est", "uniforme"): serie(est, escopo="uniforme", alvo="ambos"),
    ("est", "b1"): serie(sen, estrategia="estruturada", beta="1.0"),
    ("est", "b05"): serie(sen, estrategia="estruturada", beta="0.5"),
}
ALOCACOES = ("global", "uniforme", "b1", "b05")
PPL0 = float(CONFIGS[("mag", "global")][0]["perplexity"])

def ppl(r):
    return float(r["perplexity"])


# ---------------------------------------------------------------- modelo base (Seção 6.1)
# Taxa de 0% das dez varreduras sem pós-treinamento apresentadas nos Resultados: as oito de
# CONFIGS e as duas da verificação com beta = 0. Perplexity, parâmetros, tamanho e FLOPs são
# idênticos em todas (o assert confere); tempo e energia variam com a sessão de execução e saem
# como intervalo, com a diferença entre o maior e o menor valor relativa ao menor (orientador,
# 02/12/2026: destacar as métricas do modelo base).
# 03/12/2026 — decisão do Enzo: as quatro varreduras dos alvos isolados da poda estruturada
# (só cabeças, só neurônios do MLP) saem dos Resultados e, com elas, desta tabela. Com elas,
# eram 14 varreduras e a energia máxima era 1,616 Wh (estruturada_mlp_uniforme); sem elas,
# 1,613 Wh. O tempo (40,5 a 54,0 ms) e as diferenças arredondadas (33% e 37%) não mudam.
BASE = [r for r in mag + est + sen if float(r["esparsidade_alvo"]) == 0
        and r.get("alvo", "ambos") == "ambos"]
assert len(BASE) == 10, len(BASE)


def unico(campo):
    valores = {r[campo] for r in BASE}
    assert len(valores) == 1, (campo, valores)
    return float(valores.pop())


def faixa(campo, escala, casas):
    v = [float(r[campo]) * escala for r in BASE]
    return f"{br(min(v), casas)} a {br(max(v), casas)} & {round((max(v) / min(v) - 1) * 100)}\\%"


linhas = [r"\begin{tabular}{p{7.6cm} r c}", r"\hline",
          r"\textbf{Métrica} & \textbf{Valor} & \makecell{\textbf{Diferença entre}\\ \textbf{as varreduras}} \\",
          r"\hline",
          r"\multicolumn{3}{l}{\textit{Desempenho preditivo}} \\",
          rf"\textit{{Perplexity}} no conjunto de teste & {br(unico('perplexity'))} & Nenhuma \\",
          # Normalização (item 2.7): espaço, e não traço, entre os grupos do corpo.
          r"\addlinespace", r"\multicolumn{3}{l}{\textit{Custo computacional}} \\",
          rf"Parâmetros & {br(unico('parametros_total'), 0)} & Nenhuma \\",
          rf"Tamanho em memória (MB) & {br(unico('tamanho_mb'))} & Nenhuma \\",
          rf"FLOPs por entrada de 512 \textit{{tokens}} (G) & {br(unico('flops') / 1e9)} & Nenhuma \\",
          rf"Tempo de inferência por entrada de 512 \textit{{tokens}} (ms)"
          rf" & {faixa('tempo_inferencia_ms_media', 1, 1)} \\",
          r"\addlinespace", r"\multicolumn{3}{l}{\textit{Consumo de energia}} \\",
          rf"Energia por avaliação completa (Wh) & {faixa('energia_kwh', 1000, 3)} \\",
          r"\hline", r"\end{tabular}"]
escrever("modelo_base", linhas)


def delta_e(s, taxa):
    """Redução relativa de energia (%) frente ao denso da mesma série."""
    return (1 - float(s[taxa]["energia_kwh"]) / float(s[0]["energia_kwh"])) * 100


# ---------------------------------------------------------------- qualidade
# Capítulo organizado pelas etapas da Metodologia (orientador, 02/12/2026: "organizar a seção de
# resultados por método" e, na tabela da poda por magnitude, "métricas do modelo base -> poda sem
# sensibilidade -> poda com sensibilidade"). Uma tabela por etapa, com as duas estratégias, e o
# modelo base destacado na primeira linha. Substituem qualidade_magnitude e qualidade_estruturada,
# que traziam os quatro esquemas de uma estratégia.
ESTRATEGIAS = (("mag", "Poda por magnitude"), ("est", "Poda estruturada"))


def linha_base_ppl(colunas):
    return rf"Modelo base (0\%) & \multicolumn{{{colunas}}}{{c}}{{{br(PPL0)}}} \\"


def negrito_menor(vals):
    menor = min(vals)
    return [rf"\textbf{{{br(v)}}}" if v == menor else br(v) for v in vals]


# Etapa 2: esquemas sem análise de sensibilidade. Negrito: o menor dos dois em cada estratégia.
linhas = [r"\begin{tabular}{l cc cc}", r"\hline",
          r"& \multicolumn{2}{c}{\textbf{Poda por magnitude}} & \multicolumn{2}{c}{\textbf{Poda estruturada}} \\",
          r"\cline{2-3} \cline{4-5}",
          r"\textbf{Taxa de poda}" + r" & \textbf{Não uniforme} & \textbf{Uniforme}" * 2 + r" \\", r"\hline",
          linha_base_ppl(4), r"\addlinespace"]
for t in TAXAS[1:]:
    cels = []
    for e, _ in ESTRATEGIAS:
        cels += negrito_menor([ppl(CONFIGS[(e, a)][t]) for a in ("global", "uniforme")])
    linhas.append(f"{pct(t)} & " + " & ".join(cels) + r" \\")
linhas += [r"\hline", r"\end{tabular}"]
escrever("qualidade_sem", linhas)

# Etapa 3: esquemas com análise de sensibilidade. A primeira coluna de cada estratégia repete,
# como referência para a pergunta (B), a menor perplexity entre os dois esquemas sem análise na
# mesma taxa (a da Tabela qualidade_sem em negrito). Negrito: o menor dos três.
linhas = [r"\setlength{\tabcolsep}{4.5pt}",
          # Espaço maior entre os grupos das duas estratégias, que ficavam colados (12.322,05 / 2.957,26).
          r"\begin{tabular}{l ccc@{\hspace{16pt}}ccc}", r"\hline",
          r"& \multicolumn{3}{c}{\textbf{Poda por magnitude}} & \multicolumn{3}{c}{\textbf{Poda estruturada}} \\",
          r"\cline{2-4} \cline{5-7}",
          r"\textbf{Taxa de poda}"
          + r" & \makecell{\textbf{Melhor sem}\\ \textbf{análise}} & $\boldsymbol{\beta = 1{,}0}$"
            r" & $\boldsymbol{\beta = 0{,}5}$" * 2 + r" \\", r"\hline",
          linha_base_ppl(6), r"\addlinespace"]
for t in TAXAS[1:]:
    cels = []
    for e, _ in ESTRATEGIAS:
        sem = min(ppl(CONFIGS[(e, a)][t]) for a in ("global", "uniforme"))
        cels += negrito_menor([sem] + [ppl(CONFIGS[(e, a)][t]) for a in ("b1", "b05")])
    linhas.append(f"{pct(t)} & " + " & ".join(cels) + r" \\")
linhas += [r"\hline", r"\end{tabular}"]
escrever("qualidade_com", linhas)

# ---------------------------------------------------------------- custo teórico
# Uma coluna por estratégia (orientador, 02/12/2026: "Não ficou claro o motivo pelo qual a poda
# por magnitude adota uma alocação uniforme, enquanto a poda estruturada utiliza uma abordagem
# não uniforme"). Na magnitude, os quatro esquemas têm os mesmos valores na precisão da tabela (o
# assert confere), e a coluna vale para todos. Na estruturada, os esquemas diferem em até 2,1 pontos de esparsidade
# real, e a coluna traz o não uniforme, o mais próximo da taxa nominal em todas as taxas (a
# ordenação única escolhe o número de estruturas da taxa; os demais arredondam por camada).
cm, ce = CONFIGS[("mag", "uniforme")], CONFIGS[("est", "global")]
for a in ALOCACOES:
    for t in TAXAS:
        r = CONFIGS[("mag", a)][t]
        # Os não nulos diferem em menos de 30 parâmetros (empates no limiar): iguais em 0,1 M.
        assert (r["tamanho_mb"], r["flops"]) == (cm[t]["tamanho_mb"], cm[t]["flops"]), (a, t)
        assert abs(int(r["parametros_nao_zerados"]) - int(cm[t]["parametros_nao_zerados"])) < 30, (a, t)
        assert abs(float(CONFIGS[("est", a)][t]["esparsidade_real"]) - t / 100) >= \
               abs(float(ce[t]["esparsidade_real"]) - t / 100) - 1e-9, (a, t)
linhas = [r"\begin{tabular}{c cc cc cc}", r"\hline",
          r"& \multicolumn{2}{c}{\textbf{Parâmetros (M)}} & \multicolumn{2}{c}{\textbf{Tamanho (MB)}}"
          r" & \multicolumn{2}{c}{\textbf{FLOPs (G)}} \\",
          r"\cline{2-3} \cline{4-5} \cline{6-7}",
          r"\textbf{Taxa de poda}" + r" & \textbf{Magn.} & \textbf{Estrut.}" * 3 + r" \\", r"\hline"]
for t in TAXAS:
    a, b = cm[t], ce[t]
    linhas.append(f"{pct(t)} & {br(int(a['parametros_nao_zerados']) / 1e6, 1)}"
                  f" & {br(int(b['parametros_total']) / 1e6, 1)}"
                  f" & {br(float(a['tamanho_mb']), 1)} & {br(float(b['tamanho_mb']), 1)}"
                  f" & {br(float(a['flops']) / 1e9, 1)} & {br(float(b['flops']) / 1e9, 1)} \\\\")
linhas += [r"\hline", r"\end{tabular}"]
escrever("custo", linhas)

# ---------------------------------------------------------------- energia (ΔE)
# A alocação "global" do código aparece no texto como "não uniforme" (orientador, 30/10/2026).
ROTULO = {"global": "Não uniforme", "uniforme": "Uniforme",
          "b1": r"$\beta = 1{,}0$", "b05": r"$\beta = 0{,}5$"}


def reducao(s, taxa, campo):
    """Redução relativa (%) da grandeza medida frente ao modelo base da mesma varredura."""
    return (1 - float(s[taxa][campo]) / float(s[0][campo])) * 100


def sinal(x):
    """Valor com uma casa; o negativo (aumento) leva o sinal de menos tipográfico."""
    return f"$-${br(-x, 1)}" if round(x, 1) < 0 else br(x, 1)


def tabela_reducao(nome, campo, esquemas, cabecalho):
    # Uma tabela por etapa (capítulo organizado pelas etapas da Metodologia, 02/12/2026): os
    # esquemas sem análise de sensibilidade na Seção da poda sem otimização e os dois valores de
    # beta na da poda com otimização. Substituem as tabelas "energia" e "tempo", com os quatro
    # esquemas e a coluna "Análise".
    linhas = [r"\setlength{\tabcolsep}{5pt}",
              r"\begin{tabular}{l " + "r" * 9 + "}", r"\hline",
              r"& \multicolumn{9}{c}{\textbf{Taxa de poda}} \\", r"\cline{2-10}",
              cabecalho + " & " + " & ".join(pct(t) for t in TAXAS[1:]) + r" \\"]
    # Normalização (Manual da UFVJM, item 2.7): o corpo da tabela não é separado por traços.
    # O primeiro \hline fecha o cabeçalho; entre os grupos do corpo vai só um espaço. O nome da
    # estratégia em negrito, e não em itálico (orientador, 02/12/2026: "guiar bem o leitor [...]
    # na organização da tabela, deixando inequívoco qual método e qual configuração").
    for k, (estrategia, rotulo) in enumerate(ESTRATEGIAS):
        linhas += [r"\hline" if k == 0 else r"\addlinespace",
                   rf"\multicolumn{{10}}{{l}}{{\textbf{{{rotulo}}}}} \\"]
        for a in esquemas:
            s = CONFIGS[(estrategia, a)]
            linhas.append(f"{ROTULO[a]} & "
                          + " & ".join(sinal(reducao(s, t, campo)) for t in TAXAS[1:]) + r" \\")
    linhas += [r"\hline", r"\end{tabular}"]
    escrever(nome, linhas)


CAB_SEM = r"\makecell[l]{\textbf{Esquema}\\ \textbf{de poda}}"
CAB_COM = r"\makecell[l]{\textbf{Parâmetro de}\\ \textbf{intensidade}}"
for campo, nome in (("energia_kwh", "energia"), ("tempo_inferencia_ms_media", "tempo")):
    # Tempo de inferência (orientador, 02/12/2026: métrica da Metodologia que não estava em
    # nenhuma tabela). Redução relativa ao modelo base da mesma varredura, como a energia.
    tabela_reducao(f"{nome}_sem", campo, ("global", "uniforme"), CAB_SEM)
    tabela_reducao(f"{nome}_com", campo, ("b1", "b05"), CAB_COM)

# ---------------------------------------------------------------- perfil e esquema resultante
# Mesmo formato da Tabela tab:exemplo_alocacao da Metodologia (orientador, 02/12/2026: "manter
# nos resultados o mesmo padrão visual e as mesmas métricas definidas anteriormente"): camadas
# nas colunas, uma coluna de média e uma linha por passo do procedimento (degradação, tolerância
# e taxas por camada). Substitui a tabela vertical de degradações com postos entre parênteses e
# razão máx./mín. (a razão segue no texto) e a tabela "alocacao_50", cujas taxas viraram as duas
# últimas linhas de cada estratégia.
# Revisão final (04/12/2026, seção 7.5 do REVISAO_FINAL): sai a linha "Uniforme" de cada estratégia,
# que repetia 50% em todas as camadas; o texto diz a taxa e por que a linha não está na tabela.
# Enzo (05/12/2026): sai a linha da taxa-sonda de 30%, que destoava da tab:exemplo_alocacao; o
# esquema deriva só do perfil de 50%, e os valores de 30% seguem no texto (6.3.2 e 6.3.9).
def deltas(perfil, estrategia):
    rows = sorted((r for r in perfil if r["estrategia"] == estrategia), key=lambda r: int(r["camada"]))
    return [float(r["delta_log_ppl"]) for r in rows]


def celulas(valores, media):
    return " & ".join(valores) + f" & {media} \\\\"


# Rótulos alinhados à esquerda, sem justificar (com p{}, "Degradação, taxa-" se espaçava).
linhas = [r"\setlength{\tabcolsep}{2.2pt}",
          r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.2cm} " + "r" * 12 + " r}", r"\hline",
          r"& \multicolumn{12}{c}{\textbf{Camada}} & \\", r"\cline{2-13}",
          r"& " + " & ".join(str(c) for c in range(12)) + r" & \textbf{Média} \\"]
for k, (estrategia, chave, rotulo) in enumerate((("magnitude", "mag", "Poda por magnitude"),
                                                 ("estruturada", "est", "Poda estruturada"))):
    d50 = deltas(perfil50, estrategia)
    tol = [1 / d for d in d50]
    taxas = [float(x) for x in CONFIGS[(chave, "b1")][50]["taxas_por_camada"].split(";")]
    # beta = 1 e nenhuma camada no teto a 50%: cada taxa é a tolerância vezes o fator (passo 3).
    fator = 0.5 / (sum(tol) / 12)
    assert max(taxas) < 0.95 and all(abs(t - fator * v) < 1e-3 for t, v in zip(taxas, tol)), estrategia
    assert abs(sum(taxas) / 12 - 0.5) < 1e-3, estrategia
    linhas += [r"\hline" if k == 0 else r"\addlinespace",
               rf"\multicolumn{{14}}{{l}}{{\textbf{{{rotulo}}}}} \\",
               r"Degradação, taxa-sonda de 50\% (passo 1) & " + celulas([br(d, 3) for d in d50], "---"),
               r"Tolerância (passo 2) & " + celulas([br(v, 2) for v in tol], br(sum(tol) / 12, 2)),
               r"\multicolumn{14}{l}{\textit{Taxa de poda por camada, à taxa de poda de 50\% (passo 3)}} \\",
               r"Com análise de sensibilidade ($\beta = 1{,}0$) & "
               + celulas([f"{round(t * 100)}\\%" for t in taxas], f"{round(sum(taxas) / 12 * 100)}\\%")]
linhas += [r"\hline", r"\end{tabular}"]
escrever("perfil", linhas)

# ---------------------------------------------------------------- fine-tuning
def linha_ft(estrategia, taxa):
    return [r for r in ft if r["estrategia"] == estrategia
            and round(float(r["esparsidade_alvo"]) * 100) == taxa][0]


denso_ft = linha_ft("nenhuma", 0)
PPL0_FT, E0_FT = float(denso_ft["perplexity"]), float(denso_ft["energia_kwh"])
LINHAS_FT = [  # (rótulo, estratégia sem análise no CSV, estratégia com análise, taxa)
    ("Magnitude", "magnitude", None, 30),
    ("Magnitude", "magnitude", None, 50),
    ("Estruturada", "estruturada", "sensibilidade", 10),
    ("Estruturada", "estruturada", "sensibilidade", 30),
]


def celulas_ft(estrategia, taxa):
    if estrategia is None:
        return ["---"] * 3
    r = linha_ft(estrategia, taxa)
    return [br(float(r["perplexity_pre"])), br(ppl(r)), br(ppl(r) / PPL0_FT)]


linhas = [r"\begin{tabular}{l rrr rrr}", r"\hline",
          r"& \multicolumn{3}{c}{\textbf{Sem análise de sensibilidade}}"
          r" & \multicolumn{3}{c}{\textbf{Com análise de sensibilidade}} \\",
          r"\cline{2-4} \cline{5-7}",
          r"\textbf{Configuração}" + r" & \textbf{\textit{One-shot}} & \textbf{Pós-FT} & \textbf{Razão}" * 2
          + r" \\", r"\hline",
          rf"Modelo base & \multicolumn{{6}}{{c}}{{{br(float(denso_ft['perplexity_pre']))}"
          rf" \textit{{one-shot}}; {br(PPL0_FT)} pós-FT (referência da razão)}} \\",
          r"\addlinespace"]  # normalização (item 2.7): sem traço no corpo da tabela
for rot, sem, com, t in LINHAS_FT:
    linhas.append(f"{rot} {pct(t)} & " + " & ".join(celulas_ft(sem, t) + celulas_ft(com, t)) + r" \\")
linhas += [r"\hline", r"\end{tabular}"]
escrever("finetune", linhas)

# ---------------------------------------------------------------- trade-off
def ponto_eficiencia(s):
    """Maior taxa com PPL <= (1 + LIMIAR_SE) * PPL0, percorrendo as taxas em ordem."""
    melhor = None
    for t in TAXAS[1:]:
        if ppl(s[t]) > (1 + LIMIAR_SE) * PPL0:
            break
        melhor = t
    return pct(melhor) if melhor else "---"


NOME_ALOC = {"global": "Sem análise de sensibilidade --- não uniforme",
             "uniforme": "Sem análise de sensibilidade --- uniforme",
             "b1": r"Com análise de sensibilidade --- $\beta = 1{,}0$",
             "b05": r"Com análise de sensibilidade --- $\beta = 0{,}5$"}
# Revisão final (04/12/2026, seção 7.5 de REVISAO_FINAL.md): a coluna S*_E sai da tabela,
# vazia em 12 das 16 linhas; o valor fica no texto e é impresso abaixo para conferência.
SUB = r"\multicolumn{{4}}{{l}}{{\quad\textit{{{}}}}} \\"
linhas = [r"\begin{tabular}{l r r r}", r"\hline",
          # "Configuração" é estratégia + esquema + taxa (Metodologia, 09/11/2026); as linhas
          # sem retreinamento são médias de varreduras, daí o cabeçalho com os dois termos.
          r"\textbf{Varredura ou configuração} & \textbf{PPL} & $\boldsymbol{\Delta E}$ \textbf{(\%)}"
          r" & $\boldsymbol{\eta}$ \\", r"\hline",
          r"\multicolumn{4}{l}{\textbf{Sem pós-treinamento} (médias de 10\% a 50\%)} \\",
          rf"Modelo base & {br(PPL0)} & 0,0 & 1,000 \\"]
pontos_eficiencia = []  # (linha, S*_E), só para conferência do texto
for estrategia, nome in (("mag", "Poda por magnitude"), ("est", "Poda estruturada")):
    linhas.append(SUB.format(nome))
    for a in ALOCACOES:
        s = CONFIGS[(estrategia, a)]
        geo = math.exp(mean(math.log(ppl(s[t])) for t in FAIXA_RESUMO))
        de = mean(delta_e(s, t) for t in FAIXA_RESUMO)
        eta = (PPL0 / geo) / (1 - de / 100)
        linhas.append(rf"\qquad {NOME_ALOC[a]} & {br(geo)} & {br(de, 1)} & {br(eta, 3)} \\")
        pontos_eficiencia.append((f"{estrategia}/{a}", ponto_eficiencia(s)))
# Normalização (item 2.7): espaço, e não traço, entre os dois blocos do corpo.
linhas += [r"\addlinespace", r"\multicolumn{4}{l}{\textbf{Após o \textit{fine-tuning} de recuperação}} \\",
           rf"Modelo base pós-treinado & {br(PPL0_FT)} & 0,0 & 1,000 \\"]
CONFIGS_FT = [("Poda por magnitude", "magnitude", "uniforme", 30),
              ("Poda por magnitude", "magnitude", "uniforme", 50),
              ("Poda estruturada", "estruturada", "global", 10),
              ("Poda estruturada", "sensibilidade", "b1", 10),
              ("Poda estruturada", "estruturada", "global", 30),
              ("Poda estruturada", "sensibilidade", "b1", 30)]
anterior = None
for nome, e, a, t in CONFIGS_FT:
    if nome != anterior:
        linhas.append(SUB.format(nome))
        anterior = nome
    r = linha_ft(e, t)
    de = (1 - float(r["energia_kwh"]) / E0_FT) * 100
    eta = (PPL0_FT / ppl(r)) * (E0_FT / float(r["energia_kwh"]))
    dentro = ppl(r) <= (1 + LIMIAR_SE) * PPL0_FT
    linhas.append(rf"\qquad {NOME_ALOC[a]}, {pct(t)} & {br(ppl(r))} & {br(de, 1)} & {br(eta, 3)} \\")
    pontos_eficiencia.append((f"FT {e}/{a} {t}%", pct(t) if dentro else "---"))
linhas += [r"\hline", r"\end{tabular}"]
escrever("tradeoff", linhas)
print("S*_E (fora da tabela, citado no texto da Seção 6.5):",
      "; ".join(f"{k} {v}" for k, v in pontos_eficiencia))

print(f"Tabelas escritas em {SAIDA}")
