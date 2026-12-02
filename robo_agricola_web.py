#!/usr/bin/env python3
"""
Versão interativa do Robô Agrícola (a "versão web").

Ideia: o robo_agricola.py original mostra tudo em janelas do matplotlib, e no
Colab aquilo fica piscando e travando. Então aqui a gente roda A MESMA
simulação (as classes do projeto, sem mudar nada da lógica), só que em vez de
desenhar figura a cada passo, a gente anota o estado do robô (posição,
bateria, tanque, o que a IA decidiu...) numa lista de "quadros". Depois manda
essa lista pra página web/pagina_da_simulacao.html, que desenha o mapa e
narra o que tá acontecendo.

Dá pra abrir de dois jeitos:

  1) no computador, com um servidorzinho local:
         python robo_agricola_web.py                 -> abre http://127.0.0.1:8765
         python robo_agricola_web.py --porta 9000 --sem-navegador

  2) no Google Colab (lá não tem servidor, a página fala direto com o notebook):
         import robo_agricola_web
         robo_agricola_web.abrir_no_colab()

O servidor é só da biblioteca padrão do Python (http.server), não precisa
instalar nada além do requirements.txt. E ele só aceita conexão do próprio
computador (127.0.0.1).
"""
import argparse
import base64
import contextlib
import datetime
import heapq
import io
import json
import re
import sys
import threading
import traceback
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

import matplotlib.pyplot as plt   # a versão web não desenha figura nenhuma, só uso pra fechar as que sobrarem
from PIL import Image

PASTA_DO_PROJETO = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA_DO_PROJETO))
import robo_agricola as projeto            # noqa: E402  o projeto de verdade (os 4 blocos)
import robo_agricola_frota as frota        # noqa: E402  a extensão com vários robôs

# no original tem pausa entre os passos (time.sleep) pra dar tempo de ver a animação.
# aqui não precisa: quem controla o ritmo é a página, então zera a pausa.
projeto.VELOCIDADE_ANIMACAO = 0.0

PASTA_UPLOADS = PASTA_DO_PROJETO / "saida" / "uploads"   # fotos que a pessoa manda pela página (saida/ tá no .gitignore)
TAMANHO_MAXIMO_UPLOAD = 15 * 1024 * 1024                 # 15 MB, pra ninguém mandar arquivo gigante
EXTENSOES_DE_IMAGEM = {".png", ".jpg", ".jpeg"}
MAPA_MANUAL = "manual"            # "id" do mapa 10x10 digitado à mão (o exemplo que já vinha no projeto)

# limites dos controles da página (o servidor confere de novo, não confio só na página)
LIMITES = {"grid": (6, 24), "inspecao": (0, 10), "robos": (1, 4)}
CENARIOS = {"AUTO", "PRAGA", "SAUDAVEL"}
ESTRATEGIAS_DA_FROTA = {"cpsat", "guloso", "vrp"}

# mesmas leituras de sensor que o bloco principal usa nos cenários de teste
PERFIL_PRAGA = [188, 13.0, 14.5]        # verde claro, folha pequena, planta baixa
PERFIL_SAUDAVEL = [120, 47.0, 81.0]     # verde escuro, folha grande, planta alta

DADOS_DE_TREINO = projeto.carregar_dados_treinamento()   # o CSV do Bloco 1, carrego uma vez só
UMA_SIMULACAO_POR_VEZ = threading.Lock()   # o módulo do projeto tem variável global, então nada de rodar duas juntas


# ==============================================================================
# IMAGENS (as lavouras de exemplo + as que a pessoa enviar)
# ==============================================================================
def listar_imagens():
    """Devolve {id: caminho} com as fotos da pasta do projeto e as enviadas pela página."""
    achadas = {}
    for caminho in sorted(PASTA_DO_PROJETO.iterdir()):
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_DE_IMAGEM:
            achadas[caminho.name] = caminho
    if PASTA_UPLOADS.is_dir():
        for caminho in sorted(PASTA_UPLOADS.iterdir()):
            if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_DE_IMAGEM:
                achadas[f"enviadas/{caminho.name}"] = caminho
    return achadas


def lista_para_a_pagina():
    """O que a página precisa pra montar o seletor de lavoura."""
    return {"imagens": [{"id": i, "enviada": i.startswith("enviadas/")} for i in listar_imagens()],
            "limites": LIMITES}


def limpar_nome_do_arquivo(nome):
    # tira barra, espaço, acento etc. do nome que veio do navegador
    # (senão alguém manda "../../algumacoisa" e grava fora da pasta)
    limpo = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(nome).name).strip("._") or "imagem"
    return limpo[:60]


def salvar_foto_enviada(nome, dados):
    """Confere se é imagem de verdade e salva na pasta de uploads. Devolve o id novo."""
    if len(dados) > TAMANHO_MAXIMO_UPLOAD:
        raise ValueError("Arquivo grande demais (máximo 15 MB).")
    try:
        with Image.open(io.BytesIO(dados)) as img:   # se não abrir no Pillow, não é imagem
            img.verify()
            formato = (img.format or "").upper()
    except Exception:
        raise ValueError("Esse arquivo não é uma imagem válida (use PNG ou JPG).")
    if formato not in {"PNG", "JPEG"}:
        raise ValueError("Use uma imagem PNG ou JPG.")
    nome = Path(limpar_nome_do_arquivo(nome)).stem + (".png" if formato == "PNG" else ".jpg")
    PASTA_UPLOADS.mkdir(parents=True, exist_ok=True)
    (PASTA_UPLOADS / nome).write_bytes(dados)
    return f"enviadas/{nome}"


def foto_embutida_no_texto(caminho, lado_max=560):
    # no Colab não tem servidor pra página pedir a foto, então mando ela junto
    # na resposta, como texto (data URL). Diminuo e salvo em JPEG pra não ficar pesado.
    with Image.open(caminho) as img:
        img = img.convert("RGB")
        img.thumbnail((lado_max, lado_max))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ==============================================================================
# A* "COM ANOTAÇÃO" (pra página mostrar o algoritmo pensando)
# ==============================================================================
def busca_astar_anotada(grid, origem, destino, usar_heuristica=True):
    """
    É o MESMO A* do projeto (calcular_rota_astar_grid, no robo_agricola.py):
    mesmo custo de terreno, mesma heurística de Manhattan, mesmo desempate.
    A única diferença é que aqui eu anoto a ordem em que cada célula foi
    examinada, que é o que a página anima.

    Com usar_heuristica=False vira o Dijkstra (A* sem heurística). Uso só pra
    contar quantas células ele examinaria e comparar com o A*.

    Obs: testei com 1.050 rotas sorteadas e dá sempre a mesma rota do original.
    """
    if origem == destino:
        return [], []
    linhas, colunas = len(grid), len(grid[0])
    fila = [(0, 0, origem)]           # (f = g + h, desempate, célula)
    contador = 0
    veio_de, custo_ate_aqui = {}, {origem: 0}
    examinadas, ja_vistas = [], set()
    while fila:
        _, _, atual = heapq.heappop(fila)
        if atual not in ja_vistas:            # anota só a primeira vez que a célula sai da fila
            ja_vistas.add(atual)
            examinadas.append(atual)
        if atual == destino:                  # chegou: volta pelo "veio_de" pra montar a rota
            caminho = []
            while atual in veio_de:
                caminho.append(atual)
                atual = veio_de[atual]
            return caminho[::-1], examinadas
        for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):   # norte, sul, leste, oeste
            nr, nc = atual[0] + dr, atual[1] + dc
            if 0 <= nr < linhas and 0 <= nc < colunas:
                celula = grid[nr][nc]
                if celula == 1:               # pedra/obstáculo: não passa
                    continue
                novo_custo = custo_ate_aqui[atual] + (3 if celula == 2 else 1)   # lavoura custa 3 pra ele evitar amassar
                vizinho = (nr, nc)
                if vizinho not in custo_ate_aqui or novo_custo < custo_ate_aqui[vizinho]:
                    custo_ate_aqui[vizinho] = novo_custo
                    h = abs(nr - destino[0]) + abs(nc - destino[1]) if usar_heuristica else 0
                    veio_de[vizinho] = atual
                    contador += 1
                    heapq.heappush(fila, (novo_custo + h, contador, vizinho))
    return None, examinadas


def par(posicao):
    """(linha, coluna) -> [linha, coluna] com int normal, que é o que o JSON aceita."""
    return [int(posicao[0]), int(posicao[1])]


# ==============================================================================
# O ROBÔ "ANOTADO": mesma classe do projeto + o que a página precisa ver
# ==============================================================================
class AnotaDecisoesEBuscas:
    """
    Isso aqui é um "mixin": junto com a classe do robô do projeto, ele só
    acrescenta anotações, não muda nada do comportamento. Anota duas coisas:
      - o que a IA decidiu em cada alvo (pra mostrar o cartão da IA);
      - a busca do A* de cada trecho (pra animar o A* pensando).
    """
    _ia_ja_decidiu = False     # a IA já decidiu sobre o alvo de agora?
    _ultima_decisao = None     # na frota a decisão fica na tela por uns ciclos, então guardo ela
    _ciclo_da_decisao = -99
    _busca_do_trecho = None    # a busca do A* do trecho que acabou de começar

    def explicar_decisao(self, leitura_df):
        # o projeto chama isso uma vez por planta analisada, logo depois do Random Forest decidir
        resultado = super().explicar_decisao(leitura_df)
        self._ia_ja_decidiu = True
        return resultado

    def mudar_estado(self, novo_estado):
        saindo_da_analise = isinstance(self.estado_atual, projeto.AnalisandoPlanta)
        super().mudar_estado(novo_estado)
        if saindo_da_analise and self._ia_ja_decidiu:   # guarda a decisão pro caso da frota
            self._ultima_decisao = self.decisao_da_ia()
            self._ciclo_da_decisao = getattr(self.coordenador, "ciclos", 0)
        if not isinstance(novo_estado, (projeto.AnalisandoPlanta, projeto.Pulverizando)):
            self._ia_ja_decidiu = False   # foi pra outro estado: a decisão daquele alvo já passou

    def iniciar_navegacao(self, rota, fase="IDA"):
        # toda vez que o robô começa um trajeto, roda o A* anotado (e o Dijkstra só pra contar)
        origem = self.posicao_atual
        super().iniciar_navegacao(rota, fase)
        if rota:
            _, examinadas_astar = busca_astar_anotada(self.grid, origem, rota[-1])
            _, examinadas_dijkstra = busca_astar_anotada(self.grid, origem, rota[-1], usar_heuristica=False)
            self._busca_do_trecho = {
                "origem": par(origem), "rota": [par(c) for c in rota],
                "explorados": [par(c) for c in examinadas_astar],
                "dijkstra": len(examinadas_dijkstra),
                "volta": fase != "IDA",
            }

    def decisao_da_ia(self):
        # o projeto guarda a decisão como texto ("PRAGA (100% conf.) -> PULVERIZAR"),
        # então pego a classe pelo começo do texto
        if self.diagnostico_ia.startswith("PRAGA"):
            classe = "PRAGA"
        elif self.diagnostico_ia.startswith("SUSPEITA"):
            classe = "SUSPEITA"
        else:
            classe = "SAUDÁVEL"
        return {
            "classe": classe,
            "confianca": round(float(self.confianca_atual)),
            "leitura": [float(v) for v in self.leitura_atual] if self.leitura_atual else None,
            "fatores": [{"nome": n, "valor": round(float(v), 3)} for n, v in self.contribuicoes_shap],
        }

    def situacao_para_a_pagina(self, decisao):
        busca, self._busca_do_trecho = self._busca_do_trecho, None   # cada busca aparece em um quadro só
        return {
            "id": self.identificador,
            "estado": self.nome_estado,
            "pos": par(self.posicao_atual),
            "alvo": par(self.alvo) if self.alvo else None,
            "bateria": round(float(self.bateria_atual), 1),
            "tanque": round(float(self.litros_tanque), 1),
            "motivo": self.motivo_retorno,
            "pulverizacoes": self.total_pulverizacoes,
            "recargas": self.recargas,
            "decisao": decisao,
            "busca": busca,
        }


class GuardaQuadros:
    """Junta a situação de todos os robôs num "quadro" e coloca na lista que vai pra página."""
    _ultimo_mapa = None

    def _guardar_quadro(self, grid, robos, pausa, log, alvos_restantes):
        mapa_em_texto = "".join(str(v) for linha in grid for v in linha)
        mapa_mudou = mapa_em_texto != self._ultimo_mapa   # só mando o mapa quando ele muda (economiza)
        self._ultimo_mapa = mapa_em_texto
        self.quadros.append({"pausa": pausa, "grid": mapa_em_texto if mapa_mudou else None,
                             "log": log, "restantes": alvos_restantes, "robos": robos})


class RoboDaPagina(AnotaDecisoesEBuscas, GuardaQuadros, projeto.RoboAgricolaAutonomo):
    """
    Um robô só. No original, o robô chama desenhar() quando quer atualizar a
    tela; aqui o desenhar() em vez de desenhar guarda um quadro.
    """

    def __init__(self, *args, **kwargs):
        kwargs["render_proprio"] = False   # não deixa ele criar a figura do matplotlib
        self.quadros = []
        super().__init__(*args, **kwargs)

    def desenhar(self, pausa=0.30):
        decisao = self.decisao_da_ia() if self._ia_ja_decidiu else None
        robo = self.situacao_para_a_pagina(decisao)
        if robo["busca"]:
            pausa = max(pausa, 1.8)   # segura mais esse quadro pra dar tempo de animar o A*
        self._guardar_quadro(self.grid, [robo], pausa,
                             self.logs[-1][2:] if self.logs else "", len(self.alvos_pendentes))


class RoboDaFrota(AnotaDecisoesEBuscas, projeto.RoboAgricolaAutonomo):
    """Robô que faz parte da frota: ele só anota; quem guarda os quadros é a FrotaDaPagina."""


class FrotaDaPagina(GuardaQuadros, frota.FrotaAgricola):
    """
    A frota do robo_agricola_frota.py inteirinha (divisão dos alvos, passos
    intercalados, um esperando o outro), só que guardando quadros em vez de desenhar.
    """
    CICLOS_COM_DECISAO_NA_TELA = 4

    def __init__(self, *args, **kwargs):
        self.quadros = []
        # a FrotaAgricola cria os robôs usando o nome RoboAgricolaAutonomo.
        # aqui eu troco esse nome por um instante pra eles já nascerem "anotados".
        with mock.patch.object(frota, "RoboAgricolaAutonomo", RoboDaFrota):
            super().__init__(*args, **kwargs)
        plt.close(self.fig)   # a frota cria uma figura no __init__, mas aqui ela não é usada

    def renderizar(self, pausa=0.22):
        robos = []
        for r in self.robos:
            decisao_recente = self.ciclos - r._ciclo_da_decisao <= self.CICLOS_COM_DECISAO_NA_TELA
            robos.append(r.situacao_para_a_pagina(r._ultima_decisao if decisao_recente else None))
        if any(r["busca"] for r in robos):
            pausa = max(pausa, 0.9)
        self._guardar_quadro(self.grid, robos, pausa, self.logs[-1][2:] if self.logs else "",
                             sum(len(r.alvos_pendentes) for r in self.robos))


# ==============================================================================
# MONTAR A LAVOURA
# ==============================================================================
def mapa_manual():
    """O mapa 10x10 de exemplo que já vinha no projeto (0 livre, 1 pedra, 2 lavoura, 3 alvo)."""
    grid = [
        [0, 0, 2, 2, 0, 0, 1, 0, 0, 0],
        [0, 0, 2, 2, 0, 0, 1, 0, 2, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 2, 0],
        [1, 1, 1, 0, 2, 2, 1, 0, 0, 0],
        [0, 0, 0, 0, 2, 2, 0, 0, 1, 1],
        [0, 2, 2, 0, 0, 0, 0, 0, 0, 0],
        [0, 2, 2, 1, 1, 1, 0, 2, 2, 0],
        [0, 0, 0, 0, 0, 0, 0, 2, 2, 0],
        [0, 1, 1, 0, 2, 2, 0, 0, 0, 3],
        [0, 0, 0, 0, 2, 2, 0, 0, 0, 0],
    ]
    alvos = [(8, 9), (5, 5), (9, 4)]
    leituras = {(8, 9): [188, 13.0, 14.5], (5, 5): [120, 47.0, 81.0], (9, 4): [196, 11.5, 16.0]}
    return grid, (0, 0), alvos, leituras, None


def aplicar_edicao_da_pagina(edicao, grid_original, leituras_originais):
    """
    Quando a pessoa pinta a lavoura na página ("Editar lavoura"), o mapa chega
    aqui como um texto tipo "0012203...". Aí:
      - as manchas de praga (3) são agrupadas com o MESMO BFS do projeto (_agrupar_clusters);
      - se a mancha já era um alvo, ela mantém a leitura de sensor que veio da foto;
      - se é um foco novo que a pessoa desenhou, recebe o perfil de praga.
    """
    linhas, colunas = len(grid_original), len(grid_original[0])
    texto = edicao["grid"]
    if len(texto) != linhas * colunas:
        raise ValueError("A edição não corresponde ao tamanho do mapa. Edite de novo.")
    grid = [[int(ch) for ch in texto[r * colunas:(r + 1) * colunas]] for r in range(linhas)]
    base = tuple(edicao["base"])
    if not (0 <= base[0] < linhas and 0 <= base[1] < colunas):
        raise ValueError("A base ficou fora do mapa.")
    if grid[base[0]][base[1]] in (1, 3):
        raise ValueError("A base não pode ficar sobre um obstáculo ou um foco de praga.")
    focos = [(r, c) for r in range(linhas) for c in range(colunas) if grid[r][c] == 3]
    alvos, grupos, leituras = [], {}, {}
    for grupo in projeto._agrupar_clusters(focos):
        ja_eram_alvo = sorted(c for c in grupo if c in leituras_originais)
        representante = ja_eram_alvo[0] if ja_eram_alvo else min(grupo)
        alvos.append(representante)
        grupos[representante] = list(grupo)
        leituras[representante] = list(leituras_originais.get(representante, PERFIL_PRAGA))
    return grid, base, alvos, leituras, grupos


# ==============================================================================
# RESUMO E RELATÓRIO
# ==============================================================================
def resumir_missao(robos, ciclos=None, metodo=None):
    """Os números do cartão "Resultado da missão". Com frota, soma tudo e guarda cada robô."""
    alvos, por_robo = [], []
    soma = {"alvos_total": 0, "alvos_atendidos": 0, "recargas": 0, "pulverizacoes": 0,
            "distancia": 0, "energia": 0.0, "litros_aplicados": 0.0, "litros_poupados": 0.0}
    for robo in robos:
        preservados = sum(1 for a in robo.relatorio_alvos if a["acao"] == "PRESERVADO")
        dados = {
            "alvos_total": len(robo.alvos_iniciais),
            "alvos_atendidos": len(robo.alvos_iniciais) - len(robo.alvos_pendentes),
            "recargas": robo.recargas,
            "pulverizacoes": robo.total_pulverizacoes,
            "distancia": int(robo.distancia_ida + robo.distancia_volta),
            "energia": float(robo.energia_gasta_ida + robo.energia_gasta_volta
                             + robo.energia_gasta_pulverizacao),
            "litros_aplicados": float(robo.litros_aplicados),
            # cada planta preservada é uma dose (20 L) que não foi gasta à toa
            "litros_poupados": float(preservados * robo.litros_por_pulverizacao),
        }
        for chave, valor in dados.items():
            soma[chave] += valor
        por_robo.append({"id": robo.identificador, "estado": robo.nome_estado, **dados})
        for a in robo.relatorio_alvos:
            alvos.append({"robo": robo.identificador, "pos": par(a["posicao"]), "classe": a["classe"],
                          "confianca": round(float(a["confianca"])) if a["confianca"] else None,
                          "acao": a["acao"]})
    for chave in ("energia", "litros_aplicados", "litros_poupados"):
        soma[chave] = round(soma[chave], 1)
    finais = {r.nome_estado for r in robos if r.alvos_iniciais} or {robos[0].nome_estado}
    return {**soma, "estado_final": "FalhaCritica" if "FalhaCritica" in finais else "Concluido",
            "alvos": alvos, "robos": por_robo, "ciclos": ciclos, "metodo": metodo}


def imprimir_decisoes_da_frota(robos):
    # o relatório da frota original não mostra a IA ponto a ponto, então acrescento essa tabela
    print("DECISÃO DA IA EM CADA PONTO (frota):")
    print(f"  {'ROBÔ':<7}{'POSIÇÃO':<12}{'DIAGNÓSTICO':<14}{'CONF.':<9}{'AÇÃO'}")
    for robo in robos:
        for a in robo.relatorio_alvos:
            conf = f"{a['confianca']:.0f}%" if a["confianca"] else "-"
            print(f"  {robo.identificador:<7}{str(a['posicao']):<12}{a['classe']:<14}{conf:<9}{a['acao']}")
    print("=" * 78)


def cabecalho_do_relatorio(p, n_alvos):
    """O topo do .txt que dá pra baixar no fim: com que configuração a missão rodou."""
    lavoura = "mapa de exemplo 10x10 (manual)" if p["imagem"] == MAPA_MANUAL else (
        f"{p['imagem']} (grade {p['grid']}x{p['grid']}, {p['inspecao']} pontos extras de inspeção)")
    linhas = [
        "=" * 72,
        "ROBÔ AGRÍCOLA AUTÔNOMO — RELATÓRIO DA MISSÃO",
        "=" * 72,
        f"Gerado em              : {datetime.datetime.now():%d/%m/%Y %H:%M}",
        f"Lavoura                : {lavoura}" + ("  [editada na página]" if p["edicao"] else ""),
        f"Pontos suspeitos       : {n_alvos}",
        f"Robôs                  : {p['robos']}" + (f" (divisão: {p['estrategia']})" if p["robos"] > 1 else ""),
        f"Cenário da IA          : {p['cenario']}",
        f"Limiar para pulverizar : {projeto.LIMIAR_CONFIANCA_PRAGA:.0f}% de confiança",
        "",
    ]
    return "\n".join(linhas) + "\n"


# ==============================================================================
# RODAR UMA MISSÃO (é aqui que tudo se junta)
# ==============================================================================
def simular(p, foto_embutida=False):
    """
    Roda uma missão inteira e devolve tudo que a página precisa pra mostrar:
    o mapa, a lista de quadros, o resumo e o relatório em texto.
    Leva uns 1-2 segundos, porque não desenha nada, só calcula.
    """
    caminho_da_foto = None
    saida_do_terminal = io.StringIO()   # tudo que o projeto daria print vem pra cá (vira o relatório)
    with UMA_SIMULACAO_POR_VEZ, contextlib.redirect_stdout(saida_do_terminal), warnings.catch_warnings():
        warnings.simplefilter("ignore")   # o plt.show() do final reclama quando não tem janela, ignoro
        try:
            # 1) monta a lavoura: da foto (Bloco 4, visão computacional) ou o mapa manual
            if p["imagem"] == MAPA_MANUAL:
                grid, base, alvos, leituras, grupos = mapa_manual()
            else:
                caminho_da_foto = listar_imagens().get(p["imagem"])
                if caminho_da_foto is None:
                    raise ValueError("Essa lavoura não existe mais. Escolha outra.")
                grid, base, alvos, leituras, grupos = projeto.imagem_para_grid(
                    str(caminho_da_foto), tamanho_grid=p["grid"],
                    n_pontos_inspecao=p["inspecao"], mostrar_comparacao=False)
            if p["edicao"]:   # a pessoa pintou o mapa na página
                grid, base, alvos, leituras, grupos = aplicar_edicao_da_pagina(p["edicao"], grid, leituras)

            # 2) cenário de teste, igual ao do bloco principal do projeto
            if p["cenario"] == "PRAGA":
                leituras = {pos: list(PERFIL_PRAGA) for pos in alvos}
            elif p["cenario"] == "SAUDAVEL":
                leituras = {pos: list(PERFIL_SAUDAVEL) for pos in alvos}

            # 3) roda a missão: um robô só, ou a frota
            X, y = DADOS_DE_TREINO
            if p["robos"] == 1:
                robo = RoboDaPagina(grid=grid, base=base, alvos=alvos, X_treino=X, y_treino=y,
                                    leituras_sensores=leituras, grupos_alvo=grupos,
                                    usar_ortools=p["ortools"])
                robo.operar()   # o mesmo laço da máquina de estados do projeto
                quem_guardou, robos = robo, [robo]
                resumo = resumir_missao(robos)
            else:
                if not alvos:
                    raise ValueError("Não há nenhum ponto suspeito para a frota dividir.")
                a_frota = FrotaDaPagina(grid=grid, base=base, alvos=alvos, X_treino=X, y_treino=y,
                                        leituras_sensores=leituras, grupos_alvo=grupos,
                                        n_robos=p["robos"], estrategia=p["estrategia"], limite_segundos=2)
                a_frota.operar()
                quem_guardou, robos = a_frota, a_frota.robos
                resumo = resumir_missao(robos, a_frota.ciclos, a_frota.metodo_divisao)
                imprimir_decisoes_da_frota(robos)
        finally:
            plt.close("all")

    return {
        "linhas": len(grid), "colunas": len(grid[0]),
        "base": par(base),
        "total_alvos": len(alvos),
        "tanque_max": float(projeto.CAPACIDADE_TANQUE_L),
        "limiar": float(projeto.LIMIAR_CONFIANCA_PRAGA),
        "modo": "frota" if p["robos"] > 1 else "um",
        "editada": bool(p["edicao"]),
        "foto": None if p["imagem"] == MAPA_MANUAL else p["imagem"],
        "foto_url": None if caminho_da_foto is None else (
            foto_embutida_no_texto(caminho_da_foto) if foto_embutida else "/img/" + p["imagem"]),
        "quadros": quem_guardou.quadros,
        "resumo": resumo,
        "relatorio_texto": cabecalho_do_relatorio(p, len(alvos)) + saida_do_terminal.getvalue().lstrip("\n"),
    }


def conferir_parametros(corpo):
    """
    Pega o que a página mandou e confere tudo antes de usar (nunca confiar no
    que vem do navegador). Se tiver algo errado, levanta ValueError com uma
    mensagem que aparece pra pessoa.
    """
    imagem = str(corpo.get("imagem", ""))
    if imagem != MAPA_MANUAL and imagem not in listar_imagens():
        raise ValueError("Escolha uma lavoura válida.")
    cenario = str(corpo.get("cenario", "AUTO")).upper()
    if cenario not in CENARIOS:
        raise ValueError("Cenário inválido.")
    estrategia = str(corpo.get("estrategia", "cpsat")).lower()
    if estrategia not in ESTRATEGIAS_DA_FROTA:
        raise ValueError("Estratégia de divisão inválida.")

    def numero_inteiro(chave, padrao=None):
        minimo, maximo = LIMITES[chave]
        try:
            valor = int(corpo.get(chave, padrao))
        except (TypeError, ValueError):
            raise ValueError(f"'{chave}' precisa ser um número inteiro.")
        if not minimo <= valor <= maximo:
            raise ValueError(f"'{chave}' deve ficar entre {minimo} e {maximo}.")
        return valor

    # o mapa pintado vem como texto só com 0,1,2,3 + a posição da base
    edicao = corpo.get("edicao")
    if edicao is not None:
        texto = edicao.get("grid") if isinstance(edicao, dict) else None
        base = edicao.get("base") if isinstance(edicao, dict) else None
        if (not isinstance(texto, str) or len(texto) > 24 * 24 or not re.fullmatch(r"[0-3]+", texto)
                or not isinstance(base, list) or len(base) != 2
                or not all(isinstance(v, int) for v in base)):
            raise ValueError("Edição da lavoura inválida.")
        edicao = {"grid": texto, "base": base}

    return {"imagem": imagem, "cenario": cenario, "grid": numero_inteiro("grid"),
            "inspecao": numero_inteiro("inspecao"), "ortools": bool(corpo.get("ortools", False)),
            "robos": numero_inteiro("robos", 1), "estrategia": estrategia, "edicao": edicao}


# ==============================================================================
# SERVIDOR LOCAL (quando roda no computador)
# ==============================================================================
class RespondeAPagina(BaseHTTPRequestHandler):
    """
    Cada pedido da página cai aqui. As "rotas" são:
      GET  /                -> a página
      GET  /api/imagens     -> lista de lavouras
      GET  /img/<nome>      -> a foto de uma lavoura
      POST /api/simular     -> roda uma missão e devolve os quadros
      POST /api/upload      -> salva uma foto enviada
    """
    server_version = "RoboAgricola/2.0"
    porta = 8765

    def _pedido_do_proprio_computador(self):
        # só responde se o endereço for o do próprio computador (evita um site
        # malicioso tentar usar o servidor pelo navegador, o tal "DNS rebinding")
        return self.headers.get("Host", "") in {f"127.0.0.1:{self.porta}", f"localhost:{self.porta}"}

    def _enviar(self, status, corpo, tipo):
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def _enviar_json(self, dados, status=200):
        self._enviar(status, json.dumps(dados, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _enviar_erro(self, status, mensagem):
        self._enviar_json({"erro": mensagem}, status)

    def log_message(self, formato, *args):
        pass   # o http.server imprime cada pedido no terminal; desligo pra não poluir

    def do_GET(self):   # o http.server chama esse nome sozinho
        if not self._pedido_do_proprio_computador():
            return self._enviar_erro(403, "Host não permitido.")
        rota = urlparse(self.path).path
        try:
            if rota in ("/", "/pagina_da_simulacao.html"):
                pagina = (PASTA_DO_PROJETO / "web" / "pagina_da_simulacao.html").read_bytes()
                return self._enviar(200, pagina, "text/html; charset=utf-8")
            if rota == "/api/imagens":
                return self._enviar_json(lista_para_a_pagina())
            if rota.startswith("/img/"):
                # só entrega foto que tá na lista (assim ninguém pede um arquivo qualquer do computador)
                caminho = listar_imagens().get(rota[len("/img/"):])
                if caminho is None:
                    return self._enviar_erro(404, "Imagem não encontrada.")
                tipo = "image/png" if caminho.suffix.lower() == ".png" else "image/jpeg"
                return self._enviar(200, caminho.read_bytes(), tipo)
            return self._enviar_erro(404, "Não encontrado.")
        except (BrokenPipeError, ConnectionResetError):
            pass   # a pessoa fechou a aba no meio, normal
        except Exception:
            traceback.print_exc()
            self._enviar_erro(500, "Erro interno do servidor.")

    def do_POST(self):   # idem, o http.server chama sozinho
        if not self._pedido_do_proprio_computador():
            return self._enviar_erro(403, "Host não permitido.")
        url = urlparse(self.path)
        try:
            tamanho = int(self.headers.get("Content-Length", "0"))
            if tamanho > TAMANHO_MAXIMO_UPLOAD:
                return self._enviar_erro(413, "Arquivo grande demais (máximo 15 MB).")
            corpo = self.rfile.read(tamanho)
            if url.path == "/api/simular":
                if "application/json" not in self.headers.get("Content-Type", ""):
                    return self._enviar_erro(415, "Envie JSON.")
                try:
                    return self._enviar_json(simular(conferir_parametros(json.loads(corpo or b"{}"))))
                except (ValueError, json.JSONDecodeError) as erro:
                    return self._enviar_erro(400, str(erro))
                except Exception as erro:
                    traceback.print_exc()
                    return self._enviar_erro(500, "A simulação falhou com esta imagem "
                                                  f"({type(erro).__name__}). Tente outra foto ou outra resolução.")
            if url.path == "/api/upload":
                nome = parse_qs(url.query).get("nome", ["imagem.png"])[0]
                try:
                    return self._enviar_json({"id": salvar_foto_enviada(nome, corpo)})
                except ValueError as erro:
                    return self._enviar_erro(400, str(erro))
            return self._enviar_erro(404, "Não encontrado.")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            self._enviar_erro(500, "Erro interno do servidor.")


# ==============================================================================
# GOOGLE COLAB (lá não tem servidor)
# ==============================================================================
def abrir_no_colab():
    """
    Mostra a página dentro do notebook do Colab. Lá não dá pra ter servidor,
    então o truque é: registro as funções Python abaixo no Colab, e a página
    chama elas direto pelo kernel (google.colab.kernel.invokeFunction).
    Resultado: trocar lavoura, mexer nos ajustes, frota, editor... tudo
    funciona igualzinho à versão do computador.
    """
    from google.colab import output
    from IPython.display import HTML, JSON, display

    def responde_em_json(funcao):
        # embrulha a função pra sempre devolver JSON, e erro vira mensagem pra pessoa
        def chamada(*args):
            try:
                return JSON(funcao(*args))
            except ValueError as erro:
                return JSON({"erro": str(erro)})
            except Exception as erro:
                traceback.print_exc()
                return JSON({"erro": f"A simulação falhou ({type(erro).__name__}). "
                                     "Tente outra foto ou outra resolução."})
        return chamada

    def simular_e_salvar_relatorio(corpo):
        dados = simular(conferir_parametros(corpo), foto_embutida=True)
        # no Colab o navegador às vezes bloqueia o download que sai da célula,
        # então também deixo o relatório salvo como arquivo na pasta do projeto
        (PASTA_DO_PROJETO / "relatorio_missao.txt").write_text(dados["relatorio_texto"], encoding="utf-8")
        return dados

    output.register_callback("robo.imagens", responde_em_json(lista_para_a_pagina))
    output.register_callback("robo.simular", responde_em_json(simular_e_salvar_relatorio))
    output.register_callback("robo.upload", responde_em_json(
        lambda nome, b64: {"id": salvar_foto_enviada(nome, base64.b64decode(b64))}))

    pagina = (PASTA_DO_PROJETO / "web" / "pagina_da_simulacao.html").read_text(encoding="utf-8")
    pagina = pagina.replace("<head>", "<head><script>window.MODO_COLAB = true;</script>", 1)   # avisa a página que é Colab
    display(HTML(pagina))


# ==============================================================================
# RODANDO NO COMPUTADOR: python robo_agricola_web.py
# ==============================================================================
def main():
    import matplotlib
    matplotlib.use("Agg")   # no servidor nada pode abrir janela
    argumentos = argparse.ArgumentParser(description="Versão interativa do Robô Agrícola Autônomo")
    argumentos.add_argument("--porta", type=int, default=8765)
    argumentos.add_argument("--sem-navegador", action="store_true", help="não abrir o navegador sozinho")
    args = argumentos.parse_args()

    RespondeAPagina.porta = args.porta
    servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), RespondeAPagina)
    url = f"http://127.0.0.1:{args.porta}"
    print(f"Robô Agrícola rodando em {url}   (Ctrl+C para parar)", flush=True)
    if not args.sem_navegador:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()   # abre o navegador logo depois de subir
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrado.")
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
