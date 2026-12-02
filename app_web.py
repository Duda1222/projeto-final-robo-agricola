#!/usr/bin/env python3
"""
Interface web local do Robô Agrícola Autônomo.

Roda a MESMA simulação do codigo_completo.py (nada do projeto foi alterado),
mas em vez de abrir janelas matplotlib que bloqueiam, registra o estado do
robô a cada passo e entrega esses dados para uma página que desenha o mapa,
narra o que está acontecendo e deixa você navegar pela missão.

    python app_web.py              # abre http://127.0.0.1:8765
    python app_web.py --porta 9000 --sem-navegador

No Google Colab (sem servidor; a página conversa direto com o notebook):

    import app_web
    app_web.abrir_no_colab()

Só usa a biblioteca padrão para o servidor; as dependências são as do
requirements.txt. O servidor escuta apenas em 127.0.0.1.
"""
import argparse
import base64
import datetime
import contextlib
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

import matplotlib.pyplot as plt            # a simulação web não cria figuras; só fecha as que sobrarem
from PIL import Image

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import codigo_completo as cc               # noqa: E402  (o projeto original, intacto)
import frota_multi_robo as fm             # noqa: E402  (a extensão de frota, intacta)

cc.VELOCIDADE_ANIMACAO = 0.0               # o ritmo da animação passa a ser do navegador

PASTA_UPLOADS = RAIZ / "saida" / "uploads"  # saida/ já está no .gitignore
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
EXTENSOES = {".png", ".jpg", ".jpeg"}
MANUAL = "manual"                           # id do mapa 10x10 digitado à mão

LIMITES = {"grid": (6, 24), "inspecao": (0, 10), "robos": (1, 4)}
CENARIOS = {"AUTO", "PRAGA", "SAUDAVEL"}

DADOS_TREINO = cc.carregar_dados_treinamento()
EXECUCAO = threading.Lock()                 # uma simulação por vez (o módulo tem estado global)


# ------------------------------------------------------------------ imagens --
def listar_imagens():
    """Devolve {id: Path}: as imagens da raiz do projeto + as enviadas pela página."""
    achadas = {}
    for caminho in sorted(RAIZ.iterdir()):
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES:
            achadas[caminho.name] = caminho
    if PASTA_UPLOADS.is_dir():
        for caminho in sorted(PASTA_UPLOADS.iterdir()):
            if caminho.is_file() and caminho.suffix.lower() in EXTENSOES:
                achadas[f"enviadas/{caminho.name}"] = caminho
    return achadas


def nome_seguro(nome):
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(nome).name).strip("._") or "imagem"
    return base[:60]


def salvar_upload(nome, dados):
    """Valida e grava uma imagem enviada pela página. Devolve o id; levanta ValueError se inválida."""
    if len(dados) > MAX_UPLOAD_BYTES:
        raise ValueError("Arquivo grande demais (máximo 15 MB).")
    try:
        with Image.open(io.BytesIO(dados)) as img:
            img.verify()
            formato = (img.format or "").upper()
    except Exception:
        raise ValueError("Esse arquivo não é uma imagem válida (use PNG ou JPG).")
    if formato not in {"PNG", "JPEG"}:
        raise ValueError("Use uma imagem PNG ou JPG.")
    nome = Path(nome_seguro(nome)).stem + (".png" if formato == "PNG" else ".jpg")
    PASTA_UPLOADS.mkdir(parents=True, exist_ok=True)
    (PASTA_UPLOADS / nome).write_bytes(dados)
    return f"enviadas/{nome}"


def foto_como_dados(caminho, lado_max=560):
    """Foto reduzida em JPEG embutida na resposta (data URL): no Colab não há servidor de arquivos."""
    with Image.open(caminho) as img:
        img = img.convert("RGB")
        img.thumbnail((lado_max, lado_max))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------- simulação ---
PERFIL_PRAGA = [188, 13.0, 14.5]          # mesmos perfis do bloco principal do projeto
PERFIL_SAUDAVEL = [120, 47.0, 81.0]
ESTRATEGIAS = {"cpsat", "guloso", "vrp"}


def busca_astar(grid, origem, destino, heuristica=True):
    """
    O MESMO A* do projeto (calcular_rota_astar_grid: mesmos custos de terreno,
    mesma heurística de Manhattan e mesmo desempate), mas anotando a ordem em
    que cada célula foi examinada. É isso que a página anima como o "A*
    pensando". Com heuristica=False vira Dijkstra, usado só para comparar
    quantas células cada um precisa examinar.
    """
    if origem == destino:
        return [], []
    linhas, colunas = len(grid), len(grid[0])
    fila = [(0, 0, origem)]
    contador = 0
    veio_de, custo_g = {}, {origem: 0}
    examinadas, vistas = [], set()
    while fila:
        _, _, atual = heapq.heappop(fila)
        if atual not in vistas:
            vistas.add(atual)
            examinadas.append(atual)
        if atual == destino:
            caminho = []
            while atual in veio_de:
                caminho.append(atual)
                atual = veio_de[atual]
            return caminho[::-1], examinadas
        for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            nr, nc = atual[0] + dr, atual[1] + dc
            if 0 <= nr < linhas and 0 <= nc < colunas:
                celula = grid[nr][nc]
                if celula == 1:
                    continue
                novo_g = custo_g[atual] + (3 if celula == 2 else 1)
                vizinho = (nr, nc)
                if vizinho not in custo_g or novo_g < custo_g[vizinho]:
                    custo_g[vizinho] = novo_g
                    h = abs(nr - destino[0]) + abs(nc - destino[1]) if heuristica else 0
                    veio_de[vizinho] = atual
                    contador += 1
                    heapq.heappush(fila, (novo_g + h, contador, vizinho))
    return None, examinadas


def _par(p):
    return [int(p[0]), int(p[1])]


class RastreiaRobo:
    """
    Acrescenta ao robô do projeto o que a página precisa mostrar, sem mudar o
    comportamento dele: a decisão da IA de cada alvo e a busca do A* de cada
    trecho percorrido.
    """
    _decisao_feita = False      # a IA já decidiu sobre o alvo atual?
    _ultima_decisao = None      # para a frota: a decisão continua visível por alguns ciclos
    _ciclo_decisao = -99
    _busca = None               # busca do A* do trecho que acabou de começar

    def explicar_decisao(self, leitura_df):
        # Chamado uma vez por análise, logo depois de a IA classificar a planta.
        resultado = super().explicar_decisao(leitura_df)
        self._decisao_feita = True
        return resultado

    def mudar_estado(self, novo_estado):
        saindo_da_analise = isinstance(self.estado_atual, cc.AnalisandoPlanta)
        super().mudar_estado(novo_estado)
        if saindo_da_analise and self._decisao_feita:
            self._ultima_decisao = self.decisao_atual()
            self._ciclo_decisao = getattr(self.coordenador, "ciclos", 0)
        if not isinstance(novo_estado, (cc.AnalisandoPlanta, cc.Pulverizando)):
            self._decisao_feita = False

    def iniciar_navegacao(self, rota, fase="IDA"):
        origem = self.posicao_atual
        super().iniciar_navegacao(rota, fase)
        if rota:
            _, examinadas = busca_astar(self.grid, origem, rota[-1])
            _, dijkstra = busca_astar(self.grid, origem, rota[-1], heuristica=False)
            self._busca = {"origem": _par(origem), "rota": [_par(c) for c in rota],
                           "explorados": [_par(c) for c in examinadas], "dijkstra": len(dijkstra),
                           "volta": fase != "IDA"}

    def decisao_atual(self):
        return {
            "classe": next(c for c in ("PRAGA", "SUSPEITA", "SAUDÁVEL")
                          if self.diagnostico_ia.startswith(c) or c == "SAUDÁVEL"),
            "confianca": round(float(self.confianca_atual)),
            "leitura": [float(v) for v in self.leitura_atual] if self.leitura_atual else None,
            "fatores": [{"nome": n, "valor": round(float(v), 3)} for n, v in self.contribuicoes_shap],
        }

    def estado_publico(self, decisao):
        busca, self._busca = self._busca, None      # cada busca aparece em um quadro só
        return {
            "id": self.identificador,
            "estado": self.nome_estado,
            "pos": _par(self.posicao_atual),
            "alvo": _par(self.alvo) if self.alvo else None,
            "bateria": round(float(self.bateria_atual), 1),
            "tanque": round(float(self.litros_tanque), 1),
            "motivo": self.motivo_retorno,
            "pulverizacoes": self.total_pulverizacoes,
            "recargas": self.recargas,
            "decisao": decisao,
            "busca": busca,
        }


class GravaQuadros:
    """Transforma o estado de todos os robôs em um quadro de dados para a página."""
    _ultimo_grid = None

    def _novo_quadro(self, grid, robos, pausa, log, restantes):
        texto = "".join(str(v) for linha in grid for v in linha)
        mudou = texto != self._ultimo_grid           # o mapa só é reenviado quando muda
        self._ultimo_grid = texto
        self.historico.append({"pausa": pausa, "grid": texto if mudou else None,
                               "log": log, "restantes": restantes, "robos": robos})


class RoboWeb(RastreiaRobo, GravaQuadros, cc.RoboAgricolaAutonomo):
    """Robô único: cada vez que o projeto "desenharia" a tela, vira um quadro de dados."""

    def __init__(self, *args, **kwargs):
        kwargs["render_proprio"] = False             # não cria figura do matplotlib
        self.historico = []
        super().__init__(*args, **kwargs)

    def desenhar(self, pausa=0.30):
        robo = self.estado_publico(self.decisao_atual() if self._decisao_feita else None)
        if robo["busca"]:
            pausa = max(pausa, 1.8)                  # tempo para a página animar a busca do A*
        self._novo_quadro(self.grid, [robo], pausa,
                          self.logs[-1][2:] if self.logs else "", len(self.alvos_pendentes))


class RoboDaFrota(RastreiaRobo, cc.RoboAgricolaAutonomo):
    """Robô de uma frota: quem grava os quadros é a FrotaWeb."""


class FrotaWeb(GravaQuadros, fm.FrotaAgricola):
    """A frota do projeto (divisão, passos intercalados, colisões), gravando quadros de dados."""
    CICLOS_DECISAO_VISIVEL = 4

    def __init__(self, *args, **kwargs):
        self.historico = []
        # A FrotaAgricola cria os robôs pelo nome RoboAgricolaAutonomo: aqui eles nascem rastreados.
        with mock.patch.object(fm, "RoboAgricolaAutonomo", RoboDaFrota):
            super().__init__(*args, **kwargs)
        plt.close(self.fig)                          # a figura do matplotlib não é usada

    def renderizar(self, pausa=0.22):
        robos = []
        for r in self.robos:
            recente = self.ciclos - r._ciclo_decisao <= self.CICLOS_DECISAO_VISIVEL
            robos.append(r.estado_publico(r._ultima_decisao if recente else None))
        if any(r["busca"] for r in robos):
            pausa = max(pausa, 0.9)
        self._novo_quadro(self.grid, robos, pausa, self.logs[-1][2:] if self.logs else "",
                          sum(len(r.alvos_pendentes) for r in self.robos))


def _mapa_manual():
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


def _aplicar_edicao(edicao, grid0, leituras0):
    """
    Lavoura pintada na página: o grid vem como texto. As manchas de praga são
    reagrupadas com o mesmo BFS do projeto (_agrupar_clusters); um alvo que já
    existia mantém a leitura de sensores tirada da foto, e um foco novo recebe
    o perfil de praga.
    """
    linhas, colunas = len(grid0), len(grid0[0])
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
    for grupo in cc._agrupar_clusters(focos):
        conhecidos = sorted(c for c in grupo if c in leituras0)
        representante = conhecidos[0] if conhecidos else min(grupo)
        alvos.append(representante)
        grupos[representante] = list(grupo)
        leituras[representante] = list(leituras0.get(representante, PERFIL_PRAGA))
    return grid, base, alvos, leituras, grupos


def _resumir(robos, ciclos=None, metodo=None):
    """Resumo da missão; com vários robôs, soma tudo e guarda o detalhe de cada um."""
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
            "litros_poupados": float(preservados * robo.litros_por_pulverizacao),
        }
        for chave, valor in dados.items():
            soma[chave] += valor
        por_robo.append({"id": robo.identificador, "estado": robo.nome_estado, **dados})
        for a in robo.relatorio_alvos:
            alvos.append({"robo": robo.identificador, "pos": _par(a["posicao"]), "classe": a["classe"],
                          "confianca": round(float(a["confianca"])) if a["confianca"] else None,
                          "acao": a["acao"]})
    for chave in ("energia", "litros_aplicados", "litros_poupados"):
        soma[chave] = round(soma[chave], 1)
    finais = {r.nome_estado for r in robos if r.alvos_iniciais} or {robos[0].nome_estado}
    return {**soma, "estado_final": "FalhaCritica" if "FalhaCritica" in finais else "Concluido",
            "alvos": alvos, "robos": por_robo, "ciclos": ciclos, "metodo": metodo}


def simular(p, foto_embutida=False):
    """Roda uma missão completa e devolve tudo que a página precisa para reproduzi-la."""
    caminho = None
    saida = io.StringIO()                       # o mesmo texto que o projeto imprime no terminal
    with EXECUCAO, contextlib.redirect_stdout(saida), warnings.catch_warnings():
        warnings.simplefilter("ignore")         # plt.show() em backend não interativo só avisa
        try:
            if p["imagem"] == MANUAL:
                grid, base, alvos, leituras, grupos = _mapa_manual()
            else:
                caminho = listar_imagens().get(p["imagem"])
                if caminho is None:
                    raise ValueError("Essa lavoura não existe mais. Escolha outra.")
                grid, base, alvos, leituras, grupos = cc.imagem_para_grid(
                    str(caminho), tamanho_grid=p["grid"],
                    n_pontos_inspecao=p["inspecao"], mostrar_comparacao=False)
            if p["edicao"]:
                grid, base, alvos, leituras, grupos = _aplicar_edicao(p["edicao"], grid, leituras)

            # Cenário de demonstração (igual ao bloco principal do projeto)
            if p["cenario"] == "PRAGA":
                leituras = {pos: list(PERFIL_PRAGA) for pos in alvos}
            elif p["cenario"] == "SAUDAVEL":
                leituras = {pos: list(PERFIL_SAUDAVEL) for pos in alvos}

            X, y = DADOS_TREINO
            if p["robos"] == 1:
                robo = RoboWeb(grid=grid, base=base, alvos=alvos, X_treino=X, y_treino=y,
                               leituras_sensores=leituras, grupos_alvo=grupos,
                               usar_ortools=p["ortools"])
                robo.operar()
                fonte, robos, resumo = robo, [robo], _resumir([robo])
                divisao = [{"id": robo.identificador, "alvos": [_par(a) for a in alvos]}]
            else:
                if not alvos:
                    raise ValueError("Não há nenhum ponto suspeito para a frota dividir.")
                frota = FrotaWeb(grid=grid, base=base, alvos=alvos, X_treino=X, y_treino=y,
                                 leituras_sensores=leituras, grupos_alvo=grupos,
                                 n_robos=p["robos"], estrategia=p["estrategia"], limite_segundos=2)
                frota.operar()
                fonte, robos = frota, frota.robos
                resumo = _resumir(robos, frota.ciclos, frota.metodo_divisao)
                _imprimir_decisoes_frota(robos)
                divisao = [{"id": r.identificador, "alvos": [_par(a) for a in r.alvos_iniciais]}
                           for r in robos]
        finally:
            plt.close("all")

    return {
        "linhas": len(grid), "colunas": len(grid[0]),
        "base": _par(base),
        "total_alvos": len(alvos),
        "tanque_max": float(cc.CAPACIDADE_TANQUE_L),
        "limiar": float(cc.LIMIAR_CONFIANCA_PRAGA),
        "modo": "frota" if p["robos"] > 1 else "um",
        "divisao": divisao,
        "editada": bool(p["edicao"]),
        "foto": None if p["imagem"] == MANUAL else p["imagem"],
        "foto_url": None if caminho is None else (
            foto_como_dados(caminho) if foto_embutida else "/img/" + p["imagem"]),
        "quadros": fonte.historico,
        "resumo": resumo,
        "relatorio_texto": _cabecalho(p, len(alvos)) + saida.getvalue().lstrip("\n"),
    }


def _imprimir_decisoes_frota(robos):
    """O relatório da frota do projeto não detalha a IA por alvo; aqui ele ganha essa tabela."""
    print("DECISÃO DA IA EM CADA PONTO (frota):")
    print(f"  {'ROBÔ':<7}{'POSIÇÃO':<12}{'DIAGNÓSTICO':<14}{'CONF.':<9}{'AÇÃO'}")
    for robo in robos:
        for a in robo.relatorio_alvos:
            conf = f"{a['confianca']:.0f}%" if a["confianca"] else "-"
            print(f"  {robo.identificador:<7}{str(a['posicao']):<12}{a['classe']:<14}{conf:<9}{a['acao']}")
    print("=" * 78)


def _cabecalho(p, n_alvos):
    """Topo do relatório baixável: com que configuração a missão rodou."""
    lavoura = "mapa de exemplo 10x10 (manual)" if p["imagem"] == MANUAL else (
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
        f"Limiar para pulverizar : {cc.LIMIAR_CONFIANCA_PRAGA:.0f}% de confiança",
        "",
    ]
    return "\n".join(linhas) + "\n"


def validar_params(corpo):
    """Converte o JSON da página em parâmetros seguros; levanta ValueError se inválido."""
    imagem = str(corpo.get("imagem", ""))
    if imagem != MANUAL and imagem not in listar_imagens():
        raise ValueError("Escolha uma lavoura válida.")
    cenario = str(corpo.get("cenario", "AUTO")).upper()
    if cenario not in CENARIOS:
        raise ValueError("Cenário inválido.")
    estrategia = str(corpo.get("estrategia", "cpsat")).lower()
    if estrategia not in ESTRATEGIAS:
        raise ValueError("Estratégia de divisão inválida.")

    def inteiro(chave, valor=None):
        baixo, alto = LIMITES[chave]
        try:
            valor = int(corpo.get(chave, valor))
        except (TypeError, ValueError):
            raise ValueError(f"'{chave}' precisa ser um número inteiro.")
        if not baixo <= valor <= alto:
            raise ValueError(f"'{chave}' deve ficar entre {baixo} e {alto}.")
        return valor

    edicao = corpo.get("edicao")
    if edicao is not None:
        texto, base = edicao.get("grid") if isinstance(edicao, dict) else None, None
        if isinstance(edicao, dict):
            base = edicao.get("base")
        if (not isinstance(texto, str) or len(texto) > 24 * 24 or not re.fullmatch(r"[0-3]+", texto)
                or not isinstance(base, list) or len(base) != 2
                or not all(isinstance(v, int) for v in base)):
            raise ValueError("Edição da lavoura inválida.")
        edicao = {"grid": texto, "base": base}

    return {"imagem": imagem, "cenario": cenario, "grid": inteiro("grid"),
            "inspecao": inteiro("inspecao"), "ortools": bool(corpo.get("ortools", False)),
            "robos": inteiro("robos", 1), "estrategia": estrategia, "edicao": edicao}


# ------------------------------------------------------------------ servidor --
class Handler(BaseHTTPRequestHandler):
    server_version = "RoboAgricola/2.0"
    porta = 8765

    def _host_ok(self):
        # Defesa contra DNS rebinding: só aceita o endereço local do servidor.
        return self.headers.get("Host", "") in {f"127.0.0.1:{self.porta}", f"localhost:{self.porta}"}

    def _enviar(self, status, corpo, tipo):
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def _json(self, dados, status=200):
        self._enviar(status, json.dumps(dados, ensure_ascii=False).encode(),
                     "application/json; charset=utf-8")

    def _erro(self, status, msg):
        self._json({"erro": msg}, status)

    def log_message(self, formato, *args):   # silencia o log por requisição
        pass

    def do_GET(self):
        if not self._host_ok():
            return self._erro(403, "Host não permitido.")
        rota = urlparse(self.path).path
        try:
            if rota in ("/", "/index.html"):
                return self._enviar(200, (RAIZ / "web" / "index.html").read_bytes(),
                                    "text/html; charset=utf-8")
            if rota == "/api/imagens":
                return self._json({"imagens": [
                    {"id": i, "enviada": i.startswith("enviadas/")} for i in listar_imagens()],
                    "limites": LIMITES})
            if rota.startswith("/img/"):
                caminho = listar_imagens().get(rota[len("/img/"):])   # só serve o que está na lista
                if caminho is None:
                    return self._erro(404, "Imagem não encontrada.")
                tipo = "image/png" if caminho.suffix.lower() == ".png" else "image/jpeg"
                return self._enviar(200, caminho.read_bytes(), tipo)
            return self._erro(404, "Não encontrado.")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            self._erro(500, "Erro interno do servidor.")

    def do_POST(self):
        if not self._host_ok():
            return self._erro(403, "Host não permitido.")
        url = urlparse(self.path)
        try:
            tamanho = int(self.headers.get("Content-Length", "0"))
            if tamanho > MAX_UPLOAD_BYTES:
                return self._erro(413, "Arquivo grande demais (máximo 15 MB).")
            corpo = self.rfile.read(tamanho)
            if url.path == "/api/simular":
                if "application/json" not in self.headers.get("Content-Type", ""):
                    return self._erro(415, "Envie JSON.")
                try:
                    params = validar_params(json.loads(corpo or b"{}"))
                    return self._json(simular(params))
                except (ValueError, json.JSONDecodeError) as exc:
                    return self._erro(400, str(exc))
                except Exception as exc:
                    traceback.print_exc()
                    return self._erro(500, "A simulação falhou com esta imagem "
                                           f"({type(exc).__name__}). Tente outra foto ou outra resolução.")
            if url.path == "/api/upload":
                return self._upload(parse_qs(url.query), corpo)
            return self._erro(404, "Não encontrado.")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            self._erro(500, "Erro interno do servidor.")

    def _upload(self, consulta, corpo):
        try:
            novo_id = salvar_upload(consulta.get("nome", ["imagem.png"])[0], corpo)
        except ValueError as exc:
            return self._erro(400, str(exc))
        self._json({"id": novo_id})


# -------------------------------------------------------------------- Colab --
def _listar_para_pagina():
    return {"imagens": [{"id": i, "enviada": i.startswith("enviadas/")} for i in listar_imagens()],
            "limites": LIMITES}


def abrir_no_colab():
    """
    Mostra a interface dentro do notebook do Google Colab. Não há servidor:
    a página chama estas funções Python pelo kernel do Colab
    (google.colab.kernel.invokeFunction), então trocar de lavoura, mexer nos
    ajustes e enviar foto funcionam ao vivo, como na versão local.
    """
    from google.colab import output
    from IPython.display import HTML, JSON, display

    def responder(fn):
        def chamada(*args):
            try:
                return JSON(fn(*args))
            except ValueError as exc:
                return JSON({"erro": str(exc)})
            except Exception as exc:
                traceback.print_exc()
                return JSON({"erro": f"A simulação falhou ({type(exc).__name__}). "
                                     "Tente outra foto ou outra resolução."})
        return chamada

    output.register_callback("robo.imagens", responder(_listar_para_pagina))
    def simular_e_salvar(corpo):
        dados = simular(validar_params(corpo), foto_embutida=True)
        (RAIZ / "relatorio_missao.txt").write_text(dados["relatorio_texto"], encoding="utf-8")
        return dados

    output.register_callback("robo.simular", responder(simular_e_salvar))
    output.register_callback("robo.upload", responder(
        lambda nome, b64: {"id": salvar_upload(nome, base64.b64decode(b64))}))

    html = (RAIZ / "web" / "index.html").read_text(encoding="utf-8")
    html = html.replace("<head>", "<head><script>window.MODO_COLAB = true;</script>", 1)
    display(HTML(html))


def main():
    import matplotlib
    matplotlib.use("Agg")                      # servidor: nada pode abrir janela
    ap = argparse.ArgumentParser(description="Interface web do Robô Agrícola Autônomo")
    ap.add_argument("--porta", type=int, default=8765)
    ap.add_argument("--sem-navegador", action="store_true", help="não abrir o navegador sozinho")
    args = ap.parse_args()

    Handler.porta = args.porta
    servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), Handler)
    url = f"http://127.0.0.1:{args.porta}"
    print(f"Robô Agrícola rodando em {url}   (Ctrl+C para parar)", flush=True)
    if not args.sem_navegador:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrado.")
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
