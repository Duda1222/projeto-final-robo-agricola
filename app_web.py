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
import contextlib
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
from urllib.parse import parse_qs, urlparse

import matplotlib.pyplot as plt            # a simulação web não cria figuras; só fecha as que sobrarem
from PIL import Image

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import codigo_completo as cc               # noqa: E402  (o projeto original, intacto)

cc.VELOCIDADE_ANIMACAO = 0.0               # o ritmo da animação passa a ser do navegador

PASTA_UPLOADS = RAIZ / "saida" / "uploads"  # saida/ já está no .gitignore
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
EXTENSOES = {".png", ".jpg", ".jpeg"}
MANUAL = "manual"                           # id do mapa 10x10 digitado à mão

LIMITES = {"grid": (6, 24), "inspecao": (0, 10)}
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
class RoboWeb(cc.RoboAgricolaAutonomo):
    """
    Mesmo robô do projeto, sem matplotlib. Cada vez que o robô "desenharia" a
    tela (desenhar), guardamos um quadro com os dados: posição, bateria, o que
    a IA decidiu etc. É a página que transforma isso em imagem.
    """
    _decisao_feita = False      # a IA já decidiu sobre o alvo atual?
    _ultimo_grid = None

    def __init__(self, *args, **kwargs):
        kwargs["render_proprio"] = False        # não cria figura do matplotlib
        self.historico = []
        super().__init__(*args, **kwargs)

    def mudar_estado(self, novo_estado):
        super().mudar_estado(novo_estado)
        if not isinstance(novo_estado, (cc.AnalisandoPlanta, cc.Pulverizando)):
            self._decisao_feita = False         # decisão só vale durante a análise/pulverização

    def explicar_decisao(self, leitura_df):
        # Chamado uma vez por análise, logo depois de a IA classificar a planta.
        resultado = super().explicar_decisao(leitura_df)
        self._decisao_feita = True
        return resultado

    def desenhar(self, pausa=0.30):
        self.historico.append(self._quadro(pausa))

    def _quadro(self, pausa):
        grid = "".join(str(v) for linha in self.grid for v in linha)
        mudou = grid != self._ultimo_grid       # o mapa só é reenviado quando muda
        self._ultimo_grid = grid
        decisao = None
        if self._decisao_feita:
            decisao = {
                "classe": "PRAGA" if self.diagnostico_ia.startswith("PRAGA") else "SAUDÁVEL",
                "confianca": round(float(self.confianca_atual)),
                "leitura": [float(v) for v in self.leitura_atual] if self.leitura_atual else None,
                "fatores": [{"nome": n, "valor": round(float(v), 3)} for n, v in self.contribuicoes_shap],
            }
        return {
            "estado": self.nome_estado,
            "pausa": pausa,                     # quanto tempo o projeto original ficava neste quadro
            "pos": [int(x) for x in self.posicao_atual],
            "alvo": [int(x) for x in self.alvo] if self.alvo else None,
            "bateria": round(float(self.bateria_atual), 1),
            "tanque": round(float(self.litros_tanque), 1),
            "restantes": len(self.alvos_pendentes),
            "pulverizacoes": self.total_pulverizacoes,
            "recargas": self.recargas,
            "motivo": self.motivo_retorno,
            "decisao": decisao,
            "grid": grid if mudou else None,
            "log": self.logs[-1][2:] if self.logs else "",
        }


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


def _resumir(robo):
    preservados = sum(1 for a in robo.relatorio_alvos if a["acao"] == "PRESERVADO")
    energia = robo.energia_gasta_ida + robo.energia_gasta_volta + robo.energia_gasta_pulverizacao
    alvos = []
    for a in robo.relatorio_alvos:
        alvos.append({
            "pos": [int(x) for x in a["posicao"]], "classe": a["classe"],
            "confianca": round(float(a["confianca"])) if a["confianca"] else None,
            "acao": a["acao"],
        })
    return {
        "estado_final": robo.nome_estado,
        "alvos_total": len(robo.alvos_iniciais),
        "alvos_atendidos": len(robo.alvos_iniciais) - len(robo.alvos_pendentes),
        "recargas": robo.recargas,
        "pulverizacoes": robo.total_pulverizacoes,
        "distancia": int(robo.distancia_ida + robo.distancia_volta),
        "energia": round(float(energia), 1),
        "litros_aplicados": round(float(robo.litros_aplicados), 1),
        "litros_poupados": round(float(preservados * robo.litros_por_pulverizacao), 1),
        "alvos": alvos,
    }


def simular(p, foto_embutida=False):
    """Roda uma missão completa e devolve tudo que a página precisa para reproduzi-la."""
    caminho = None
    with EXECUCAO, contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")         # plt.show() em backend Agg só avisa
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

            # Cenário de demonstração (igual ao bloco principal do projeto)
            if p["cenario"] == "PRAGA":
                leituras = {pos: [188, 13.0, 14.5] for pos in alvos}
            elif p["cenario"] == "SAUDAVEL":
                leituras = {pos: [120, 47.0, 81.0] for pos in alvos}

            X, y = DADOS_TREINO
            robo = RoboWeb(grid=grid, base=base, alvos=alvos, X_treino=X, y_treino=y,
                           leituras_sensores=leituras, grupos_alvo=grupos,
                           usar_ortools=p["ortools"])
            robo.operar()
        finally:
            plt.close("all")

    return {
        "linhas": robo.linhas, "colunas": robo.colunas,
        "base": [int(x) for x in robo.base],
        "total_alvos": len(robo.alvos_iniciais),
        "tanque_max": float(robo.capacidade_tanque_l),
        "foto": None if p["imagem"] == MANUAL else p["imagem"],
        "foto_url": None if caminho is None else (
            foto_como_dados(caminho) if foto_embutida else "/img/" + p["imagem"]),
        "quadros": robo.historico,
        "resumo": _resumir(robo),
    }


def validar_params(corpo):
    """Converte o JSON da página em parâmetros seguros; levanta ValueError se inválido."""
    imagem = str(corpo.get("imagem", ""))
    if imagem != MANUAL and imagem not in listar_imagens():
        raise ValueError("Escolha uma lavoura válida.")
    cenario = str(corpo.get("cenario", "AUTO")).upper()
    if cenario not in CENARIOS:
        raise ValueError("Cenário inválido.")

    def inteiro(chave):
        baixo, alto = LIMITES[chave]
        try:
            valor = int(corpo.get(chave))
        except (TypeError, ValueError):
            raise ValueError(f"'{chave}' precisa ser um número inteiro.")
        if not baixo <= valor <= alto:
            raise ValueError(f"'{chave}' deve ficar entre {baixo} e {alto}.")
        return valor

    return {"imagem": imagem, "cenario": cenario, "grid": inteiro("grid"),
            "inspecao": inteiro("inspecao"), "ortools": bool(corpo.get("ortools", False))}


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
    output.register_callback("robo.simular", responder(
        lambda corpo: simular(validar_params(corpo), foto_embutida=True)))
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
