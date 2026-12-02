# ==============================================================================
# PROJETO FINAL — ROBÔ AGRÍCOLA AUTÔNOMO (spot spraying com IA)
# Tópicos — Ciência da Computação — Universidade Federal de Jataí (UFJ)
# ------------------------------------------------------------------------------
# o que esse arquivo faz, resumindo:
#   o robô recebe uma foto aérea da lavoura, transforma ela num mapa de
#   células, vai até cada ponto suspeito pelo caminho mais curto (A*), usa a
#   IA (Random Forest) pra decidir se é praga ou planta saudável, e só
#   pulveriza se a IA tiver certeza. no meio disso ele controla a bateria e o
#   tanque, e volta pra base recarregar quando precisa.
#
# tá dividido nos 4 blocos que a gente viu na matéria:
#   BLOCO 1 -> dados de treino e a IA (pandas + scikit-learn)
#   BLOCO 2 -> a máquina de estados (padrão State: cada estado é uma classe)
#   BLOCO 3 -> o robô em si: física da bateria/peso, A*, planejamento, telemetria
#   BLOCO 4 -> visão computacional (foto -> mapa) e o "main" que roda a missão
#
# o que a gente acrescentou em cima do código-base:
#   1. vários alvos na mesma foto: as manchas vermelhas viram alvos (agrupadas,
#      uma mancha = um alvo só) + uns pontos de lavoura mais "fraca" pra
#      inspecionar. o robô atende todos numa missão só.
#   2. estado de RECARGA: antes de sair o robô calcula se a bateria dá pra ir,
#      agir e voltar. se não der, volta pra base, recarrega e enche o tanque.
#   3. os "sensores" saem da própria foto (índice ExG, de agricultura de
#      precisão), então cada alvo tem a sua leitura e a IA decide alvo a alvo.
#   4. visão mais esperta: testa vegetação antes de "escuro = pedra" (senão
#      foto escura vira tudo pedra) e olha a textura dentro da célula pra achar
#      pedra pequena.
#   5. a base é posicionada testando com o próprio A* se todo alvo cabe numa carga.
#   6. limiar de confiança: só pulveriza com >= 70% de certeza da IA. abaixo
#      disso fica como "suspeita" e o robô não gasta defensivo.
#
# pra rodar: python robo_agricola.py   (deixa a lavoura_exemplo_1.png na mesma pasta)
# obs: num mapa 10x10 cada célula é ~1% da foto, então caminho estreito e pedra
# pequena podem sumir na média. dá pra aumentar TAMANHO_GRID lá no final.
# ==============================================================================


# ==============================================================================
# BLOCO 1: PREPARAÇÃO DE DADOS E IMPORTAÇÕES
# ==============================================================================
# aqui ficam os imports e o dataset que a IA usa pra aprender. as bibliotecas
# opcionais (shap, scikit-image, ortools, imageio) têm try/except: se não tiver
# instalada o projeto roda igual, só sem aquele recurso.
import io                             # Permite ler textos em memória como se fossem arquivos reais (simula a leitura do CSV)
import time                           # Controla pausas na execução (dá o ritmo passo a passo da animação em tempo real)
import heapq                          # Cria a Fila de Prioridade (Min-Heap), essencial para o A* escolher sempre o menor f(n)
import numpy as np                    # Processamento rápido de matrizes numéricas (pixels RGB do mapa e da imagem)
import pandas as pd                   # Manipulação de dados tabulares/DataFrames (carrega o CSV e estrutura os sensores)
import matplotlib.pyplot as plt       # Geração de gráficos e interfaces visuais (grid animado e painel de telemetria)
import matplotlib.patches as mpatches # Formas geométricas e blocos de cor (barra de bateria e legenda do mapa)
from collections import deque         # Fila FIFO usada na Busca em Largura (BFS) que posiciona a Base e agrupa os alvos
from abc import ABC, abstractmethod   # Classes Abstratas e contratos/interfaces (base do Padrão de Projeto State em POO)
from sklearn.ensemble import RandomForestClassifier  # Floresta Aleatória: classifica se o alvo é praga ou planta saudável

# SHAP (SHapley Additive exPlanations) — explica POR QUE a IA tomou cada decisão.
# É opcional: sem a biblioteca o robô funciona igual, só não mostra a explicação.
# Instale com:  pip install shap
try:
    import shap
    SHAP_DISPONIVEL = True
except ImportError:
    SHAP_DISPONIVEL = False

# imageio: grava a simulação em MP4. Opcional — sem ele o GIF ainda é gerado,
# porque o PillowWriter já vem junto com o matplotlib.
# Instale com:  pip install imageio imageio-ffmpeg
try:
    import imageio.v2 as imageio
    IMAGEIO_DISPONIVEL = True
except ImportError:
    IMAGEIO_DISPONIVEL = False

# Detecta automaticamente se o código está rodando no Google Colab / Jupyter
try:
    from IPython import get_ipython
    from IPython.display import display, clear_output
    EM_NOTEBOOK = get_ipython() is not None
except ImportError:
    EM_NOTEBOOK = False

# Multiplicador global de velocidade da animação.
#   1.0 = ritmo normal | 0.3 = apresentação rápida | 0.0 = sem pausas (testes)
VELOCIDADE_ANIMACAO = 1.0

# Dataset histórico simulado de leituras de sensores agrícolas (formato CSV)
# Features (Características):
#   - intensidade_verde: canal G do RGB (0 a 255). Ervas daninhas aqui são mais claras.
#   - area_foliar_cm2  : tamanho médio da folha detectada pela câmera.
#   - altura_cm        : altura medida pelo sensor de profundidade/LiDAR.
# Target (Alvo / Gabarito):
#   - 0 = Cultura Saudável (ex: Milho/Soja - NÃO pulverizar)
#   - 1 = Praga / Erva Daninha (PULVERIZAR)
CONTEUDO_CSV = """intensidade_verde,area_foliar_cm2,altura_cm,classe
118,46.0,82.0,0
115,50.5,85.0,0
125,44.0,78.0,0
130,42.5,75.0,0
122,48.0,80.0,0
110,52.0,88.0,0
134,40.0,70.0,0
127,45.5,76.5,0
190,12.0,15.0,1
185,10.5,12.0,1
200,14.0,18.0,1
195,11.0,14.0,1
178,16.0,20.0,1
205,9.5,11.0,1
168,20.0,28.0,1
172,18.5,24.0,1
"""


def carregar_dados_treinamento():
    """Lê o CSV com Pandas e separa as características (X) do gabarito (y)."""
    # Em produção com arquivo externo, troque a linha abaixo por:
    # df = pd.read_csv('dataset_lavoura.csv')
    df = pd.read_csv(io.StringIO(CONTEUDO_CSV))
    X = df.drop(columns=['classe'])   # Entradas para a IA aprender
    y = df['classe']                  # Resposta correta (0 ou 1)
    return X, y


# ==============================================================================
# BLOCO 2: MÁQUINA DE ESTADOS (STATE PATTERN - ORIENTAÇÃO A OBJETOS)
# ==============================================================================
# cada estado do robô é uma classe com um método executar(robo). o robô só
# chama self.estado_atual.executar(self) num laço, e cada estado decide pra
# qual estado ir depois. assim não precisa de um if/else gigante.
#   SelecionandoAlvo -> IndoParaAlvo -> AnalisandoPlanta -> (Pulverizando) ->
#   SelecionandoAlvo ... e quando precisa: RetornandoBase -> Recarregando.
#   FalhaCritica pode acontecer em qualquer um (acabou bateria ou sem caminho).
class EstadoMissao(ABC):
    """Interface (Contrato): todo estado concreto deve implementar 'executar'."""

    @abstractmethod
    def executar(self, robo):
        pass


class SelecionandoAlvo(EstadoMissao):
    """
    Estado 0 (NOVO - múltiplas detecções):
    Decide qual é o próximo alvo da fila e se o robô tem autonomia para atendê-lo.
    É aqui que nasce o comportamento inteligente: o robô planeja ANTES de andar.
    """

    def executar(self, robo):
        # Não há mais nada a fazer na lavoura -> encerra a missão
        if not robo.alvos_pendentes:
            if robo.posicao_atual == robo.base:
                robo.registrar_log("Todos os alvos foram atendidos.")
                robo.mudar_estado(Concluido())
            else:
                robo.motivo_retorno = "FIM"
                robo.mudar_estado(RetornandoBase())
            return

        # Escolhe o alvo mais barato a partir da posição atual (menor custo A*)
        alvo, rota_ida = robo.escolher_proximo_alvo()
        if alvo is None:
            robo.registrar_log("Nenhum alvo restante é alcançável. Encerrando.")
            for pendente in list(robo.alvos_pendentes):
                robo.descartar_alvo(pendente, "INALCANÇÁVEL (sem rota)")
            robo.motivo_retorno = "FIM"
            robo.mudar_estado(RetornandoBase())
            return

        # Orçamento energético da empreitada: ida + bomba + volta + margem de segurança
        orcamento = robo.estimar_custo_missao(alvo, rota_ida)
        tanque_insuficiente = robo.litros_tanque < robo.litros_por_pulverizacao

        if orcamento > robo.bateria_atual or tanque_insuficiente:
            motivo = "tanque vazio" if tanque_insuficiente else f"precisa de {orcamento:.1f}%"
            # Já está na base: só faz sentido recarregar se isso realmente mudar o cenário
            if robo.posicao_atual == robo.base:
                if robo.bateria_atual >= robo.bateria_inicial - 0.01 and not tanque_insuficiente:
                    # Mesmo com tudo cheio o alvo não cabe na autonomia -> descarta e segue
                    robo.descartar_alvo(alvo, "FORA DA AUTONOMIA")
                    robo.registrar_log(f"Alvo {alvo} excede a autonomia máxima. Descartado.")
                    return
                robo.mudar_estado(Recarregando())
            else:
                robo.registrar_log(f"Autonomia insuficiente ({motivo}). Retornando para recarga.")
                robo.motivo_retorno = "RECARGA"
                robo.mudar_estado(RetornandoBase())
            return

        # Tudo certo: assume o alvo e parte
        robo.alvo = alvo
        robo.rota_planejada = rota_ida
        robo.registrar_log(
            f"Alvo {alvo} selecionado ({len(rota_ida)} blocos | custo previsto {orcamento:.1f}%)."
        )
        robo.mudar_estado(IndoParaAlvo())


class IndoParaAlvo(EstadoMissao):
    """Estado 1: Navega pela rota ótima (A*) até o alvo escolhido."""

    def executar(self, robo):
        # Primeira entrada no estado: arma a rota
        if robo.rota_em_curso is None:
            rota = robo.rota_planejada or robo.calcular_rota_astar(robo.posicao_atual, robo.alvo)
            if rota is None:
                robo.registrar_log("ERRO: Caminho até o alvo bloqueado por obstáculos!")
                robo.descartar_alvo(robo.alvo, "INALCANÇÁVEL (sem rota)")
                robo.mudar_estado(SelecionandoAlvo())
                return
            robo.registrar_log("Seguindo rota otimizada (A*) até o alvo...")
            robo.iniciar_navegacao(rota, fase="IDA")

        resultado = robo.avancar_um_passo()
        robo.desenhar(pausa=0.30)

        if resultado == 'falhou':
            robo.encerrar_navegacao()
            robo.mudar_estado(FalhaCritica())
        elif resultado == 'chegou':
            robo.encerrar_navegacao()
            robo.registrar_log("Alvo alcançado! Ativando sensores para análise.")
            robo.mudar_estado(AnalisandoPlanta())
        # 'andando' e 'esperando' apenas devolvem o controle ao laço


class AnalisandoPlanta(EstadoMissao):
    """Estado 2: Usa Machine Learning (Random Forest) para classificar a planta."""

    def executar(self, robo):
        robo.registrar_log("Capturando imagem e extraindo características...")
        robo.desenhar(pausa=0.9)

        # Leitura dos sensores daquele alvo específico (vinda da imagem ou do cenário manual)
        leitura = robo.obter_leitura_sensores(robo.alvo)

        # Monta o DataFrame com os mesmos nomes de colunas do treinamento
        leitura_atual = pd.DataFrame(
            [leitura],
            columns=['intensidade_verde', 'area_foliar_cm2', 'altura_cm']
        )

        # Inferência da IA: prevê a classe (0 ou 1) e a probabilidade (%)
        predicao = robo.modelo_ml.predict(leitura_atual)[0]
        probabilidades = robo.modelo_ml.predict_proba(leitura_atual)[0]
        confianca = probabilidades[predicao] * 100

        robo.confianca_atual = confianca
        robo.leitura_atual = leitura

        # Explicabilidade: por que a IA chegou nesse veredito?
        robo.prob_praga = probabilidades[robo.CLASSE_PRAGA]
        robo.base_shap, robo.contribuicoes_shap = robo.explicar_decisao(leitura_atual)
        if robo.contribuicoes_shap:
            principal = max(robo.contribuicoes_shap, key=lambda kv: abs(kv[1]))
            direcao = "PRAGA" if principal[1] > 0 else "PRESERVAR"
            robo.registrar_log(
                f"Fator decisivo (SHAP): {principal[0]} ({principal[1]:+.2f} p/ {direcao})."
            )

        if predicao == 1 and confianca >= LIMIAR_CONFIANCA_PRAGA:
            robo.diagnostico_ia = f"PRAGA ({confianca:.0f}% conf.) -> PULVERIZAR"
            robo.registrar_log(f"IA detectou PRAGA ({confianca:.0f}%). Liberando bomba.")
            robo.desenhar(pausa=1.0)
            robo.mudar_estado(Pulverizando())
        elif predicao == 1:
            # Praga provável, mas sem a confiança exigida: não desperdiça defensivo.
            robo.diagnostico_ia = f"SUSPEITA ({confianca:.0f}% conf.) -> PRESERVAR"
            robo.registrar_log(
                f"Suspeita de PRAGA não confirmada ({confianca:.0f}% < "
                f"{LIMIAR_CONFIANCA_PRAGA:.0f}%). Bomba não acionada."
            )
            robo.concluir_alvo(robo.alvo, "SUSPEITA", confianca, pulverizado=False)
            robo.desenhar(pausa=1.0)
            robo.mudar_estado(SelecionandoAlvo())
        else:
            robo.diagnostico_ia = f"SAUDÁVEL ({confianca:.0f}% conf.) -> PRESERVAR"
            robo.registrar_log(f"IA detectou CULTURA SAUDÁVEL ({confianca:.0f}%). Abortando bomba.")
            robo.concluir_alvo(robo.alvo, "SAUDÁVEL", confianca, pulverizado=False)
            robo.desenhar(pausa=1.0)
            robo.mudar_estado(SelecionandoAlvo())


class Pulverizando(EstadoMissao):
    """Estado 3: Aciona a bomba, gasta energia operacional e esvazia parte do tanque."""

    def executar(self, robo):
        robo.registrar_log("Acionando bicos pulverizadores no alvo...")
        if robo.bateria_atual < robo.custo_bomba_pulverizacao:
            robo.registrar_log("Bateria insuficiente para acionar a bomba!")
            robo.mudar_estado(FalhaCritica())
            return

        # Consome energia elétrica da bomba
        robo.bateria_atual -= robo.custo_bomba_pulverizacao
        robo.energia_gasta_pulverizacao += robo.custo_bomba_pulverizacao

        # Aplica o defensivo: o tanque perde a dose e o robô fica fisicamente mais leve!
        dose = min(robo.litros_por_pulverizacao, robo.litros_tanque)
        robo.litros_tanque -= dose
        robo.litros_aplicados += dose
        robo.total_pulverizacoes += 1

        estado_tanque = "Tanque vazio" if robo.litros_tanque <= 0.01 else f"Restam {robo.litros_tanque:.0f} L"
        robo.registrar_log(
            f"Pulverização concluída! -{dose:.0f} L. {estado_tanque} -> Peso {robo.peso_total_kg:.1f} kg."
        )
        robo.registrar_log(
            f"Novo consumo: {robo.consumo_por_bloco:.2f}%/bloco (mais leve!)."
        )
        robo.concluir_alvo(robo.alvo, "PRAGA", robo.confianca_atual, pulverizado=True)
        robo.desenhar(pausa=1.0)
        robo.mudar_estado(SelecionandoAlvo())


class RetornandoBase(EstadoMissao):
    """Estado 4: Retorna ao ponto A (Base) usando o consumo proporcional ao peso atual."""

    def executar(self, robo):
        if robo.rota_em_curso is None:
            status_peso = ("LEVE (economia ativa)" if robo.litros_tanque < robo.capacidade_tanque_l
                           else "PESADO (tanque cheio)")
            destino = "recarga" if robo.motivo_retorno == "RECARGA" else "encerramento"
            robo.registrar_log(f"Calculando retorno à Base para {destino}. Robô está {status_peso}.")

            rota = [] if robo.posicao_atual == robo.base else robo.calcular_rota_astar(
                robo.posicao_atual, robo.base)
            if rota is None:
                robo.registrar_log("ERRO: Sem rota de retorno para a Base!")
                robo.mudar_estado(FalhaCritica())
                return
            robo.iniciar_navegacao(rota, fase="VOLTA")

        resultado = robo.avancar_um_passo()
        robo.desenhar(pausa=0.30)

        if resultado == 'falhou':
            robo.encerrar_navegacao()
            robo.mudar_estado(FalhaCritica())
        elif resultado == 'chegou':
            robo.encerrar_navegacao()
            if robo.motivo_retorno == "RECARGA":
                robo.mudar_estado(Recarregando())
            else:
                robo.mudar_estado(Concluido())


class Recarregando(EstadoMissao):
    """
    Estado 5 (NOVO): Acoplado à base, o robô recarrega a bateria e reabastece
    o tanque de defensivo. Depois volta a planejar: se ainda há alvos pendentes,
    sai de novo; se não há, encerra a missão.
    """

    def executar(self, robo):
        robo.registrar_log("Acoplado na base. Iniciando recarga e reabastecimento...")
        robo.desenhar(pausa=0.8)

        robo.recargas += 1
        energia_reposta = robo.bateria_inicial - robo.bateria_atual
        litros_repostos = robo.capacidade_tanque_l - robo.litros_tanque

        robo.bateria_atual = robo.bateria_inicial
        robo.litros_tanque = robo.capacidade_tanque_l
        robo.energia_total_reposta += energia_reposta
        robo.litros_reabastecidos += litros_repostos
        robo.motivo_retorno = None

        robo.registrar_log(
            f"Recarga #{robo.recargas} concluída: +{energia_reposta:.1f}% bateria, +{litros_repostos:.0f} L."
        )
        robo.desenhar(pausa=0.9)

        if robo.alvos_pendentes:
            robo.mudar_estado(SelecionandoAlvo())
        else:
            robo.mudar_estado(Concluido())


class Concluido(EstadoMissao):
    """Estado Final de Sucesso."""

    def executar(self, robo):
        robo.registrar_log("MISSÃO CONCLUÍDA! Robô acoplado na Base.")
        robo.desenhar(pausa=0.6)
        robo.ativo = False


class FalhaCritica(EstadoMissao):
    """Estado Final de Emergência (Bateria esgotada ou sem rota)."""

    def executar(self, robo):
        robo.registrar_log("FALHA CRÍTICA! Operação interrompida.")
        robo.desenhar(pausa=0.6)
        robo.ativo = False


# ==============================================================================
# BLOCO 3: O CONTEXTO (ROBÔ AUTÔNOMO + FÍSICA + A* + VISUALIZAÇÃO TEMPO REAL)
# ==============================================================================
# o robô em si (no padrão State ele é o "contexto"). guarda bateria, tanque,
# posição, faz as contas de consumo (quanto mais pesado, mais gasta), calcula
# rota com A* e desenha o mapa + painel de telemetria no matplotlib.
# a física, resumindo: consumo por bloco = 1.5 + litros_no_tanque * 0.05
#   (tanque cheio 20 L = 2,50%/bloco; vazio = 1,50%/bloco), bomba = 15%.
# Constantes físicas do projeto, em um só lugar: a classe do robô E o
# posicionamento automático da Base (Bloco 4) leem daqui, para que o
# planejamento nunca fique dessincronizado da física real da simulação.
BATERIA_MAXIMA = 100.0        # % de carga de uma bateria cheia
PESO_CHASSI_KG = 30.0         # Peso seco do robô
CAPACIDADE_TANQUE_L = 20.0    # Capacidade do reservatório (1 L ~ 1 kg)
# Dose aplicada em cada alvo tratado. O padrão é DESCARREGAR O TANQUE INTEIRO,
# como na física original do projeto: 50 kg -> 30 kg, 2.50% -> 1.50% por bloco.
# Consequência direta no projeto multi-alvo: depois de pulverizar uma vez o robô
# fica SEM defensivo, então um segundo foco de praga obriga a passar pelo estado
# de Recarga para reabastecer. É esse acoplamento que torna o novo estado
# estruturalmente necessário, e não apenas decorativo.
LITROS_POR_PULVERIZACAO = CAPACIDADE_TANQUE_L
CUSTO_BOMBA = 15.0            # % de bateria para acionar os bicos
# O robô só gasta defensivo quando a IA CONFIRMA a praga com alta probabilidade.
# Abaixo deste limiar a praga fica como "suspeita": o robô preserva a planta,
# registra a suspeita e não aciona a bomba (economiza 20 L e 15% de bateria).
LIMIAR_CONFIANCA_PRAGA = 70.0
MARGEM_SEGURANCA = 6.0        # Reserva de bateria exigida no planejamento


def consumo_por_bloco_para(litros):
    """
    Fórmula de consumo baseada no peso transportado:
      - Tanque cheio (20 L / 50 kg): 1.5 + (20 * 0.05) = 2.50% por bloco.
      - Tanque vazio (0 L  / 30 kg): 1.5 + ( 0 * 0.05) = 1.50% por bloco.
    """
    return 1.5 + (litros * 0.05)


def estimar_custo_viagem(blocos_ida, blocos_volta, litros_atuais):
    """
    Orçamento energético de uma ida-e-volta até um alvo, em % de bateria.

    O robô não sabe de antemão o que a IA vai responder no local, então ele
    orça o PIOR dos dois desfechos possíveis:
      Ramo A (IA diz SAUDÁVEL) : não aciona a bomba, mas volta com o tanque
                                 cheio, ou seja, pesado e caro por bloco.
      Ramo B (IA diz PRAGA)    : paga a bomba, porém volta mais leve.
    Partir só é autorizado se o PIOR dos dois couber na bateria.
    """
    consumo_atual = consumo_por_bloco_para(litros_atuais)
    litros_apos = max(0.0, litros_atuais - LITROS_POR_PULVERIZACAO)
    consumo_apos = consumo_por_bloco_para(litros_apos)

    custo_ramo_a = (blocos_ida + blocos_volta) * consumo_atual
    custo_ramo_b = (blocos_ida * consumo_atual) + CUSTO_BOMBA + (blocos_volta * consumo_apos)
    return max(custo_ramo_a, custo_ramo_b)


# OR-Tools: resolve a ORDEM de visita dos alvos (problema do caixeiro viajante).
# Opcional — sem ele o planejamento cai na heurística do vizinho mais próximo.
# Instale com:  pip install ortools
try:
    from ortools.constraint_solver import routing_enums_pb2, pywrapcp
    ORTOOLS_DISPONIVEL = True
except ImportError:
    ORTOOLS_DISPONIVEL = False

INALCANCAVEL = 9999   # custo sentinela para pares sem rota


def matriz_distancias(grid, nos):
    """Matriz de distâncias (em blocos) entre todos os pontos, medida pelo A*."""
    n = len(nos)
    matriz = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rota = calcular_rota_astar_grid(grid, nos[i], nos[j])
            matriz[i][j] = len(rota) if rota is not None else INALCANCAVEL
    return matriz


def ordenar_alvos_guloso(matriz):
    """Heurística do vizinho mais próximo. Índice 0 é sempre a base."""
    n = len(matriz)
    atual, restantes, ordem, total = 0, set(range(1, n)), [], 0
    while restantes:
        proximo = min(restantes, key=lambda k: matriz[atual][k])
        total += matriz[atual][proximo]
        ordem.append(proximo)
        restantes.remove(proximo)
        atual = proximo
    return ordem, total + matriz[atual][0]


def ordenar_alvos_ortools(matriz, limite_segundos=5):
    """
    Ordem ótima de visita pelo OR-Tools (TSP com retorno ao depósito).

    Por que não basta o guloso: o vizinho mais próximo decide olhando um passo
    à frente, então ele "deixa para trás" alvos isolados e precisa de uma
    travessia cara no fim. Com poucos alvos os dois empatam; medido neste
    projeto, a partir de ~9 alvos o solver economiza de 8% a 22% da distância.
    """
    n = len(matriz)
    gerenciador = pywrapcp.RoutingIndexManager(n, 1, 0)   # n nós, 1 veículo, depósito = 0
    modelo = pywrapcp.RoutingModel(gerenciador)

    def custo(i, j):
        return matriz[gerenciador.IndexToNode(i)][gerenciador.IndexToNode(j)]

    indice_custo = modelo.RegisterTransitCallback(custo)
    modelo.SetArcCostEvaluatorOfAllVehicles(indice_custo)

    parametros = pywrapcp.DefaultRoutingSearchParameters()
    parametros.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    parametros.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    parametros.time_limit.FromSeconds(limite_segundos)

    solucao = modelo.SolveWithParameters(parametros)
    if solucao is None:
        return None, None

    indice, ordem, total = modelo.Start(0), [], 0
    while not modelo.IsEnd(indice):
        proximo = solucao.Value(modelo.NextVar(indice))
        total += modelo.GetArcCostForVehicle(indice, proximo, 0)
        no = gerenciador.IndexToNode(proximo)
        if no != 0:
            ordem.append(no)
        indice = proximo
    return ordem, total


def planejar_ordem_alvos(grid, base, alvos, usar_ortools=False, limite_segundos=5):
    """
    Decide em que ordem visitar os alvos.
    Devolve (lista_de_alvos_ordenada, método_usado, total_guloso, total_otimo).

    POR QUE O PADRÃO É O GULOSO, E NÃO O OR-TOOLS
    ---------------------------------------------
    O OR-Tools resolve o Caixeiro Viajante: o menor TOUR CONTÍNUO que passa
    por todos os alvos e volta ao depósito. Só que este robô não faz um tour:
    o tanque carrega UMA dose, então toda pulverização o obriga a voltar à
    base para reabastecer. A missão real é um conjunto de idas-e-voltas, e
    não um circuito — o OR-Tools está otimizando a métrica errada.

    Pior: depois de cada recarga o robô reinicia na base, e a ordem fixa do
    tour ignora onde ele está de fato. O guloso reescolhe a cada partida e,
    de quebra, encadeia alvos vizinhos quando a IA diz "saudável" (aí não há
    pulverização, o tanque continua cheio e dá para seguir direto).

    Medido neste projeto, grid 10x10, 5 alvos:

        lavoura_1   guloso: tour 36 -> missão real 42 blocos
                    OR-Tools: tour 34 -> missão real 52 blocos  (+24%)
        lavoura_2   guloso: tour 32 -> missão real 60 blocos
                    OR-Tools: tour 32 -> missão real 74 blocos  (+23%)

    O tour do OR-Tools é igual ou menor nos dois casos — e a missão é pior
    nos dois. Deixe USAR_ORTOOLS=True para reproduzir a comparação.

    Onde o OR-Tools REALMENTE ganha aqui é na frota: dividir os alvos entre
    vários robôs é um VRP de verdade, com ganho real (ver robo_agricola_frota.py).
    """
    if not alvos:
        return [], "vazio", 0, 0

    nos = [base] + list(alvos)
    matriz = matriz_distancias(grid, nos)
    ordem_gulosa, total_guloso = ordenar_alvos_guloso(matriz)

    if usar_ortools and ORTOOLS_DISPONIVEL and len(alvos) >= 3:
        ordem, total = ordenar_alvos_ortools(matriz, limite_segundos)
        if ordem is not None and total <= total_guloso:
            return [nos[i] for i in ordem], "OR-Tools", total_guloso, total

    metodo = "guloso" if ORTOOLS_DISPONIVEL or not usar_ortools else "guloso (OR-Tools ausente)"
    return [nos[i] for i in ordem_gulosa], metodo, total_guloso, total_guloso


def calcular_rota_astar_grid(grid, origem, destino):
    """
    Algoritmo A* (A-Star) sobre a matriz da lavoura.

    Encontra o caminho ótimo desviando de obstáculos (1). Dá preferência a
    corredores livres (custo 1), mas pode atravessar plantas (2) com
    penalidade (custo 3) se não houver outro caminho.

    Fórmula: f(n) = g(n) + h(n), com h = Distância de Manhattan.
    Está como função de módulo (e não apenas como método) para que o Bloco 4
    possa reaproveitar exatamente o mesmo planejador ao posicionar a Base.
    """
    if origem == destino:
        return []

    linhas, colunas = len(grid), len(grid[0])

    def heuristica(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])  # Distância de Manhattan

    fila = []
    contador = 0
    heapq.heappush(fila, (0, contador, origem))
    veio_de = {}
    custo_g = {origem: 0}
    direcoes = [(-1, 0), (1, 0), (0, 1), (0, -1)]  # Norte, Sul, Leste, Oeste

    while fila:
        _, _, atual = heapq.heappop(fila)
        if atual == destino:
            caminho = []
            while atual in veio_de:
                caminho.append(atual)
                atual = veio_de[atual]
            return caminho[::-1]  # Retorna sem repetir a posição inicial

        for dr, dc in direcoes:
            nr, nc = atual[0] + dr, atual[1] + dc
            if 0 <= nr < linhas and 0 <= nc < colunas:
                celula = grid[nr][nc]
                if celula == 1:          # Obstáculo sólido (pedra, muro, lago)
                    continue
                # Penaliza andar sobre plantações (2) para o robô preferir corredores
                custo_terreno = 3 if celula == 2 else 1
                novo_g = custo_g[atual] + custo_terreno
                vizinho = (nr, nc)
                if vizinho not in custo_g or novo_g < custo_g[vizinho]:
                    custo_g[vizinho] = novo_g
                    f_score = novo_g + heuristica(vizinho, destino)
                    veio_de[vizinho] = atual
                    contador += 1
                    heapq.heappush(fila, (f_score, contador, vizinho))
    return None


class RoboAgricolaAutonomo:
    """
    Contexto do Padrão State. Concentra:
      - a física (peso, bateria, consumo proporcional à carga);
      - a navegação (A* com custo de terreno);
      - o planejamento multi-alvo (qual alvo atender primeiro e quando recarregar);
      - a visualização em tempo real (mapa + painel de telemetria).
    """

    # Legenda do Grid: 0=Livre, 1=Obstáculo, 2=Plantas, 3=Alvo, 4=Pulverizado, 5=Preservado
    CORES_MAPA = {
        0: [0.92, 0.85, 0.72],  # Caminho livre (terra bege)
        1: [0.25, 0.27, 0.30],  # Obstáculo (pedra/barreira cinza escuro)
        2: [0.28, 0.65, 0.32],  # Plantas saudáveis (verde)
        3: [0.90, 0.30, 0.15],  # Alvo suspeito (vermelho/laranja)
        4: [0.15, 0.70, 0.75],  # Alvo pulverizado (ciano)
        5: [0.55, 0.80, 0.40],  # Alvo inspecionado e preservado (verde claro)
    }

    def __init__(self, grid, base, alvos, X_treino, y_treino,
                 leituras_sensores=None, dados_alvo_sensor=None, grupos_alvo=None,
                 render_proprio=True, usar_ortools=False):
        # --- Mapa e coordenadas ---
        self.grid = [linha[:] for linha in grid]  # Cópia segura da matriz
        self.linhas = len(self.grid)
        self.colunas = len(self.grid[0])
        self.base = base
        self.posicao_atual = base

        # --- Múltiplas detecções: fila de alvos a visitar ---
        if isinstance(alvos, tuple):   # Compatibilidade com o código-base (um único alvo)
            alvos = [alvos]
        self.alvos_iniciais = list(alvos)
        self.alvos_pendentes = list(alvos)
        self.alvo = None
        for (r, c) in self.alvos_pendentes:
            self.grid[r][c] = 3        # Garante a marcação dos alvos no grid

        # Leituras de sensores por alvo. Se não vier nada, usa o vetor único do código-base.
        self.leituras_sensores = dict(leituras_sensores or {})
        self.dados_alvo_sensor = dados_alvo_sensor

        # Mancha completa associada a cada alvo. Um foco de praga normalmente
        # ocupa várias células; o robô inspeciona o centro do foco, mas o
        # tratamento (ou a preservação) vale para a mancha inteira.
        self.grupos_alvo = {a: list((grupos_alvo or {}).get(a, [a])) for a in self.alvos_iniciais}

        # --- Atributos Físicos e Controle Energético ---
        self.bateria_inicial = BATERIA_MAXIMA
        self.bateria_atual = BATERIA_MAXIMA
        self.peso_chassi_kg = PESO_CHASSI_KG
        self.capacidade_tanque_l = CAPACIDADE_TANQUE_L
        self.litros_tanque = CAPACIDADE_TANQUE_L        # Começa com tanque cheio (50 kg no total)
        self.litros_por_pulverizacao = LITROS_POR_PULVERIZACAO
        self.custo_bomba_pulverizacao = CUSTO_BOMBA
        self.margem_seguranca = MARGEM_SEGURANCA

        # --- Telemetria detalhada para monitoramento ---
        self.distancia_ida = 0
        self.distancia_volta = 0
        self.energia_gasta_ida = 0.0
        self.energia_gasta_pulverizacao = 0.0
        self.energia_gasta_volta = 0.0
        self.energia_total_reposta = 0.0
        self.litros_aplicados = 0.0
        self.litros_reabastecidos = 0.0
        self.total_pulverizacoes = 0
        self.recargas = 0
        self.relatorio_alvos = []
        self.diagnostico_ia = "Aguardando chegada ao alvo..."
        self.confianca_atual = 0.0
        self.leitura_atual = None
        self.base_shap = None
        self.contribuicoes_shap = []
        self.prob_praga = 0.0

        # --- Rastreamento visual (um segmento por trecho percorrido) ---
        self.segmentos_ida = []
        self.segmentos_volta = []
        self.rota_planejada = []
        self.logs = []

        # --- Controle da FSM ---
        self.ativo = True
        self.motivo_retorno = None
        self.estado_atual = SelecionandoAlvo()

        # --- Navegação em passos atômicos ---
        self.rota_em_curso = None
        self.indice_rota = 0
        self.fase_navegacao = "IDA"
        self.segmento_atual = None

        # --- Gravação da simulação (GIF/MP4) ---
        self.gravando = False
        self.quadros = []
        self.max_quadros = 600      # trava de memória: ~600 quadros ja dao um video longo

        # --- Integração com a frota (preenchidos por FrotaAgricola) ---
        self.coordenador = None     # objeto que arbitra colisões e alvos
        self.identificador = "R"    # rótulo desenhado no mapa
        self.cor = '#000000'
        self.render_proprio = render_proprio
        self.ciclos_esperando = 0

        # --- Treinamento da IA (Machine Learning - Random Forest) ---
        self.modelo_ml = self._treinar_modelo(X_treino, y_treino)

        # --- Planejamento da ORDEM de visita (feito uma vez, a partir da base) ---
        # Interrupções para recarga não invalidam a ordem: o robô sempre
        # reinicia da base, então basta seguir a sequência de onde parou.
        self.ordem_alvos, self.metodo_ordem, self.total_guloso, self.total_otimo = (
            planejar_ordem_alvos(self.grid, self.base, self.alvos_iniciais, usar_ortools)
        )
        if self.alvos_iniciais:
            economia = self.total_guloso - self.total_otimo
            if economia > 0:
                self.registrar_log(
                    f"Ordem por {self.metodo_ordem}: {self.total_otimo} blocos "
                    f"({economia} a menos que o guloso)."
                )
            else:
                self.registrar_log(f"Ordem definida por {self.metodo_ordem}: {self.total_otimo} blocos.")

        # --- Configuração da janela de visualização em tempo real ---
        if not self.render_proprio:
            self.fig = None
            return                      # numa frota quem desenha é o coordenador
        if not EM_NOTEBOOK:
            try:
                plt.ion()
            except Exception:
                pass
        self.fig, (self.ax_mapa, self.ax_painel) = plt.subplots(
            1, 2, figsize=(13.5, 6.5), gridspec_kw={'width_ratios': [1.15, 1]}
        )
        # Eixo embutido para as barras de explicação (SHAP).
        # ATENÇÃO: Axes.clear() DESCARTA os eixos-filhos, então este inset
        # precisa ser recriado depois de cada clear() do painel — ver
        # renderizar_simulacao(). Criar só aqui faz o gráfico sumir no 1º quadro.
        self.AREA_SHAP = [0.07, 0.325, 0.86, 0.145]
        self.ax_shap = self.ax_painel.inset_axes(self.AREA_SHAP)

    # --- Propriedades Físicas Dinâmicas ---
    @property
    def peso_total_kg(self):
        """Peso do chassi + peso do líquido restante no tanque."""
        return self.peso_chassi_kg + self.litros_tanque

    @property
    def consumo_por_bloco(self):
        """
        Fórmula de consumo baseada no peso:
          - Tanque cheio (20L / 50kg): 1.5 + (20 * 0.05) = 2.50% por bloco.
          - Tanque vazio (0L  / 30kg): 1.5 + ( 0 * 0.05) = 1.50% por bloco.
        """
        return consumo_por_bloco_para(self.litros_tanque)

    @property
    def nome_estado(self):
        return self.estado_atual.__class__.__name__

    # --- Machine Learning ---
    def _treinar_modelo(self, X, y):
        modelo = RandomForestClassifier(n_estimators=40, random_state=42)
        modelo.fit(X, y)
        self.registrar_log("Modelo Random Forest treinado com sucesso.")

        # TreeExplainer é o algoritmo exato do SHAP para modelos de árvore:
        # rápido o bastante para rodar SÍNCRONO, dentro da própria decisão,
        # sem travar a animação. (A análise em lote do dataset inteiro, com
        # shap.summary_plot, é offline e não entra no laço da missão.)
        self.nomes_features = list(X.columns)
        if SHAP_DISPONIVEL:
            try:
                self.explicador_shap = shap.TreeExplainer(modelo)
                self.registrar_log("Explicador SHAP acoplado ao modelo.")
            except Exception:
                self.explicador_shap = None
        else:
            self.explicador_shap = None
        return modelo

    CLASSE_PRAGA = 1   # Índice da classe "praga" no modelo (0 = cultura saudável)

    def explicar_decisao(self, leitura_df):
        """
        Decompõe a probabilidade de PRAGA nas contribuições de cada sensor:

            P(praga) = valor_base (prior do modelo) + soma das contribuições

        A explicação é SEMPRE medida na direção da classe praga, nunca na
        direção da classe prevista. Isso mantém o sinal com significado fixo
        no painel — positivo sempre empurra para PULVERIZAR, negativo sempre
        empurra para PRESERVAR — em vez de inverter de alvo para alvo.

        Devolve (base, [(nome, valor)]) ou (None, []) se o SHAP não estiver
        instalado ou falhar.
        """
        if self.explicador_shap is None:
            return None, []
        try:
            alvo = self.CLASSE_PRAGA
            valores = np.array(self.explicador_shap.shap_values(leitura_df))
            # O formato varia conforme a versão do SHAP: (1, n_features, n_classes),
            # (n_classes, 1, n_features) ou (1, n_features) para saída única.
            if valores.ndim == 3 and valores.shape[-1] == 2:
                contribuicoes = valores[0, :, alvo]
            elif valores.ndim == 3:
                contribuicoes = valores[alvo][0]
            else:
                contribuicoes = valores[0]

            base = self.explicador_shap.expected_value
            if hasattr(base, "__len__"):
                base = base[alvo]
            return float(base), list(zip(self.nomes_features, [float(v) for v in contribuicoes]))
        except Exception:
            return None, []

    def obter_leitura_sensores(self, alvo):
        """Devolve o vetor [verde, área foliar, altura] do alvo informado."""
        if alvo in self.leituras_sensores:
            return list(self.leituras_sensores[alvo])
        if self.dados_alvo_sensor is not None:
            return list(self.dados_alvo_sensor)
        return [150.0, 30.0, 45.0]  # Leitura neutra de contingência

    # --- Gestão da Máquina de Estados ---
    def mudar_estado(self, novo_estado):
        self.estado_atual = novo_estado

    def registrar_log(self, mensagem):
        self.logs.append(f"- {mensagem}")
        if len(self.logs) > 5:
            self.logs.pop(0)  # Mantém apenas os 5 eventos mais recentes no painel

    def concluir_alvo(self, alvo, classe, confianca, pulverizado):
        """Tira o alvo da fila, repinta a mancha tratada e registra o desfecho."""
        if alvo in self.alvos_pendentes:
            self.alvos_pendentes.remove(alvo)
        # 4 = mancha pulverizada | 5 = mancha inspecionada e preservada
        marca = 4 if pulverizado else 5
        for (r, c) in self.grupos_alvo.get(alvo, [alvo]):
            self.grid[r][c] = marca
        self.relatorio_alvos.append({
            'posicao': alvo,
            'classe': classe,
            'confianca': confianca,
            'acao': 'PULVERIZADO' if pulverizado else 'PRESERVADO',
            'leitura': self.leitura_atual,
            'shap': list(self.contribuicoes_shap),
        })
        self.alvo = None

    def descartar_alvo(self, alvo, motivo):
        """Remove um alvo que não pôde ser atendido (sem rota ou fora da autonomia)."""
        if alvo in self.alvos_pendentes:
            self.alvos_pendentes.remove(alvo)
        self.relatorio_alvos.append({
            'posicao': alvo,
            'classe': '-',
            'confianca': 0.0,
            'acao': f'NÃO ATENDIDO ({motivo})',
            'leitura': None,
            'shap': [],
        })
        if self.alvo == alvo:
            self.alvo = None

    def operar(self):
        """Loop principal (Polimorfismo): delega toda a lógica ao estado atual."""
        self.desenhar(pausa=0.6)
        iteracoes = 0
        while self.ativo and iteracoes < 5000:  # Guarda contra laços infinitos
            self.estado_atual.executar(self)
            iteracoes += 1
        if iteracoes >= 5000:
            self.registrar_log("Limite de ciclos atingido. Encerrando por segurança.")
        self.imprimir_relatorio_final()
        if not EM_NOTEBOOK:
            try:
                plt.ioff()
            except Exception:
                pass
        plt.show()

    # --- Planejamento Multi-Alvo (expansão de múltiplas detecções) ---
    def escolher_proximo_alvo(self):
        """
        Segue a ordem global planejada no início da missão (OR-Tools, quando
        disponível). Se o próximo da fila ficou inalcançável, cai para o
        vizinho mais próximo entre os que sobraram.
        """
        for alvo in self.ordem_alvos:
            if alvo not in self.alvos_pendentes:
                continue                      # já tratado ou descartado
            rota = self.calcular_rota_astar(self.posicao_atual, alvo)
            if rota is not None:
                return alvo, rota

        # Plano B: vizinho mais próximo entre os pendentes
        melhor_alvo, melhor_rota = None, None
        for alvo in self.alvos_pendentes:
            rota = self.calcular_rota_astar(self.posicao_atual, alvo)
            if rota is None:
                continue
            if melhor_rota is None or len(rota) < len(melhor_rota):
                melhor_alvo, melhor_rota = alvo, rota
        return melhor_alvo, melhor_rota

    def estimar_custo_missao(self, alvo, rota_ida=None):
        """
        Orçamento energético da empreitada até um alvo: o pior dos dois
        desfechos possíveis da análise da IA (ver estimar_custo_viagem),
        acrescido da margem de segurança exigida para nunca ficar sem carga
        no meio da lavoura.
        """
        rota_ida = rota_ida if rota_ida is not None else self.calcular_rota_astar(self.posicao_atual, alvo)
        rota_volta = self.calcular_rota_astar(alvo, self.base)
        if rota_ida is None or rota_volta is None:
            return float('inf')
        custo = estimar_custo_viagem(len(rota_ida), len(rota_volta), self.litros_tanque)
        return custo + self.margem_seguranca

    # --- Path Planning Inteligente: Algoritmo A* (A-Star) ---
    def calcular_rota_astar(self, origem, destino):
        """Delega para a função de módulo, usando o grid atual do robô."""
        return calcular_rota_astar_grid(self.grid, origem, destino)

    # --- Locomoção e Controle Energético (execução em passos atômicos) ---
    # A navegação foi quebrada em passos para que VÁRIOS robôs possam ser
    # intercalados pelo mesmo laço (ver robo_agricola_frota.py). Um laço interno
    # bloqueante andaria a rota inteira de um robô antes do próximo se mexer.
    def iniciar_navegacao(self, rota, fase="IDA"):
        """Arma uma rota para ser percorrida um bloco por chamada."""
        self.rota_em_curso = list(rota)
        self.indice_rota = 0
        self.fase_navegacao = fase
        self.segmento_atual = [self.posicao_atual]
        if fase == "IDA":
            self.segmentos_ida.append(self.segmento_atual)
        else:
            self.segmentos_volta.append(self.segmento_atual)

    def encerrar_navegacao(self):
        self.rota_em_curso = None
        self.indice_rota = 0
        self.segmento_atual = None

    def avancar_um_passo(self):
        """
        Anda UM bloco da rota armada. Devolve:
          'chegou'    -> rota terminada
          'andando'   -> deu um passo, ainda faltam blocos
          'esperando' -> próximo bloco ocupado por outro robô da frota
          'falhou'    -> bateria insuficiente para o próximo bloco
        """
        if self.rota_em_curso is None or self.indice_rota >= len(self.rota_em_curso):
            return 'chegou'

        destino = self.rota_em_curso[self.indice_rota]
        gasto_passo = self.consumo_por_bloco

        if self.bateria_atual < gasto_passo:
            self.bateria_atual = 0.0
            self.registrar_log("Bateria insuficiente para o próximo passo!")
            return 'falhou'

        # Em frota: cede a vez se outro robô já está no bloco de destino
        if self.coordenador is not None and self.coordenador.bloco_ocupado(destino, self):
            self.ciclos_esperando += 1
            return 'esperando'

        # Atualiza posição e desconta energia conforme o peso atual
        self.posicao_atual = destino
        self.bateria_atual -= gasto_passo
        self.segmento_atual.append(destino)
        self.indice_rota += 1

        if self.fase_navegacao == "IDA":
            self.distancia_ida += 1
            self.energia_gasta_ida += gasto_passo
        else:
            self.distancia_volta += 1
            self.energia_gasta_volta += gasto_passo

        return 'chegou' if self.indice_rota >= len(self.rota_em_curso) else 'andando'

    def desenhar(self, pausa=0.30):
        """Só desenha se este robô for dono da figura (fora de uma frota)."""
        if self.render_proprio:
            self.renderizar_simulacao(pausa=pausa)

    # --- Visualização Gráfica e Telemetria em Tempo Real ---
    def renderizar_simulacao(self, pausa=0.30):
        self.ax_mapa.clear()
        self.ax_painel.clear()
        # Recria o inset do SHAP, descartado junto com o clear() acima
        self.ax_shap = self.ax_painel.inset_axes(self.AREA_SHAP)

        # 1. DESENHO DO MAPA (GRID)
        img_grid = np.zeros((self.linhas, self.colunas, 3))
        for r in range(self.linhas):
            for c in range(self.colunas):
                img_grid[r, c] = self.CORES_MAPA.get(self.grid[r][c], [1, 1, 1])
        self.ax_mapa.imshow(img_grid, origin='upper')

        # Grades de separação das células
        self.ax_mapa.set_xticks(np.arange(-0.5, self.colunas, 1), minor=True)
        self.ax_mapa.set_yticks(np.arange(-0.5, self.linhas, 1), minor=True)
        self.ax_mapa.grid(which='minor', color='white', linestyle='-', linewidth=0.8, alpha=0.5)
        passo_tick = 1 if self.colunas <= 12 else 2
        self.ax_mapa.set_xticks(range(0, self.colunas, passo_tick))
        self.ax_mapa.set_yticks(range(0, self.linhas, passo_tick))
        self.ax_mapa.tick_params(labelsize=7)

        # Trilhas: Ida (azul tracejado) e Volta (amarelo contínuo), um traço por trecho
        primeiro = True
        for seg in self.segmentos_ida:
            if len(seg) > 1:
                ys, xs = zip(*seg)
                self.ax_mapa.plot(xs, ys, color='#1E88E5', linestyle='--', linewidth=2.3,
                                  label='Ida' if primeiro else None, zorder=3)
                primeiro = False
        primeiro = True
        for seg in self.segmentos_volta:
            if len(seg) > 1:
                ys, xs = zip(*seg)
                self.ax_mapa.plot(xs, ys, color='#FFD600', linestyle='-', linewidth=2.3,
                                  label='Volta' if primeiro else None, zorder=3)
                primeiro = False

        # Marcação da Base (Ponto A), dos alvos pendentes e do Robô
        for (r, c) in self.alvos_pendentes:
            self.ax_mapa.scatter(c, r, s=130, facecolors='none', edgecolors='white',
                                 linewidth=1.8, marker='o', zorder=4)
        self.ax_mapa.scatter(self.base[1], self.base[0], s=240, c='#0D47A1', marker='s',
                             edgecolors='white', zorder=5)
        self.ax_mapa.text(self.base[1], self.base[0], 'A', color='white', ha='center',
                          va='center', fontweight='bold', fontsize=9, zorder=6)
        self.ax_mapa.scatter(self.posicao_atual[1], self.posicao_atual[0], s=300, c='black',
                             marker='o', edgecolors='yellow', linewidth=2.5, zorder=7)
        self.ax_mapa.text(self.posicao_atual[1], self.posicao_atual[0], 'R', color='yellow',
                          ha='center', va='center', fontweight='bold', fontsize=9, zorder=8)

        tratados = len(self.alvos_iniciais) - len(self.alvos_pendentes)
        self.ax_mapa.set_title(
            f"Simulação em Tempo Real — Mapa da Lavoura  ({tratados}/{len(self.alvos_iniciais)} alvos)",
            fontsize=11, fontweight='bold'
        )

        # Legenda compacta abaixo do mapa
        legendas = [
            mpatches.Patch(color=self.CORES_MAPA[0], label='Livre'),
            mpatches.Patch(color=self.CORES_MAPA[1], label='Obstáculo'),
            mpatches.Patch(color=self.CORES_MAPA[2], label='Plantas'),
            mpatches.Patch(color=self.CORES_MAPA[3], label='Alvo'),
            mpatches.Patch(color=self.CORES_MAPA[4], label='Pulverizado'),
            mpatches.Patch(color=self.CORES_MAPA[5], label='Preservado'),
        ]
        self.ax_mapa.legend(handles=legendas, loc='upper center',
                            bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=8)

        # 2. DESENHO DO PAINEL DE TELEMETRIA AO VIVO
        self.ax_painel.axis('off')
        self.ax_painel.set_xlim(0, 10)
        self.ax_painel.set_ylim(0, 10)
        self.ax_painel.set_title("Painel de Telemetria do Robô", fontsize=11, fontweight='bold')

        # Barra visual de Bateria
        cor_bat = '#2E7D32' if self.bateria_atual > 50 else ('#F9A825' if self.bateria_atual > 20 else '#C62828')
        self.ax_painel.add_patch(mpatches.Rectangle((0.4, 9.0), 9.2, 0.62,
                                                    facecolor='#E0E0E0', edgecolor='black'))
        self.ax_painel.add_patch(mpatches.Rectangle((0.4, 9.0), 9.2 * (self.bateria_atual / 100.0), 0.62,
                                                    facecolor=cor_bat))
        self.ax_painel.text(5.0, 9.31, f"BATERIA: {self.bateria_atual:.1f}%", ha='center',
                            va='center', color='black', fontweight='bold', fontsize=10)

        # Barra visual do Tanque de defensivo
        frac_tanque = self.litros_tanque / self.capacidade_tanque_l
        self.ax_painel.add_patch(mpatches.Rectangle((0.4, 8.25), 9.2, 0.52,
                                                    facecolor='#E0E0E0', edgecolor='black'))
        self.ax_painel.add_patch(mpatches.Rectangle((0.4, 8.25), 9.2 * frac_tanque, 0.52,
                                                    facecolor='#1565C0'))
        self.ax_painel.text(5.0, 8.51, f"TANQUE: {self.litros_tanque:.1f} / {self.capacidade_tanque_l:.0f} L",
                            ha='center', va='center', color='black', fontweight='bold', fontsize=9)

        # Bloco de Métricas (compacto, para deixar espaço à explicação da IA)
        alvo_txt = f"{self.alvo}" if self.alvo else "--"
        tratados = len(self.alvos_iniciais) - len(self.alvos_pendentes)
        texto_telemetria = (
            f"Estado (FSM)  : {self.nome_estado}\n"
            f"Posição/Alvo  : (L{self.posicao_atual[0]},C{self.posicao_atual[1]}) -> {alvo_txt}\n"
            f"Alvos         : {tratados}/{len(self.alvos_iniciais)} tratados"
            f" | {len(self.alvos_pendentes)} pendentes\n"
            f"Peso/Consumo  : {self.peso_total_kg:.1f} kg | {self.consumo_por_bloco:.2f}%/bloco\n"
            f"Distância     : {self.distancia_ida} ida / {self.distancia_volta} volta blocos\n"
            f"Gastos        : ida {self.energia_gasta_ida:.1f}%"
            f" | bomba {self.energia_gasta_pulverizacao:.1f}%"
            f" | volta {self.energia_gasta_volta:.1f}%\n"
            f"Recargas      : {self.recargas} | pulverizações: {self.total_pulverizacoes}\n"
            f"Diagnóstico IA: {self.diagnostico_ia}"
        )
        self.ax_painel.text(0.4, 7.95, texto_telemetria, va='top', ha='left', fontsize=8.8,
                            family='monospace',
                            bbox=dict(boxstyle='round,pad=0.45', facecolor='#F5F7FA',
                                      edgecolor='#B0BEC5'))

        # 3. EXPLICAÇÃO DA DECISÃO (SHAP) — por que a IA concluiu aquilo
        self._desenhar_explicacao_shap()

        # Caixa de Logs em Tempo Real
        texto_logs = "LOG DE EVENTOS:\n" + "\n".join(self.logs)
        self.ax_painel.text(0.4, 2.35, texto_logs, va='top', ha='left', fontsize=8,
                            family='monospace',
                            bbox=dict(boxstyle='round,pad=0.45', facecolor='#FFFDE7',
                                      edgecolor='#FBC02D'))

        plt.tight_layout()

        # Atualiza a tela de acordo com o ambiente (Colab ou Local)
        pausa_real = pausa * VELOCIDADE_ANIMACAO
        if EM_NOTEBOOK:
            clear_output(wait=True)
            display(self.fig)
            if pausa_real > 0:
                time.sleep(pausa_real)
        else:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            if pausa_real > 0:
                plt.pause(pausa_real)
        self.capturar_quadro()

    def _desenhar_explicacao_shap(self):
        """
        Barras horizontais com a contribuição de cada sensor para a decisão.
        Vermelho = empurrou para PRAGA, verde = empurrou para PRESERVAR.
        Sem SHAP instalado (ou antes da primeira análise) o espaço só avisa.
        """
        eixo = self.ax_shap
        eixo.set_facecolor('#FAFAFA')
        for lado in eixo.spines.values():
            lado.set_edgecolor('#B0BEC5')

        if not self.contribuicoes_shap:
            eixo.set_xticks([])
            eixo.set_yticks([])
            aviso = ("Explicação da IA (SHAP) aparece aqui na análise do alvo"
                     if SHAP_DISPONIVEL else
                     "SHAP não instalado — rode: pip install shap")
            eixo.text(0.5, 0.5, aviso, ha='center', va='center',
                      fontsize=7.5, style='italic', color='#607D8B',
                      transform=eixo.transAxes)
            return

        nomes = [n for n, _ in self.contribuicoes_shap]
        valores = [v for _, v in self.contribuicoes_shap]
        posicoes = range(len(nomes))
        cores = ['#C62828' if v > 0 else '#2E7D32' for v in valores]

        eixo.barh(list(posicoes), valores, color=cores, height=0.6)
        eixo.axvline(0, color='#455A64', linewidth=0.9)
        eixo.set_yticks(list(posicoes))
        eixo.set_yticklabels(nomes, fontsize=7)
        eixo.invert_yaxis()
        eixo.tick_params(axis='x', labelsize=6.5)

        limite = max(0.05, max(abs(v) for v in valores) * 1.55)
        eixo.set_xlim(-limite, limite)
        for i, v in enumerate(valores):
            deslocamento = limite * 0.04
            eixo.text(v + (deslocamento if v >= 0 else -deslocamento), i, f"{v:+.2f}",
                      va='center', ha='left' if v >= 0 else 'right', fontsize=6.5,
                      fontweight='bold', color=cores[i])

        titulo = "POR QUE? (SHAP)    vermelho -> PRAGA    verde -> PRESERVAR"
        if self.base_shap is not None:
            titulo += f"    |    base {self.base_shap:.2f} + contrib. = P(praga) {self.prob_praga:.2f}"
        eixo.set_title(titulo, fontsize=6.3, fontweight='bold', pad=3)

    # --- Gravação da simulação ---
    def capturar_quadro(self):
        """
        Guarda o quadro atual como matriz RGB. É chamado no fim de cada
        renderização, então a gravação acompanha exatamente o que foi exibido
        — sem precisar reexecutar a missão com FuncAnimation.
        """
        if not self.gravando or self.fig is None:
            return
        if len(self.quadros) >= self.max_quadros:
            return
        self.fig.canvas.draw()
        largura, altura = self.fig.canvas.get_width_height()
        buffer = np.frombuffer(self.fig.canvas.buffer_rgba(), dtype=np.uint8)
        self.quadros.append(buffer.reshape(altura, largura, 4)[:, :, :3].copy())

    def exportar_animacao(self, nome_base="missao_robo", fps=8, escala_gif=0.5):
        """
        Salva os quadros capturados em GIF e, se o imageio estiver instalado,
        também em MP4. Devolve a lista de arquivos gravados.

        `escala_gif` encolhe só o GIF: em tamanho cheio ele passa de 4 MB, o
        que é pesado demais para README ou slide. O MP4 sai em resolução
        integral, porque comprime muito melhor (mesma missão: GIF 4,6 MB
        contra MP4 0,8 MB).
        """
        if not self.quadros:
            print("Nenhum quadro capturado — defina gravando=True antes de operar().")
            return []

        arquivos = []
        from PIL import Image as _Image

        # GIF: o Pillow já acompanha o matplotlib, então sempre funciona
        caminho_gif = f"{nome_base}.gif"
        imagens = [_Image.fromarray(q) for q in self.quadros]
        if escala_gif and escala_gif != 1.0:
            nova_largura = int(imagens[0].width * escala_gif)
            nova_altura = int(imagens[0].height * escala_gif)
            imagens = [img.resize((nova_largura, nova_altura), _Image.Resampling.LANCZOS)
                       for img in imagens]
        # Paleta adaptativa de 128 cores: o painel tem poucas cores, então a
        # perda é imperceptível e o arquivo cai bastante.
        imagens = [img.convert("P", palette=_Image.Palette.ADAPTIVE, colors=128)
                   for img in imagens]
        imagens[0].save(caminho_gif, save_all=True, append_images=imagens[1:],
                        duration=int(1000 / fps), loop=0, optimize=True)
        arquivos.append(caminho_gif)

        # MP4: precisa do imageio (+ imageio-ffmpeg)
        if IMAGEIO_DISPONIVEL:
            try:
                caminho_mp4 = f"{nome_base}.mp4"
                # H.264 exige dimensões pares
                altura, largura = self.quadros[0].shape[:2]
                corte = (slice(0, altura - altura % 2), slice(0, largura - largura % 2))
                with imageio.get_writer(caminho_mp4, fps=fps, macro_block_size=None) as escritor:
                    for quadro in self.quadros:
                        escritor.append_data(quadro[corte])
                arquivos.append(caminho_mp4)
            except Exception as erro:
                print(f"MP4 não gerado ({type(erro).__name__}). O GIF foi salvo normalmente.")
                print("  Para MP4: pip install imageio imageio-ffmpeg")

        tamanho_mb = sum(__import__('os').path.getsize(a) for a in arquivos) / 1e6
        print(f"Animação exportada: {', '.join(arquivos)} "
              f"({len(self.quadros)} quadros, {tamanho_mb:.1f} MB)")
        return arquivos

    def imprimir_relatorio_final(self):
        energia_consumida = (self.energia_gasta_ida + self.energia_gasta_volta
                             + self.energia_gasta_pulverizacao)
        distancia_total = self.distancia_ida + self.distancia_volta

        print("\n" + "=" * 72)
        print("RELATÓRIO FINAL DE EFICIÊNCIA ENERGÉTICA E MISSÃO")
        print("=" * 72)
        print(f"Status Final            : {self.nome_estado}")
        print(f"Alvos detectados        : {len(self.alvos_iniciais)}")
        print(f"Alvos atendidos         : {len(self.alvos_iniciais) - len(self.alvos_pendentes)}")
        print(f"Recargas na base        : {self.recargas}")
        economia_rota = self.total_guloso - self.total_otimo
        linha_ordem = f"Ordem dos alvos         : {self.metodo_ordem} ({self.total_otimo} blocos planejados)"
        if economia_rota > 0:
            linha_ordem += (f" | guloso faria {self.total_guloso} -> tour {economia_rota} blocos menor")
        print(linha_ordem)
        if self.metodo_ordem == "OR-Tools":
            print("  (atenção: tour menor != missão menor — o tanque de uma dose força")
            print("   volta à base a cada pulverização. Ver planejar_ordem_alvos.)")
        print("-" * 72)
        print("DETALHAMENTO POR ALVO (decisão da IA em cada ponto inspecionado):")
        print(f"  {'#':<3}{'POSIÇÃO':<12}{'DIAGNÓSTICO':<14}{'CONF.':<9}{'AÇÃO':<14}{'FATOR DECISIVO (SHAP)'}")
        for i, item in enumerate(self.relatorio_alvos, start=1):
            conf = f"{item['confianca']:.0f}%" if item['confianca'] else "-"
            if item.get('shap'):
                nome, valor = max(item['shap'], key=lambda kv: abs(kv[1]))
                fator = f"{nome} ({valor:+.2f} p/ {'praga' if valor > 0 else 'preservar'})"
            else:
                fator = "-"
            print(f"  {i:<3}{str(item['posicao']):<12}{item['classe']:<14}{conf:<9}"
                  f"{item['acao']:<14}{fator}")
        if not self.relatorio_alvos:
            print("  (nenhum alvo processado)")
        print("-" * 72)
        print(f"Distância Total         : {distancia_total} blocos "
              f"({self.distancia_ida} ida + {self.distancia_volta} volta)")
        print(f"Consumo na Ida          : {self.energia_gasta_ida:.2f}%")
        print(f"Consumo na Pulverização : {self.energia_gasta_pulverizacao:.2f}% "
              f"({self.total_pulverizacoes} acionamento(s) x {self.custo_bomba_pulverizacao:.1f}%)")
        print(f"Consumo na Volta        : {self.energia_gasta_volta:.2f}%")
        print(f"Energia Total Consumida : {energia_consumida:.2f}% "
              f"(reposta nas recargas: {self.energia_total_reposta:.2f}%)")
        print(f"Bateria Restante        : {self.bateria_atual:.2f}%")
        print("-" * 72)
        print(f"Defensivo aplicado      : {self.litros_aplicados:.1f} L "
              f"({self.litros_por_pulverizacao:.1f} L por alvo tratado)")
        print(f"Peso final do robô      : {self.peso_total_kg:.1f} kg "
              f"| consumo final {self.consumo_por_bloco:.2f}%/bloco")

        # Economia do spot spraying: quanto de defensivo foi poupado ao preservar plantas
        preservados = sum(1 for a in self.relatorio_alvos if a['acao'] == 'PRESERVADO')
        if preservados:
            poupado = preservados * self.litros_por_pulverizacao
            economia_bomba = preservados * self.custo_bomba_pulverizacao
            print(f"Economia (spot spraying): {poupado:.1f} L de defensivo e "
                  f"{economia_bomba:.1f}% de bateria poupados em {preservados} alvo(s) saudável(is)")
        print("=" * 72)


# ==============================================================================
# BLOCO 4: VISÃO COMPUTACIONAL (IMAGEM -> GRID) + EXECUÇÃO DA MISSÃO
# ==============================================================================
# pega a foto e transforma num grid: cada célula vira livre, pedra, lavoura
# ou alvo pela cor. depois escolhe onde fica a base e lá embaixo (no main)
# junta tudo e roda a missão.
from PIL import Image

# scikit-image: segmentação em superpixels (SLIC). Também é opcional — sem ela
# o código cai na segmentação por cor média, que é o comportamento anterior.
# Instale com:  pip install scikit-image
try:
    from skimage.segmentation import slic as _slic
    from skimage.measure import regionprops as _regionprops
    SKIMAGE_DISPONIVEL = True
except ImportError:
    SKIMAGE_DISPONIVEL = False


def detectar_obstaculos_slic(img_rgb, tamanho_grid, limiar_escuro,
                             n_superpixels=400, cobertura_minima=0.12):
    """
    Encontra obstáculos pequenos que a média de cor do grid apaga.

    O PROBLEMA: num grid 10x10 cada célula cobre ~1% da foto. Uma pedra de
    25x25 px dentro de uma célula de 88x88 px é só ~8% dos pixels, então a
    média da célula continua "verde" e o obstáculo simplesmente desaparece do
    mapa. Pior: a pedra escurece a célula, isso derruba o índice de vigor, e
    a célula acabava sendo escolhida como PONTO DE INSPEÇÃO — ou seja, o robô
    gastava bateria para ir fotografar uma pedra.

    A SOLUÇÃO: segmentar a imagem na resolução CHEIA com SLIC (K-means no
    espaço cor+posição). A pedra vira um superpixel próprio, com cor média
    própria, e aí é fácil classificá-la. Só depois o resultado é rasterizado
    para o grid: a célula vira obstáculo se o material rochoso cobrir mais
    que `cobertura_minima` dela (uma pedra não precisa encher o quadrado para
    impedir a passagem do robô).

    Devolve o conjunto de células (linha, coluna) que são obstáculo.
    """
    if not SKIMAGE_DISPONIVEL:
        return set(), 0

    segmentos = _slic(img_rgb, n_segments=n_superpixels, compactness=12, start_label=1)
    mascara = np.zeros(segmentos.shape, dtype=bool)
    n_flagrados = 0

    for prop in _regionprops(segmentos):
        regiao = segmentos == prop.label
        R, G, B = img_rgb[regiao].mean(axis=0)
        brilho = (R + G + B) / 3.0

        if (G > R * 1.08) and (G > B * 1.15):
            continue                                   # vegetação, nunca obstáculo
        acromatico = abs(R - G) < 35 and abs(G - B) < 35   # cinza: pedra, muro, asfalto
        azulado = B > R and B >= G * 0.92                  # água
        if brilho < limiar_escuro and (acromatico or azulado):
            mascara |= regiao
            n_flagrados += 1

    if not mascara.any():
        return set(), segmentos.max()

    # Rasteriza a máscara para o grid medindo a cobertura de cada célula
    cobertura = np.array(
        Image.fromarray((mascara * 255).astype(np.uint8))
             .resize((tamanho_grid, tamanho_grid), Image.Resampling.BOX),
        dtype=float
    ) / 255.0
    celulas = {(r, c)
               for r in range(tamanho_grid)
               for c in range(tamanho_grid)
               if cobertura[r, c] > cobertura_minima}
    return celulas, segmentos.max()


def obter_caminho_imagem(caminho_local_padrao="lavoura_exemplo_1.png"):
    """
    Se estiver no Google Colab, abre o botão de upload para subir a imagem.
    Se estiver rodando localmente (VS Code/PyCharm), usa o caminho do arquivo local.
    """
    if EM_NOTEBOOK:
        try:
            from google.colab import files
            print("Selecione a imagem da lavoura (.png ou .jpg) no botão abaixo:")
            enviados = files.upload()
            nome_arquivo = next(iter(enviados.keys()))
            print(f"Imagem '{nome_arquivo}' carregada com sucesso!\n")
            return nome_arquivo
        except ImportError:
            # Caso esteja em Jupyter Notebook local (fora do Colab)
            return caminho_local_padrao
    return caminho_local_padrao


def calcular_indice_vigor(R, G, B):
    """
    Índice ExG (Excess Green), métrica clássica de agricultura de precisão:
        ExG = 2g - r - b,  com r,g,b = canais normalizados pela soma.
    Vegetação densa e sadia fica perto de 0.30; solo exposto perto de 0.10;
    manchas avermelhadas (praga/estresse severo) ficam negativas.
    Retorna um "índice de saúde" normalizado entre 0.0 (ruim) e 1.0 (ótimo).
    """
    soma = max(R + G + B, 1.0)
    r, g, b = R / soma, G / soma, B / soma
    exg = (2.0 * g) - r - b
    return float(np.clip((exg - 0.05) / 0.25, 0.0, 1.0)), exg


def simular_leitura_sensores(R, G, B):
    """
    Converte a cor média da célula nas 3 features que o Random Forest espera.
    O mapeamento é monotônico no índice de vigor:
        saúde 1.0 -> verde escuro, folha grande, planta alta  (cultura sadia)
        saúde 0.0 -> verde claro,  folha pequena, planta baixa (praga/daninha)
    """
    saude, _ = calcular_indice_vigor(R, G, B)
    intensidade_verde = 205.0 - (90.0 * saude)   # 205 (daninha clara) .. 115 (cultura escura)
    area_foliar_cm2 = 9.0 + (43.0 * saude)       # 9 cm2 .. 52 cm2
    altura_cm = 11.0 + (75.0 * saude)            # 11 cm .. 86 cm
    return [round(intensidade_verde, 1), round(area_foliar_cm2, 1), round(altura_cm, 1)]


def _agrupar_clusters(celulas):
    """
    Busca em Largura (BFS) sobre a vizinhança-8 para transformar uma mancha de
    várias células vermelhas em UM único alvo (evita pulverizar 8x o mesmo foco).
    """
    restantes = set(celulas)
    clusters = []
    while restantes:
        inicio = restantes.pop()
        grupo = [inicio]
        fila = deque([inicio])
        while fila:
            r, c = fila.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    viz = (r + dr, c + dc)
                    if viz in restantes:
                        restantes.remove(viz)
                        grupo.append(viz)
                        fila.append(viz)
        clusters.append(grupo)
    return clusters


def posicionar_base(grid, alvos, max_candidatas=60):
    """
    Escolhe a posição da Base (Ponto A) e devolve (base, alvos_ordenados).

    Por que não basta "a célula livre mais distante do alvo", como na versão
    base? Porque agora existem VÁRIOS alvos: uma base jogada num canto deixa a
    mancha do outro extremo fora da autonomia, e nenhuma recarga resolve isso
    (recarregar só ajuda ENTRE viagens, não DURANTE uma viagem longa demais).

    Então avaliamos cada célula livre candidata com o próprio A*:
      custo(alvo) = (blocos_ida + blocos_volta) * consumo_cheio + bomba + margem
    Uma candidata é APROVADA se nenhum alvo estoura a bateria cheia. Entre as
    aprovadas fica a mais distante (missão mais interessante); se nenhuma for
    aprovada, fica a que minimiza o pior caso.
    """
    linhas, colunas = len(grid), len(grid[0])
    orcamento_maximo = BATERIA_MAXIMA - MARGEM_SEGURANCA

    candidatas = [(r, c) for r in range(linhas) for c in range(colunas) if grid[r][c] == 0]
    if not candidatas:   # Lavoura sem solo exposto: aceita pisar na vegetação
        candidatas = [(r, c) for r in range(linhas) for c in range(colunas)
                      if grid[r][c] == 2]
    if not candidatas:
        return alvos[0], alvos

    # Em grids grandes, amostra as candidatas para manter a análise instantânea
    if len(candidatas) > max_candidatas:
        passo = len(candidatas) / float(max_candidatas)
        candidatas = [candidatas[int(i * passo)] for i in range(max_candidatas)]

    melhor_aprovada = None     # (soma_blocos, base, alcancados)
    melhor_reserva = None      # (pior_custo, base, alcancados)

    for cand in candidatas:
        blocos_por_alvo = {}
        for alvo in alvos:
            ida = calcular_rota_astar_grid(grid, cand, alvo)
            if ida is None:
                continue
            volta = calcular_rota_astar_grid(grid, alvo, cand)
            n_volta = len(volta) if volta is not None else len(ida)
            blocos_por_alvo[alvo] = (len(ida), n_volta)

        if not blocos_por_alvo:
            continue

        alcancados = len(blocos_por_alvo)
        soma_blocos = sum(ida + volta for ida, volta in blocos_por_alvo.values())
        pior_custo = max(estimar_custo_viagem(ida, volta, CAPACIDADE_TANQUE_L)
                         for ida, volta in blocos_por_alvo.values())

        # Prioridade absoluta: alcançar o maior número possível de alvos
        chave_aprovada = (alcancados, soma_blocos)
        chave_reserva = (alcancados, -pior_custo)

        if pior_custo <= orcamento_maximo:
            if melhor_aprovada is None or chave_aprovada > melhor_aprovada[0]:
                melhor_aprovada = (chave_aprovada, cand, alcancados)
        if melhor_reserva is None or chave_reserva > melhor_reserva[0]:
            melhor_reserva = (chave_reserva, cand, alcancados)

    if melhor_aprovada is not None:
        base = melhor_aprovada[1]
    else:
        base = melhor_reserva[1] if melhor_reserva else alvos[0]
        print("AVISO: nenhuma posição de base cobre todos os alvos dentro de uma "
              "carga. Alguns focos podem ser marcados como fora da autonomia.")

    if grid[base[0]][base[1]] != 0:
        grid[base[0]][base[1]] = 0

    # Ordena os alvos do mais próximo ao mais distante (apenas para exibição)
    def dist_base(a):
        rota = calcular_rota_astar_grid(grid, base, a)
        return len(rota) if rota is not None else 9999
    alvos = sorted(alvos, key=dist_base)
    return base, alvos


def imagem_para_grid(caminho_imagem, tamanho_grid=10, n_pontos_inspecao=4,
                     mostrar_comparacao=True, usar_slic=True):
    """
    Converte uma imagem da lavoura (PNG/JPG) em dados prontos para o robô.
    Devolve (grid, base, alvos, leituras_de_sensores, grupos_de_cada_alvo).

    Legenda do grid:
        0 = Caminho Livre (Bege/Terra)
        1 = Obstáculo (Cinza escuro / Azul escuro - pedras, muros, lago)
        2 = Plantas / Cultura (Verde dominante)
        3 = Alvo Suspeito (manchas vermelhas + pontos de inspeção)

    Diferenças para a versão base (MÚLTIPLAS DETECÇÕES):
      - todas as manchas vermelhas viram alvos, agrupadas em clusters;
      - além delas, as células de vegetação com menor vigor viram "pontos de
        inspeção": o robô vai até lá e deixa o Random Forest decidir;
      - devolve também a leitura de sensores de cada alvo, lida dos pixels.
    """
    # 1. Abre a imagem em RGB e gera DUAS resoluções:
    #      - a grossa (tamanho_grid x tamanho_grid): cor média de cada célula;
    #      - a fina  (tamanho_grid*8): textura interna da célula.
    #    A cor média sozinha apaga obstáculos pequenos (uma pedra no meio do
    #    verde vira "verde médio"). Olhando a textura fina conseguimos dizer
    #    "30% desta célula é escuro e sem clorofila" e marcá-la como obstáculo.
    SUBDIVISOES = 8
    img_original = Image.open(caminho_imagem).convert("RGB")
    img_reduzida = img_original.resize((tamanho_grid, tamanho_grid), Image.Resampling.BOX)
    pixels = np.array(img_reduzida, dtype=float)

    lado_fino = tamanho_grid * SUBDIVISOES
    pixels_finos = np.array(
        img_original.resize((lado_fino, lado_fino), Image.Resampling.BOX), dtype=float
    )

    grid = [[0 for _ in range(tamanho_grid)] for _ in range(tamanho_grid)]
    celulas_vermelhas = []
    vigor_vegetacao = {}

    # Limiar adaptativo de escuridão: uma foto tirada ao entardecer é escura
    # por inteiro, então um corte fixo marcaria a lavoura toda como obstáculo.
    # O limiar acompanha o brilho médio da imagem, preso entre 70 e 115.
    brilho_medio = float(pixels_finos.mean())
    limiar_escuro = float(np.clip(brilho_medio * 0.70, 70.0, 115.0))

    # Fração de pixels escuros e SEM dominância de verde dentro de cada célula
    Rf, Gf, Bf = pixels_finos[:, :, 0], pixels_finos[:, :, 1], pixels_finos[:, :, 2]
    brilho_fino = pixels_finos.mean(axis=2)
    verde_dominante_fino = (Gf > Rf * 1.08) & (Gf > Bf * 1.15)
    mascara_escura = (brilho_fino < limiar_escuro) & (~verde_dominante_fino)
    # Obstáculos finos detectados por superpixels na resolução cheia
    obstaculos_slic, n_superpixels = (
        detectar_obstaculos_slic(np.array(img_original), tamanho_grid, limiar_escuro)
        if usar_slic else (set(), 0)
    )

    fracao_escura = (mascara_escura
                     .reshape(tamanho_grid, SUBDIVISOES, tamanho_grid, SUBDIVISOES)
                     .transpose(0, 2, 1, 3)
                     .reshape(tamanho_grid, tamanho_grid, SUBDIVISOES * SUBDIVISOES)
                     .mean(axis=2))

    # 2. Classifica cada célula do grid com base nos canais R, G e B
    for r in range(tamanho_grid):
        for c in range(tamanho_grid):
            R, G, B = pixels[r, c]
            brilho = (R + G + B) / 3.0

            # Segmentação do terreno por cor.
            # A ORDEM IMPORTA: o teste de vegetação vem ANTES do teste de
            # "escuro = obstáculo". Sem isso, lavouras fotografadas com pouca
            # luz (verde escuro) eram confundidas com pedras e o mapa inteiro
            # virava obstáculo. Água e rocha continuam capturadas porque não
            # têm dominância de verde.
            if (r, c) in obstaculos_slic:
                grid[r][c] = 1                  # Obstáculo visto pelo SLIC (pedra, muro, lago)
            elif R > 150 and R > G * 1.25 and R > B * 1.4:
                grid[r][c] = 3                  # Alvo (Vermelho/Laranja)
                celulas_vermelhas.append((r, c))
            elif G > R * 1.08 and G > B * 1.15:
                grid[r][c] = 2                  # Plantas / Lavoura (Verde dominante)
                saude, _ = calcular_indice_vigor(R, G, B)
                vigor_vegetacao[(r, c)] = saude
            elif (brilho < limiar_escuro                      # célula escura por inteiro
                  or fracao_escura[r, c] > 0.30               # pedra/muro ocupando parte da célula
                  or (B > R and B >= G * 0.92 and brilho < 150)):  # água (azul sem clorofila)
                grid[r][c] = 1                  # Obstáculo (pedras escuras, muros ou lago)
            else:
                grid[r][c] = 0                  # Caminho Livre (Solo bege/claro)

    # 3. MÚLTIPLAS DETECÇÕES — manchas vermelhas viram um alvo por cluster
    clusters_vermelhos = _agrupar_clusters(celulas_vermelhas)
    alvos = []
    grupos = {}

    def score_vermelho(cel):
        R, G, B = pixels[cel[0], cel[1]]
        return R - ((G + B) / 2.0)

    for grupo in clusters_vermelhos:
        # Representante do cluster: a célula mais "vermelha" da mancha
        representante = max(grupo, key=score_vermelho)
        alvos.append(representante)
        grupos[representante] = list(grupo)

    # 4. Pontos de inspeção: vegetação com menor vigor (possível foco incipiente).
    #    O robô não sabe se é praga - quem decide é o Random Forest, no local.
    limite_alvos = len(clusters_vermelhos) + n_pontos_inspecao
    candidatos = sorted(vigor_vegetacao.items(), key=lambda kv: kv[1])
    for (pos, _saude) in candidatos:
        if len(alvos) >= limite_alvos:
            break
        # Mantém espaçamento mínimo para não inspecionar duas células coladas
        if all(abs(pos[0] - a[0]) + abs(pos[1] - a[1]) >= 3 for a in alvos):
            alvos.append(pos)
            grupos[pos] = [pos]
            grid[pos[0]][pos[1]] = 3

    if not alvos:   # Imagem sem nenhum indício: cria um ponto de inspeção central
        alvos = [(tamanho_grid // 2, tamanho_grid // 2)]
        grupos = {alvos[0]: [alvos[0]]}
        grid[alvos[0][0]][alvos[0][1]] = 3

    # 5. Posiciona a Base (Ponto A) automaticamente.
    #    Critério (expansão): a Base precisa COBRIR a lavoura. Para cada célula
    #    livre candidata medimos, com o MESMO A* do robô, o custo de ida e volta
    #    até cada alvo. São aprovadas as candidatas em que todo alvo cabe numa
    #    carga de bateria; entre as aprovadas escolhemos a MAIS DISTANTE, para
    #    que a missão continue exigindo navegação de verdade.
    base_detectada, alvos = posicionar_base(grid, alvos)

    # 6. Descarta alvos que ficaram ilhados atrás de obstáculos
    alvos_validos = [a for a in alvos
                     if calcular_rota_astar_grid(grid, base_detectada, a) is not None]
    for a in alvos:
        if a not in alvos_validos:
            for (r, c) in grupos.get(a, [a]):
                grid[r][c] = 2     # Volta a ser vegetação comum no mapa
            grupos.pop(a, None)
    alvos = alvos_validos or alvos

    # 7. Leitura dos sensores de cada alvo, derivada dos pixels daquela célula
    leituras = {}
    for (r, c) in alvos:
        R, G, B = pixels[r, c]
        leituras[(r, c)] = simular_leitura_sensores(R, G, B)

    # 8. Exibe a comparação entre a imagem enviada e o grid interpretado
    if mostrar_comparacao:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8))
        ax1.imshow(img_original)
        ax1.set_title("Imagem Real Enviada (Entrada)")
        ax1.axis('off')

        cores_lista = [RoboAgricolaAutonomo.CORES_MAPA[k] for k in sorted(RoboAgricolaAutonomo.CORES_MAPA)]
        img_cores = np.zeros((tamanho_grid, tamanho_grid, 3))
        for r in range(tamanho_grid):
            for c in range(tamanho_grid):
                img_cores[r, c] = cores_lista[grid[r][c]]
        ax2.imshow(img_cores)
        ax2.set_title(f"Grid Interpretado ({tamanho_grid}x{tamanho_grid}) — {len(alvos)} alvo(s)")
        ax2.set_xticks(np.arange(-0.5, tamanho_grid, 1), minor=True)
        ax2.set_yticks(np.arange(-0.5, tamanho_grid, 1), minor=True)
        ax2.grid(which='minor', color='white', linewidth=0.7, alpha=0.5)
        ax2.tick_params(labelsize=7)
        ax2.scatter(base_detectada[1], base_detectada[0], c='#0D47A1', s=150, marker='s',
                    edgecolors='white', label='Base (A)')
        ys = [a[0] for a in alvos]
        xs = [a[1] for a in alvos]
        ax2.scatter(xs, ys, c='red', s=150, marker='X', edgecolors='white', label='Alvos')
        ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=8)
        plt.tight_layout()
        plt.show()

        print(f"Visão computacional concluída: {len(alvos)} alvo(s) detectado(s).")
        if usar_slic and SKIMAGE_DISPONIVEL:
            print(f"SLIC: {n_superpixels} superpixels analisados -> "
                  f"{len(obstaculos_slic)} célula(s) marcada(s) como obstáculo "
                  f"{sorted(obstaculos_slic) if obstaculos_slic else ''}")
        elif usar_slic:
            print("SLIC indisponível (pip install scikit-image) — "
                  "usando apenas segmentação por cor média.")
        print(f"Base (Ponto A) posicionada automaticamente em {base_detectada}.")
        print(f"  {'ALVO':<10}{'VERDE':<9}{'ÁREA(cm2)':<12}{'ALTURA(cm)'}")
        for pos in alvos:
            v, a, h = leituras[pos]
            print(f"  {str(pos):<10}{v:<9}{a:<12}{h}")
        print()
        time.sleep(1.5 * VELOCIDADE_ANIMACAO)

    return grid, base_detectada, alvos, leituras, grupos


# ==============================================================================
# EXECUÇÃO PRINCIPAL DA MISSÃO
# ==============================================================================
# é aqui que começa quando roda o arquivo. dá pra mudar tudo no painel de
# configuração logo abaixo (qual foto, tamanho do mapa, cenário de teste...).
if __name__ == "__main__":
    # ------------------------- PAINEL DE CONFIGURAÇÃO -------------------------
    USAR_IMAGEM = True                      # True = visão computacional | False = mapa manual
    CAMINHO_IMAGEM_LOCAL = "lavoura_exemplo_1.png"  # Usado apenas se rodar fora do Colab
    TAMANHO_GRID = 10                       # 10x10 mantém boa leitura e autonomia de bateria
    N_PONTOS_INSPECAO = 4                   # Alvos extras escolhidos pelo índice de vigor
    CENARIO_TESTE = "AUTO"                  # "AUTO" (sensores da imagem) | "PRAGA" | "SAUDAVEL"
    # Ordem dos alvos. O padrão é False de propósito: o TSP do OR-Tools piora
    # a missão real deste robô em ~23% (o tanque de uma dose força volta à base
    # a cada pulverização, então não existe "tour"). Ver planejar_ordem_alvos.
    USAR_ORTOOLS = False
    GRAVAR_ANIMACAO = False                 # True salva a missão em GIF (e MP4, se houver imageio)
    FPS_ANIMACAO = 8
    # --------------------------------------------------------------------------

    # 1. Carrega os dados de treinamento do Machine Learning (Bloco 1)
    X_treino, y_treino = carregar_dados_treinamento()

    if USAR_IMAGEM:
        # 2a. Faz o upload da imagem (no Colab) ou lê o arquivo local (no VS Code)
        caminho_arquivo = obter_caminho_imagem(CAMINHO_IMAGEM_LOCAL)
        mapa_lavoura, ponto_base, pontos_alvo, leituras, grupos_alvo = imagem_para_grid(
            caminho_arquivo,
            tamanho_grid=TAMANHO_GRID,
            n_pontos_inspecao=N_PONTOS_INSPECAO,
            mostrar_comparacao=True
        )
    else:
        # 2b. Mapa manual de exemplo (10x10)
        # 0 = Caminho livre | 1 = Obstáculo (pedra/muro) | 2 = Plantas | 3 = Alvo
        mapa_lavoura = [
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
        ponto_base = (0, 0)
        pontos_alvo = [(8, 9), (5, 5), (9, 4)]        # Múltiplos alvos também no modo manual
        leituras = {
            (8, 9): [188, 13.0, 14.5],                # Verde claro, folha pequena -> praga
            (5, 5): [120, 47.0, 81.0],                # Verde escuro, folha grande -> saudável
            (9, 4): [196, 11.5, 16.0],                # Outra daninha
        }
        grupos_alvo = None                            # No mapa manual cada alvo é uma célula só

    # 3. Cenário de demonstração em sala.
    #    "AUTO"     -> cada alvo usa a leitura extraída da própria imagem (recomendado)
    #    "PRAGA"    -> força todos os alvos a terem perfil de praga
    #    "SAUDAVEL" -> força todos os alvos a terem perfil de cultura sadia
    if CENARIO_TESTE == "PRAGA":
        leituras = {pos: [188, 13.0, 14.5] for pos in pontos_alvo}
    elif CENARIO_TESTE == "SAUDAVEL":
        leituras = {pos: [120, 47.0, 81.0] for pos in pontos_alvo}

    # 4. Instancia o robô com o mapa gerado e inicia a missão em tempo real
    robo = RoboAgricolaAutonomo(
        grid=mapa_lavoura,
        base=ponto_base,
        alvos=pontos_alvo,
        X_treino=X_treino,
        y_treino=y_treino,
        leituras_sensores=leituras,
        grupos_alvo=grupos_alvo,
        usar_ortools=USAR_ORTOOLS
    )

    # Gravação: ligue GRAVAR_ANIMACAO no painel acima. Os quadros são captados
    # durante a própria missão, então o vídeo mostra exatamente o que rodou.
    robo.gravando = GRAVAR_ANIMACAO

    robo.operar()

    if GRAVAR_ANIMACAO:
        robo.exportar_animacao(nome_base="missao_robo", fps=FPS_ANIMACAO)
