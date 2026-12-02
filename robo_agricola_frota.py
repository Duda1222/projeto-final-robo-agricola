# ==============================================================================
# EXTENSÃO: FROTA DE ROBÔS NA MESMA LAVOURA
# Tópicos — Ciência da Computação — Universidade Federal de Jataí (UFJ)
# ------------------------------------------------------------------------------
# o robo_agricola.py simula UM robô. aqui são vários robôs dividindo a mesma
# lavoura. cada robô continua sendo o robô completo do projeto (mesma máquina
# de estados, bateria e tanque próprios); essa parte só cuida de três coisas
# novas que aparecem quando tem mais de um:
#
#   1. QUEM VAI EM QUAL ALVO. a missão só acaba quando o ÚLTIMO robô volta,
#      então o importante é dividir a carga por igual, não somar menos
#      distância. quem resolve é o CP-SAT do OR-Tools. como o tanque tem uma
#      dose só e toda pulverização obriga a voltar pra base, cada alvo custa
#      mais ou menos 2 x a distância até ele, então é um problema de dividir
#      tarefas (escalonamento), não de rota. comparando os três jeitos que
#      estão aqui (grid 14, 13 alvos, 3 robôs):
#
#          jeito de dividir             ciclos até acabar   distância somada
#          OR-Tools CP-SAT (padrão)            96                  170
#          guloso equilibrado                 109                  190
#          OR-Tools VRP (roteamento)          129                  162
#
#      o VRP anda menos no total mas demora mais: ele joga muitos alvos num
#      robô só pra encurtar os trajetos.
#
#   2. TODO MUNDO ANDANDO JUNTO. a navegação do robô já é em passos (um bloco
#      por vez), então a cada ciclo cada robô dá um passo. sem thread, sem
#      async, e dá o mesmo resultado toda vez.
#
#   3. NÃO TROMBAR. dois robôs não podem ficar na mesma célula: quem chega
#      depois espera. tem uma "válvula" pra não travarem um esperando o outro
#      (explicado no bloco_ocupado).
#
# pra rodar: python robo_agricola_frota.py
# ==============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from robo_agricola import (
    EM_NOTEBOOK, VELOCIDADE_ANIMACAO, ORTOOLS_DISPONIVEL,
    RoboAgricolaAutonomo,
    carregar_dados_treinamento, imagem_para_grid,
    matriz_distancias, calcular_rota_astar_grid,
    CAPACIDADE_TANQUE_L, BATERIA_MAXIMA,
)

if EM_NOTEBOOK:
    from IPython.display import display, clear_output

import time

# Cores dos robôs no mapa (até 6; depois repete)
CORES_ROBOS = ['#000000', '#6A1B9A', '#004D40', '#BF360C', '#1A237E', '#4E342E']


# ==============================================================================
# DIVISÃO DOS ALVOS ENTRE OS ROBÔS
# ==============================================================================
def dividir_alvos_vrp(grid, base, alvos, n_robos, limite_segundos=5):
    """
    Reparte os alvos entre os robôs com o OR-Tools, minimizando a rota do robô
    MAIS CARREGADO (e não a soma das rotas).

    A diferença importa: minimizar a soma pode dar tudo para um robô só, se
    por acaso os alvos estiverem no caminho dele. Como a missão só acaba
    quando o último robô volta, o que interessa é equilibrar — é para isso
    que serve o SetGlobalSpanCostCoefficient.
    """
    if not ORTOOLS_DISPONIVEL:
        return dividir_alvos_equilibrado(grid, base, alvos, n_robos), "guloso equilibrado"

    from ortools.constraint_solver import routing_enums_pb2, pywrapcp

    nos = [base] + list(alvos)
    matriz = matriz_distancias(grid, nos)

    gerenciador = pywrapcp.RoutingIndexManager(len(nos), n_robos, 0)
    modelo = pywrapcp.RoutingModel(gerenciador)

    def custo(i, j):
        return matriz[gerenciador.IndexToNode(i)][gerenciador.IndexToNode(j)]

    indice_custo = modelo.RegisterTransitCallback(custo)
    modelo.SetArcCostEvaluatorOfAllVehicles(indice_custo)

    # Dimensão de distância, usada para equilibrar as rotas
    modelo.AddDimension(indice_custo, 0, 100000, True, "Distancia")
    dimensao = modelo.GetDimensionOrDie("Distancia")
    dimensao.SetGlobalSpanCostCoefficient(100)   # pesa MUITO a rota mais longa

    parametros = pywrapcp.DefaultRoutingSearchParameters()
    parametros.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    parametros.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    parametros.time_limit.FromSeconds(limite_segundos)

    solucao = modelo.SolveWithParameters(parametros)
    if solucao is None:
        return dividir_alvos_equilibrado(grid, base, alvos, n_robos), "guloso equilibrado"

    atribuicoes = []
    for veiculo in range(n_robos):
        indice = modelo.Start(veiculo)
        rota = []
        while not modelo.IsEnd(indice):
            no = gerenciador.IndexToNode(indice)
            if no != 0:
                rota.append(nos[no])
            indice = solucao.Value(modelo.NextVar(indice))
        atribuicoes.append(rota)
    return atribuicoes, "OR-Tools (VRP)"


def dividir_alvos_cpsat(grid, base, alvos, n_robos, limite_segundos=5):
    """
    Divide os alvos minimizando o TEMPO DO ROBÔ MAIS LENTO (o makespan).

    POR QUE NÃO USAR O VRP AQUI
    ---------------------------
    O VRP (dividir_alvos_vrp) minimiza o comprimento dos TOURS. Mas o tanque
    carrega uma dose só: toda pulverização manda o robô de volta à base. Na
    prática a missão de cada robô é um conjunto de idas-e-voltas, e o custo
    de atender o alvo i é aproximadamente 2 x d(base, i), independente da
    ordem. Isso não é um problema de roteamento — é de ESCALONAMENTO:
    repartir tarefas de custo conhecido entre N máquinas minimizando a
    carga da mais cheia.

    O CP-SAT modela isso direto:
        minimizar  C
        sujeito a  cada alvo atribuído a exatamente um robô
                   carga[r] <= C   para todo robô r

    Medido neste projeto (grid 14, 13 alvos, 3 robôs), em ciclos até a
    missão terminar: VRP 129, guloso equilibrado 109, CP-SAT 96.

    O CP-SAT venceu o makespan em 4 das 6 configurações testadas e nunca
    ficou muito atrás nas outras 2. O VRP não venceu nenhuma: ele minimiza
    distância somada, e chega a deixar um robô ocioso (com 3 e com 4 robôs
    o resultado dele foi idêntico — o quarto robô não saiu da base).
    """
    if not ORTOOLS_DISPONIVEL:
        return dividir_alvos_equilibrado(grid, base, alvos, n_robos), "guloso equilibrado"

    from ortools.sat.python import cp_model

    # Custo real de atender cada alvo: ida + volta à base
    custos = []
    for alvo in alvos:
        ida = calcular_rota_astar_grid(grid, base, alvo)
        volta = calcular_rota_astar_grid(grid, alvo, base)
        if ida is None:
            custos.append(9999)
        else:
            custos.append(len(ida) + (len(volta) if volta is not None else len(ida)))

    modelo = cp_model.CpModel()
    atribuido = {}
    for i in range(len(alvos)):
        for r in range(n_robos):
            atribuido[(i, r)] = modelo.NewBoolVar(f"a_{i}_{r}")
        modelo.AddExactlyOne(atribuido[(i, r)] for r in range(n_robos))

    limite_carga = modelo.NewIntVar(0, sum(custos), "makespan")
    for r in range(n_robos):
        modelo.Add(
            sum(atribuido[(i, r)] * custos[i] for i in range(len(alvos))) <= limite_carga
        )
    modelo.Minimize(limite_carga)

    solucionador = cp_model.CpSolver()
    solucionador.parameters.max_time_in_seconds = float(limite_segundos)
    status = solucionador.Solve(modelo)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dividir_alvos_equilibrado(grid, base, alvos, n_robos), "guloso equilibrado"

    atribuicoes = [[] for _ in range(n_robos)]
    for i, alvo in enumerate(alvos):
        for r in range(n_robos):
            if solucionador.Value(atribuido[(i, r)]):
                atribuicoes[r].append(alvo)
                break
    return atribuicoes, "OR-Tools (CP-SAT)"


def dividir_alvos_equilibrado(grid, base, alvos, n_robos):
    """
    Plano B sem OR-Tools: distribui os alvos mais caros primeiro, sempre para
    o robô com a menor carga acumulada (bin packing guloso). Simples, mas já
    evita o pior caso de um robô ficar com tudo.
    """
    custos = []
    for alvo in alvos:
        rota = calcular_rota_astar_grid(grid, base, alvo)
        custos.append((len(rota) if rota is not None else 9999, alvo))
    custos.sort(reverse=True)

    atribuicoes = [[] for _ in range(n_robos)]
    cargas = [0] * n_robos
    for custo, alvo in custos:
        menor = cargas.index(min(cargas))
        atribuicoes[menor].append(alvo)
        cargas[menor] += custo
    return atribuicoes


# ==============================================================================
# O COORDENADOR DA FROTA
# ==============================================================================
class FrotaAgricola:
    """
    Dono do mapa compartilhado, do relógio da simulação e da figura.
    Cada robô continua sendo um RoboAgricolaAutonomo completo, com a própria
    máquina de estados, bateria e tanque — a frota só intercala os passos,
    arbitra colisões e desenha todo mundo junto.
    """

    LIMITE_ESPERA = 4   # ciclos cedendo passagem antes de forçar o avanço

    ESTRATEGIAS = ("cpsat", "vrp", "guloso")

    def __init__(self, grid, base, alvos, X_treino, y_treino,
                 leituras_sensores=None, grupos_alvo=None, n_robos=3,
                 estrategia="cpsat", limite_segundos=5):
        self.base = base
        self.alvos_iniciais = list(alvos)
        self.linhas, self.colunas = len(grid), len(grid[0])

        # 1. Divide os alvos entre os robôs
        if estrategia == "vrp":
            self.atribuicoes, self.metodo_divisao = dividir_alvos_vrp(
                grid, base, alvos, n_robos, limite_segundos)
        elif estrategia == "guloso":
            self.atribuicoes = dividir_alvos_equilibrado(grid, base, alvos, n_robos)
            self.metodo_divisao = "guloso equilibrado"
        else:
            self.atribuicoes, self.metodo_divisao = dividir_alvos_cpsat(
                grid, base, alvos, n_robos, limite_segundos)

        # 2. Cria os robôs (sem figura própria: quem desenha é a frota)
        self.robos = []
        for i, alvos_do_robo in enumerate(self.atribuicoes):
            robo = RoboAgricolaAutonomo(
                grid=grid, base=base, alvos=alvos_do_robo,
                X_treino=X_treino, y_treino=y_treino,
                leituras_sensores=leituras_sensores, grupos_alvo=grupos_alvo,
                render_proprio=False, usar_ortools=False,
            )
            robo.coordenador = self
            robo.identificador = f"R{i + 1}"
            robo.cor = CORES_ROBOS[i % len(CORES_ROBOS)]
            if not alvos_do_robo:
                robo.ativo = False          # robô sem serviço nesta missão
            self.robos.append(robo)

        # 3. MAPA COMPARTILHADO: um robô precisa ver o que o outro pulverizou.
        #    Cada robô criou a própria cópia do grid no __init__; aqui todos
        #    passam a apontar para a MESMA matriz, com todos os alvos marcados.
        self.grid = [linha[:] for linha in grid]
        for (r, c) in self.alvos_iniciais:
            self.grid[r][c] = 3
        for robo in self.robos:
            robo.grid = self.grid

        self.ciclos = 0
        self.logs = []
        self.gravando = False
        self.quadros = []
        self.max_quadros = 600

        # 4. Figura compartilhada
        if not EM_NOTEBOOK:
            try:
                plt.ion()
            except Exception:
                pass
        self.fig, (self.ax_mapa, self.ax_painel) = plt.subplots(
            1, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [1.1, 1]}
        )

    # --- Arbitragem de colisões ---
    def bloco_ocupado(self, bloco, solicitante):
        """
        True se outro robô ativo está nesse bloco e o solicitante deve esperar.

        Duas exceções importantes:
          - A BASE é uma estação com várias vagas, então nunca bloqueia. Sem
            isso, dois robôs voltando para recarregar travariam na entrada.
          - Depois de LIMITE_ESPERA ciclos cedendo passagem, o robô avança
            assim mesmo. É a válvula contra travamento mútuo: dois robôs em
            corredor estreito esperariam um pelo outro para sempre. Na prática
            eles passam "de raspão" por um ciclo, o que é aceitável numa
            simulação em grade — e garante que a missão sempre termina.
        """
        if bloco == self.base:
            return False
        if solicitante.ciclos_esperando >= self.LIMITE_ESPERA:
            solicitante.ciclos_esperando = 0
            self.registrar_log(f"{solicitante.identificador} forçou passagem (evitando travamento).")
            return False
        for robo in self.robos:
            if robo is not solicitante and robo.ativo and robo.posicao_atual == bloco:
                return True
        return False

    def registrar_log(self, mensagem):
        self.logs.append(f"- {mensagem}")
        if len(self.logs) > 7:
            self.logs.pop(0)

    # --- Laço principal ---
    def operar(self, limite_ciclos=4000):
        """Um passo de cada robô por ciclo, depois um quadro para todos."""
        self.renderizar(pausa=0.6)
        while any(r.ativo for r in self.robos) and self.ciclos < limite_ciclos:
            for robo in self.robos:
                if robo.ativo:
                    estado_antes = robo.nome_estado
                    robo.estado_atual.executar(robo)
                    # Espelha no log da frota só as transições relevantes
                    if robo.nome_estado != estado_antes and robo.logs:
                        self.registrar_log(f"{robo.identificador}: {robo.logs[-1][2:]}")
            self.ciclos += 1
            self.renderizar(pausa=0.22)
        self.relatorio_final()
        if not EM_NOTEBOOK:
            try:
                plt.ioff()
            except Exception:
                pass
        plt.show()

    # --- Desenho ---
    def renderizar(self, pausa=0.22):
        self.ax_mapa.clear()
        self.ax_painel.clear()

        cores = RoboAgricolaAutonomo.CORES_MAPA
        img = np.zeros((self.linhas, self.colunas, 3))
        for r in range(self.linhas):
            for c in range(self.colunas):
                img[r, c] = cores.get(self.grid[r][c], [1, 1, 1])
        self.ax_mapa.imshow(img, origin='upper')

        self.ax_mapa.set_xticks(np.arange(-0.5, self.colunas, 1), minor=True)
        self.ax_mapa.set_yticks(np.arange(-0.5, self.linhas, 1), minor=True)
        self.ax_mapa.grid(which='minor', color='white', linewidth=0.8, alpha=0.5)
        self.ax_mapa.set_xticks(range(self.colunas))
        self.ax_mapa.set_yticks(range(self.linhas))
        self.ax_mapa.tick_params(labelsize=7)

        # Trilhas de cada robô, na cor dele
        for robo in self.robos:
            for seg in robo.segmentos_ida + robo.segmentos_volta:
                if len(seg) > 1:
                    ys, xs = zip(*seg)
                    self.ax_mapa.plot(xs, ys, color=robo.cor, linewidth=1.9,
                                      alpha=0.75, zorder=3)

        # Base
        self.ax_mapa.scatter(self.base[1], self.base[0], s=260, c='#0D47A1',
                             marker='s', edgecolors='white', zorder=5)
        self.ax_mapa.text(self.base[1], self.base[0], 'A', color='white', ha='center',
                          va='center', fontweight='bold', fontsize=9, zorder=6)

        # Robôs
        for robo in self.robos:
            if not robo.alvos_iniciais:
                continue
            self.ax_mapa.scatter(robo.posicao_atual[1], robo.posicao_atual[0], s=330,
                                 c=robo.cor, marker='o', edgecolors='yellow',
                                 linewidth=2.2, zorder=7)
            self.ax_mapa.text(robo.posicao_atual[1], robo.posicao_atual[0],
                              robo.identificador, color='yellow', ha='center',
                              va='center', fontweight='bold', fontsize=7, zorder=8)

        tratados = sum(len(r.alvos_iniciais) - len(r.alvos_pendentes) for r in self.robos)
        self.ax_mapa.set_title(
            f"Frota de {len(self.robos)} robôs — ciclo {self.ciclos}  "
            f"({tratados}/{len(self.alvos_iniciais)} alvos)",
            fontsize=11, fontweight='bold')

        legendas = [mpatches.Patch(color=cores[k], label=rotulo) for k, rotulo in
                    [(0, 'Livre'), (1, 'Obstáculo'), (2, 'Plantas'),
                     (3, 'Alvo'), (4, 'Pulverizado'), (5, 'Preservado')]]
        self.ax_mapa.legend(handles=legendas, loc='upper center',
                            bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=8)

        # --- Painel: uma faixa por robô ---
        self.ax_painel.axis('off')
        self.ax_painel.set_xlim(0, 10)
        self.ax_painel.set_ylim(0, 10)
        self.ax_painel.set_title("Telemetria da Frota", fontsize=11, fontweight='bold')

        topo = 9.4
        altura_faixa = 1.55
        for robo in self.robos:
            y = topo - altura_faixa * self.robos.index(robo)
            if y < 2.6:
                break
            self.ax_painel.add_patch(mpatches.Rectangle(
                (0.25, y - 1.35), 9.5, 1.3, facecolor='#F5F7FA',
                edgecolor=robo.cor, linewidth=1.8))
            tratados_r = len(robo.alvos_iniciais) - len(robo.alvos_pendentes)
            self.ax_painel.text(0.5, y - 0.22,
                                f"{robo.identificador}  {robo.nome_estado}",
                                fontsize=8.5, fontweight='bold', color=robo.cor,
                                va='center', family='monospace')
            self.ax_painel.text(0.5, y - 0.62,
                                f"alvos {tratados_r}/{len(robo.alvos_iniciais)}  "
                                f"recargas {robo.recargas}  "
                                f"dist {robo.distancia_ida + robo.distancia_volta}",
                                fontsize=7.5, va='center', family='monospace')
            # Barra de bateria
            cor_bat = ('#2E7D32' if robo.bateria_atual > 50 else
                       '#F9A825' if robo.bateria_atual > 20 else '#C62828')
            self.ax_painel.add_patch(mpatches.Rectangle((0.5, y - 1.18), 6.2, 0.33,
                                                        facecolor='#E0E0E0', edgecolor='black'))
            self.ax_painel.add_patch(mpatches.Rectangle(
                (0.5, y - 1.18), 6.2 * (robo.bateria_atual / BATERIA_MAXIMA), 0.33,
                facecolor=cor_bat))
            self.ax_painel.text(3.6, y - 1.015, f"{robo.bateria_atual:.0f}%", fontsize=7,
                                ha='center', va='center', fontweight='bold')
            cheio = robo.litros_tanque >= CAPACIDADE_TANQUE_L - 0.01
            self.ax_painel.text(7.1, y - 1.015,
                                f"tanque {'cheio' if cheio else 'vazio'}",
                                fontsize=7, va='center', family='monospace',
                                color='#1565C0' if cheio else '#B71C1C')

        texto_logs = "LOG DA FROTA:\n" + "\n".join(self.logs)
        self.ax_painel.text(0.3, 2.4, texto_logs, va='top', ha='left', fontsize=7.5,
                            family='monospace',
                            bbox=dict(boxstyle='round,pad=0.45', facecolor='#FFFDE7',
                                      edgecolor='#FBC02D'))

        plt.tight_layout()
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

    def capturar_quadro(self):
        if not self.gravando or len(self.quadros) >= self.max_quadros:
            return
        self.fig.canvas.draw()
        largura, altura = self.fig.canvas.get_width_height()
        buffer = np.frombuffer(self.fig.canvas.buffer_rgba(), dtype=np.uint8)
        self.quadros.append(buffer.reshape(altura, largura, 4)[:, :, :3].copy())

    def exportar_animacao(self, nome_base="missao_frota", fps=8, escala_gif=0.5):
        RoboAgricolaAutonomo.exportar_animacao(self, nome_base, fps, escala_gif)

    # --- Relatório ---
    def relatorio_final(self):
        print("\n" + "=" * 78)
        print("RELATÓRIO FINAL DA FROTA")
        print("=" * 78)
        print(f"Robôs na frota          : {len(self.robos)}")
        print(f"Divisão dos alvos       : {self.metodo_divisao}")
        print(f"Ciclos até terminar     : {self.ciclos}  (tempo da missão = robô mais lento)")
        print("-" * 78)
        print(f"  {'ROBÔ':<7}{'ALVOS':<9}{'DIST.':<8}{'RECARGAS':<11}{'PULVER.':<10}"
              f"{'ESPERAS':<10}{'STATUS'}")
        total_dist = total_pulv = total_rec = total_esp = 0
        for robo in self.robos:
            dist = robo.distancia_ida + robo.distancia_volta
            tratados = len(robo.alvos_iniciais) - len(robo.alvos_pendentes)
            total_dist += dist
            total_pulv += robo.total_pulverizacoes
            total_rec += robo.recargas
            total_esp += robo.ciclos_esperando
            print(f"  {robo.identificador:<7}{f'{tratados}/{len(robo.alvos_iniciais)}':<9}"
                  f"{dist:<8}{robo.recargas:<11}{robo.total_pulverizacoes:<10}"
                  f"{robo.ciclos_esperando:<10}{robo.nome_estado}")
        print("-" * 78)
        print(f"Distância somada        : {total_dist} blocos")
        print(f"Pulverizações           : {total_pulv}   |   Recargas: {total_rec}")
        print(f"Esperas por colisão     : {total_esp} ciclos")

        # Comparação com um robô só fazendo tudo
        distancias = [r.distancia_ida + r.distancia_volta for r in self.robos if r.alvos_iniciais]
        if distancias:
            print(f"Rota mais longa         : {max(distancias)} blocos "
                  f"(este é o que define o tempo total)")
            print(f"Desequilíbrio           : {max(distancias) - min(distancias)} blocos "
                  f"entre o robô mais e o menos carregado")
        print("=" * 78)


# ==============================================================================
# EXECUÇÃO
# ==============================================================================
if __name__ == "__main__":
    # ------------------------- PAINEL DE CONFIGURAÇÃO -------------------------
    CAMINHO_IMAGEM = "lavoura_exemplo_1.png"
    TAMANHO_GRID = 12            # um pouco maior: mais espaço para a frota
    N_PONTOS_INSPECAO = 8        # mais alvos, para a divisão fazer diferença
    N_ROBOS = 3
    # Como repartir os alvos entre os robôs:
    #   "cpsat"  -> OR-Tools CP-SAT, equilibra a carga (padrão, mais rápido)
    #   "vrp"    -> OR-Tools roteamento, minimiza a distância somada
    #   "guloso" -> sem OR-Tools, bin packing simples
    ESTRATEGIA = "cpsat"
    GRAVAR_ANIMACAO = False
    # --------------------------------------------------------------------------

    X_treino, y_treino = carregar_dados_treinamento()

    mapa, base, alvos, leituras, grupos = imagem_para_grid(
        CAMINHO_IMAGEM, tamanho_grid=TAMANHO_GRID,
        n_pontos_inspecao=N_PONTOS_INSPECAO, mostrar_comparacao=True
    )

    frota = FrotaAgricola(
        grid=mapa, base=base, alvos=alvos,
        X_treino=X_treino, y_treino=y_treino,
        leituras_sensores=leituras, grupos_alvo=grupos,
        n_robos=N_ROBOS, estrategia=ESTRATEGIA
    )
    frota.gravando = GRAVAR_ANIMACAO

    print(f"\nDivisão dos alvos ({frota.metodo_divisao}):")
    for robo in frota.robos:
        print(f"  {robo.identificador}: {robo.alvos_iniciais or '(sem alvos)'}")
    print()

    frota.operar()

    if GRAVAR_ANIMACAO:
        frota.exportar_animacao(nome_base="missao_frota", fps=8)
