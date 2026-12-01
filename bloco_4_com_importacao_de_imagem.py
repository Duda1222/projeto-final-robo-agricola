# ==============================================================================
# BLOCO 4 (SUBSTITUTO) — VISÃO COMPUTACIONAL + EXECUÇÃO DA MISSÃO
# ------------------------------------------------------------------------------
# COMO USAR:
#   Este arquivo é o Bloco 4 isolado. Para usá-lo, apague o Bloco 4 do
#   "codigo_completo.py" (tudo a partir do comentário "# BLOCO 4: ...") e cole
#   este conteúdo no lugar.
#
#   No Google Colab: cole numa célula, depois das células dos Blocos 1, 2 e 3.
#   Ao rodar, aparece o botão de upload da imagem.
#   No VS Code / PyCharm: deixe a imagem na mesma pasta do .py e ajuste
#   CAMINHO_IMAGEM_LOCAL no painel de configuração no final do arquivo.
#
# BIBLIOTECA OPCIONAL USADA AQUI:
#   scikit-image (pip install scikit-image) — segmentação SLIC em superpixels,
#   que encontra pedras e muros pequenos demais para aparecer na média de cor
#   do grid. Sem ela o código roda igual, só com a segmentação por cor média.
#
# DEPENDE DO BLOCO 3 (precisa estar carregado antes):
#   calcular_rota_astar_grid, consumo_por_bloco_para, estimar_custo_viagem,
#   RoboAgricolaAutonomo, BATERIA_MAXIMA, CAPACIDADE_TANQUE_L, MARGEM_SEGURANCA
# DEPENDE DO BLOCO 1:
#   carregar_dados_treinamento, EM_NOTEBOOK, VELOCIDADE_ANIMACAO,
#   np, plt, time, deque
# ==============================================================================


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


def obter_caminho_imagem(caminho_local_padrao="lavoura_1.png"):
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
if __name__ == "__main__":
    # ------------------------- PAINEL DE CONFIGURAÇÃO -------------------------
    USAR_IMAGEM = True                      # True = visão computacional | False = mapa manual
    CAMINHO_IMAGEM_LOCAL = "lavoura_1.png"  # Usado apenas se rodar fora do Colab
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
