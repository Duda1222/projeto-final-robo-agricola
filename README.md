# Robô Agrícola Autônomo — *spot spraying* com IA

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Duda1222/projeto-final-robo-agricola/blob/main/robo_agricola_colab.ipynb)

Simulação de um robô agrícola que percorre uma lavoura, decide por conta própria
quais plantas tratar e volta à base gerenciando a própria energia. O mapa não é
digitado à mão: ele é extraído de uma imagem aérea da lavoura.

Projeto final da disciplina de **Tópicos** — Bacharelado em Ciência
da Computação, Instituto de Ciências Exatas e Tecnológicas, **Universidade Federal
de Jataí (UFJ)**.

![Painel de telemetria em tempo real](docs/painel-telemetria.png)

---

## A ideia

Pulverizar a lavoura inteira desperdiça defensivo e dinheiro. *Spot spraying* é
aplicar só onde há praga. Para isso o robô precisa de quatro competências que o
projeto reúne:

| Competência | Como foi resolvido |
|---|---|
| Enxergar a lavoura | Segmentação da imagem em RGB + superpixels (SLIC) |
| Decidir o que é praga | Random Forest, com a decisão explicada por SHAP |
| Chegar lá sem bater | A\* com custo de terreno |
| Não ficar sem bateria | Física de peso/consumo + estado de Recarga |

## Arquitetura — os 4 blocos

```
Bloco 1  Dados e ML          Pandas + scikit-learn. Dataset de sensores e treino do modelo.
Bloco 2  Máquina de Estados  Padrão State (POO). Controla o ciclo da missão sem if/else gigante.
Bloco 3  Contexto e Física   Classe do robô: bateria, peso, A*, planejamento e telemetria.
Bloco 4  Visão e Execução    Imagem -> matriz. Detecta alvos, posiciona a base, roda a missão.
```

O isolamento é real: mexer na IA do Bloco 1 não quebra a física do Bloco 3.

### Máquina de estados

```
SelecionandoAlvo ──> IndoParaAlvo ──> AnalisandoPlanta ──┬─ praga ──> Pulverizando ──┐
      ▲                                                  │                            │
      │                                                  └─ saudável ─────────────────┤
      │                                                                               │
      └──────────────── Recarregando <── RetornandoBase <───────────────────────────┘

FalhaCritica: alcançável de qualquer estado (bateria esgotada ou sem rota)
```

`SelecionandoAlvo` e `Recarregando` são os dois estados que tornam a missão
multi-alvo possível. Todos herdam da interface abstrata `EstadoMissao(ABC)`, e o
laço principal é só polimorfismo:

```python
self.estado_atual.executar(self)
```

## Física da energia

O consumo por bloco depende do peso transportado:

```python
consumo = 1.5 + (litros_no_tanque * 0.05)   # % de bateria por bloco
```

| Situação | Tanque | Peso | Consumo |
|---|---|---|---|
| Indo ao alvo | 20 L | 50 kg | 2,50 %/bloco |
| Voltando após pulverizar | 0 L | 30 kg | 1,50 %/bloco |

Acionar a bomba custa 15 % de bateria instantâneos. Como uma pulverização esvazia
o tanque, um segundo foco de praga **obriga** o robô a voltar e reabastecer — é
isso que torna o estado de Recarga estrutural, e não decorativo.

Antes de sair, o robô orça o **pior dos dois desfechos** que a IA pode dar:

- IA diz *saudável* → não paga a bomba, mas volta pesado (caro por bloco)
- IA diz *praga* → paga a bomba, mas volta leve

Só parte se o pior caso couber na bateria, com margem de segurança. Se não couber,
vai recarregar antes.

## Visão computacional

A imagem vira matriz em duas resoluções: a cor média de cada célula define o
terreno, e a textura fina de cada célula revela obstáculos pequenos.

![Imagem de entrada e grid interpretado](docs/visao-computacional.png)

| Cor na imagem | Valor | Significado | Custo no A\* |
|---|---|---|---|
| Bege | 0 | Carreador livre | 1 |
| Cinza / azul escuro | 1 | Pedra, muro, lago | intransponível |
| Verde | 2 | Cultura | 3 (penalidade, evita amassar) |
| Vermelho / laranja | 3 | Foco suspeito | 1 |

Detalhes que valem citar:

- **A ordem dos testes importa.** Vegetação é testada *antes* de "escuro =
  obstáculo". Sem isso, uma lavoura fotografada com pouca luz vira um mapa
  inteiro de pedra.
- **Limiar adaptativo.** O corte de escuridão acompanha o brilho médio da foto,
  em vez de um número fixo.
- **Manchas viram um alvo só.** Uma mancha vermelha de 9 células é agrupada por
  BFS e tratada como um foco único — não como 9 pulverizações.
- **A base é posicionada por cobertura.** Cada célula livre candidata é avaliada
  com o próprio A\*: só é aprovada se *todo* alvo couber em uma carga de bateria.

### Sensores derivados da imagem

A leitura que alimenta o Random Forest sai dos pixels do próprio alvo, pelo índice
**ExG** (*Excess Green*), métrica usada em agricultura de precisão:

```
ExG = 2g - r - b          (r, g, b normalizados pela soma dos canais)
```

Vegetação densa e sadia fica perto de 0,30; solo exposto perto de 0,10; manchas
avermelhadas ficam negativas. Daí saem as três features: intensidade de verde,
área foliar e altura.

## Só pulveriza com certeza

O robô só gasta defensivo quando o Random Forest **confirma** a praga com pelo
menos 70 % de probabilidade (`LIMIAR_CONFIANCA_PRAGA`). Isso cria três desfechos:

| IA diz | Confiança | Ação |
|---|---|---|
| Praga | ≥ 70 % | Pulveriza (gasta 20 L e 15 % de bateria) |
| Praga | 50–70 % | **Suspeita**: registra e preserva, sem acionar a bomba |
| Saudável | — | Preserva |

Para ver a suspeita na prática: `lavoura_exemplo_2.png`, grade 8×8, 4 pontos de
inspeção — dois alvos ficam em 57 % e 52 %.

## Explicabilidade (SHAP)

O painel mostra, a cada diagnóstico, *por que* o modelo decidiu aquilo. Exemplo
real de um alvo classificado como saudável com apenas 75 % de confiança:

```
area_foliar_cm2    -0.21  -> PRESERVAR
altura_cm          -0.15  -> PRESERVAR
intensidade_verde  +0.08  -> PRAGA
base 0.52 + contribuições = P(praga) 0.25
```

Folha grande e planta alta disseram "cultura sadia", mas o verde claro demais
puxou para o outro lado — e é exatamente isso que derrubou a confiança.

A contribuição é sempre medida **na direção da classe praga**, nunca na direção da
classe prevista. Assim o sinal tem significado fixo no painel: positivo sempre
empurra para pulverizar, negativo sempre para preservar.

## Como rodar

### Google Colab

O jeito mais fácil: abra o notebook
[`robo_agricola_colab.ipynb`](https://colab.research.google.com/github/Duda1222/projeto-final-robo-agricola/blob/main/robo_agricola_colab.ipynb)
e clique em **▶**. A única célula baixa o projeto e abre a interface interativa
dentro do próprio notebook. Lá não há servidor: a página chama as funções Python
do notebook pelo kernel do Colab, então ajustes, frota, editor e envio de foto
funcionam ao vivo.

Se preferir montar à mão, cole os blocos 1 a 4 em células e execute. O botão de
upload da imagem aparece sozinho. As bibliotecas opcionais:

```python
!pip install shap scikit-image
```

### Local (VS Code / PyCharm)

```bash
pip install -r requirements.txt
python robo_agricola.py
```

Deixe `lavoura_exemplo_1.png` na mesma pasta. O painel de configuração fica no final do
arquivo:

```python
USAR_IMAGEM = True            # False usa o mapa 10x10 digitado à mão
CAMINHO_IMAGEM_LOCAL = "lavoura_exemplo_1.png"
TAMANHO_GRID = 10             # 14 ou 16 revelam mais detalhes do terreno
N_PONTOS_INSPECAO = 4         # alvos extras escolhidos pelo índice de vigor
CENARIO_TESTE = "AUTO"        # "AUTO" | "PRAGA" | "SAUDAVEL"
```

`VELOCIDADE_ANIMACAO`, no topo do arquivo, controla o ritmo: `0.3` para apresentar
rápido, `0` para rodar sem pausas.

### Interface web interativa

```bash
python robo_agricola_web.py          # abre http://127.0.0.1:8765
```

Roda a mesma simulação do `robo_agricola.py` (que não é alterado), mas numa
página que **narra a missão em linguagem simples** ("Indo até o ponto suspeito",
"A IA concluiu: é praga"…), com um mapa limpo, os medidores de bateria e tanque,
e um cartão que mostra o que a IA decidiu e quais sensores pesaram (SHAP). No
fim aparece o resultado: pontos atendidos, pulverizações, recargas e defensivo
poupado.

A missão é calculada em ~2 s e já sai tocando, no mesmo ritmo do projeto
original. Dá para pausar, andar passo a passo, arrastar a linha do tempo e mudar
a velocidade. Escolha a lavoura no topo (ou envie uma foto sua, inclusive
arrastando o arquivo); em **Ajustes** ficam a resolução do mapa, os pontos extras
de inspeção, o cenário da IA e o OR-Tools, e qualquer mudança recalcula na hora.
O botão "Foto aérea" mostra o robô andando sobre a imagem original.

Três recursos mostram os algoritmos funcionando:

- **Frota (Robôs: 1 a 4)** — roda a `FrotaAgricola` do `robo_agricola_frota.py`: os
  pontos são divididos pelo CP-SAT (ou guloso/VRP, em Ajustes), cada robô aparece
  com sua cor e o resultado mostra os ciclos até o último robô voltar.
- **A\* pensando** — no começo de cada trajeto o mapa anima as células que o A\*
  examinou, na ordem em que as visitou, e acende a rota escolhida. Um cartão soma
  quantas células o A\* examinou e quantas o Dijkstra (mesma busca, sem heurística)
  examinaria. A busca animada é uma cópia instrumentada do `calcular_rota_astar_grid`
  com os mesmos custos e desempate; ela devolve a mesma rota do original (conferido
  em 1.050 rotas sorteadas).
- **Editar lavoura** — pinte pedras, focos de praga, lavoura ou caminho e mude a
  base com o mouse; a missão recalcula na hora. As manchas pintadas são agrupadas
  pelo mesmo BFS do projeto (`_agrupar_clusters`), e os pontos que já existiam
  mantêm a leitura de sensores tirada da foto.

Atalhos: `Espaço` reproduz/pausa, `←` `→` andam um passo (com `Shift`, dez) e
`Home` `End` vão ao início e ao fim. O servidor escuta só em `127.0.0.1` e usa
apenas a biblioteca padrão para HTTP; `--porta` muda a porta e `--sem-navegador`
não abre o navegador sozinho.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `robo_agricola.py` | Projeto inteiro, os 4 blocos — **comece por aqui** |
| `robo_agricola_frota.py` | Extensão: vários robôs cooperando na mesma lavoura |
| `robo_agricola_web.py` | Versão interativa: servidor local e modo Colab (não muda a simulação) |
| `web/pagina_da_simulacao.html` | A página da versão interativa (mapa, narração, editor) |
| `robo_agricola_colab.ipynb` | Notebook de uma célula que abre a versão interativa no Colab |
| `lavoura_exemplo_1.png`, `lavoura_exemplo_2.png` | Imagens de exemplo |
| `docs/` | Imagens usadas neste README |

## Resultados

Missões completas nas duas lavouras de teste, grid 10×10:

| | lavoura_1 | lavoura_2 |
|---|---|---|
| Alvos detectados e atendidos | 5 / 5 | 5 / 5 |
| Recargas na base | 1 | 2 |
| Pulverizações | 2 | 3 |
| Defensivo economizado | 60 L | 40 L |

A economia vem dos alvos que a IA classificou como saudáveis: cada um poupa 20 L
de defensivo e os 15 % de bateria que a bomba consumiria.

## Dependências opcionais

Ambas degradam com elegância — sem elas o projeto roda igual, só sem o recurso:

- **`shap`** — sem ela, o painel avisa e segue sem a explicação.
- **`scikit-image`** — sem ela, a segmentação cai para cor média apenas. O efeito
  é concreto: na `lavoura_1`, duas pedras pequenas somem do mapa, as células
  ficam mais escuras, o índice de vigor cai e o robô acaba escolhendo justamente
  essas células como pontos de inspeção — ou seja, gasta bateria para ir
  fotografar pedra. Com SLIC elas viram obstáculo e saem da lista de alvos.

## Limite conhecido

Em um grid 10×10 cada célula cobre cerca de 1 % da foto. Carreadores estreitos e
pedras pequenas desaparecem na média dos pixels — o SLIC recupera parte disso,
mas não tudo. Aumentar `TAMANHO_GRID` para 14, 16 ou 20 melhora a fidelidade do
mapa, ao custo de rotas mais longas e mais recargas.

## Frota de múltiplos robôs

`robo_agricola_frota.py` põe vários robôs na mesma lavoura, compartilhando o mapa.

![Telemetria da frota](docs/painel-frota.png)

```bash
python robo_agricola_frota.py
```

Três problemas novos aparecem:

**Quem atende o quê.** A missão só acaba quando o *último* robô volta, então o
objetivo não é somar menos distância — é equilibrar a carga. Como o tanque tem
uma dose e toda pulverização obriga a voltar à base, atender um alvo custa
cerca de `2 × d(base, alvo)` seja qual for a ordem. Isso é escalonamento, não
roteamento, e quem resolve é o **CP-SAT** do OR-Tools:

```
minimizar  C
sujeito a  cada alvo vai para exatamente um robô
           carga[robô] ≤ C   para todo robô
```

**Execução intercalada.** Como a navegação do Bloco 3 foi quebrada em passos
atômicos, a frota só chama um passo de cada robô por ciclo. Sem threads, sem
async, determinístico e fácil de depurar.

**Não trombar.** Quem chega depois espera. A base é exceção (é estação com
várias vagas, senão dois robôs voltando para recarregar travariam na entrada),
e depois de 4 ciclos cedendo passagem o robô avança assim mesmo — válvula
contra travamento mútuo em corredor estreito.

### Comparação das três estratégias de divisão

Grid 14×14, 13 alvos, 3 robôs. O que importa é a coluna de ciclos:

| Estratégia | Ciclos até terminar | Distância somada |
|---|---|---|
| OR-Tools CP-SAT (padrão) | **96** | 170 |
| Guloso equilibrado | 109 | 190 |
| OR-Tools VRP (roteamento) | 129 | **162** |

O VRP faz a menor distância somada e mesmo assim é o mais lento: para encurtar
os tours ele concentra alvos em poucos robôs. Com 3 e com 4 robôs ele devolveu
o mesmo resultado — o quarto robô nem saiu da base. Troque em `ESTRATEGIA`,
no fim do arquivo, para reproduzir.

## Por que o OR-Tools *não* ordena os alvos do robô único

Vale registrar porque é contraintuitivo. O TSP minimiza o menor **tour
contínuo** passando por todos os alvos. Mas este robô não faz tour: o tanque
tem uma dose, então toda pulverização o manda de volta à base. Medido:

| | Tour planejado | Missão real |
|---|---|---|
| lavoura_1 — guloso | 36 | **42** |
| lavoura_1 — OR-Tools | **34** | 52 (+24%) |
| lavoura_2 — guloso | 32 | **60** |
| lavoura_2 — OR-Tools | 32 | 74 (+23%) |

O tour do OR-Tools é igual ou menor nos dois casos, e a missão é pior nos dois.
Por isso `USAR_ORTOOLS` vem como `False` no robô único — e por isso a frota usa
CP-SAT, e não o solver de roteamento.

## Exportar a simulação

Ligue `GRAVAR_ANIMACAO = True` no painel de configuração. Os quadros são
capturados durante a própria missão, então o vídeo mostra exatamente o que
rodou — sem reexecutar nada com `FuncAnimation`.

![Missão do robô único](docs/missao-robo-unico.gif)

Saem dois arquivos: um GIF (via `PillowWriter`, que já vem com o matplotlib) e
um MP4 (via `imageio`, se instalado). O GIF sai reduzido a 50% porque em
tamanho cheio passa de 4 MB; o MP4 sai em resolução integral e ainda assim é
menor — mesma missão, GIF 2,7 MB contra MP4 0,8 MB.

## Possíveis próximos passos

- Replanejar a divisão da frota em tempo real quando um robô falha, em vez de
  fixá-la no início.
- Reserva de bloco com antecedência (as colisões hoje são resolvidas na hora).
- Treinar o modelo com fotos reais de drone em vez do dataset sintético.
