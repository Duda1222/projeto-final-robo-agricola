# Robô Agrícola Autônomo — *spot spraying* com IA

Simulação de um robô agrícola que percorre uma lavoura, decide por conta própria
quais plantas tratar e volta à base gerenciando a própria energia. O mapa não é
digitado à mão: ele é extraído de uma imagem aérea da lavoura.

Projeto final da disciplina de **Inteligência Artificial** — Bacharelado em Ciência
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

Cole os blocos 1 a 4 em células e execute. O botão de upload da imagem aparece
sozinho. As bibliotecas opcionais:

```python
!pip install shap scikit-image
```

### Local (VS Code / PyCharm)

```bash
pip install -r requirements.txt
python codigo_completo.py
```

Deixe `lavoura_1.png` na mesma pasta. O painel de configuração fica no final do
arquivo:

```python
USAR_IMAGEM = True            # False usa o mapa 10x10 digitado à mão
CAMINHO_IMAGEM_LOCAL = "lavoura_1.png"
TAMANHO_GRID = 10             # 14 ou 16 revelam mais detalhes do terreno
N_PONTOS_INSPECAO = 4         # alvos extras escolhidos pelo índice de vigor
CENARIO_TESTE = "AUTO"        # "AUTO" | "PRAGA" | "SAUDAVEL"
```

`VELOCIDADE_ANIMACAO`, no topo do arquivo, controla o ritmo: `0.3` para apresentar
rápido, `0` para rodar sem pausas.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `codigo_completo.py` | Projeto inteiro, os 4 blocos |
| `bloco_4_com_importacao_de_imagem.py` | Bloco 4 isolado, para substituir no arquivo principal |
| `lavoura_1.png`, `lavoura_2.png` | Imagens de exemplo |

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

## Possíveis próximos passos

- **OR-Tools** para a ordem dos alvos. A heurística atual é vizinho mais próximo.
  Medido neste projeto: com 5 alvos o guloso já acerta o ótimo; com 9 ou mais, o
  solver economiza de 8 % a 22 % da distância.
- Exportar a simulação em GIF/MP4 (`PillowWriter` do matplotlib).
- Múltiplos robôs cooperando na mesma lavoura.
