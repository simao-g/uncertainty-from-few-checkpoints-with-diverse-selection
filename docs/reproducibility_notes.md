# Notas de Reprodutibilidade — Baseline SPTD/NNTD (CIFAR-10)

Documentação dos problemas encontrados ao tentar reproduzir o baseline do
código público associado ao paper *Selective Prediction via Training
Dynamics* (Rabanser et al., TMLR 2025), e das correções aplicadas.
Relevante para a secção de "Empirical study — experimental setup" do
Checkpoint 2 / relatório final.

---

## Resumo

O código disponibilizado pelos autores (repositório associado ao paper)
continha três problemas que impediram a reprodução direta do baseline em
CIFAR-10 com o método NNTD (a implementação do SPTD). Todos foram
identificados e corrigidos antes de se obter um treino válido.

Comando final usado, depois de todas as correções:

```bash
python main.py --sc-method nntd --epochs 100 --dataset cifar10 \
  --gpu-id 0 --seed 42 --lr 0.01 --weight-decay 0.0001
```

Resultado obtido (época 99/100):
- `test/accuracy`: **0.8975**
- `train_accuracy`: 0.9976
- `val/accuracy`: 0.887
- Accuracy/coverage trade-off coerente (ex: erro de 1.8% a 74% coverage,
  subindo gradualmente até 10.4% de erro a 100% coverage)

Valor de referência do paper (Tabela 1, CIFAR-10, 100% coverage): 92.9%.
A diferença (≈3 pp) é razoável e consistente com o uso de menos épocas
efetivas / possível diferença de hardware face ao setup original dos
autores (paper usa 200 épocas; aqui usámos 100 por restrições de tempo/
custo computacional).

---

## Problema 1 — Hiperparâmetros por defeito incorretos

**Sintoma:** com os defaults do `argparse` (`--lr 0.1`, `--weight-decay
5e-4`), o treino é estável nas primeiras épocas (ex: 62% accuracy às 3
épocas) mas diverge mais tarde, com a loss a tornar-se `NaN` e a accuracy
a colapsar para ~10% (nível de "chute aleatório" em CIFAR-10, 10 classes).

**Causa:** os defaults do código (`lr=0.1`, `weight_decay=5e-4`) não
correspondem aos hiperparâmetros reportados no texto do paper (Secção 4.1,
"Datasets & Training"):

> *"...using the SGD optimizer with an initial learning rate of 10⁻²,
> momentum 0.9, and weight decay 10⁻⁴..."*

Ou seja, o paper usa `lr=0.01` e `weight_decay=0.0001` — 10x e 5x mais
baixos, respetivamente, do que os defaults do código público.

**Correção:** passar explicitamente os hiperparâmetros corretos via linha
de comando:
```bash
--lr 0.01 --weight-decay 0.0001
```
(`schedule_interval=25` e `schedule_gamma=0.5`, também defaults do código,
já batiam certo com o paper e não precisaram de alteração.)

---

## Problema 2 — Instabilidade numérica no termo de regularização de entropia

**Sintoma:** mesmo isolado (testado momentaneamente com
`--beta-entropy 0.0` antes de se perceber a causa raiz), o treino
continuava a divergir para `NaN` logo nas primeiras épocas.

**Causa:** em `main.py`, dentro de `train()`:
```python
output = F.softmax(output, dim=1)
entropy = -torch.sum(output * torch.log(output), dim=1)
ent_reg = args.beta_entropy * torch.sum(entropy)
```
Se alguma probabilidade do softmax chegar a exatamente `0.0` (underflow
numérico, comum com ResNet-18 em classificação), `torch.log(0) = -inf`, e
`0 * -inf = NaN` em aritmética de vírgula flutuante (em vez do valor
matematicamente correto, que seria 0). Como `NaN * 0 = NaN`, mesmo pôr
`beta_entropy = 0.0` não resolve — o `NaN` já está "dentro" do `entropy`
antes dessa multiplicação.

**Correção:** adicionar um epsilon de estabilização dentro do `log`, em
`main.py`:
```python
# antes
entropy = -torch.sum(output * torch.log(output), dim=1)
# depois
entropy = -torch.sum(output * torch.log(output + 1e-12), dim=1)
```
Esta é a forma padrão de estabilizar numericamente o cálculo de entropia;
o impacto no valor numérico é desprezável, mas evita o caso degenerado
`log(0)`.

---

## Problema 3 — `preds_val` não podia ser concatenado (bug de shape)

**Sintoma:**
```
IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)
```
na linha `preds_val = torch.cat(preds_val, dim=1)` em `main.py`.

**Causa:** assimetria na forma como `preds_te` e `preds_val` são
recolhidos durante o treino:
- `preds_te` é avaliado **várias vezes por época** (a cada
  `batch_checkpoint_freq` batches, dentro do loop de batches em
  `train()`), e as previsões de cada avaliação são empilhadas com
  `torch.stack(test_preds, dim=1)` — criando corretamente uma nova
  dimensão de "checkpoint".
- `preds_val` é avaliado **só uma vez por época** (fora do loop de
  batches), através da função `test()`, que devolve as previsões já
  achatadas para 1D (`predictions.cat(...).flatten()`).

No fim do treino, `preds_val` é portanto uma lista de tensores **1D**
(um por época), e `torch.cat(preds_val, dim=1)` falha porque tenta
concatenar ao longo de uma dimensão que não existe em tensores 1D.

**Correção:** em `main.py`, trocar `cat` por `stack` nessa linha:
```python
# antes
preds_val = torch.cat(preds_val, dim=1)
# depois
preds_val = torch.stack(preds_val, dim=1)
```

**Consequência a ter em conta:** depois desta correção, `preds_te` e
`preds_val` passam a ter **granularidades de checkpoint diferentes**:
`preds_te` tem um checkpoint a cada `batch_checkpoint_freq` batches
(bastantes por época), enquanto `preds_val` tem apenas um checkpoint por
época. Isto é relevante para qualquer análise que precise de "alinhar"
checkpoints entre val e test (ex: selecionar checkpoints no val e aplicar
a mesma seleção no test) — nesses casos, usar a posição *relativa* no
treino (fração `t/T` ∈ [0,1]) em vez de índices absolutos, mapeando essa
fração para o índice mais próximo em cada tensor separadamente.

---

## Problema 4 — Reaproveitamento indevido de resultados de runs anteriores

**Sintoma:** depois de corrigidos os Problemas 1–3, uma nova run de 100
épocas (já com os hiperparâmetros corretos) terminou em segundos, sem
nenhum `NaN` no log, mas ainda assim com `test/accuracy ≈ 0.10` — como se
o treino nunca tivesse corrido de verdade.

**Causa:** em `main.py`:
```python
final_checkpoint_path = f"{args.results_path}model_epoch{args.epochs}_run{r}.pt"
...
if not os.path.exists(final_checkpoint_path):
    # treina do zero
    ...
else:
    print("Prior model found.")
    checkpoint = torch.load(final_checkpoint_path)
    ...  # carrega modelo e previsões já existentes, SEM treinar
```
O caminho de resultados (`args.results_path`) depende apenas de
`dataset`, `sc_method`, `seed` e `epsilon` — **não** depende de `epochs`,
`lr` ou `weight_decay`. Como uma tentativa anterior (com os
hiperparâmetros errados do Problema 1) já tinha gerado um
`model_epoch100_run0.pt` corrompido (treino que divergiu para `NaN`)
nessa mesma pasta, o código, ao ver que esse ficheiro já existia, **saltou
o treino por completo** e limitou-se a recarregar o modelo e as previsões
já corrompidos da tentativa anterior.

**Correção:** apagar manualmente os ficheiros de resultados "contaminados"
de tentativas anteriores com a mesma configuração de
`dataset`/`sc_method`/`seed`/`epsilon` antes de relançar:
```bash
rm results/cifar10_nntd_seed42_epsiloninf/model_epoch{N}_run0.pt
rm results/cifar10_nntd_seed42_epsiloninf/preds_te_epoch{N}_run0.pt
rm results/cifar10_nntd_seed42_epsiloninf/preds_val_epoch{N}_run0.pt
```
onde `{N}` é o número de épocas da run a repetir.

**Nota preventiva:** antes de relançar qualquer run depois de uma
correção, confirmar que não existe já um `model_epoch{N}_run0.pt` para o
`N` pretendido na pasta de resultados correspondente, com:
```bash
ls -la results/{identifier}/model_epoch*
```

---

## Problema 5 — Conjunto de validação avaliado com *data augmentation* (encontrado depois do baseline)

**Sintoma:** ao escolher hiperparâmetros na validação (tarefa 1.4 em
`docs/next_steps.md`), as escolhas não se transferiam para o teste. Por
exemplo, a validação escolhia `warmup_frac = 0.40` para a seleção diversa,
que no teste é claramente pior do que 0.10. No fim do treino, quando o
modelo já quase não muda, as previsões de validação mudavam de uma época
para a seguinte 3–4 vezes mais do que as de teste (épocas 75–99: 9,2% dos
pontos por época na validação, contra 2,8% no teste), e a accuracy de
validação (0,887) ficava abaixo da de teste (0,897).

**Causa:** em `utils/datasets_utils.py`, o conjunto de validação era
construído com a mesma transformação do treino:
```python
val_set = CIFAR10(..., transform=train_transform if not args.dp else test_transform)
```
O `train_transform` inclui `RandomCrop(32, padding=4)` e
`RandomHorizontalFlip()`. Por isso, em cada época, cada imagem de validação
era vista com um recorte e um flip aleatórios diferentes, e as discordâncias
`a_t` na validação misturam a dinâmica de treino com ruído da
*augmentation*. O conjunto de teste usa `test_transform` (sem
*augmentation*) e não tem este problema. O mesmo padrão existia em todos os
datasets (MNIST, FashionMNIST, ImageNet, CIFAR-10, CIFAR-100, SVHN, GTSRB,
Cars, Food).

**Correção:** o `val_set` passa a usar sempre `test_transform`:
```python
val_set = CIFAR10(..., transform=test_transform)
```
O `train_set` mantém a *augmentation*, por isso o treino não muda; só as
previsões de validação passam a ser feitas sobre as imagens originais.

**Consequência:** as previsões de validação da run de seed 42
(`preds_val_epoch100_run0.pt`) estão contaminadas e não podem ser
corrigidas sem voltar a treinar, porque os checkpoints de cada época não
foram guardados. Tudo o que nesta run usa a validação deve ser repetido com
as runs novas (Tier 2 em `docs/next_steps.md`): a escolha de
hiperparâmetros e a própria seleção diversa, que mede distâncias entre as
previsões de validação.

---

## Outras alterações ao código (saídas extra, não são bugs)

- `main.py:669–671`: guardar os rótulos verdadeiros de validação e de teste
  (`true_val.pt`, `true_te.pt`), usados no notebook.
- `main.py:672–674` (tarefa 1.5): guardar as probabilidades softmax do
  modelo final (`softmax_val.pt`, `softmax_te.pt`), usadas no baseline
  Softmax Response. Para a run de seed 42, obtiveram-se voltando a correr o
  comando original: como o `model_epoch100_run0.pt` já existe, o `main.py`
  não treina e só reavalia o modelo (ver Problema 4). Os rótulos guardados
  nessa reavaliação são idênticos aos da run original, por isso a divisão
  treino/validação é a mesma.

## Observação — empates no score do Softmax Response (precisão float32)

O código calcula o score do Softmax Response como `1 - max p` em float32
(`get_sc_scores` em `main.py`). No modelo de seed 42, a maior probabilidade
é exatamente 1,0 em float32 para 57,1% dos pontos de teste, por isso todos
esses pontos ficam empatados com score 0: nenhum limiar os consegue
separar, e não é possível escolher uma cobertura abaixo de 57%. Somar as
outras nove probabilidades dá a mesma quantidade sem este cancelamento e
sem empates (AURC exata 0,0175 em vez de 0,0198). Não alterámos o código;
a análise usa a forma estável (secção 8e do notebook). Se os resultados de
SR do artigo foram calculados desta forma, podem estar subestimados para
coberturas baixas; vale a pena confirmar antes de o afirmar.

---

## Ficheiros finais usados (baseline válido, 100 épocas, lr=0.01, wd=0.0001)

Localização: `results/cifar10_nntd_seed42_epsiloninf/`

| Ficheiro | Conteúdo |
|---|---|
| `preds_te_epoch100_run0.pt` | Previsões do checkpoint em cada avaliação (várias por época) no test set — shape `[N_test, T_te]` |
| `preds_val_epoch100_run0.pt` | Previsões por época no validation set — shape `[N_val, T_val]`, `T_val` ≠ `T_te` (ver Problema 3) |
| `true_te.pt` | Rótulos verdadeiros do test set |
| `true_val.pt` | Rótulos verdadeiros do validation set |
| `model_epoch100_run0.pt` | Pesos do modelo final |
| `softmax_te.pt` | Probabilidades softmax do modelo final no test set — shape `[N_test, 10]` (tarefa 1.5) |
| `softmax_val.pt` | Probabilidades softmax do modelo final no validation set, sem *augmentation* (Problema 5) — shape `[N_val, 10]` |

Estes ficheiros foram reutilizados diretamente no notebook de
prototipagem da variante (seleção diversa de checkpoints).
