# Rastreabilidade acadêmica

## Fase II — auditoria do conjunto fornecido

Todos os 49 requisitos auditados estão validados. O integrante que baixou o arquivo confirmou que a professora disponibilizou `ndt_tests_corrigido.csv` junto às instruções do trabalho no Google Classroom. O enunciado cita `ndt_tests_tratado.csv`. A validação de D01 se baseia na procedência informada e na integridade do arquivo utilizado, sem presumir que as duas versões sejam idênticas. A validação dos cálculos considera o arquivo identificado pelo SHA-256 abaixo e as hipóteses declaradas.

O [PR #1](https://github.com/arthurmsen/Projeto-de-Curso-Probest/pull/1) foi integrado à [main em 590ebec](https://github.com/arthurmsen/Projeto-de-Curso-Probest/tree/590ebece8c3d0b277d3cb70bc7c07ac30b4726d0). O endereço indicado em `ia.tex` para as duas partes permite acesso público aos seis módulos Python e aos três arquivos de testes. Os nove arquivos obtidos sem autenticação coincidiram byte a byte com os respectivos arquivos desse commit.

| Evidência | Escopo e resultado |
|---|---|
| tests/test_reference.py | 105 séries. Estatísticas com divisor n−1, quantis lineares, MLE Normal com divisor n, ajuste Gamma com localização zero, taxa inversa da escala, Binomial com 1.000 pacotes. Log-verossimilhanças, AIC, CDF, densidade ou massa, quantis QQ e KS confrontados com NumPy/SciPy. Tolerâncias relativa 1e−6 e absoluta 1e−12. |
| EDA e MLE | Na EDA, a sobredispersão agora compara frações discretizadas com a variância binomial. A seleção AIC/KS da perda ficou sem vencedor, pois não houve disputa entre famílias nessa variável. No MLE, a distância discreta usa o mesmo lado dos saltos das duas CDFs. Para client13 passou de 0,2423 a 0,2120. Corrigidos suporte da Gamma, contagens não inteiras e controle do escore em séries quase constantes. |
| tests/test_inference.py | 105 ajustes integrais e 105 de treino, parâmetros e momentos por fórmulas independentes. Marginalização numérica de uma observação por família e comparação com densidade ou massa preditiva. Conferência de média e variância amostral das cinco séries no teste por entidade. Tolerâncias relativa 1e−6 e absoluta 1e−10. |
| Equações 1–25 | Precisões normais somadas ao completar o quadrado. Contagens agregadas somadas aos parâmetros Beta. Variância da fração igual à variância da contagem dividida por 1000². A integração da taxa Gamma gera Beta-prime(k,a) de escala b conforme (23), em concordância com (24–25). Condições a>1 e a>2 satisfeitas nas séries. As fórmulas e a divergência do texto de 4.3.3 estão no relatório. |
| LRT | Otimização numérica de cada hipótese com parâmetros comuns fixos confirma as duas diferenças de log-verossimilhança. Quantil 3,841459 e cauda conferidos via Normal padrão. Gamma W=2856,13922 e log natural de p ≈ −1432,274. Normal W=4,70957 e p=0,0299952. Rejeições nominais individuais a 5%. |
| Premissas | A forma Gamma individual no treino é 8,06 e 318,22 e a autocorrelação de vazão de client11 é 0,78. O pressuposto de forma comum é frágil. O RTT tem desvios de 3,31 e 5,75 ms no teste. Limitar a interpretação à comparação exploratória das janelas. A perda teve cobertura de 4,94% no intervalo nominal de 95%. A sensibilidade das médias às priors foi pequena no treino global. |
| Reprodução | Python 3.14 em ambiente virtual limpo, requirements.txt, 15 testes aprovados. Duas execuções produziram SHA-256 idênticos para os 13 CSVs. Corrigido o arredondamento de empates em 0,35% e 0,45%, sem alteração em nenhuma observação válida. |
| Relatório oficial | 2.522 valores numéricos nas tabelas por entidade conferidos à precisão exibida. Atualizados o QQ de client13, histogramas MLE, referências, priors, intervalos, interpretação e LRTs. Compilação Overleaf sem erros ou avisos. Fonte exportado recompilado em 27 páginas sem referências indefinidas. |

## Fase I — registro histórico da integração

Branch coe241-fase1. Corte UTC em 23/08/2025 08:51:33 com 4.960 registros no treino e 2.127 no teste. Foram produzidos 105 ajustes por recorte de estimação e dois LRTs na janela posterior. O campo log_p preserva caudas abaixo da precisão linear. O Overleaf recebeu quatro inclusões e seis figuras e compilou com zero erros e um aviso de altura de cabeçalho. A auditoria posterior está registrada na Fase II.

### Reprodução em PowerShell

Python 3.14 e ndt_tests_corrigido.csv no diretório pai ou caminho NDT_CSV. NDT_PLOTS direciona figuras regeneradas para fora dos originais. O texto interpretativo do exportador é específico do CSV fornecido. Revê-lo após mudanças de parâmetros ou resultados.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
$env:PYTHONUTF8 = '1'
$env:NDT_PLOTS = 'resultados'
python -m pip install -r requirements.txt
python EDA.py
python MLE.py
python Bayesian.py
python HypothesisTests.py
python ExportReport.py
python -m unittest discover -s tests
```

## Diagnóstico inicial antes da implementação

Inventário da cópia local em `7f90aa9` (`main`, mesmo HEAD consultado no remoto). Histórico inteiro de Arthur Monteiro: `6747de6` README, `a9c91d7` EDA e cinco PNGs, `caac8f8` seis PNGs MLE, `7f90aa9` código MLE. A única alteração anterior no repositório era o link no README. Sem outros arquivos não versionados ou ignorados no Git no inventário. Sem manifesto de dependências, testes, scripts Bayes/LRT ou CSVs de saída no Git. No diretório pai constam o CSV de entrada, o enunciado em Markdown, o PDF de dez páginas do enunciado e AGENTS.md.

A cópia local do CSV tem 7.087 medições, 13 clientes, 7 servidores, UTC de 2025-08-01 00:02:31 a 2025-08-30 23:54:52, ordem original não cronológica, 11 timestamps repetidos além da primeira ocorrência e zero linhas totalmente duplicadas. SHA-256 `1e31b6d5dcc2c3fb83ed046907c2c9f587f7a4d6de00a6694ec0a887e1c0d353`. O nome fornecido no enunciado difere do nome local. O CSV está fora do Git e ambos os scripts esperam o nome corrigido dentro dele.

`EDA.py --skip-models` rodou em cópia temporária sem tocar os gráficos originais. Produziu 5/65/35 linhas nas tabelas global/cliente/servidor. N válidos para download, RTT download e perda: 7.082 por variável. Upload e RTT upload: 7.085 cada. Médias globais observadas: 506,657 e 378,267 Mbps, 48,484 e 37,487 ms, perda bruta 1,90118% (1.471 zeros e máximo 22,3891%). Os ensaios com o ambiente existente usaram Python 3.14.6, NumPy 2.5.2, pandas 3.0.6, Matplotlib 3.11.1 e backend Agg. SciPy está ausente. A avaliação completa de candidatos ficou pendente e `MLE.py --skip-plots` parou no import de SciPy.

Os 11 PNGs existentes foram inspecionados. A EDA usa histogramas/KDE e boxplots de throughput e RTT de download para client13 e server07 e um scatter duplo com correlações. No client13, o throughput se concentra perto do teto e tem quedas extremas. O server07 tem multimodalidade pronunciada. Os seis diagnósticos MLE cobrem as cinco variáveis no global, client13 e server07, com três histogramas sobre PDF/PMF e três QQ plots. As caudas e os modos discrepam em várias séries. Os PNGs e as tabelas no Overleaf são evidência de resultados anteriores.

O `main.tex` foi consultado no Overleaf, com recursos em `figuras/` e `MLE/`. A compilação exibida registrava um aviso. Há estrutura e conteúdo para introdução, dataset, EDA, MLE e posterior Bayesiana. Há 10 tabelas EDA e 5 figuras EDA, 8 tabelas MLE (definições, global, cinco por variável e diagnóstico) e 6 figuras MLE, e 7 tabelas Bayesianas (especificação, global e cinco por variável). O cabeçalho de conclusão da Parte 1, Parte 2 e seção de IA/código estão vazios. O dataset do relatório inverte clientes/servidores e descreve a coluna em % como se fosse fração 0–1. As tabelas Bayesianas usam tamanhos globais iguais aos dados válidos integrais e sua geração ainda precisa ser reproduzida. Valores ilustrativos do relatório integral: posterior de perda 1,8997%, posterior de RTT de download 48,48 ms, e média posterior da taxa Gamma de download 0,002952 por Mbps. São transcrições do material existente, sem certificação matemática.

## Estados

Estados disponíveis: Não iniciado, Em desenvolvimento, Implementado — aguardando validação, Em validação, Validado. `OL` significa `main.tex` do projeto existente no Overleaf. IDs servem de referência no plano. Dependências representam condições de execução ou de integração.

| ID / seção | Requisito | Arquivo responsável | Função/componente | Evidência de implementação | Resultado esperado | Estado atual | Dependências | Pendências |
|---|---|---|---|---|---|---|---|---|
| OBJ / 1 | Aplicar e interpretar EDA, MLE, Bayes e comparação | OL | Introdução e discussão | Overleaf, execução local e resultados/manifest.json | Interpretação de todas as etapas | Validado | Dados e resultados | Conferido na Fase II |
| D01 / 2 | Identificar arquivo e origem M-Lab NDT | resultados/split.json e OL | Entrada e proveniência | O relatório e os scripts originais de Arthur (a9c91d7 e 7f90aa9) identificam `ndt_tests_corrigido.csv`. SHA-256 igual ao manifesto, 7.087 registros, 13 clientes, 7 servidores, 4.960 registros de treino e 2.127 de teste | Execução com arquivo identificado e origem registrada | Validado | CSV fornecido pela professora no Classroom | Procedência confirmada pelo integrante que baixou o arquivo. Divergência de nome registrada acima. |
| D02 / 2 | Cinco variáveis, unidades, IDs e horário | EDA.py; OL | load_and_clean_data | Data.py e descrição corrigida no Overleaf | Metadados e limpeza coerentes | Validado | D01 | Conferido na Fase II |
| E01 / 3.1 | Média, mediana, variância, DP e quantis nas cinco variáveis | EDA.py | compute_series_stats | EDA.py, resultados_eda/ e sete figuras regeneradas | Estatísticas com unidades | Validado | D02 | Conferido na Fase II |
| E02 / 3.1 | Justificar quantis de rede | OL | EDA | EDA.py, resultados_eda/ e sete figuras regeneradas | Justificativa orientada ao desempenho | Validado | E01 | Conferido na Fase II |
| E03 / 3.1 | Tabelas e diferenças por cliente e servidor | EDA.py; OL | compute_grouped_stats; 10 tabelas | EDA.py, resultados_eda/ e sete figuras regeneradas | Cinco variáveis para cada entidade | Validado | E01 | Conferido na Fase II |
| E04 / 3.1 | Escolher dois clientes ou cliente e servidor, justificar | EDA.py; OL | SELECTED_CLIENT/SELECTED_SERVER | EDA.py, resultados_eda/ e sete figuras regeneradas | Par exploratório justificado | Validado | E03 | Conferido na Fase II |
| E05 / 3.1 | Histogramas, boxplots, scatter de um par relevante e interpretação | EDA.py; OL | plot_histograms; plot_boxplots; plot_scatter_pair | EDA.py, resultados_eda/ e sete figuras regeneradas | Figuras comentadas e unidades legíveis | Validado | E04 | Conferido na Fase II |
| E06 / 3.1 | Modelo candidato por variável, a partir da EDA | EDA.py; OL | evaluate_candidate_models; texto de escolha | EDA.py, resultados_eda/ e sete figuras regeneradas | Cinco escolhas justificadas e limitações | Validado | E05; SciPy | Conferido na Fase II |
| M01 / 3.2 | Definir e estimar Gamma DL/UL | MLE.py; OL | fit_gamma_mle | MLE.py, resultados_mle/ e seis painéis regenerados | Valores, verossimilhanças e unidades | Validado | E06; SciPy | Conferido na Fase II |
| M02 / 3.2 | Definir e estimar Normal RTT DL/UL | MLE.py; OL | fit_normal_mle | MLE.py, resultados_mle/ e seis painéis regenerados | Valores e parametrização | Validado | E06; SciPy | Conferido na Fase II |
| M03 / 3.2 | Definir e estimar Binomial | MLE.py; OL | fit_binomial_mle | MLE.py, resultados_mle/ e seis painéis regenerados | Valores, totais e perda em proporção e % | Validado | E06; SciPy | Conferido na Fase II |
| M04 / 3.2 | Tabelas numéricas | MLE.py; OL | compute_all_mle_tables | MLE.py, resultados_mle/ e seis painéis regenerados | 5 CSVs de 21 linhas com parâmetros, tamanhos, logL/AIC | Validado | M01–M03 | Conferido na Fase II |
| M05 / 3.2.1 | Histograma com PDF/PMF ajustada | MLE.py; OL | _plot_hist_pdf_figure | MLE.py, resultados_mle/ e seis painéis regenerados | Comparação de mesma escala estatística | Validado | M04 | Conferido na Fase II |
| M06 / 3.2.2 | QQ plot e diagnóstico | MLE.py; OL | _plot_qq_figure; run_diagnostics_and_plots | MLE.py, resultados_mle/ e seis painéis regenerados | 15 linhas de diagnóstico e QQ com referência y=x | Validado | M04 | Conferido na Fase II |
| B01 / 3.3 | Definir likelihoods e priors conjugadas com justificativa | Bayesian.py; OL | Atualizações específicas | Bayesian.py e resultados/predictions.csv | Configuração e justificativas explícitas | Validado | M01–M03 | Conferido na Fase II |
| B02 / 3.3 | Calcular parâmetros e médias posteriores | Bayesian.py; OL | Ajuste por série | Bayesian.py e resultados/predictions.csv | Resultados reproduzíveis para as cinco séries no treino | Validado | B01; B03 | Conferido na Fase II |
| B03 / 3.3.1 predição | Separar treino e teste | Data.py | split_chronological | Bayesian.py e resultados/predictions.csv | Corte UTC global próximo de 70/30, manifesto e n por variável | Validado | D02 | Conferido na Fase II |
| B04 / 3.3.2 predição | Equação, previsão, esperança e variância futuras | Bayesian.py; OL | Preditivas dos três modelos | Bayesian.py e resultados/predictions.csv | Distribuições, momentos e gráficos quantitativos de teste | Validado | B02; N03; P03; G03 | Conferido na Fase II |
| B05 / 3.3.3 predição | Comparar média e variância preditivas com observadas | Bayesian.py; OL | Avaliação fora da amostra | Bayesian.py e resultados/predictions.csv | Tabela com n, unidade e diferenças por série/escopo | Validado | B04 | Conferido na Fase II |
| B06 / 3.3 | Comparar MLE vs média posterior e discutir prior | Bayesian.py; OL | Estimativas pontuais e discussão | Bayesian.py e resultados/predictions.csv | Comparação sobre o mesmo treino, por parâmetro | Validado | B02; M04 | Conferido na Fase II |
| N01 / 4.1.1 | Normal com variância MLE fixa e prior Normal (1–2) | Bayesian.py; OL | Likelihood de RTT | Bayesian.posterior, bayes.tex e predictions.csv | Sigma² do treino em s², prior para mu | Validado | M02; B03 | Conferido na Fase II |
| N02 / 4.1.2 | Posterior Normal (3–5) e estimador | Bayesian.py; OL | Normal–Normal | Bayesian.posterior, bayes.tex e predictions.csv | Atualização por precisões | Validado | N01 | Conferido na Fase II |
| N03 / 4.1.3 | Preditiva Normal (6), média e variância total | Bayesian.py; OL | Preditiva RTT | Bayesian.posterior, bayes.tex e predictions.csv | Normal com variância sigma² + tau_n² | Validado | N02 | Conferido na Fase II |
| P01 / 4.2.1–2 | Binomial com conversão de %, n_t fixo e prior Beta (7–8) | MLE.py; Bayesian.py; OL | Conversão compartilhada | Data.loss_counts e Bayesian.posterior, bayes.tex | Contagens em [0,n_t], percentuais e frações identificados | Validado | M03 | Conferido na Fase II |
| P02 / 4.2.3 | Posterior Beta e totais de treino (9–11) | Bayesian.py; OL | Beta conjugada | Data.loss_counts e Bayesian.posterior, bayes.tex | a_n, b_n, média e totais no treino | Validado | B03; P01 | Conferido na Fase II |
| P03 / 4.2.4–5 | PMF Beta–Binomial; momentos em contagem e proporção (12–15) | Bayesian.py; OL | Preditiva para perdas | Data.loss_counts e Bayesian.posterior, bayes.tex | PMF, E/Var de contagem e conversão para fração | Validado | P02 | Conferido na Fase II |
| G01 / 4.3.1 | Gamma forma fixa MLE e prior Gamma na taxa (16–18) | Bayesian.py; OL | Likelihood de throughput | Bayesian.posterior e bayes.tex, parâmetros em Mbps | Parâmetros por escopo e unidades de taxa e recíproca | Validado | M01; B03 | Conferido na Fase II |
| G02 / 4.3.2 | Posterior Gamma, esperança e variância (19–22) | Bayesian.py; OL | Gamma conjugada | Bayesian.posterior e bayes.tex, parâmetros em Mbps | Parâmetros e momentos rastreáveis | Validado | G01 | Conferido na Fase II |
| G03 / 4.3.3 | Beta-prime escalada (23), momentos (24–25) | Bayesian.py; OL | Preditiva de throughput | Bayesian.posterior e bayes.tex, parâmetros em Mbps | Forma (k,a_n), escala b_n e condições a_n > 1 para a média e a_n > 2 para a variância | Validado | G02 | Conferido na Fase II |
| R01 / 5.1 | Introdução, objetivo e hipóteses iniciais | OL | Parte 1 → Introdução | Overleaf main.tex e complementos integrados | Introdução alinhada às duas partes | Validado | OBJ | Conferido na Fase II |
| R02 / 5.2 | Dataset, unidades, período, pré-processamento | OL | Descrição do Dataset | Overleaf main.tex e complementos integrados | Metadados conferidos | Validado | D01–D02 | Conferido na Fase II |
| R03 / 5.3 | EDA, quantis, gráficos e escolhas | OL | Análise Exploratória | Overleaf main.tex e complementos integrados | Resumo legível com justificativa das 5 séries | Validado | E01–E06 | Conferido na Fase II |
| R04 / 5.4 MLE | Parametrização, estimativas e diagnóstico | OL | Estimativa de Máxima Verossimilhança | Overleaf main.tex e complementos integrados | Tabelas/figuras rastreáveis a CSVs e PNGs | Validado | M01–M06 | Conferido na Fase II |
| R05 / 5.4 Bayes | Priors, posteriores e preditivas com momentos | OL | Inferência Bayesiana | Overleaf main.tex e complementos integrados | Fórmulas e tabelas integradas à seção atual | Validado | B01–B06 | Conferido na Fase II |
| R06 / 5.5 | Discussão MLE vs Bayes, teste, prior, limitações | OL | Discussão e Conclusão da Parte 1 | Overleaf main.tex e complementos integrados | Síntese interpretativa por família | Validado | B05–B06 | Conferido na Fase II |
| R07 / 5.6 | Uso de IA e link do código | OL | Uso de IA e Link para o Código | Seção de IA no Overleaf e código público na main (Bayesian.py) | Ferramentas, uso efetivo e URL pública do código | Validado | Entrega Parte 1 | Acesso público verificado em 590ebec |
| T00 / 6, itens 1–3 | Escolher dois clientes ou dois servidores e justificar via EDA | HypothesisTests.py; OL | Seleção homogênea; um teste por métrica | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | Par, direção e contraste pré-especificados | Validado | E03; B03 | Ver limitações do modelo no relatório |
| TG1 / 6.1.1 | Likelihood Gamma sob H0 | HypothesisTests.py; OL | Taxa comum em k comum | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | LogL conjunta e estimativa k / média conjunta | Validado | T00; M01 | Ver limitações do modelo no relatório |
| TG2 / 6.1.2 | Likelihood Gamma sob H1 | HypothesisTests.py; OL | Taxas por grupo em mesmo k | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | LogL separada e taxas k / médias respectivas | Validado | TG1 | Ver limitações do modelo no relatório |
| TG3 / 6.1.3 | Demonstrar W Gamma | OL; HypothesisTests.py | Substituição algébrica | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | Demonstração e igualdade com 2(logL1−logL0) | Validado | TG1–TG2 | Ver limitações do modelo no relatório |
| TG4 / 6.1.4 | W observado, quantil crítico, valor-p e decisão Gamma | HypothesisTests.py; OL | LRT Gamma | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | W, qui-quadrado 1 gl, p, decisão e interpretação | Validado | TG3 | Ver limitações do modelo no relatório |
| TN1 / 6.2.1 | Likelihood Normal sob H0 | HypothesisTests.py; OL | Média comum e sigma² comum | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | LogL Normal e média conjunta | Validado | T00; M02 | Ver limitações do modelo no relatório |
| TN2 / 6.2.2 | Likelihood Normal sob H1 | HypothesisTests.py; OL | Médias por grupo e mesmo sigma² | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | LogL separada e médias amostrais | Validado | TN1 | Ver limitações do modelo no relatório |
| TN3 / 6.2.3 | Demonstrar W Normal | OL; HypothesisTests.py | Decomposição das somas de quadrados | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | Demonstração e igualdade com razão de logL | Validado | TN1–TN2 | Ver limitações do modelo no relatório |
| TN4 / 6.2.4 | W observado, quantil crítico, valor-p e decisão RTT | HypothesisTests.py; OL | LRT Normal | HypothesisTests.lrt, resultados/lrt.csv e testes.tex | W, 1 gl, p, decisão e interpretação | Validado | TN3 | Ver limitações do modelo no relatório |
| R08 / 6.3.1 | Responder todos os itens dos dois testes | OL | Parte 2 → Teste de Hipótese | Overleaf main.tex e complementos integrados | Dois testes, demonstrações, resultados e decisões | Validado | TG1–TG4; TN1–TN4 | Conferido na Fase II |
| R09 / 6.3.2 | Discussão e conclusão dos testes, limitações | OL | Parte 2 → Discussão e Conclusão | Overleaf main.tex e complementos integrados | Efeito observado, inferência, seleção e premissas | Validado | R08 | Conferido na Fase II |
| R10 / 6.3.3 | Uso de IA e link do código na segunda parte | OL | Parte 2 → uso de IA/código | Seção de IA no Overleaf e código público na main (HypothesisTests.py) | Descrição por parte com referência cruzada ou entrada dedicada | Validado | R07; R08 | Acesso público verificado em 590ebec |

## Complementos opcionais após a Fase II

Os 49 requisitos originais permanecem na matriz acima. Os complementos foram integrados à edição de 29 páginas do Overleaf. Usar o ambiente e os comandos de reprodução acima e, após gerar as previsões e testes, executar `python ExportReport.py --supplement`. Os arquivos produzidos ficam em resultados/. Enviar somente suplemento/complementos.tex e suplemento/temporal.pdf ao Overleaf. O main.tex já chama as macros de cada seção.

| Tarefa | Evidência e escopo | Estado |
|---|---|---|
| 9 | Temporal.py e temporal.csv. Seis painéis na p. 12. Corte UTC, dias sem observações, contagens e médias conferidos. | Validado |
| 10 | Diagnostics.py e diagnostics.csv. 42 diagnósticos conferidos diretamente no CSV. As 489 medições do client11 têm 23,72% de zeros brutos e 26,99% após discretização. P. 25. | Validado |
| 11 | PriorSensitivity.py e priors.csv. 65 pares de cenários com treino comum. Comparação da base com predictions.csv e isolamento do futuro. P. 26. | Validado |
| 12 | LrtSensitivity.py e lrt_sensitivity.csv. Oito recortes por modelo e janela no total. RTT nominal com p de 0,030, 0,074 e 0,199 na janela completa e metades. Os servidores comuns mantêm a amostra inteira. P. 28. | Validado |
| 13 | ExportReport.py e suplemento/manifest.json. 21 testes aprovados. Repetição dos CSVs e comparação byte a byte de full.csv, predictions.csv, lrt.csv e split.json. PDF conferido com zero erros, zero avisos e uma ocorrência de Underfull hbox. | Validado |

Os recortes exploratórios se sobrepõem. As estimativas empíricas usam o treino dos demais clientes e tratam seus hiperparâmetros como fixos. A procedência da discussão consta na seção de IA e fontes do relatório.

## Fase III — revisão acadêmica e editorial

O PDF oficial tem 43 páginas, com referências na página 19 e apêndices a partir da página 20. As páginas da seção anterior são históricas. As 16 tarefas editoriais complementam a matriz de 49 requisitos. A revisão usa a versão do exportador em 92c438e, os mesmos dados da disciplina e a versão colaborativa do Overleaf.

| ID | Evidência da revisão | Estado |
|---|---|---|
| P01 | p. 13, tabela 7. Unidades de β, μ e p e comparação no mesmo treino. | Validado |
| P02 | pp. 8 e 12, figura 2 e tabela 5. Corte UTC, empates, totais e contagens por variável. | Validado |
| P03 | p. 6. Recortes com 644 e 3.746 medições e interseção de 325. | Validado |
| P04 | Código público da p. 18. [PR #2](https://github.com/arthurmsen/Projeto-de-Curso-Probest/pull/2) integrado à [main em 551e8b1](https://github.com/arthurmsen/Projeto-de-Curso-Probest/commit/551e8b194e1ad72be4b4d8f7c9d10bc5fca14e04). Reprodução pós-merge conferida abaixo. | Validado |
| P05 | Apêndices A–D nas pp. 20, 25, 29 e 32. Conferidas as 20 entidades nas cinco variáveis. | Validado |
| P06 | Tabelas 5–12. Separação de parâmetros, médias, variâncias, cobertura e decisões. | Validado |
| P07 | Figuras 1–18. Painéis adicionais nas pp. 32–43 e diagnósticos no corpo. | Validado |
| P08 | p. 13. Três cálculos de treino em worked_examples conferidos com predictions.csv. | Validado |
| P09 | pp. 13–15. Peso da prior Normal e três comparações de vazão sob duas priors. | Validado |
| P10 | p. 7. Pearson de −0,889 com 644 pares e −0,338 com 642. | Validado |
| P11 | pp. 14–15. Cobertura de 4,94% e razão de variâncias de 21,7. | Validado |
| P12 | pp. 16–17. Tabelas 12–13 com decisões e sensibilidade. | Validado |
| P13 | pp. 2–18. Sumário, perguntas e interpretação nas duas partes. | Validado |
| P14 | pp. 12–16. Conversões de variância, pontos percentuais e notação científica testadas. | Validado |
| P15 | pp. 17–18. Síntese dos erros de previsão e da evidência dos LRTs. | Validado |
| P16 | p. 18. Declaração de uso de IA, fonte externa e código. | Validado |

Em ambiente virtual novo, a reprodução dos 17 CSVs coincidiu byte a byte com os resultados anteriores. Os 27 testes passaram. O PDF oficial compilou com zero erros e zero avisos e a inspeção encontrou 33 tabelas e 18 figuras, sem referências indefinidas. O main.tex inclui resolucao.tex, que organiza os arquivos de análise e os apêndices. Os textos e os recursos completos permanecem no Overleaf.

### P04 — verificação da versão pública em 20/12/2026

O endereço da capa e da página 18 permite clonar a main sem autenticação. Os dez módulos Python, sete arquivos de testes, README.md, requirements.txt e PROGRESSO.md obtidos publicamente coincidiram byte a byte com o commit 551e8b1. O enunciado e o CSV de entrada permanecem fora do Git.

Em um clone limpo desse commit, usamos o ambiente virtual da reprodução anterior, conferido com pip check, e o CSV externo identificado pelo SHA-256 desta matriz. Executamos a sequência do README, incluindo a exportação dos complementos. Os 27 testes passaram e os 17 CSVs gerados tiveram SHA-256 idêntico ao das respectivas referências locais. Com isso, as 16 tarefas da Fase III estão validadas.
