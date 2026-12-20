# Projeto-de-Curso-Probest
Projeto final da disciplina COE241 - Estatística e Modelos Probabilísticos, dividido em 2 partes.

## Reprodução da análise

Usamos Python 3.14 e o arquivo `ndt_tests_corrigido.csv` fornecido pela professora no Classroom. Coloque o arquivo no diretório pai desta cópia ou configure `NDT_CSV` com o caminho absoluto. O SHA-256 da versão analisada é `1e31b6d5dcc2c3fb83ed046907c2c9f587f7a4d6de00a6694ec0a887e1c0d353`.

Na raiz do projeto, em PowerShell, execute os comandos na ordem abaixo.

```powershell
python -m venv .venv
$env:PYTHONUTF8 = '1'
$env:MPLBACKEND = 'Agg'
$env:NDT_PLOTS = 'resultados'
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python EDA.py
.venv/Scripts/python MLE.py
.venv/Scripts/python Bayesian.py
.venv/Scripts/python HypothesisTests.py
.venv/Scripts/python ExportReport.py
.venv/Scripts/python ExportReport.py --supplement
.venv/Scripts/python -m unittest discover -s tests -v
```

| Parte do relatório | Como conferir |
|---|---|
| Exploração e MLE | Tabelas em resultados_eda e resultados_mle e gráficos em resultados/graficos_eda e resultados/graficos_mle |
| Inferência | resultados/full.csv descreve o mês inteiro. resultados/split.json e resultados/predictions.csv registram o corte e a avaliação fora da amostra |
| Testes de download | resultados/lrt.csv compara client11 e client13. Para caudas muito pequenas, consultar log_p |
| Sensibilidade | A opção --supplement executa Temporal.py, Diagnostics.py, PriorSensitivity.py e LrtSensitivity.py. Os CSVs temporal, diagnostics, priors e lrt_sensitivity ficam em resultados |

O Overleaf mantém a versão oficial. A exportação produz trechos LaTeX em resultados/overleaf e resultados/suplemento para revisão junto aos textos dos autores. As tabelas usam booktabs, graphicx e float. A reprodução das análises requer o CSV da disciplina. Consulte [PROGRESSO.md](PROGRESSO.md) para rastrear os requisitos.
