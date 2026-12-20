"""Exporta somente os complementos do main.tex colaborativo."""
from pathlib import Path
import hashlib
import os
import zipfile
import json
import shutil
import subprocess

import numpy as np
import pandas as pd

import Data

package = Data.OUT / "overleaf"
labels = ["Vazão DL", "Vazão UL", "RTT DL", "RTT UL", "Perda"]


def display_value(value: float, factor: float, *, variance: bool = False) -> float:
    return value * factor**(2 if variance else 1)


def fmt(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def number(x, precision=8):
    mantissa, marker, power = f"{x:.{precision}g}".partition("e")
    if marker:
        return "$" + mantissa.replace(".", "{,}") + r"\times 10^{" + str(int(power)) + "}$"
    return mantissa.replace(".", ",")


def table(headers, rows, *, caption=None, label=None):
    if any(len(row) != len(headers) for row in rows):
        raise ValueError("Quantidade de células incompatível")
    title = [r"\caption{" + caption + "}"] if caption else []
    if label:
        title.append(r"\label{" + label + "}")
    body = [" & ".join(map(str, row)) + r"\\" for row in rows]
    return "\n".join([r"\begin{table}[H]\centering\small\setlength{\tabcolsep}{4pt}",
                      *title, r"\begin{tabular}{l" + "r"*(len(headers)-1) + r"}\toprule",
                      " & ".join(headers) + r"\\\midrule", *body,
                      r"\bottomrule\end{tabular}\end{table}"])


def decision_table(lrt: pd.DataFrame) -> str:
    g, n = [lrt.set_index("family").loc[name] for name in ("Gamma", "Normal")]
    rows = [[r"$n_A$ / $n_B$", *[f"{int(r.nA)} / {int(r.nB)}" for r in (g,n)]],
            ["Parâmetro comum", "$k="+fmt(g.fixed,5)+"$",
             r"$\sigma^2="+fmt(n.fixed*1e6,3)+r"\,\mathrm{ms}^2$"]]
    for field, title in [('meanA','Média A'), ('meanB','Média B'), ('mean','Média conjunta')]:
        rows.append([title,fmt(g[field]),fmt(n[field]*1000)])
    rows.append(["Diferença A menos B",fmt(g.meanA-g.meanB),fmt(1000*(n.meanA-n.meanB))])
    for field, title in [('logL0',r'$\ell_0$'),('logL1',r'$\ell_1$'),('W',r'$W$')]:
        rows.append([title,fmt(g[field],3),fmt(n[field],3)])
    rows.append(["Valor-p", *[r"$<10^{-300}$" if r.log_p < -300*np.log(10)
                              else fmt(np.exp(r.log_p),3) for r in (g,n)]])
    for level, critical in [(5,3.841458820694124),(1,6.6348966010212145)]:
        rows.append([fr"{level}\% (crítico {fmt(critical,3)})",
                     *["Rejeitar" if r.W > critical else "Não rejeitar" for r in (g,n)]])
    return table(["Resultado","Vazão (Mbps)","RTT (ms)"],rows,
                 caption="Download no teste. A representa client11 e B, client13. Log-verossimilhanças em Mbps e segundos.",
                 label="tab:decisoes")


def worked_examples(global_rows: pd.DataFrame) -> str:
    g, _, n, _, p = [global_rows.loc[key] for key in Data.VARIABLES]
    weight = n.fixed/(n.fixed+n.n_train*.01)
    return fr"""
\subsubsection{{Dos dados de treino à previsão}}
\paragraph{{RTT de download.}}
Com $n={int(n.n_train)}$, média {fmt(n.mle,9)} s e variância {fmt(n.fixed,9)} s$^2$,
a média posterior é $w\mu_0+(1-w)\bar r$, com
$w=\sigma^2/(\sigma^2+n\tau_0^2)\approx {fmt(weight,7)}$.
A média inicial de 50 ms recebe peso pequeno diante de tantas medições.
A previsão é {fmt(n.pred_mean*1000,3)} ms. Somar a variância da média à variância
das medições dá {fmt(n.pred_var*1e6)} ms$^2$ para uma nova observação.

\paragraph{{Perda de pacotes.}}
Em {int(p.n_tot)} pacotes hipotéticos contabilizamos {int(p.x_tot)} perdas.
Com a prior uniforme, $a=1+{int(p.x_tot)}={int(p.a)}$ e
$b=1+{int(p.n_tot)}-{int(p.x_tot)}={int(p.b)}$.
Assim, $a/(a+b)$ corresponde a {fmt(p.pred_mean*100,4)}\% dos pacotes.
A variância da fração é a da contagem dividida por $1000^2$.

\paragraph{{Vazão de download.}}
Com $k\approx {fmt(g.fixed,6)}$, temos $a=1+{int(g.n_train)}k\approx {fmt(g.a,4)}$
e $b=100+{fmt(g.b-100,4)}\approx {fmt(g.b,4)}$ Mbps.
A média da taxa $a/b$ é {fmt(g.estimate,9)} por Mbps.
Já a média de uma nova vazão é $kb/(a-1)\approx {fmt(g.pred_mean)}$ Mbps.
Os cálculos usam os valores completos antes do arredondamento.
"""


def split_table(global_rows):
    return table(["Série","Válidas","Treino","Teste"],
                 [[label,int(r.n_train+r.n_test),int(r.n_train),int(r.n_test)]
                  for label,r in zip(labels,global_rows.itertuples())],
                 caption="Medições após a limpeza por variável. DL indica download e UL, upload.",
                 label="tab:corte")


def loss_summary(row):
    return (fr"A variância observada equivale a {fmt(row.test_var/row.pred_var,1)} vezes a prevista. "
            fr"O intervalo preditivo nominal de 95\% cobriu {fmt(100*row.coverage)}\% das medições. "
            "A média deslocada e a concentração excessiva da preditiva ajudam a explicar essa baixa cobertura.")


def comparison(global_rows):
    means, variances = [], []
    for label,r in zip(labels,global_rows.itertuples()):
        factor,unit = {"s":(1000,"ms"),"Mbps":(1,"Mbps"),"fração":(100,r"\%")}[r.unit]
        means.append([label,unit,fmt(r.pred_mean*factor),fmt(r.test_mean*factor),
                      fmt((r.pred_mean-r.test_mean)*factor)])
        loss = r.unit == "fração"
        scale = 1 if loss else factor
        variances.append([label, ("fração" if loss else unit)+r"$^2$",
                          *[fmt(display_value(x,scale,variance=True),8 if loss else 2)
                            for x in (r.pred_var,r.test_var)],fmt(r.coverage*100)])
    return table(["Série","Unidade","Previsão","Observada","Erro"],means,
                 caption="Médias no teste. Erro = previsão menos observação, em pontos percentuais para perda.",
                 label="tab:medias") + "\n" + table(
                 ["Série","Unidade","Prevista","Observada",r"Cobertura (\%)"],variances,
                 caption=r"Variâncias e cobertura do intervalo preditivo de 95\%.",
                 label="tab:variancias")



def check_source(digest):
    # A discussão acadêmica descreve exclusivamente a versão fornecida.
    if digest != "1e31b6d5dcc2c3fb83ed046907c2c9f587f7a4d6de00a6694ec0a887e1c0d353":
        raise ValueError("Revisar textos e resultados para o novo conjunto de dados")


def archive(target, files):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for file in files:
            bundle.write(file, file.name)


def main():
    package.mkdir(exist_ok=True)
    split = json.loads((Data.OUT/"split.json").read_text())
    check_source(split["sha256"])
    if hashlib.sha256(Data.CSV.read_bytes()).hexdigest() != split["sha256"]:
        raise ValueError("CSV alterado desde a previsão")
    pred = pd.read_csv(Data.OUT/"predictions.csv")
    global_rows = pred[pred.scope == "global"].set_index("variable").loc[Data.VARIABLES]
    parameters, estimates = [], []
    for label,r in zip(labels,global_rows.itertuples()):
        first, second = (r.mu,r.tau2) if r.unit=='s' else (r.a,r.b)
        parameters.append([label,number(r.fixed),number(first),number(second)])
        estimates.append([label,number(r.mle),number(r.estimate),number(r.delta),
                          f"[{number(r.ci_low)}, {number(r.ci_high)}]"])
    bayes = r"""
\subsubsection{Previsão fora da amostra}
Para simular a previsão de medições futuras, dividimos a série cronologicamente em aproximadamente 70\% para treino e 30\% para teste. Ordenamos os registros em UTC e
reservamos as medições a partir de 23/08/2025 às 08:51:33 para teste
(4.960 registros anteriores e 2.127 posteriores ou simultâneos ao corte).
Removemos sentinelas por variável. Reestimamos os parâmetros fixos e as
posteriores apenas no treino com as priors já apresentadas. Como a EDA integral
já era conhecida, esta avaliação é retrospectiva.

""" + split_table(global_rows) + r"""
Para RTT em segundos, fixamos a variância MLE do treino. Com
$\tau_n^2=(1/\tau_0^2+n/\sigma^2)^{-1}$ e
$\mu_n=\tau_n^2(\mu_0/\tau_0^2+n\bar r/\sigma^2)$, a posterior da média é
normal com esses momentos. A nova observação segue
$N(\mu_n,\sigma^2+\tau_n^2)$, incorporando ruído e incerteza da média.

Para perda, $a=1+\sum x_i$, $b=1+1000n-\sum x_i$ e
$p\mid D\sim\mathrm{Beta}(a,b)$. Para $m=1000$ pacotes hipotéticos,
$P(X=j\mid D)=\binom{m}{j}B(a+j,b+m-j)/B(a,b)$.
Com $s=a+b$, $E(X)=ma/s$ e
$\mathrm{Var}(X)=mab(s+m)/(s^2(s+1))$.
Dividimos por $m$ e $m^2$, respectivamente, para comparar frações discretizadas.

Para vazão em Mbps, $k$ vem do MLE no treino,
$a=1+nk$ e $b=100+\sum y_i$. A taxa posterior é Gamma de forma $a$
e taxa $b$, com média $a/b$ e variância $a/b^2$. Integrando em $\beta$,
\[
p(y\mid D)=\frac{y^{k-1} b^a}{\Gamma(k)\Gamma(a)}
\int_0^\infty \beta^{k+a-1}e^{-(b+y)\beta}d\beta
=\frac{y^{k-1}b^a}{B(k,a)(b+y)^{k+a}}.
\]
A equação (23) implica $Y/b\sim\mathrm{BetaPrime}(k,a)$.
A descrição verbal do enunciado inverte as formas e a escala.
Usamos escala $b$, consistente com $E(Y)=kb/(a-1)$ para $a>1$
e $\mathrm{Var}(Y)=k(k+a-1)b^2/[(a-1)^2(a-2)]$ para $a>2$.

A coluna de parâmetros fixos contém $k$, $\sigma^2$ ou $m$. Os dois parâmetros posteriores
são $(a,b)$ ou $(\mu_n,\tau_n^2)$.
"""
    bayes += table(["Série","Fixo","Primeiro","Segundo"],parameters,
                   caption="Posteriores globais do treino.",label="tab:posttreino")
    bayes += worked_examples(global_rows)
    bayes += r"""
\subsubsection{Quanto a informação inicial altera a estimativa?}
Comparamos a taxa $\beta$ em $\mathrm{Mbps}^{-1}$, a média $\mu$ em segundos e $p$ em fração de zero a um.
Usamos o mesmo treino nos dois métodos. A diferença é a média posterior menos o MLE.
O intervalo de credibilidade (ICr) descreve o parâmetro. O intervalo preditivo (IP)
descreve uma nova medição e inclui também a variabilidade entre observações.
"""
    bayes += table(["Série","MLE","Bayes","Diferença",r"ICr 95\%"],estimates,
                   caption="Estimativas obtidas no treino.",label="tab:estimativas")
    bayes += r"""
\subsubsection{Como as previsões se comparam às medições posteriores?}
A variância observada usa divisor $n-1$. A cobertura é a proporção dos valores de teste
dentro do IP central de 95\%. Os erros de RTT estão em milissegundos.
"""
    bayes += comparison(global_rows)

    (package/"bayes.tex").write_text(bayes, encoding="utf-8")
    (package/"discussao.tex").write_text(r"""
No treino global, as médias posteriores diferem dos MLEs em menos de
$10^{-6}$ nas unidades dos parâmetros. Os dois pseudopacotes da Beta,
a precisão inicial da Normal e os 100 Mbps adicionados à soma de vazões têm
peso pequeno frente ao treino. Ainda assim, a vazão média observada superou a
prevista em cerca de 48 Mbps no download e 37 Mbps no upload. O RTT médio foi
superestimado nas duas direções. A Normal atribui cerca de 24\% e 27\%
de massa a tempos negativos, o que limita a interpretação da cobertura.

No treino global, variar $b_0$ de 10 a 1.000 Mbps alterou as taxas
posteriores em menos de $2\times10^{-6}$ por Mbps entre os extremos.
Variar $\tau_0^2$ entre 0,001 e 0,1 s$^2$ alterou as médias de RTT em
menos de 0,01 ms. Para perda, trocar a prior uniforme por
$\mathrm{Beta}(1/2,1/2)$ altera a média em menos de $10^{-6}$ em fração.

A perda prevista foi 2,26\%, ante 1,05\% no teste, tanto com a fração bruta
como com a discretizada após arredondamento a duas casas percentuais.
""" + loss_summary(global_rows.iloc[-1]) + r"""
A hipótese de uma probabilidade comum e o número artificial de pacotes
restringem a dispersão. Misturas de rotas, rajadas e dependência temporal
podem comprometer as hipóteses de independência e estabilidade.
""", encoding="utf-8")
    lrt = pd.read_csv(Data.OUT/"lrt.csv")
    tests = r"""
\subsection{Teste de hipótese}
Escolhemos A (client11) e B (client13) pelo contraste de vazões de download
no treino (684,12 e 594,16 Mbps) e RTTs médios próximos (12,68 e 11,73 ms).
A pergunta agora é se as médias de dois clientes diferem, por isso substituímos o servidor da análise exploratória por outro cliente. Comparamos as duas métricas de download no período posterior.
Calibramos no treino a forma comum por MLE após dividir cada vazão pela média
do grupo, o que equivale a perfilar as duas taxas. Para o RTT estimamos
$\sigma^2$ pela soma dos quadrados intragrupo dividida pelo total de medições
de treino. Mantivemos esses parâmetros sob ambas as hipóteses.

\paragraph{Vazão em Mbps.}
Testamos $H_0:\beta_A=\beta_B$ contra taxas distintas.
Com $S_g=\sum_i y_{gi}$, $n=n_A+n_B$ e
$C=\prod_{gi}y_{gi}^{k-1}/\Gamma(k)^n$,
\[
L_0=C\beta^{nk}e^{-\beta(S_A+S_B)},\qquad
L_1=C\prod_g\beta_g^{n_g k}e^{-\beta_g S_g}.
\]
Anular os escores fornece $\hat\beta=k/\bar y$ e
$\hat\beta_g=k/\bar y_g$. Em ambos os máximos o termo exponencial é
$e^{-nk}$. Cancelando-o e cancelando $C$, obtemos
$W=2(\ell_1-\ell_0)=2k\sum_g n_g\log(\bar y/\bar y_g)$.

\paragraph{RTT em segundos.}
Testamos $H_0:\mu_A=\mu_B$ contra médias distintas. Para
$Q_g(u)=\sum_i(y_{gi}-u)^2$ e $K=(2\pi\sigma^2)^{-n/2}$,
\[
L_0=K e^{-\sum_g Q_g(\mu)/(2\sigma^2)},\qquad
L_1=K e^{-\sum_g Q_g(\mu_g)/(2\sigma^2)}.
\]
Minimizar as somas quadráticas dá $\bar y$ e $\bar y_g$, respectivamente.
O termo cruzado na expansão em torno de $\bar y_g$ desaparece, pois os
resíduos somam zero. Assim
$W=\sum_g n_g(\bar y_g-\bar y)^2/\sigma^2
=n_A n_B(\bar y_A-\bar y_B)^2/(n\sigma^2)$.

As médias conjuntas são ponderadas pelos tamanhos dos grupos.
Para a vazão, as taxas estimadas sob a hipótese nula e sob a alternativa
(A e B) foram 0,049432, 0,128527 e 0,031551 por Mbps, respectivamente.
Para RTT, as estimativas são as médias conjunta e individuais, convertidas para ms na tabela.
Usamos $p=2\Phi(-\sqrt{W})$ em escala logarítmica para evitar subfluxo.

Em cada teste usamos $\alpha=0,05$ e a aproximação $\chi^2_1$,
pois os parâmetros comuns foram estimados. Rejeitamos quando
$W>3,84146$, com $p=P(\chi^2_1\ge W)$. A Tabela~\ref{tab:decisoes} resume as decisões.
"""
    tests += decision_table(lrt)
    tests += r"""
\begin{figure}[H]\centering\includegraphics[width=.83\linewidth]{coe-lrt.pdf}\caption{Região de rejeição a 5\%. O valor de W da Gamma excede a escala horizontal.}\label{fig:lrt}\end{figure}
\subsection{Discussão e conclusão}
Rejeitamos ambas as hipóteses ao nível individual de 5\%. A vazão média de A
caiu para 145,66 Mbps, enquanto B registrou 593,34 Mbps, invertendo a ordem do
treino. Essa mudança põe em dúvida a estabilidade do parâmetro de forma.
O RTT médio de A superou o de B em cerca de 1,50 ms. Uma diferença de 1,50 ms pode ter impacto distinto conforme a aplicação. A evidência para RTT
é mais sensível ao nível adotado. A seleção exploratória, possíveis alterações
de rota, dependência temporal e parâmetros comuns limitam a generalização.
As decisões são por teste, sem controle conjunto de erro.
No treino, as formas Gamma estimadas separadamente foram 8,06 e 318,22.
No teste foram 23,26 e 467,49. A autocorrelação de primeira ordem da
vazão de A, ordenada por instante, foi 0,78 no treino e 0,31 no teste.
Assim, forma comum e independência são aproximações frágeis. Para RTT,
os desvios padrão no teste foram 3,31 e 5,75 ms. Os valores-p são nominais,
condicionados às hipóteses dos modelos. A diferença observada descreve
estas janelas e pode refletir a composição de rotas e servidores.
"""
    (package/"testes.tex").write_text(tests, encoding="utf-8")
    (package/"ia.tex").write_text(r"""
Na Parte 1, usamos Antigravity para pesquisar bibliotecas e planejar o código e Gemini para preparar tabelas. O Codex auxiliou no inventário do código existente, no planejamento,
na implementação das posteriores e previsões e na geração de tabelas e figuras.
Na Parte 2, auxiliou na formulação dos testes, nos cálculos e na preparação
das demonstrações. Os cálculos foram confrontados com estimativas de referência, integração numérica e otimização independente das verossimilhanças.
Código do projeto: \url{https://github.com/arthurmsen/Projeto-de-Curso-Probest}.
""", encoding="utf-8")
    files = [package/name for name in ("bayes.tex", "discussao.tex", "testes.tex", "ia.tex")]
    for folder, names in [("graficos_bayes", ["ALL", "client13", "server07"]),
                          ("graficos_testes", ["lrt"])]:
        for name in names:
            shutil.copyfile(Data.ROOT/folder/f"{name}.pdf", package/f"coe-{name}.pdf")
            files.append(package/f"coe-{name}.pdf")
    for name in ["client13", "server07"]:
        filename = f"{name}_complemento.png"
        shutil.copyfile(Path(os.getenv("NDT_PLOTS", Data.ROOT))/"graficos_eda"/filename, package/filename)
        files.append(package/filename)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Data.ROOT, text=True)
    manifest = dict(split=split, revision=revision.strip(),
                    files={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                           for f in files})
    (Data.OUT/"manifest.json").write_text(json.dumps(manifest, indent=2))
    archive(Data.OUT/"overleaf.zip", files)


def verify_run(ref, run):
    if any(ref[k] != run[k] for k in ('sha256', 'cutoff')):
        raise ValueError('Entrada ou corte divergente')


def supplement():
    import Temporal
    import Diagnostics
    import PriorSensitivity
    import LrtSensitivity

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    ref = json.loads((Data.OUT/'split.json').read_text())
    check_source(ref['sha256'])
    target = Data.OUT/'suplemento'
    target.mkdir(exist_ok=True)

    def verify():
        _, test = Data.split_chronological(Data.load())
        verify_run(ref, dict(sha256=digest(Data.CSV), cutoff=str(test.timestamp.min())))

    verify()
    for module in (Temporal, Diagnostics, PriorSensitivity, LrtSensitivity):
        module.main()
        verify()
    files = [Data.OUT/name for name in ('temporal.csv','diagnostics.csv','priors.csv','lrt_sensitivity.csv')]
    figure = target/'temporal.pdf'
    shutil.copyfile(Data.ROOT/'graficos_bayes'/figure.name, figure)
    diag = pd.read_csv(files[1]).set_index(['entity','variable'])
    priors = pd.read_csv(files[2]).set_index(['entity','variable','scenario'])
    tests = pd.read_csv(files[3]).set_index(['family','window'])



    rows = []
    for client in Temporal.CLIENTS:
        base, empirical = [priors.loc[client,'download_throughput_bps',s] for s in ('base','empirical')]
        rows.append([client, fmt(base.pred_mean), fmt(empirical.pred_mean), fmt(base.test_mean),
                     fmt(100*base.coverage,1), fmt(100*empirical.coverage,1)])
    forecasts = table(['Cliente','Base','Empírica','Observada',r'IP base (\%)',r'IP emp. (\%)'],rows, caption="Download no teste sob duas priors.", label="tab:forecasts")
    rows = []
    for client in Temporal.CLIENTS:
        loss = diag.loc[client,'packet_loss_percent']
        mass = diag.loc[client,'rtt_download_sec'].negative_mass
        rows.append([client, fmt(100*mass), fmt(100*loss.raw_zero), fmt(100*loss.zero),
                     number(loss.model_zero, 3), fmt(loss.dispersion)])
    support = table(['Cliente',r'RTT DL $<0$ (\%)',r'Brutos (\%)',r'Discretos (\%)',
                     r'$P(X=0)$','Dispersão'], rows, caption="Diagnóstico dos ajustes integrais.", label="tab:support")
    rows = []
    for key, label in [('full','Inteira'), ('first','Primeira metade'), ('last','Segunda metade'),
                       ('common','Servidores comuns')]:
        g, n = tests.loc['Gamma',key], tests.loc['Normal',key]
        rows.append([label, f'{n.nA}/{n.nB}',fmt(g.difference),fmt(g.W),fmt(n.difference),fmt(n.W),fmt(n.p,3)])
    windows = table(['Janela','A/B',r'$\Delta$ Mbps',r'$W$ vazão',r'$\Delta$ ms',r'$W$ RTT',r'$p$ RTT'],rows, caption="Contrastes de download por período.", label="tab:windows")
    source = r"""
\newcommand{\serieNDT}{
\paragraph{Vazão ao longo do mês.}
A linha vertical marca o corte de 23/08 às 08:51:33 UTC. Cada ponto resume a parte do dia
pertencente à respectiva janela. As faixas mostram os quartis e as lacunas indicam dias sem dados.
Perto de 22/08, a mediana de download sobe no client08 e cai no client11. O client13 mantém
um patamar próximo de 600 Mbps. Essas mudanças aparentes motivam a análise dos erros de previsão.
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{temporal.pdf}\caption{Vazão diária e previsão média. Azul indica treino e laranja, teste.}\label{fig:tempo}\end{figure}\par}
\newcommand{\diagnosticoNDT}{
\paragraph{Limites dos modelos na amostra completa.}
A Normal ajustada atribui probabilidade a tempos negativos. Para a perda, comparamos
a frequência de zeros antes e depois da conversão para mil pacotes com a probabilidade
binomial de zero (em fração). A dispersão divide a variância amostral das contagens pela
variância binomial ajustada.
""" + support + r"""
O arredondamento aumenta a frequência de zeros. Mesmo os zeros brutos do client11 são
muito mais frequentes que o previsto. A heterogeneidade entre medições pode contribuir
para a dispersão excessiva.
\paragraph{Sensibilidade às distribuições a priori.}
Em cada cliente, usamos apenas o treino dos demais clientes, com pesos iguais, para
estimar por momentos uma Normal para as médias de RTT, uma Beta para as proporções
de perda e uma Gamma para as taxas estimadas de vazão. Mantivemos a variância do RTT
e a forma da Gamma do treino do cliente analisado. Este Bayes empírico trata os
hiperparâmetros estimados como fixos e omite sua incerteza. A tabela compara médias
de download (Mbps) e cobertura dos intervalos preditivos de 95\% no teste.
""" + forecasts + r"""
Nos três casos, a previsão muda menos de 0,2 Mbps. No client11, ambas as previsões
excedem a média observada em mais de 530 Mbps. A mudança temporal é compatível com
esse erro persistente sob as duas escolhas de prior.\par}
\newcommand{\janelasNDT}{
\paragraph{Sensibilidade ao período observado.}
Dividimos o teste em metades de mesma duração e mantivemos a calibração do treino.
As diferenças seguem a ordem A menos B. A/B indica os tamanhos amostrais.
""" + windows + r"""
Para vazão, todos os valores de $W$ excedem o crítico de 6,63 a 1\%.
Para RTT, a diferença continua positiva, mas só a janela inteira e sua restrição
a servidores comuns rejeitam a igualdade a 5\%, e nenhuma rejeita a 1\%.
Cada metade tem menos observações, o que reduz a potência do teste para um mesmo efeito. A restrição conserva todas as medições e admite
pesos diferentes por servidor. Os recortes se sobrepõem e a dependência temporal
limita a leitura dos valores-p nominais.\par}
\newcommand{\creditoNDT}{O Codex também auxiliou no brainstorming e na implementação dos
diagnósticos temporais e das análises de sensibilidade. A discussão tomou como referência
a \href{https://github.com/PhelHilha/probest-ndt-2026/tree/2efce44}{análise pública de
PhelHilha} sobre mudanças temporais, suporte dos modelos e priors. Recalculamos os
resultados com os dados da disciplina e o corte cronológico deste trabalho.}
"""
    tex = target/'complementos.tex'
    tex.write_text(source,encoding='utf-8')
    manifest = dict(ref, files={f.name:digest(f) for f in [*files,figure,tex,Data.OUT/'full.csv',
                                                         Data.OUT/'predictions.csv',Data.OUT/'lrt.csv']})
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--supplement', action='store_true')
    if parser.parse_args().supplement:
        supplement()
    else:
        main()
