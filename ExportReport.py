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


def table(headers, rows):
    body = [" & ".join(map(str, row)) + r"\\" for row in rows]
    return "\n".join([r"\begin{center}\resizebox{\linewidth}{!}{%",
                      r"\begin{tabular}{l" + "r"*(len(headers)-1) + r"}\toprule",
                      " & ".join(headers) + r"\\\midrule", *body,
                      r"\bottomrule\end{tabular}}\end{center}"])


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
    estimates, forecasts, parameters = [], [], []
    for label, row in zip(labels, global_rows.itertuples()):
        estimates.append([label, row.n_train, f"{row.mle:.8g}", f"{row.estimate:.8g}",
                          f"{row.delta:.4g}", f"[{row.ci_low:.6g}, {row.ci_high:.6g}]"])
        forecasts.append([label, row.unit, row.n_test, f"{row.pred_mean:.6g}",
                          f"{row.test_mean:.6g}", f"{row.pred_var:.6g}",
                          f"{row.test_var:.6g}", f"{100*row.coverage:.2f}"])
        first, second = (row.mu, row.tau2) if row.unit == "s" else (row.a, row.b)
        parameters.append([label, f"{row.fixed:.7g}", f"{first:.8g}", f"{second:.8g}"])
    bayes = r"""
\subsubsection{Previsão fora da amostra}
As tabelas anteriores descrevem a série integral. Ordenamos os registros em UTC e
reservamos as medições a partir de 23/08/2025 às 08:51:33 para teste
(4.960 registros anteriores e 2.127 posteriores ou simultâneos ao corte).
Removemos sentinelas por variável. Reestimamos os parâmetros fixos e as
posteriores apenas no treino com as priors já apresentadas. Como a EDA integral
já era conhecida, esta avaliação é retrospectiva.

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

A coluna fixa contém $k$, $\sigma^2$ ou $m$. Os dois parâmetros posteriores
são $(a,b)$ ou $(\mu_n,\tau_n^2)$.
"""
    bayes += table(["Série", "Fixo", "Primeiro", "Segundo"], parameters)
    bayes += r"""
Comparamos $\beta$ em $\mathrm{Mbps}^{-1}$, $\mu$ em segundos e $p$ em fração.
A diferença é a média posterior menos o MLE. O intervalo é de credibilidade.
"""
    bayes += table(["Série", "Treino", "MLE", "Bayes", "Diferença", r"ICr 95\%"], estimates)
    bayes += r"""
Momentos para uma nova observação e momentos empíricos no teste.
A variância amostral usa divisor $n-1$ e unidades quadráticas.
A cobertura considera o intervalo preditivo central de 95\%.
"""
    bayes += table(["Série", "Unidade", "Teste", "Média prev.", "Média obs.",
                    "Var. prev.", "Var. obs.", r"Cobertura (\%)"], forecasts)
    for entity in ["ALL", "client13", "server07"]:
        bayes += "\n" + r"\par\noindent\includegraphics[width=\linewidth]{coe-" + entity + ".pdf}\n"
    (package/"bayes.tex").write_text(bayes, encoding="utf-8")
    (package/"discussao.tex").write_text(r"""
Na amostra global, as médias posteriores diferem dos MLEs em menos de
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
A variância observada da fração discretizada foi mais de vinte vezes a prevista.
Apenas 4,94\% das observações ficaram no intervalo nominal de 95\%.
A hipótese de uma probabilidade comum e o número artificial de pacotes
restringem a dispersão. Misturas de rotas, rajadas e dependência temporal
podem comprometer as hipóteses de independência e estabilidade.
""", encoding="utf-8")
    lrt = pd.read_csv(Data.OUT/"lrt.csv")
    results = []
    for row in lrt.itertuples():
        p = f"{row.p:.6g}" if np.isfinite(row.p) else r"$<10^{-300}$"
        results.append([row.family, row.nA, row.nB, f"{row.fixed:.7g}",
                        f"{row.meanA:.7g}", f"{row.meanB:.7g}", f"{row.mean:.7g}",
                        f"{row.logL0:.7f}", f"{row.logL1:.7f}", f"{row.W:.6g}", p])
    tests = r"""
\subsection{Teste de hipótese}
Escolhemos A (client11) e B (client13) pelo contraste de vazões de download
no treino (684,12 e 594,16 Mbps) e RTTs médios próximos (12,68 e 11,73 ms).
Comparamos as duas métricas de download no período posterior.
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
Para RTT, as estimativas são as médias conjuntas e individuais da tabela.
Usamos $p=2\Phi(-\sqrt{W})$ em escala logarítmica para evitar subfluxo.

Em cada teste usamos $\alpha=0,05$ e a aproximação $\chi^2_1$,
pois os parâmetros comuns foram estimados. Rejeitamos quando
$W>3,84146$, com $p=P(\chi^2_1\ge W)$. A coluna fixa mostra $k$ ou $\sigma^2$.
"""
    tests += table(["Modelo", "A (n)", "B (n)", "Fixo", "Média A", "Média B", "Conjunta",
                    r"$\ell_0$", r"$\ell_1$", "$W$", "$p$"], results)
    tests += r"""
\par\noindent\includegraphics[width=\linewidth]{coe-lrt.pdf}
\subsection{Discussão e conclusão}
Rejeitamos ambas as hipóteses ao nível individual de 5\%. A vazão média de A
caiu para 145,66 Mbps, enquanto B registrou 593,34 Mbps, invertendo a ordem do
treino. Essa mudança põe em dúvida a estabilidade do parâmetro de forma.
O RTT médio de A superou o de B em cerca de 1,50 ms. A evidência para RTT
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
Na Parte 1, o Codex auxiliou no inventário do código existente, no planejamento,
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

    def fmt(x, digits=2):
        return f'{x:.{digits}f}'.replace('.', ',')

    rows = []
    for client in Temporal.CLIENTS:
        base, empirical = [priors.loc[client,'download_throughput_bps',s] for s in ('base','empirical')]
        rows.append([client, fmt(base.pred_mean), fmt(empirical.pred_mean), fmt(base.test_mean),
                     fmt(100*base.coverage,1), fmt(100*empirical.coverage,1)])
    forecasts = table(['Cliente','Base','Empírica','Observada',r'Cob. base (\%)',r'Cob. emp. (\%)'],rows)
    rows = []
    for client in Temporal.CLIENTS:
        loss = diag.loc[client,'packet_loss_percent']
        mass = diag.loc[client,'rtt_download_sec'].negative_mass
        rows.append([client, fmt(100*mass), fmt(100*loss.raw_zero), fmt(100*loss.zero),
                     f'{loss.model_zero:.2e}', fmt(loss.dispersion)])
    support = table(['Cliente',r'RTT DL negativo (\%)',r'Zeros brutos (\%)',r'Zeros discretos (\%)',
                     r'$P(X=0)$ binomial','Dispersão'], rows)
    rows = []
    for key, label in [('full','Inteira'), ('first','Primeira metade'), ('last','Segunda metade'),
                       ('common','Servidores comuns')]:
        g, n = tests.loc['Gamma',key], tests.loc['Normal',key]
        rows.append([label, f'{n.nA}/{n.nB}',fmt(g.difference),fmt(g.W),fmt(n.difference),fmt(n.W),fmt(n.p,3)])
    windows = table(['Janela','A/B',r'$\Delta$ Mbps',r'$W$ vazão',r'$\Delta$ ms',r'$W$ RTT',r'$p$ RTT'],rows)
    source = r"""
\newcommand{\serieNDT}{
\paragraph{Vazão ao longo do mês.}
A linha vertical marca o corte de 23/08 às 08:51:33 UTC. Cada ponto resume a parte do dia
pertencente à respectiva janela. As faixas mostram os quartis e as lacunas indicam dias sem dados.
Perto de 22/08, a mediana de download sobe no client08 e cai no client11. O client13 mantém
um patamar próximo de 600 Mbps. Essas mudanças aparentes motivam a análise dos erros de previsão.
\par\noindent\includegraphics[width=\linewidth]{temporal.pdf}\par}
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
As metades têm menos observações. A restrição conserva todas as medições e admite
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
