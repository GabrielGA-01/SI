"""Comparação estatística dos 7 cenários de features (frequencia, geometrica, misto e combinações).

Pergunta: há diferença de desempenho entre os cenários e usar mais de um tipo de análise ajuda?

Entradas (geradas por `experimento_cruzado.py`, em `analysis_results/cross_dataset/`):
  * `predicoes/*.csv`  -> probabilidade de cada imagem de teste, por (experimento, treino, teste, cenário).
                          Base da análise PAREADA (recomendada).
  * `resumo_*.csv`     -> usado apenas se `predicoes/` não existir (modo reduzido, sem bootstrap).

Análises
  1. Por combinação (experimento, treino, teste): ROC-AUC por cenário com IC95% e as diferenças par a par
     por bootstrap pareado, reamostrando GRUPOS de origem (as mesmas imagens em todos os cenários),
     com correção de Holm para as 21 comparações.
  2. "Combinar ajuda?": cada cenário composto contra cada um dos seus componentes (ex.: frequencia+geometrica
     vs frequencia e vs geometrica), com Holm dentro de cada combinação.
  3. Entre combinações: teste de Friedman (blocos = combinações) com postos médios, Wilcoxon pareado com Holm
     e contagem de vitórias. Poucos blocos => baixo poder; o relatório mostra os limites.

Uso:  python analise_cenarios.py [--dir analysis_results/cross_dataset] [--n-boot 2000] [--metrica roc_auc]
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

CENARIOS_BASE = ("frequencia", "geometrica", "misto")


# ----------------------------------------------------------------------------
# Métricas e utilidades
# ----------------------------------------------------------------------------
def auc_roc_rapido(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC por postos (Mann-Whitney); NaN se faltar uma das classes."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _auc_pr(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, p))


METRICAS = {"roc_auc": auc_roc_rapido, "pr_auc": _auc_pr}


def holm(pvalores: np.ndarray) -> np.ndarray:
    """Correção de Holm-Bonferroni (p ajustados, monótonos)."""
    p = np.asarray(pvalores, dtype=float)
    ordem = np.argsort(p)
    m = len(p)
    aj = np.empty(m)
    atual = 0.0
    for rank, i in enumerate(ordem):
        atual = max(atual, (m - rank) * p[i])
        aj[i] = min(1.0, atual)
    return aj


def componentes(cenario: str) -> tuple[str, ...]:
    return tuple(cenario.split("+"))


def constituintes_simples(cenario: str) -> list[str]:
    """Subconjuntos próprios do cenário composto (ex.: 'a+b+c' -> a, b, c, a+b, a+c, b+c)."""
    comp = componentes(cenario)
    out = []
    for r in range(1, len(comp)):
        out.extend("+".join(c) for c in combinations(comp, r))
    return out


# ----------------------------------------------------------------------------
# Carregamento
# ----------------------------------------------------------------------------
def carregar_predicoes(dir_pred: Path) -> dict[tuple[str, str, str], dict]:
    """{(experimento, treino, teste): {"y", "grupos", "P": DataFrame(cenário -> proba)}} alinhado por imagem."""
    arquivos = sorted(dir_pred.glob("*.csv"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum CSV de predições em {dir_pred}")
    df = pd.concat((pd.read_csv(a) for a in arquivos), ignore_index=True)
    saida: dict[tuple[str, str, str], dict] = {}
    for chave, g in df.groupby(["experimento", "dataset_treino", "dataset_teste"], sort=False):
        base = None
        colunas = {}
        for cen, gc in g.groupby("cenario", sort=False):
            gc = gc.reset_index(drop=True)
            ref = gc[["image_id", "grupo", "y_true"]]
            if base is None:
                base = ref
            elif not ref.equals(base):
                raise ValueError(f"Conjuntos de teste desalinhados entre cenários em {chave}")
            colunas[cen] = gc["y_proba"].to_numpy()
        saida[chave] = {
            "y": base["y_true"].to_numpy().astype(int),
            "grupos": base["grupo"].astype(str).to_numpy(),
            "P": pd.DataFrame(colunas),
        }
    return saida


def carregar_resumos(dir_saida: Path, metrica: str) -> pd.DataFrame:
    """Modo reduzido: (experimento, treino, teste, cenário, valor) lido dos resumos."""
    partes = []
    for arq in sorted(dir_saida.glob("resumo_*.csv")):
        d = pd.read_csv(arq)
        if "experimento" not in d.columns:
            d["experimento"] = "cruzado"
        partes.append(d[["experimento", "dataset_treino", "dataset_teste", "cenario", metrica]])
    if not partes:
        raise FileNotFoundError(f"Nenhum resumo_*.csv em {dir_saida}")
    return pd.concat(partes, ignore_index=True).rename(columns={metrica: "valor"})


# ----------------------------------------------------------------------------
# 1) Bootstrap pareado por combinação
# ----------------------------------------------------------------------------
def bootstrap_pareado(
    y: np.ndarray, P: pd.DataFrame, grupos: np.ndarray, metrica: str = "roc_auc",
    n_boot: int = 2000, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (valores observados [S], réplicas [B, S]) reamostrando grupos com os mesmos índices em todos os cenários."""
    f = METRICAS[metrica]
    M = P.to_numpy()
    obs = np.array([f(y, M[:, j]) for j in range(M.shape[1])])
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(grupos, return_inverse=True)
    indices = [np.flatnonzero(inv == k) for k in range(len(ug))]
    reps = np.full((n_boot, M.shape[1]), np.nan)
    for b in range(n_boot):
        sel = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([indices[k] for k in sel])
        yb = y[idx]
        if yb.sum() in (0, len(yb)):
            continue
        for j in range(M.shape[1]):
            reps[b, j] = f(yb, M[idx, j])
    return obs, reps


def _p_bootstrap(delta_reps: np.ndarray) -> float:
    d = delta_reps[~np.isnan(delta_reps)]
    if len(d) == 0:
        return float("nan")
    # bilateral; +1 evita p=0 exato
    return float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))


def analisar_combinacao(chave, dados, metrica, n_boot, seed):
    y, grupos, P = dados["y"], dados["grupos"], dados["P"]
    cen = list(P.columns)
    obs, reps = bootstrap_pareado(y, P, grupos, metrica, n_boot, seed)
    exp, tr, te = chave

    por_cen = []
    for j, c in enumerate(cen):
        r = reps[:, j][~np.isnan(reps[:, j])]
        por_cen.append({
            "experimento": exp, "dataset_treino": tr, "dataset_teste": te, "cenario": c,
            "n_teste": len(y), "n_grupos": len(np.unique(grupos)), "prevalencia": float(y.mean()),
            "valor": obs[j],
            "ic_inf": float(np.percentile(r, 2.5)) if len(r) else np.nan,
            "ic_sup": float(np.percentile(r, 97.5)) if len(r) else np.nan,
        })

    pares = []
    for i, j in combinations(range(len(cen)), 2):
        d = reps[:, i] - reps[:, j]
        dd = d[~np.isnan(d)]
        pares.append({
            "experimento": exp, "dataset_treino": tr, "dataset_teste": te,
            "cenario_a": cen[i], "cenario_b": cen[j], "delta": obs[i] - obs[j],
            "delta_ic_inf": float(np.percentile(dd, 2.5)) if len(dd) else np.nan,
            "delta_ic_sup": float(np.percentile(dd, 97.5)) if len(dd) else np.nan,
            "p": _p_bootstrap(d),
        })
    pares = pd.DataFrame(pares)
    pares["p_holm"] = holm(pares["p"].to_numpy())

    contrastes = []
    for c in cen:
        for comp in constituintes_simples(c):
            if comp not in cen:
                continue
            i, j = cen.index(c), cen.index(comp)
            d = reps[:, i] - reps[:, j]
            dd = d[~np.isnan(d)]
            contrastes.append({
                "experimento": exp, "dataset_treino": tr, "dataset_teste": te,
                "composto": c, "componente": comp, "delta": obs[i] - obs[j],
                "delta_ic_inf": float(np.percentile(dd, 2.5)) if len(dd) else np.nan,
                "delta_ic_sup": float(np.percentile(dd, 97.5)) if len(dd) else np.nan,
                "p": _p_bootstrap(d),
            })
    contrastes = pd.DataFrame(contrastes)
    if len(contrastes):
        contrastes["p_holm"] = holm(contrastes["p"].to_numpy())
    return pd.DataFrame(por_cen), pares, contrastes


# ----------------------------------------------------------------------------
# 3) Entre combinações
# ----------------------------------------------------------------------------
def analise_entre_combinacoes(tab: pd.DataFrame) -> dict:
    """tab: linhas = combinações, colunas = cenários (valor da métrica)."""
    tab = tab.dropna(axis=1, how="any").dropna(axis=0, how="any")
    cen = list(tab.columns)
    n_blocos, k = tab.shape
    res: dict = {"n_blocos": n_blocos, "cenarios": cen}
    ranks = tab.rank(axis=1, ascending=False)
    res["postos_medios"] = ranks.mean().sort_values()
    res["medias"] = tab.mean().sort_values(ascending=False)
    if n_blocos >= 2 and k >= 3:
        stat, p = stats.friedmanchisquare(*[tab[c].to_numpy() for c in cen])
        res["friedman"] = (float(stat), float(p))
        # tamanho de efeito: W de Kendall
        res["kendall_w"] = float(stat / (n_blocos * (k - 1)))
    linhas = []
    for a, b in combinations(cen, 2):
        d = tab[a].to_numpy() - tab[b].to_numpy()
        if np.allclose(d, 0):
            p = 1.0
        else:
            try:
                p = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
            except ValueError:
                p = float("nan")
        linhas.append({
            "cenario_a": a, "cenario_b": b, "delta_medio": float(d.mean()),
            "vitorias_a": int((d > 0).sum()), "vitorias_b": int((d < 0).sum()), "empates": int((d == 0).sum()),
            "p": p,
        })
    pares = pd.DataFrame(linhas)
    valid = pares["p"].notna()
    pares["p_holm"] = np.nan
    if valid.any():
        pares.loc[valid, "p_holm"] = holm(pares.loc[valid, "p"].to_numpy())
    res["pares"] = pares
    # menor p possível do Wilcoxon exato com n blocos (limite de poder)
    res["p_minimo_wilcoxon"] = float(2 / 2 ** n_blocos) if n_blocos else float("nan")
    return res


def contrastes_entre_combinacoes(tab: pd.DataFrame) -> pd.DataFrame:
    """Composto vs cada componente, agregando as combinações (Wilcoxon pareado, Holm)."""
    linhas = []
    for c in tab.columns:
        for comp in constituintes_simples(c):
            if comp not in tab.columns:
                continue
            d = (tab[c] - tab[comp]).dropna().to_numpy()
            if len(d) == 0:
                continue
            try:
                p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)
            except ValueError:
                p = float("nan")
            linhas.append({
                "composto": c, "componente": comp, "n_combinacoes": len(d), "delta_medio": float(d.mean()),
                "vitorias_composto": int((d > 0).sum()), "derrotas_composto": int((d < 0).sum()), "p": p,
            })
    out = pd.DataFrame(linhas)
    if len(out):
        v = out["p"].notna()
        out["p_holm"] = np.nan
        out.loc[v, "p_holm"] = holm(out.loc[v, "p"].to_numpy())
    return out


# ----------------------------------------------------------------------------
# Relatório
# ----------------------------------------------------------------------------
def _fmt(df: pd.DataFrame, **kw) -> str:
    return df.to_markdown(index=False, floatfmt=".3f", **kw) if len(df) else "_(vazio)_"


def _sig(p: float) -> str:
    return "sim" if (p == p and p < 0.05) else "não"


def gerar_relatorio(metrica, por_cen, pares, contrastes, tab, entre, contr_entre, modo, n_boot) -> str:
    L: list[str] = [f"# Comparação dos 7 cenários — {metrica.upper().replace('_', '-')}", ""]
    if modo == "resumo":
        L += ["> **Modo reduzido**: não há `predicoes/`; sem bootstrap pareado por combinação. "
              "Rode o experimento de novo (os hiperparâmetros salvos são reaproveitados) para gerá-las.", ""]
    else:
        L += [f"Bootstrap pareado por grupo de origem, {n_boot} réplicas, IC95% percentil, Holm nas comparações.", ""]

    L += ["## 1. Desempenho por combinação (treino → teste)", "",
          tab.reset_index().rename(columns={"experimento": "exp", "dataset_treino": "treino",
                                             "dataset_teste": "teste"}).pipe(_fmt), ""]

    if len(por_cen):
        L += ["### Intervalos de confiança (95%)", ""]
        t = por_cen.copy()
        t["valor (IC95%)"] = t.apply(lambda r: f"{r.valor:.3f} [{r.ic_inf:.3f}; {r.ic_sup:.3f}]", axis=1)
        L += [_fmt(t.pivot_table(index=["experimento", "dataset_treino", "dataset_teste"],
                                  columns="cenario", values="valor (IC95%)", aggfunc="first").reset_index()), ""]

    if len(pares):
        L += ["## 2. Diferença significativa entre cenários dentro de cada combinação", "",
              "Pares com p ajustado (Holm) < 0,05:", ""]
        sig = pares[pares["p_holm"] < 0.05]
        L += [_fmt(sig[["experimento", "dataset_treino", "dataset_teste", "cenario_a", "cenario_b",
                        "delta", "delta_ic_inf", "delta_ic_sup", "p_holm"]]) if len(sig)
              else "Nenhum par difere significativamente após a correção.", ""]
        n_tot = pares.groupby(["experimento", "dataset_treino", "dataset_teste"]).size().iloc[0]
        resumo = pares.groupby(["experimento", "dataset_treino", "dataset_teste"]).apply(
            lambda g: pd.Series({"pares_significativos": int((g["p_holm"] < 0.05).sum()),
                                 "de": len(g)}), include_groups=False).reset_index()
        L += ["Resumo (pares significativos por combinação):", "", _fmt(resumo), ""]
        del n_tot

    if len(contrastes):
        L += ["## 3. Combinar tipos de análise melhora? (composto vs componentes)", "",
              "Δ = desempenho do composto − desempenho do componente. Positivo = combinar ajudou.", ""]
        c = contrastes.copy()
        c["ajuda?"] = np.where(c["p_holm"] < 0.05, np.where(c["delta"] > 0, "melhora", "piora"), "indistinguível")
        L += [_fmt(c[["experimento", "dataset_treino", "dataset_teste", "composto", "componente",
                      "delta", "delta_ic_inf", "delta_ic_sup", "p_holm", "ajuda?"]]), "",
              "Contagem:", "",
              _fmt(c.groupby("ajuda?").size().rename("n").reset_index()), ""]

    L += ["## 4. Entre combinações (visão global)", ""]
    if "friedman" in entre:
        st, p = entre["friedman"]
        L += [f"- Friedman: χ² = {st:.3f}, p = {p:.4f} ({_sig(p)} a 5%), blocos = {entre['n_blocos']}, "
              f"W de Kendall = {entre['kendall_w']:.3f}.", ""]
    L += ["Postos médios (1 = melhor) e média da métrica:", "",
          _fmt(pd.DataFrame({"posto_medio": entre["postos_medios"], "media": entre["medias"]})
               .sort_values("posto_medio").reset_index().rename(columns={"index": "cenario"})), ""]
    L += [f"Com {entre['n_blocos']} combinações o menor p possível do Wilcoxon exato é "
          f"{entre['p_minimo_wilcoxon']:.4f}; após Holm (21 pares) é muito difícil rejeitar. "
          "Use a contagem de vitórias como evidência de consistência.", ""]
    L += ["Composto vs componentes agregando combinações:", "", _fmt(contr_entre), ""]

    L += ["## Limites", "",
          "- Combinações que reutilizam as mesmas imagens (holdout e as linhas `columbia`/`casia_v1` do conjunto) "
          "não são independentes; trate os p entre combinações como indicativos.",
          "- Cenários com mais features têm mais graus de liberdade; ganho de composto pode refletir isso.",
          "- A seleção de hiperparâmetros é feita por cenário no treino, não no teste; diferenças pequenas "
          "dentro do ruído da busca não são evidência de superioridade.",
          "- Significância estatística não implica relevância prática; olhe Δ e o IC, não só p."]
    return "\n".join(L)


def _figura(tab: pd.DataFrame, caminho: Path, metrica: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.3 * tab.shape[1] + 3, 0.5 * len(tab) + 2))
    im = ax.imshow(tab.to_numpy(), cmap="viridis", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(tab.shape[1]), tab.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(tab)), [" | ".join(map(str, i)) for i in tab.index])
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v < 0.75 else "k", fontsize=8)
    fig.colorbar(im, label=metrica)
    ax.set_title(f"{metrica} por cenário e combinação (experimento | treino | teste)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Orquestração
# ----------------------------------------------------------------------------
def analisar(dir_saida: Path, metrica: str = "roc_auc", n_boot: int = 2000, seed: int = 42,
             dir_destino: Path | None = None) -> dict:
    dir_saida = Path(dir_saida)
    destino = Path(dir_destino) if dir_destino else dir_saida / "comparacao_cenarios"
    destino.mkdir(parents=True, exist_ok=True)
    dir_pred = dir_saida / "predicoes"

    if dir_pred.is_dir() and any(dir_pred.glob("*.csv")):
        modo = "predicoes"
        dados = carregar_predicoes(dir_pred)
        todos_cen, todos_par, todos_con = [], [], []
        for chave, d in dados.items():
            print(f"[{'|'.join(chave)}] bootstrap pareado ({len(d['y'])} imagens)...")
            a, b, c = analisar_combinacao(chave, d, metrica, n_boot, seed)
            todos_cen.append(a); todos_par.append(b); todos_con.append(c)
        por_cen = pd.concat(todos_cen, ignore_index=True)
        pares = pd.concat(todos_par, ignore_index=True)
        contrastes = pd.concat(todos_con, ignore_index=True)
        tab = por_cen.pivot_table(index=["experimento", "dataset_treino", "dataset_teste"],
                                  columns="cenario", values="valor", aggfunc="first")
    else:
        modo = "resumo"
        r = carregar_resumos(dir_saida, metrica)
        tab = r.pivot_table(index=["experimento", "dataset_treino", "dataset_teste"],
                            columns="cenario", values="valor", aggfunc="first")
        por_cen = pares = contrastes = pd.DataFrame()

    entre = analise_entre_combinacoes(tab)
    contr_entre = contrastes_entre_combinacoes(tab)

    tab.to_csv(destino / f"tabela_{metrica}.csv")
    if len(por_cen):
        por_cen.to_csv(destino / f"{metrica}_por_cenario_ic.csv", index=False)
        pares.to_csv(destino / f"{metrica}_pares_por_combinacao.csv", index=False)
        contrastes.to_csv(destino / f"{metrica}_composto_vs_componentes.csv", index=False)
    entre["pares"].to_csv(destino / f"{metrica}_pares_entre_combinacoes.csv", index=False)
    contr_entre.to_csv(destino / f"{metrica}_composto_vs_componentes_global.csv", index=False)
    try:
        _figura(tab, destino / f"mapa_{metrica}.png", metrica)
    except Exception as e:  # figura é opcional
        print(f"[aviso] figura não gerada: {e}")
    relatorio = gerar_relatorio(metrica, por_cen, pares, contrastes, tab, entre, contr_entre, modo, n_boot)
    (destino / f"relatorio_{metrica}.md").write_text(relatorio, encoding="utf-8")
    print(f"\n[Saída] {destino}")
    return {"tabela": tab, "entre": entre, "contrastes_global": contr_entre, "modo": modo,
            "por_cenario": por_cen, "pares": pares, "contrastes": contrastes, "destino": destino}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dir_padrao = Path(__file__).resolve().parent.parent / "analysis_results" / "cross_dataset"
    p.add_argument("--dir", default=dir_padrao)
    p.add_argument("--metrica", choices=sorted(METRICAS), default="roc_auc")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--destino", default=None)
    return p


if __name__ == "__main__":
    a = _parser().parse_args()
    analisar(Path(a.dir), a.metrica, a.n_boot, a.seed, Path(a.destino) if a.destino else None)