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

Além do gráfico da métrica escolhida, gera sempre `mapa_acuracia.png` para comparar os cenários.
Quando há modelos em `modelos/`, grava as cinco features de cada modelo em CSV e, no TXT, somente
para o cenário com frequência, geometria e bordas/sensores combinados. Também atualiza a tabela
LaTeX importada por `article/default/article.tex`.
Também gera mapas de frequência, geometria e bordas/sensores para quatro imagens de exemplo em `imagens/`.

Uso:  python analise_cenarios.py [--dir analysis_results/cross_dataset] [--n-boot 2000] [--metrica roc_auc]
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

CENARIOS_BASE = ("frequencia", "geometrica", "misto")
CENARIO_TODAS_FEATURES = "+".join(CENARIOS_BASE)
ARQUIVO_TABELA_FEATURES_TEX = (
    Path(__file__).resolve().parent.parent / "article" / "default" / "top_5_features_por_modelo.tex"
)
IMAGENS_AMOSTRA = (
    ("casia_v1", "casia", "Au_nat_0075.jpg", "4cam_auth", Path("data/Casia_V1/Au/Au_nat_0075.jpg")),
    (
        "casia_v1", "casia", "Sp_S_NNN_T_txt0007_txt0007_0007.jpg", "4cam_splc",
        Path("data/Casia_V1/Sp/Sp_S_NNN_T_txt0007_txt0007_0007.jpg"),
    ),
    (
        "columbia", "columbia", "canonxt_08_sub_01_edgemask_3.jpg", "4cam_auth",
        Path("data/columbia/4cam_auth/edgemask/canonxt_08_sub_01_edgemask_3.jpg"),
    ),
    (
        "columbia", "columbia", "nikond70_canonxt_sub_04_edgemask.jpg", "4cam_splc",
        Path("data/columbia/4cam_splc/edgemask/nikond70_canonxt_sub_04_edgemask.jpg"),
    ),
)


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


def _acuracia(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    return float(np.mean(y == (p >= 0.5)))


METRICAS = {"acuracia": _acuracia, "roc_auc": auc_roc_rapido, "pr_auc": _auc_pr}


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


def _rotulo_cenario(cenario):
    if not isinstance(cenario, str):
        return cenario
    partes = componentes(cenario)
    if not all(parte in CENARIOS_BASE for parte in partes):
        return cenario
    return "+".join("bordas e sensores" if parte == "misto" else parte for parte in partes)


def _rotular_cenarios(df: pd.DataFrame) -> pd.DataFrame:
    resultado = df.copy()
    for coluna in ("cenario", "cenario_a", "cenario_b", "composto", "componente"):
        if coluna in resultado.columns:
            resultado[coluna] = resultado[coluna].map(_rotulo_cenario)
    resultado = resultado.rename(columns={
        coluna: _rotulo_cenario(coluna)
        for coluna in resultado.columns
        if isinstance(coluna, str) and _rotulo_cenario(coluna) != coluna
    })
    return resultado


def _formatar_top_features_txt(top_features: pd.DataFrame) -> str:
    top_completo = top_features[top_features["cenario"] == CENARIO_TODAS_FEATURES]
    exibicao = _rotular_cenarios(top_completo)
    linhas = []
    for (modelo, cenario), grupo in exibicao.groupby(["modelo", "cenario"], sort=False):
        features = "; ".join(
            f"{linha.feature}, {linha.importancia:.6f}" for linha in grupo.itertuples(index=False)
        )
        treino = modelo.rpartition("__")[0] or modelo
        linhas.append(f"{cenario} - {features} [modelo: {treino}]")
    return "\n".join(linhas) + ("\n" if linhas else "")


def _origem_feature_tex(feature: str) -> str:
    if feature in {"n_janelas", "frac_bloco_valido", "tem_ref_prnu", "textura_var_mediana"}:
        return "Bordas e sensores (contexto)"
    if feature.startswith(("ruido_mad_", "z_ruido_", "pico_ream_", "z_ream_")):
        return r"Frequ\^encia"
    if feature == "n_segmentos" or feature.startswith(
        ("comp_", "ang_std", "n_linhas", "vp1_", "vp2_", "razao_votos_")
    ):
        return r"Geom\'etrica"
    if feature.startswith(
        ("borda_halo_", "z_borda_", "prnu_rms_", "z_prnu_rms_", "z_prnu_corr_anom_")
    ):
        return "Bordas e sensores"
    raise ValueError(f"Origem de análise desconhecida para a feature {feature!r}")


def _escapar_identificador_tex(valor: str) -> str:
    return valor.replace("_", r"\_")


def _formatar_top_features_tex(top_features: pd.DataFrame) -> str:
    top_completo = top_features[top_features["cenario"] == CENARIO_TODAS_FEATURES]
    linhas = [
        "% Gerado automaticamente por codes/analisar_cenarios.py; nao editar manualmente.",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular}{@{}c l r l@{}}",
        r"    \toprule",
        r"    Posi\c{c}\~ao & Vari\'avel & Import\^ancia & An\'alise de origem \\",
        r"    \midrule",
    ]
    modelos = top_completo["modelo"].drop_duplicates().tolist()
    for indice, modelo in enumerate(modelos):
        if indice:
            linhas.append(r"    \midrule")
        treino = modelo.rpartition("__")[0] or modelo
        linhas.append(
            rf"    \multicolumn{{4}}{{@{{}}l}}{{\textbf{{\texttt{{{_escapar_identificador_tex(treino)}}}}}}} \\"
        )
        grupo = top_completo[top_completo["modelo"] == modelo].sort_values("posicao")
        for linha in grupo.itertuples(index=False):
            feature = _escapar_identificador_tex(str(linha.feature))
            importancia = f"{float(linha.importancia):.6f}".replace(".", ",")
            origem = _origem_feature_tex(str(linha.feature))
            linhas.append(
                f"    {int(linha.posicao)} & \\texttt{{{feature}}} & {importancia} & {origem} \\\\"
            )
    linhas.extend((
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Cinco vari\'aveis mais importantes do modelo com frequ\^encia + geometria + bordas e sensores, por configura\c{c}\~ao de conjunto de dados.}",
        r"  \label{tab:importancias}",
        r"\end{table}",
        "",
    ))
    return "\n".join(linhas)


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


def _tabela_predicoes(dados: dict, metrica: str) -> pd.DataFrame:
    linhas = []
    for (experimento, treino, teste), d in dados.items():
        for cenario in d["P"].columns:
            linhas.append({
                "experimento": experimento,
                "dataset_treino": treino,
                "dataset_teste": teste,
                "cenario": cenario,
                "valor": METRICAS[metrica](d["y"], d["P"][cenario].to_numpy()),
            })
    return pd.DataFrame(linhas).pivot_table(
        index=["experimento", "dataset_treino", "dataset_teste"],
        columns="cenario",
        values="valor",
        aggfunc="first",
    )


def principais_features_modelos(dir_modelos: Path) -> pd.DataFrame:
    """Extrai as cinco maiores importâncias do Random Forest de cada modelo salvo."""
    colunas_saida = ["modelo", "cenario", "posicao", "feature", "importancia"]
    arquivos = sorted(Path(dir_modelos).glob("*.joblib"))
    linhas = []
    for arquivo in arquivos:
        pacote = joblib.load(arquivo)
        if not isinstance(pacote, dict) or not {"modelo", "colunas"} <= set(pacote):
            raise ValueError(f"Formato inválido no modelo salvo: {arquivo}")

        modelo = pacote["modelo"]
        etapas = getattr(modelo, "named_steps", None)
        if etapas is None or "rf" not in etapas:
            raise ValueError(f"Etapa 'rf' ausente no modelo salvo: {arquivo}")
        floresta = etapas["rf"]
        if not hasattr(floresta, "feature_importances_"):
            raise ValueError(f"Importâncias de features ausentes no modelo salvo: {arquivo}")

        features = list(pacote["colunas"])
        importancias = np.asarray(floresta.feature_importances_, dtype=float)
        if len(features) != len(importancias):
            imputador = etapas.get("imputer")
            if imputador is None or not hasattr(imputador, "get_feature_names_out"):
                raise ValueError(f"Features e importâncias desalinhadas no modelo salvo: {arquivo}")
            features = list(imputador.get_feature_names_out(input_features=features))
        if len(features) != len(importancias):
            raise ValueError(f"Features e importâncias desalinhadas no modelo salvo: {arquivo}")
        if not np.isfinite(importancias).all():
            raise ValueError(f"Importâncias não finitas no modelo salvo: {arquivo}")

        ordem = np.argsort(-importancias, kind="stable")[:5]
        cenario = arquivo.stem.rsplit("__", 1)[-1]
        linhas.extend({
            "modelo": arquivo.stem,
            "cenario": cenario,
            "posicao": posicao,
            "feature": str(features[indice]),
            "importancia": float(importancias[indice]),
        } for posicao, indice in enumerate(ordem, start=1))
    return pd.DataFrame(linhas, columns=colunas_saida)


def _titulo_mapa_amostra(nome_dataset: str, nome_imagem: str, label: str, analise: str) -> str:
    datasets = {"casia": "CASIA v1", "columbia": "Columbia"}
    splice_por_label = {"4cam_auth": "Sem splicing", "4cam_splc": "Com splicing"}
    analises = {
        "frequencia": "Frequência",
        "geometrica": "Geométrica",
        "bordas_e_sensores": "Bordas e sensores",
    }
    if nome_dataset not in datasets:
        raise ValueError(f"Dataset de amostra desconhecido: {nome_dataset!r}")
    if not nome_imagem:
        raise ValueError("Nome da imagem de amostra não pode estar vazio")
    if label not in splice_por_label:
        raise ValueError(f"Rótulo de amostra desconhecido: {label!r}")
    if analise not in analises:
        raise ValueError(f"Análise de amostra desconhecida: {analise!r}")
    return (
        f"{datasets[nome_dataset]} - {Path(nome_imagem).name} - "
        f"{splice_por_label[label]} - {analises[analise]}"
    )


def _adicionar_cabecalho_mapa(
    mapa: np.ndarray,
    titulo: str,
    rotulos: tuple[str, ...],
) -> np.ndarray:
    import cv2

    if mapa.ndim != 3 or mapa.shape[2] != 3 or not rotulos or mapa.shape[1] % len(rotulos):
        raise ValueError("O mapa precisa ter três canais e largura igualmente divisível pelos rótulos.")

    largura, altura_cabecalho = mapa.shape[1], 64
    largura_painel = largura // len(rotulos)
    cabecalho = np.full((altura_cabecalho, largura, 3), 255, dtype=np.uint8)
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    cor = (35, 35, 35)
    escala_titulo = 0.62
    tamanho, _ = cv2.getTextSize(titulo, fonte, escala_titulo, 1)
    if tamanho[0] > largura - 24:
        escala_titulo *= (largura - 24) / tamanho[0]
        tamanho, _ = cv2.getTextSize(titulo, fonte, escala_titulo, 1)
    cv2.putText(
        cabecalho, titulo, ((largura - tamanho[0]) // 2, 23), fonte, escala_titulo, cor, 1, cv2.LINE_AA,
    )

    for indice, rotulo in enumerate(rotulos):
        escala_rotulo = 0.58
        tamanho, _ = cv2.getTextSize(rotulo, fonte, escala_rotulo, 1)
        if tamanho[0] > largura_painel - 12:
            escala_rotulo *= (largura_painel - 12) / tamanho[0]
            tamanho, _ = cv2.getTextSize(rotulo, fonte, escala_rotulo, 1)
        x = indice * largura_painel + (largura_painel - tamanho[0]) // 2
        cv2.putText(cabecalho, rotulo, (x, 53), fonte, escala_rotulo, cor, 1, cv2.LINE_AA)
        if indice:
            cv2.line(cabecalho, (indice * largura_painel, 32), (indice * largura_painel, 63), (190, 190, 190), 1)

    return cv2.vconcat([cabecalho, mapa])


def _ajustar_dimensoes_painel(imagem: np.ndarray, largura_alvo: int, altura_alvo: int) -> np.ndarray:
    import cv2

    if imagem.ndim != 3 or imagem.shape[2] != 3 or largura_alvo <= 0 or altura_alvo <= 0:
        raise ValueError("A imagem precisa ter três canais e as dimensões alvo devem ser positivas.")

    altura, largura = imagem.shape[:2]
    escala = min(largura_alvo / largura, altura_alvo / altura)
    nova_largura = min(largura_alvo, max(1, round(largura * escala)))
    nova_altura = min(altura_alvo, max(1, round(altura * escala)))
    interpolacao = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
    redimensionada = cv2.resize(imagem, (nova_largura, nova_altura), interpolation=interpolacao)
    painel = np.full((altura_alvo, largura_alvo, 3), 255, dtype=imagem.dtype)
    x = (largura_alvo - nova_largura) // 2
    y = (altura_alvo - nova_altura) // 2
    painel[y:y + nova_altura, x:x + nova_largura] = redimensionada
    return painel


def gerar_imagens_amostra(dir_saida: Path) -> list[Path]:
    """Gera mapas das três análises para quatro imagens com painéis no tamanho CASIA."""
    import cv2

    raiz = Path(__file__).resolve().parent.parent
    destino = Path(dir_saida) / "imagens"
    arquivos_features = {
        "ruido_haar_hh.csv": ["image_id", "label", "win_r", "win_c", "ruido_mad"],
        "reamostragem_fft.csv": ["image_id", "label", "win_r", "win_c", "pico_reamostragem"],
        "bordas_halo.csv": ["image_id", "label", "win_r", "win_c", "borda_halo"],
        "ruido_prnu.csv": ["image_id", "label", "win_r", "win_c", "prnu_rms"],
        "segmentos_linhas.csv": ["image_id", "label", "x1", "y1", "x2", "y2"],
        "pontos_fuga.csv": ["image_id", "label", "vp1_x", "vp1_y", "vp2_x", "vp2_y"],
    }
    ausentes = [
        raiz / caminho
        for _, _, _, _, caminho in IMAGENS_AMOSTRA
        if not (raiz / caminho).is_file()
    ]
    for dataset in {entrada[0] for entrada in IMAGENS_AMOSTRA}:
        ausentes.extend(
            raiz / "analysis_results" / "features" / dataset / nome
            for nome in arquivos_features
            if not (raiz / "analysis_results" / "features" / dataset / nome).is_file()
        )
    if ausentes:
        print(f"[aviso] Mapas de exemplo não gerados; arquivos ausentes: {ausentes}")
        return []

    _, _, imagem_referencia_id, _, caminho_referencia = next(
        entrada for entrada in IMAGENS_AMOSTRA if entrada[0] == "casia_v1"
    )
    dados_referencia = np.fromfile(str(raiz / caminho_referencia), dtype=np.uint8)
    imagem_referencia = cv2.imdecode(
        dados_referencia, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if imagem_referencia is None:
        raise ValueError(f"Não foi possível ler a imagem CASIA de referência: {imagem_referencia_id}")
    altura_alvo, largura_alvo = imagem_referencia.shape[:2]

    cache: dict[tuple[str, str], pd.DataFrame] = {}

    def linhas_csv(dataset: str, nome: str, image_id: str, label: str) -> pd.DataFrame:
        chave = (dataset, nome)
        if chave not in cache:
            caminho = raiz / "analysis_results" / "features" / dataset / nome
            cache[chave] = pd.read_csv(caminho, usecols=arquivos_features[nome])
        tabela = cache[chave]
        linhas = tabela[tabela["image_id"].astype(str) == image_id]
        if linhas.empty:
            raise ValueError(f"Imagem {image_id!r} não encontrada em {dataset}/{nome}")
        if set(linhas["label"].astype(str)) != {label}:
            raise ValueError(f"Rótulo inesperado para {image_id!r} em {dataset}/{nome}")
        return linhas

    def grade_janelas(linhas: pd.DataFrame, valor: str, image_id: str) -> np.ndarray:
        coords = linhas[["win_r", "win_c"]].to_numpy(dtype=float)
        valores = pd.to_numeric(linhas[valor], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(coords).all() or not np.equal(coords, np.floor(coords)).all():
            raise ValueError(f"Coordenadas de janelas inválidas para {image_id!r}")
        if not np.isfinite(valores).all():
            raise ValueError(f"Valores não finitos em {valor} para {image_id!r}")
        coords = coords.astype(int)
        n_linhas, n_colunas = int(coords[:, 0].max()) + 1, int(coords[:, 1].max()) + 1
        if len(linhas) != n_linhas * n_colunas or len(np.unique(coords, axis=0)) != len(linhas):
            raise ValueError(f"Grade de janelas incompleta ou duplicada para {image_id!r}")
        grade = np.empty((n_linhas, n_colunas), dtype=np.float32)
        grade[coords[:, 0], coords[:, 1]] = valores
        return grade

    def mapa_colorido(grade: np.ndarray, largura: int, altura: int, mapa: int) -> np.ndarray:
        normalizada = cv2.normalize(grade, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        ampliada = cv2.resize(normalizada, (largura, altura), interpolation=cv2.INTER_LINEAR)
        return cv2.applyColorMap(ampliada, mapa)

    def ajustar_painel(painel: np.ndarray) -> np.ndarray:
        return _ajustar_dimensoes_painel(painel, largura_alvo, altura_alvo)

    def salvar(caminho: Path, imagem: np.ndarray) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        sucesso, conteudo = cv2.imencode(".png", imagem)
        if not sucesso:
            raise OSError(f"Falha ao codificar imagem: {caminho}")
        conteudo.tofile(str(caminho))

    destinos = []
    for dataset, nome_dataset, image_id, label, caminho_relativo in IMAGENS_AMOSTRA:
        caminho_imagem = raiz / caminho_relativo
        dados_imagem = np.fromfile(str(caminho_imagem), dtype=np.uint8)
        imagem = cv2.imdecode(dados_imagem, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if imagem is None:
            raise ValueError(f"Não foi possível ler a imagem: {caminho_imagem}")
        altura, largura = imagem.shape[:2]
        imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        original_cinza = cv2.cvtColor(imagem_cinza, cv2.COLOR_GRAY2BGR)
        base_features = raiz / "analysis_results" / "features" / dataset

        ruido = linhas_csv(dataset, "ruido_haar_hh.csv", image_id, label)
        reamostragem = linhas_csv(dataset, "reamostragem_fft.csv", image_id, label)
        mapa_frequencia = cv2.hconcat([
            ajustar_painel(original_cinza),
            ajustar_painel(
                mapa_colorido(grade_janelas(ruido, "ruido_mad", image_id), largura, altura, cv2.COLORMAP_INFERNO)
            ),
            ajustar_painel(
                mapa_colorido(
                    grade_janelas(reamostragem, "pico_reamostragem", image_id),
                    largura, altura, cv2.COLORMAP_MAGMA,
                )
            ),
        ])

        bordas = linhas_csv(dataset, "bordas_halo.csv", image_id, label)
        prnu = linhas_csv(dataset, "ruido_prnu.csv", image_id, label)
        mapa_bordas_sensores = cv2.hconcat([
            ajustar_painel(original_cinza),
            ajustar_painel(
                mapa_colorido(grade_janelas(bordas, "borda_halo", image_id), largura, altura, cv2.COLORMAP_TURBO)
            ),
            ajustar_painel(
                mapa_colorido(grade_janelas(prnu, "prnu_rms", image_id), largura, altura, cv2.COLORMAP_VIRIDIS)
            ),
        ])

        linhas = linhas_csv(dataset, "segmentos_linhas.csv", image_id, label)
        pontos = linhas_csv(dataset, "pontos_fuga.csv", image_id, label)
        if len(pontos) != 1:
            raise ValueError(f"Esperada uma linha de pontos de fuga para {image_id!r}")
        mapa_geometria = imagem.copy()
        for linha in linhas.itertuples(index=False):
            cv2.line(
                mapa_geometria,
                (int(round(linha.x1)), int(round(linha.y1))),
                (int(round(linha.x2)), int(round(linha.y2))),
                (0, 255, 0),
                2,
            )
        for rotulo, col_x, col_y, cor in (
            ("VP1", "vp1_x", "vp1_y", (0, 0, 255)),
            ("VP2", "vp2_x", "vp2_y", (255, 0, 0)),
        ):
            x, y = float(pontos.iloc[0][col_x]), float(pontos.iloc[0][col_y])
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            ponto = (int(round(x)), int(round(y)))
            if 0 <= ponto[0] < largura and 0 <= ponto[1] < altura:
                cv2.circle(mapa_geometria, ponto, 10, cor, 2)
                cv2.putText(
                    mapa_geometria, rotulo, (min(ponto[0] + 12, largura - 50), max(ponto[1] - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2,
                )

        mapa_geometria = ajustar_painel(mapa_geometria)
        stem = f"{nome_dataset}_{Path(image_id).stem}"
        for sufixo, mapa, rotulos in (
            (
                "frequencia", mapa_frequencia,
                ("Imagem original", "Ruído Haar HH (MAD)", "Pico de reamostragem (FFT)"),
            ),
            ("geometrica", mapa_geometria, ("Segmentos de linhas e pontos de fuga",)),
            (
                "bordas_e_sensores", mapa_bordas_sensores,
                ("Imagem original", "Borda de halo", "PRNU RMS"),
            ),
        ):
            caminho = destino / f"{stem}_{sufixo}.png"
            titulo = _titulo_mapa_amostra(nome_dataset, image_id, label, sufixo)
            salvar(caminho, _adicionar_cabecalho_mapa(mapa, titulo, rotulos))
            destinos.append(caminho)
    print(f"[Imagens] {len(destinos)} mapas salvos em {destino}")
    return destinos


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


def gerar_relatorio(
    metrica, por_cen, pares, contrastes, tab, entre, contr_entre, modo, n_boot, top_features,
) -> str:
    L: list[str] = [f"# Comparação dos 7 cenários — {metrica.upper().replace('_', '-')}", ""]
    por_cen = _rotular_cenarios(_ocultar_datasets_conjunto(por_cen))
    pares = _rotular_cenarios(_ocultar_datasets_conjunto(pares))
    contrastes = _rotular_cenarios(_ocultar_datasets_conjunto(contrastes))
    contr_entre = _rotular_cenarios(contr_entre)
    top_features = _rotular_cenarios(top_features)
    tab_exibicao = _rotular_cenarios(_ocultar_datasets_conjunto(tab.reset_index()))
    if modo == "resumo":
        L += ["> **Modo reduzido**: não há `predicoes/`; sem bootstrap pareado por combinação. "
              "Rode o experimento de novo (os hiperparâmetros salvos são reaproveitados) para gerá-las.", ""]
    else:
        L += [f"Bootstrap pareado por grupo de origem, {n_boot} réplicas, IC95% percentil, Holm nas comparações.", ""]

    L += ["## 1. Desempenho por combinação (treino → teste)", "",
          tab_exibicao.rename(columns={"experimento": "exp", "dataset_treino": "treino",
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
          _fmt(_rotular_cenarios(
              pd.DataFrame({"posto_medio": entre["postos_medios"], "media": entre["medias"]})
              .sort_values("posto_medio").reset_index().rename(columns={"index": "cenario"})
          )), ""]
    L += [f"Com {entre['n_blocos']} combinações o menor p possível do Wilcoxon exato é "
          f"{entre['p_minimo_wilcoxon']:.4f}; após Holm (21 pares) é muito difícil rejeitar. "
          "Use a contagem de vitórias como evidência de consistência.", ""]
    L += ["Composto vs componentes agregando combinações:", "", _fmt(contr_entre), ""]

    L += ["## 5. Cinco features mais importantes por modelo", ""]
    if len(top_features):
        L += ["Importância por redução média de impureza do Random Forest.", "", _fmt(top_features), ""]
    else:
        L += ["Nenhum modelo `.joblib` encontrado; as importâncias não foram geradas.", ""]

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
    vmin = 0.0 if metrica == "acuracia" else 0.4
    im = ax.imshow(tab.to_numpy(), cmap="viridis", vmin=vmin, vmax=1.0, aspect="auto")
    ax.set_xticks(range(tab.shape[1]), [_rotulo_cenario(c) for c in tab.columns], rotation=30, ha="right")
    ax.set_yticks(range(len(tab)), [_rotulo_combinacao(i) for i in tab.index])
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v < 0.75 else "k", fontsize=8)
    fig.colorbar(im, label=metrica)
    ax.set_title(f"{metrica} por cenário e combinação (experimento | treino | teste)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def _rotulo_combinacao(indice) -> str:
    experimento, treino, teste = map(str, indice)
    if "conjunto" in experimento.lower() and treino.startswith("conjunto("):
        treino = "conjunto"
    return " | ".join((experimento, treino, teste))


def _ocultar_datasets_conjunto(df: pd.DataFrame) -> pd.DataFrame:
    """Omite os nomes dos datasets no rótulo de treino do experimento conjunto."""
    resultado = df.copy()
    if {"experimento", "dataset_treino"} <= set(resultado.columns):
        conjunto = resultado["experimento"].astype(str).str.lower().str.startswith("conjunto")
        resultado.loc[conjunto, "dataset_treino"] = "conjunto"
    return resultado


# ----------------------------------------------------------------------------
# Orquestração
# ----------------------------------------------------------------------------
def analisar(dir_saida: Path, metrica: str = "roc_auc", n_boot: int = 2000, seed: int = 42,
             dir_destino: Path | None = None) -> dict:
    dir_saida = Path(dir_saida)
    destino = Path(dir_destino) if dir_destino else dir_saida / "comparacao_cenarios"
    destino.mkdir(parents=True, exist_ok=True)
    imagens = gerar_imagens_amostra(dir_saida)
    top_features = principais_features_modelos(dir_saida / "modelos")
    if len(top_features):
        top_features_exibicao = _rotular_cenarios(top_features)
        top_features_exibicao.to_csv(destino / "top_5_features_por_modelo.csv", index=False)
        (destino / "top_5_features_por_modelo.txt").write_text(
            _formatar_top_features_txt(top_features), encoding="utf-8",
        )
        ARQUIVO_TABELA_FEATURES_TEX.parent.mkdir(parents=True, exist_ok=True)
        ARQUIVO_TABELA_FEATURES_TEX.write_text(
            _formatar_top_features_tex(top_features), encoding="utf-8",
        )
    else:
        print(f"[aviso] Nenhum modelo .joblib encontrado em {dir_saida / 'modelos'}; sem importâncias de features.")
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
        tab_acuracia = tab if metrica == "acuracia" else _tabela_predicoes(dados, "acuracia")
    else:
        modo = "resumo"
        r = carregar_resumos(dir_saida, metrica)
        tab = r.pivot_table(index=["experimento", "dataset_treino", "dataset_teste"],
                            columns="cenario", values="valor", aggfunc="first")
        if metrica == "acuracia":
            tab_acuracia = tab
        else:
            acuracia = carregar_resumos(dir_saida, "acuracia")
            tab_acuracia = acuracia.pivot_table(
                index=["experimento", "dataset_treino", "dataset_teste"],
                columns="cenario",
                values="valor",
                aggfunc="first",
            )
        por_cen = pares = contrastes = pd.DataFrame()

    entre = analise_entre_combinacoes(tab)
    contr_entre = contrastes_entre_combinacoes(tab)

    _rotular_cenarios(tab).to_csv(destino / f"tabela_{metrica}.csv")
    if len(por_cen):
        _rotular_cenarios(por_cen).to_csv(destino / f"{metrica}_por_cenario_ic.csv", index=False)
        _rotular_cenarios(pares).to_csv(destino / f"{metrica}_pares_por_combinacao.csv", index=False)
        _rotular_cenarios(contrastes).to_csv(destino / f"{metrica}_composto_vs_componentes.csv", index=False)
    _rotular_cenarios(entre["pares"]).to_csv(destino / f"{metrica}_pares_entre_combinacoes.csv", index=False)
    _rotular_cenarios(contr_entre).to_csv(
        destino / f"{metrica}_composto_vs_componentes_global.csv", index=False,
    )
    try:
        _figura(tab, destino / f"mapa_{metrica}.png", metrica)
        if metrica != "acuracia":
            _figura(tab_acuracia, destino / "mapa_acuracia.png", "acuracia")
    except Exception as e:  # figura é opcional
        print(f"[aviso] figura não gerada: {e}")
    relatorio = gerar_relatorio(
        metrica, por_cen, pares, contrastes, tab, entre, contr_entre, modo, n_boot, top_features,
    )
    (destino / f"relatorio_{metrica}.md").write_text(relatorio, encoding="utf-8")
    print(f"\n[Saída] {destino}")
    return {"tabela": tab, "entre": entre, "contrastes_global": contr_entre, "modo": modo,
            "por_cenario": por_cen, "pares": pares, "contrastes": contrastes,
            "top_features": top_features, "imagens": imagens, "destino": destino}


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
    tempo_inicio_total = time.perf_counter()
    try:
        a = _parser().parse_args()
        analisar(Path(a.dir), a.metrica, a.n_boot, a.seed, Path(a.destino) if a.destino else None)
    finally:
        print(f"\n[Tempo de execução total] {time.perf_counter() - tempo_inicio_total:.2f}s")
